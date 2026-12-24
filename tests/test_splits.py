import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from PIL import Image

from dataloader import build_loader
from utils.dataset_layout import DatasetLayout, label_path
from utils.make_splits import make_splits, validate_splits


class SplitTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Path(temp.name)
        self.data = self.workspace / "data"
        self.metadata = self.workspace / "data_metadata"

    def sequence(self, name, frame_widths, *, group=None, frame_groups=None, dataset="ARD-MAV", source_split="train"):
        images = []
        for index, widths in enumerate(frame_widths):
            rel = Path(dataset, name, f"frame{index}.png")
            image = self.data / "images" / rel
            image.parent.mkdir(parents=True, exist_ok=True)
            image.touch()
            if widths is not None:
                label = (self.data / "bounding_box_class" / rel).with_suffix(".json")
                label.parent.mkdir(parents=True, exist_ok=True)
                label.write_text(json.dumps({
                    f"object_{index}": {"class": "drone", "bbox": [0.5, 0.5, width, 0.1]}
                    for index, width in enumerate(widths)
                }), encoding="utf-8")
            row = {"image_file": f"{name}/frame{index}.png"}
            source_group = frame_groups[index] if frame_groups is not None else group or name
            if dataset == "ARD-MAV":
                row["source"] = {"video_member": source_group}
            elif dataset == "avid":
                row.update(video_id=source_group, source_split=source_split)
            if dataset in {"ARD-MAV", "avid"}:
                provenance = self.metadata / dataset / "provenance.jsonl"
                provenance.parent.mkdir(parents=True, exist_ok=True)
                with provenance.open("a", encoding="utf-8") as stream:
                    stream.write(json.dumps(row) + "\n")
            images.append(image.relative_to(self.data).as_posix())
        return images

    def lists(self, **splits):
        directory = self.workspace / "manual"
        directory.mkdir(exist_ok=True)
        for split, images in splits.items():
            (directory / f"{split}.txt").write_text("\n".join(images) + "\n", encoding="utf-8")
        return directory

    def partition(self, mapping):
        train = self.data / "train"
        train.mkdir()
        (self.data / "images").rename(train / "images")
        (self.data / "bounding_box_class").rename(train / "bounding_box_classes")
        for original, current in mapping.items():
            retained = f"train/{original}"
            if retained == current:
                continue
            for old, new in (
                (self.data / retained, self.data / current),
                (label_path(self.data, retained), label_path(self.data, current)),
            ):
                if old.is_file():
                    new.parent.mkdir(parents=True, exist_ok=True)
                    old.rename(new)
        (self.metadata / "split_manifest.json").write_text(
            json.dumps({"schema_version": 1, "image_paths": mapping}), encoding="utf-8",
        )

    def test_partitioned_training_uses_only_train_and_resolves_legacy_lists(self):
        prefix, tail = self.sequence("selected", [[0.03], [0.04]])
        other, = self.sequence("unselected", [[0.05]])
        retained = f"train/{prefix}"
        held_out = f"test/{prefix}"
        self.partition({prefix: retained, tail: held_out})
        generated = self.workspace / "generated"

        with self.assertLogs("apollo.splits", level="INFO") as logs:
            make_splits(self.data, generated)

        validated = validate_splits(self.data, generated)
        self.assertCountEqual(validated["train"] + validated["val"], [retained, f"train/{other}"])
        self.assertNotIn("without published images", "\n".join(logs.output))
        self.assertEqual(DatasetLayout(self.data).original_image(held_out), tail)

        manual = self.lists(train=[prefix], val=[other])
        self.assertEqual(validate_splits(self.data, manual), {"train": [retained], "val": [f"train/{other}"]})
        for image, message in ((tail, "moved to test"), (held_out, "requires train/images")):
            with self.subTest(image=image):
                manual = self.lists(train=[image], val=[other])
                with self.assertRaisesRegex(ValueError, message):
                    validate_splits(self.data, manual)
                with self.assertRaisesRegex(ValueError, message):
                    build_loader(self.data, manual / "train.txt", ["drone"], (8, 8), shuffle=False, split="train")

    def test_partitioned_test_loader_reads_its_own_current_labels(self):
        prefix, tail = self.sequence("selected", [[0.03], [0.04]])
        held_out = f"test/{prefix}"
        self.partition({prefix: f"train/{prefix}", tail: held_out})
        Image.new("RGB", (8, 8)).save(self.data / held_out)
        legacy = self.workspace / "historical" / "test.txt"
        path = DatasetLayout(self.data).split_list("test", legacy)
        self.assertEqual(path, self.data / "test.txt")
        path.write_text(f"{held_out}\n", encoding="utf-8")

        loader = build_loader(self.data, path, ["drone"], (8, 8), shuffle=False, split="test")
        self.assertEqual(next(iter(loader))["targets"][0]["labels"].tolist(), [0])
        label_path(self.data, held_out).write_text("{}", encoding="utf-8")
        edited = next(iter(loader))["targets"][0]
        self.assertTrue(edited["annotated"])
        self.assertEqual(edited["labels"].tolist(), [])
        self.assertNotEqual(label_path(self.data, f"train/{prefix}").read_text(encoding="utf-8"), "{}")

        path.write_text(f"train/{prefix}\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "requires test/images"):
            build_loader(self.data, path, ["drone"], (8, 8), shuffle=False, split="test")

    def test_partitioned_split_uses_explicit_metadata_directory(self):
        prefix, tail = self.sequence("selected", [[0.03], [0.04]])
        other, = self.sequence("unselected", [[0.05]])
        retained = f"train/{prefix}"
        self.partition({prefix: retained, tail: f"test/{prefix}"})
        alternate = self.metadata.rename(self.workspace / "alternate-metadata")
        manual = self.lists(train=[prefix], val=[other])

        paths = validate_splits(self.data, manual, metadata_root=alternate)
        self.assertEqual(paths, {"train": [retained], "val": [f"train/{other}"]})
        loader = build_loader(self.data, manual / "train.txt", ["drone"], (8, 8), shuffle=False,
                              split="train", metadata_root=alternate)
        self.assertEqual(loader.dataset.paths, [retained])
        generated = self.workspace / "generated"
        make_splits(self.data, generated, metadata_root=alternate)
        paths = validate_splits(self.data, generated, metadata_root=alternate)
        self.assertCountEqual(paths["train"] + paths["val"], [retained, f"train/{other}"])

    def test_loader_generates_and_reads_missing_split_only_when_requested(self):
        first = self.sequence("first", [[]])
        second = self.sequence("second", [[]])
        directory = self.workspace / "generated"

        val = directory / "val.txt"
        with self.assertRaises(FileNotFoundError):
            build_loader(self.data, val, ["drone"], (8, 8), shuffle=False)
        self.assertFalse(directory.exists())

        loader = build_loader(self.data, val, ["drone"], (8, 8), shuffle=False, generate_splits=True)

        train = (directory / "train.txt").read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(loader.dataset.paths), 1)
        self.assertCountEqual(train + loader.dataset.paths, first + second)

    def test_loader_preserves_existing_split_by_default(self):
        first = self.sequence("first", [[]])
        second = self.sequence("second", [[]])
        directory = self.lists(val=first + second)
        val = directory / "val.txt"
        original = val.read_bytes()

        loader = build_loader(self.data, val, ["drone"], (8, 8), shuffle=False)

        self.assertEqual(loader.dataset.paths, first + second)
        self.assertEqual(val.read_bytes(), original)
        self.assertFalse((directory / "train.txt").exists())

    def test_loader_replaces_both_existing_splits_when_generation_requested(self):
        first = self.sequence("first", [[]])
        second = self.sequence("second", [[]])
        directory = self.lists(train=first + second, val=first + second)
        val = directory / "val.txt"

        loader = build_loader(self.data, val, ["drone"], (8, 8), shuffle=False, generate_splits=True)

        rows = validate_splits(self.data, directory)
        self.assertEqual(len(rows["train"]), 1)
        self.assertEqual(len(rows["val"]), 1)
        self.assertCountEqual(rows["train"] + rows["val"], first + second)
        self.assertEqual(loader.dataset.paths, rows["val"])

    def test_manual_cutoffs_and_full_sequence_filter_in_all_splits(self):
        tiny_sequences = [
            self.sequence(f"drop_{split}", [[0.13], [0.1229], None, [0.1229]])[0]
            for split in ("train", "val")
        ]
        train = self.sequence("half_boxes", [[0.1229, 0.13]])[0]
        val = self.sequence("half_frames", [[0.1229], []])[0]
        equal = self.sequence("width_equals_configured_threshold", [[0.123]])[0]
        manual = self.lists(train=[tiny_sequences[0], train, equal], val=[tiny_sequences[1], val])
        originals = {path: path.read_bytes() for path in manual.iterdir()}

        surviving = validate_splits(self.data, manual, exclude_tiny_box_sequences=12.3)

        self.assertEqual(surviving, {"train": [train, equal], "val": [val]})
        self.assertEqual({path: path.read_bytes() for path in manual.iterdir()}, originals)

    def test_recording_groups_remain_disjoint_with_manual_filtering(self):
        train = self.sequence("train", [[0.02]], group="shared")
        val = self.sequence("val", [[0.02]])
        excluded = self.sequence("tiny_val", [[0.001]], group="shared")
        manual = self.lists(train=train, val=[*excluded, *val])

        with self.assertRaisesRegex(ValueError, "source group 'shared' crosses splits"):
            validate_splits(self.data, manual, exclude_tiny_box_sequences=True)

    def test_automatic_split_keeps_linked_sequences_in_one_split(self):
        bridge = self.sequence("bridge", [[], []], frame_groups=("recording_left", "recording_shared"))
        linked = self.sequence("linked", [[]], group="recording_shared")
        unrelated = self.sequence("unrelated", [[]])

        with self.assertLogs("apollo.splits", level="INFO") as logs:
            paths = make_splits(self.data, self.workspace / "linked")

        rows = {split: path.read_text(encoding="utf-8").splitlines() for split, path in paths.items()}
        self.assertCountEqual([sorted(images) for images in rows.values()], [sorted(bridge + linked), unrelated])
        self.assertEqual(validate_splits(self.data, paths), rows)
        counts = "; ".join(
            f"{split} {len(images)} images, {len({Path(image).parent for image in images})} seq"
            for split, images in rows.items()
        )
        self.assertIn(f"ARD-MAV: total 4 images; {counts}", "\n".join(logs.output))

    def test_automatic_filter_happens_before_smoke_sampling(self):
        for group in ("a", "b"):
            self.sequence(group, [[0.025], [0.03]])
        self.sequence("tiny", [[0.03], [0.0249], [0.0249]])

        paths = make_splits(self.data, self.workspace / "smoke", exclude_tiny_box_sequences=2.5,
                            smoke_groups_per_split=1, smoke_frames_per_group=1)

        rows = {split: path.read_text(encoding="utf-8").splitlines() for split, path in paths.items()}
        self.assertTrue(all(len(images) == 1 for images in rows.values()))
        self.assertEqual({Path(images[0]).parent.name for images in rows.values()}, {"a", "b"})
        self.assertFalse((self.workspace / "smoke" / "test.txt").exists())

    def test_manual_directory_ignores_legacy_test_file(self):
        train = self.sequence("train", [[0.03]])
        val = self.sequence("val", [[0.03]])
        manual = self.lists(train=train, val=val)
        legacy = manual / "test.txt"
        legacy.write_text("unusable and ignored legacy path\n", encoding="utf-8")

        self.assertEqual(validate_splits(self.data, manual), {"train": train, "val": val})
        self.assertEqual(legacy.read_text(encoding="utf-8"), "unusable and ignored legacy path\n")

    def test_manual_unverified_sequences_and_missing_annotations(self):
        train = self.sequence("train", [None], dataset="new_source")
        val = self.sequence("val", [[]], dataset="new_source")
        manual = self.lists(train=train, val=val)

        with self.assertLogs("apollo.splits", level="WARNING") as logs:
            self.assertEqual(validate_splits(self.data, manual), {"train": train, "val": val})

        self.assertIn("original recordings cannot be verified for 2 listed frames", "\n".join(logs.output))
        self.assertIn("train: 1 listed frames without source annotations will be masked", "\n".join(logs.output))

    def test_automatic_partitions_cover_eligible_frames_and_omit_avid_holdout(self):
        eligible = set()
        for group in ("avid_a", "avid_b", "avid_c"):
            eligible.update(self.sequence(group, [[0.03]], dataset="avid"))
        self.sequence("official_holdout", [[0.03], [0.03]], dataset="avid", source_split="val")
        for group in ("ard_a", "ard_b", "ard_c"):
            eligible.update(self.sequence(group, [[0.03]]))
        destination = self.workspace / "mixed"

        with self.assertLogs("apollo.splits", level="INFO") as logs:
            paths = make_splits(self.data, destination)
        self.assertEqual(set(paths), {"train", "val"})
        self.assertEqual({path.name for path in destination.iterdir()}, {"train.txt", "val.txt"})
        training, validation = (set(paths[split].read_text(encoding="utf-8").splitlines()) for split in ("train", "val"))
        self.assertFalse(training & validation)
        self.assertEqual(training | validation, eligible)
        self.assertIn("; 2 reserved", "\n".join(logs.output))

    def test_opt_in_includes_labeled_avid_holdout_by_original_recording(self):
        training = self.sequence("official_train", [[0.03]], dataset="avid")
        positive, missing_label = self.sequence(
            "official_val_first_part", [[0.03], None], group="shared", dataset="avid", source_split="val",
        )
        negative, = self.sequence(
            "official_val_second_part", [[]], group="shared", dataset="avid", source_split="val",
        )
        other_holdout = self.sequence("other_official_val", [[0.03]], dataset="avid", source_split="val")

        paths = make_splits(self.data, self.workspace / "include-holdout", include_avid_holdout=True)

        rows = {split: path.read_text(encoding="utf-8").splitlines() for split, path in paths.items()}
        self.assertCountEqual(rows["train"] + rows["val"], [*training, positive, negative, *other_holdout])
        self.assertNotIn(missing_label, rows["train"] + rows["val"])
        self.assertEqual(positive in rows["train"], negative in rows["train"])
        self.assertEqual(validate_splits(self.data, paths, include_avid_holdout=True), rows)

        manual = self.lists(train=[positive], val=[negative])
        with self.assertRaisesRegex(ValueError, "source group 'shared' crosses splits"):
            validate_splits(self.data, manual, include_avid_holdout=True)

    def test_manual_lists_reject_avid_holdout(self):
        train = self.sequence("train", [[0.03]], dataset="avid")
        plan = self.sequence("official_holdout", [[0.03]], dataset="avid", source_split="val")
        manual = self.lists(train=train, val=plan)
        with self.assertRaisesRegex(ValueError, "Official AVID holdout frame .* must stay outside train and val"):
            validate_splits(self.data, manual)

    def test_manual_holdout_check_uses_original_recording_metadata(self):
        train = self.sequence("incorrectly_exported", [[0.03]], dataset="avid", group="heldout")
        self.sequence("official_holdout", [[0.03]], dataset="avid", group="heldout", source_split="val")
        val = self.sequence("val", [[0.03]])
        manual = self.lists(train=train, val=val)
        with self.assertRaisesRegex(ValueError, "Official AVID holdout frame .* must stay outside train and val"):
            validate_splits(self.data, manual)

    def test_conflicting_original_avid_recording_assignment_is_rejected_before_filter(self):
        self.sequence("training_part", [[0.03]], group="shared", dataset="avid")
        self.sequence("tiny_official", [[0.001]], group="shared", dataset="avid", source_split="val")

        with self.assertRaisesRegex(ValueError, "shares an original recording across its official"):
            make_splits(self.data, self.workspace / "avid", exclude_tiny_box_sequences=True)

    def test_width_zero_disables_filter_and_booleans_preserve_previous_behavior(self):
        narrow = self.sequence("narrow", [[0.0099]])[0]
        train = self.sequence("equal_to_one_percent", [[0.01]])[0]
        val = self.sequence("validation", [[0.025]])[0]
        manual = self.lists(train=[narrow, train], val=[val])

        for setting in (0, 0.0, False):
            with self.subTest(setting=setting):
                self.assertEqual(validate_splits(self.data, manual, exclude_tiny_box_sequences=setting),
                                 {"train": [narrow, train], "val": [val]})
        for setting in (1.0, True):
            with self.subTest(setting=setting):
                self.assertEqual(validate_splits(self.data, manual, exclude_tiny_box_sequences=setting),
                                 {"train": [train], "val": [val]})

    def test_width_one_hundred_is_valid_and_retains_boxes_with_full_image_width(self):
        narrower = self.sequence("narrower", [[0.9999]])[0]
        train = self.sequence("train", [[1.0]])[0]
        val = self.sequence("validation", [[1.0]])[0]
        manual = self.lists(train=[narrower, train], val=[val])

        self.assertEqual(validate_splits(self.data, manual, exclude_tiny_box_sequences=100),
                         {"train": [train], "val": [val]})

    def test_width_percentage_rejects_invalid_values(self):
        for setting in (-1, 101, "1", "false", float("nan"), float("inf"), None):
            with self.subTest(setting=setting):
                with self.assertRaisesRegex(ValueError, "0.*100"):
                    make_splits(self.data, self.workspace / "invalid", exclude_tiny_box_sequences=setting)
                with self.assertRaisesRegex(ValueError, "0.*100"):
                    validate_splits(self.data, self.workspace / "missing", exclude_tiny_box_sequences=setting)


if __name__ == "__main__":
    unittest.main()
