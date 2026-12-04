import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from utils.make_splits import make_splits, validate_splits


class SplitTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.workspace = Path(temp.name)
        self.data = self.workspace / "data"
        self.metadata = self.workspace / "data_metadata"

    def sequence(self, name, frame_widths, *, group=None, dataset="ARD-MAV", source_split="train"):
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
            if dataset == "ARD-MAV":
                row["source"] = {"video_member": group or name}
            elif dataset == "avid":
                row.update(video_id=group or name, source_split=source_split)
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

    def test_manual_cutoffs_and_full_sequence_filter_in_all_splits(self):
        tiny_sequences = [
            self.sequence(f"drop_{split}", [[0.02], [0.001], None, [0.001]])[0]
            for split in ("train", "val", "test")
        ]
        train = self.sequence("half_boxes", [[0.001, 0.02]])[0]
        val = self.sequence("half_frames", [[0.001], []])[0]
        test = self.sequence("width_equals_one_percent", [[0.01]])[0]
        manual = self.lists(train=[tiny_sequences[0], train], val=[tiny_sequences[1], val],
                            test=[tiny_sequences[2], test])
        originals = {path: path.read_bytes() for path in manual.iterdir()}

        surviving = validate_splits(self.data, manual, exclude_tiny_box_sequences=True)

        self.assertEqual(surviving, {"train": [train], "val": [val], "test": [test]})
        self.assertEqual({path: path.read_bytes() for path in manual.iterdir()}, originals)

    def test_recording_groups_remain_disjoint_with_manual_filtering(self):
        train = self.sequence("train", [[0.02]], group="shared")
        val = self.sequence("val", [[0.02]])
        excluded = self.sequence("tiny_test", [[0.001]], group="shared")
        test = self.sequence("test", [[0.02]])
        manual = self.lists(train=train, val=val, test=[*excluded, *test])

        with self.assertRaisesRegex(ValueError, "source group 'shared' crosses splits"):
            validate_splits(self.data, manual, exclude_tiny_box_sequences=True)

    def test_automatic_filter_happens_before_smoke_sampling(self):
        for group in ("a", "b", "c"):
            self.sequence(group, [[0.03], [0.03]])
        self.sequence("tiny", [[0.03], [0.001], [0.001]])

        paths = make_splits(self.data, self.workspace / "smoke", exclude_tiny_box_sequences=True,
                            smoke_groups_per_split=1, smoke_frames_per_group=1)

        rows = {split: path.read_text(encoding="utf-8").splitlines() for split, path in paths.items()}
        self.assertTrue(all(len(images) == 1 for images in rows.values()))
        self.assertEqual({Path(images[0]).parent.name for images in rows.values()}, {"a", "b", "c"})

    def test_supplied_test_list_holds_out_recording_after_filter(self):
        self.sequence("a", [[0.03]])
        self.sequence("b", [[0.03]])
        shared = self.sequence("different_export_sequence", [[0.03]], group="held_out")[0]
        excluded = self.sequence("tiny_supplied", [[0.001]], group="held_out")[0]
        test = self.sequence("kept_supplied", [[0.03]])[0]
        supplied = self.workspace / "heldout.txt"
        supplied.write_text(f"{excluded}\n{test}\n", encoding="utf-8")

        with self.assertLogs("apollo.splits", level="INFO") as logs:
            paths = make_splits(self.data, self.workspace / "run", test_list=supplied, exclude_tiny_box_sequences=True)

        rows = {split: path.read_text(encoding="utf-8").splitlines() for split, path in paths.items()}
        self.assertEqual(rows["test"], [test])
        self.assertNotIn(shared, rows["train"] + rows["val"])
        self.assertIn("Excluded 1 supplied test frames", "\n".join(logs.output))

    def test_manual_unverified_sequences_and_missing_annotations(self):
        train = self.sequence("train", [None], dataset="new_source")
        val = self.sequence("val", [[]], dataset="new_source")
        test = self.sequence("test", [None], dataset="new_source")
        manual = self.lists(train=train, val=val, test=test)

        with self.assertLogs("apollo.splits", level="WARNING") as logs:
            self.assertEqual(validate_splits(self.data, manual), {"train": train, "val": val, "test": test})

        self.assertIn("original recordings cannot be verified for 3 listed frames", "\n".join(logs.output))
        self.assertIn("train: 1 listed frames without source annotations will be masked", "\n".join(logs.output))

    def test_filter_does_not_promote_avid_training_recordings_into_test(self):
        for group in ("avid_a", "avid_b", "avid_c"):
            self.sequence(group, [[0.03]], dataset="avid")
        self.sequence("tiny_official", [[0.001]], dataset="avid", source_split="val")
        for group in ("ard_a", "ard_b", "ard_c"):
            self.sequence(group, [[0.03]])

        with self.assertRaisesRegex(ValueError, "No test frames remain"):
            make_splits(self.data, self.workspace / "avid", datasets=["avid"], exclude_tiny_box_sequences=True)

        paths = make_splits(self.data, self.workspace / "mixed", exclude_tiny_box_sequences=True)

        test = paths["test"].read_text(encoding="utf-8").splitlines()
        self.assertEqual(len(test), 1)
        self.assertTrue(test[0].startswith("images/ARD-MAV/"))

    def test_conflicting_original_avid_recording_assignment_is_rejected_before_filter(self):
        self.sequence("training_part", [[0.03]], group="shared", dataset="avid")
        self.sequence("tiny_official", [[0.001]], group="shared", dataset="avid", source_split="val")

        with self.assertRaisesRegex(ValueError, "shares an original recording across its official"):
            make_splits(self.data, self.workspace / "avid", exclude_tiny_box_sequences=True)

    def test_sequence_flag_requires_boolean(self):
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            make_splits(self.data, self.workspace / "invalid", exclude_tiny_box_sequences="false")
        with self.assertRaisesRegex(ValueError, "must be a boolean"):
            validate_splits(self.data, self.workspace / "missing", exclude_tiny_box_sequences="false")


if __name__ == "__main__":
    unittest.main()
