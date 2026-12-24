from argparse import Namespace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from dataloader import _is_prepared_native_crop_split, build_loader, prepare_input, set_loader_epoch
from train import initialize_artifacts, make_loader
from utils.dataset_layout import label_path
from utils.experiment import split_hashes
from utils.temporal_feedback import ground_truth_batch_inputs


class NativeCropTests(unittest.TestCase):
    width, height = 40, 10
    image_size = (10, 10)
    class_names = ["bird", "nonbird"]
    class_map = {"drone": "nonbird"}

    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.workspace = Path(directory.name)
        self.root = self.workspace / "data"
        self.pixels = np.arange(self.width * self.height * 3, dtype=np.uint8).reshape(self.height, self.width, 3)

    def frame(self, sequence, *objects, pixels=None, number=0):
        path = f"images/example/{sequence}/frame{number}.png"
        image = self.root / path
        image.parent.mkdir(parents=True, exist_ok=True)
        pixels = self.pixels if pixels is None else pixels
        height, width = pixels.shape[:2]
        Image.fromarray(pixels).save(image)
        target = label_path(self.root, path)
        target.parent.mkdir(parents=True, exist_ok=True)
        contents = {}
        for index, (class_name, (x1, y1, x2, y2)) in enumerate(objects):
            contents[f"object_{index}"] = {
                "class": class_name,
                "bbox": [
                    (x1 + x2) / (2 * width), (y1 + y2) / (2 * height),
                    (x2 - x1) / width, (y2 - y1) / height,
                ],
            }
        target.write_text(json.dumps(contents), encoding="utf-8")
        return path

    def list(self, directory, split, paths):
        path = directory / f"{split}.txt"
        path.write_text("\n".join(paths) + "\n", encoding="utf-8")
        return path

    def loader(self, paths, *, workers=0, **options):
        return build_loader(
            self.root, self.list(self.workspace, "train", paths), self.class_names, self.image_size,
            shuffle=False, native_random_crop=True, seed=42, workers=workers, class_map=self.class_map, **options,
        )

    def test_preserves_anchor_pixels_and_clips_secondary_boxes(self):
        path = self.frame(
            "positive", ("bird", (1, 1, 9, 7)), ("drone", (6, 0, 18, 7)), ("drone", (25, 0, 37, 6)),
        )
        image, target, sample_path, geometry = self.loader([path]).dataset[0]
        self.assertEqual(sample_path, path)
        left, top = target["crop_origin"]
        self.assertIn(left, (0, 1))
        self.assertEqual(top, 0)
        self.assertEqual(geometry.content_bounds, (0, 0, 10, 10))
        self.assertEqual(geometry.scale, (1, 1))
        expected = self.pixels[:, left:left + 10]
        self.assertTrue(np.array_equal((image * 255).round().byte().permute(1, 2, 0).numpy(), expected))
        self.assertEqual(target["labels"].tolist(), [0, 1])
        self.assertEqual(target["is_bird"].tolist(), [True, False])
        expected_boxes = torch.tensor([[1, 1, 9, 7], [6, 0, left + 10, 7]], dtype=torch.float64)
        torch.testing.assert_close(target["original_boxes"], expected_boxes)
        torch.testing.assert_close(geometry.to_original(target["boxes"].double()), expected_boxes)

    def test_temporal_frames_and_prior_labels_share_the_current_frames_crop(self):
        for height in (8, 10):
            with self.subTest(height=height):
                pixels = np.tile(np.arange(40, dtype=np.uint8), (height, 1))
                past = self.frame("clip", ("drone", (10, 2, 15, 6)), ("drone", (1, 1, 3, 3)), pixels=pixels)
                recent = self.frame("clip", ("drone", (16, 2, 19, 6)), number=1, pixels=pixels + 60)
                anchor = self.frame("clip", ("bird", (12, 0, 12 + height, height)), number=2, pixels=pixels + 120)
                loader = self.loader([past, recent, anchor], input_mode="gray3_heatmap", input_channels=4,
                                     ground_truth_history=True, batch_size=3)
                batch = next(iter(loader))
                geometry = batch["geometry"][-1]
                np.testing.assert_allclose(batch["targets"][-1]["crop_origin"], [12, 0], atol=1e-7)
                for channel in range(3):
                    expected = Image.fromarray(pixels + channel * 60).crop((12, 0, 12 + height, height))
                    expected = expected.resize((10, 10), Image.Resampling.BILINEAR)
                    actual = (batch["images"][-1, channel] * 255).round().byte().numpy()
                    np.testing.assert_array_equal(actual, np.asarray(expected))
                older, latest = (targets[-1] for targets in batch["history_targets"])
                for prior, clipped_pixels in ((older, [12, 2, 15, 6]), (latest, [16, 2, 19, 6])):
                    expected = geometry.to_input(torch.tensor([clipped_pixels], dtype=torch.float32))
                    torch.testing.assert_close(prior["boxes"], expected)
                self.assertEqual(batch["history_valid"].tolist(), [[False, False], [False, True], [True, True]])
                inputs = ground_truth_batch_inputs(batch, heatmap_stride=1, diameter_scale=0.2)
                self.assertEqual(inputs[0, 3].count_nonzero(), 0)
                # Both historical nonbird objects remain visible even though the current box is a bird.
                self.assertGreater(float(inputs[-1, 3, :, :4].max()), 0.1)
                self.assertGreater(float(inputs[-1, 3, :, 5:].max()), 0.3)

    def test_upscale_covers_input_and_preserves_a_complete_target_at_source_edges(self):
        color = (31, 109, 203)
        cases = (
            ((8, 6), (3, 5.5, 5.5, 8), (0, 2), 10 / 6),
            ((8, 40), (38, 1, 40, 4), (32, 0), 10 / 8),
        )
        for index, (size, box, origin, scale) in enumerate(cases):
            with self.subTest(source_size=size):
                pixels = np.full((*size, 3), color, dtype=np.uint8)
                path = self.frame(f"zoom_{index}", ("drone", box), pixels=pixels)
                image, target, _, geometry = self.loader([path]).dataset[0]
                self.assertEqual(geometry.original_size, size)
                self.assertEqual(geometry.content_bounds, (0, 0, 10, 10))
                self.assertEqual(geometry.scale, (scale, scale))
                for observed, expected in zip(target["crop_origin"], origin, strict=True):
                    self.assertAlmostEqual(observed, expected)
                torch.testing.assert_close(image * 255, torch.tensor(color)[:, None, None].expand_as(image).float())
                expected_box = torch.tensor([box], dtype=torch.float64)
                torch.testing.assert_close(target["original_boxes"], expected_box)
                torch.testing.assert_close(geometry.to_original(target["boxes"].double()), expected_box)
                self.assertTrue(((target["boxes"] >= 0) & (target["boxes"] <= 10)).all())

    def test_zero_crop_probability_keeps_full_image_and_all_targets(self):
        path = self.frame("positive", ("bird", (1, 1, 9, 7)), ("drone", (29, 1, 36, 9)))
        loader = self.loader([path], native_random_crop_probability=0.0)
        expected, full_geometry = prepare_input(Image.fromarray(self.pixels), self.image_size)
        for seed in (42, 43, 44):
            set_loader_epoch(loader, seed)
            image, target, _, geometry = loader.dataset[0]
            self.assertNotIn("crop_origin", target)
            self.assertEqual(geometry, full_geometry)
            torch.testing.assert_close(
                geometry.to_original(target["boxes"].double()),
                torch.tensor([[1, 1, 9, 7], [29, 1, 36, 9]], dtype=torch.float64),
                atol=1e-5, rtol=0,
            )
            torch.testing.assert_close(image, expected)

    def test_twenty_percent_crop_is_deterministic_by_epoch_across_workers(self):
        path = self.frame("positive", ("bird", (21, 1, 24, 7)), pixels=self.pixels[:8])
        main = self.loader([path], native_random_crop_probability=0.2)
        workers = self.loader([path], workers=1, native_random_crop_probability=0.2)
        random_crops, full_frames = {}, []
        for seed in range(42, 298):
            set_loader_epoch(main, seed)
            target = main.dataset[0][1]
            if "crop_origin" in target:
                random_crops[seed] = target["crop_origin"]
            else:
                full_frames.append(seed)
        self.assertGreaterEqual(len(random_crops), 30)
        self.assertLessEqual(len(random_crops), 75)
        self.assertGreater(len(set(random_crops.values())), 1)
        baseline, geometry = prepare_input(Image.fromarray(self.pixels[:8]), self.image_size)
        for seed in (next(iter(random_crops)), full_frames[0]):
            set_loader_epoch(main, seed)
            set_loader_epoch(workers, seed)
            first, second = next(iter(main)), next(iter(workers))
            torch.testing.assert_close(first["images"], second["images"])
            self.assertEqual(first["targets"][0].get("crop_origin"), random_crops.get(seed))
            self.assertEqual(second["targets"][0].get("crop_origin"), random_crops.get(seed))
            if seed in full_frames:
                torch.testing.assert_close(first["images"][0], baseline)
                self.assertEqual(first["geometry"][0], geometry)

    def test_confirmed_negative_uses_random_crop_when_selected(self):
        path = self.frame("negative", pixels=self.pixels[:8])
        loader = self.loader([path])
        origins = set()
        for seed in (42, 43, 44):
            set_loader_epoch(loader, seed)
            _, target, _, geometry = loader.dataset[0]
            self.assertTrue(target["annotated"])
            self.assertEqual(len(target["boxes"]), 0)
            self.assertEqual(geometry.content_bounds, (0, 0, 10, 10))
            origins.add(target["crop_origin"])
        self.assertGreater(len(origins), 1)

    def test_audit_filters_only_train_and_validation_stays_letterboxed(self):
        too_wide = self.frame("too_wide", ("drone", (2, 0, 14, 7)))
        fractional = self.frame("fractional", ("bird", (0.2, 0, 10.2, 7)))
        fits_exactly = self.frame("exact", ("bird", (0, 0, 10, 8)))
        short = self.pixels[:8]
        too_wide_after_zoom = self.frame("zoom_too_wide", ("bird", (2, 0, 11, 7)), pixels=short)
        fractional_zoom = self.frame("zoom_fractional", ("drone", (0.2, 0, 8.2, 8)), pixels=short)
        negative = self.frame("negative", pixels=short)
        val = self.frame("validation", ("drone", (2, 0, 14, 7)), pixels=short)
        source, run = self.workspace / "splits", self.workspace / "run"
        source.mkdir()
        run.mkdir()
        self.list(source, "train", [too_wide, fractional, fits_exactly, too_wide_after_zoom, fractional_zoom, negative])
        self.list(source, "val", [val])
        config = {
            "data": {"datasets": ["example"], "class_map": self.class_map},
            "model": {"class_names": self.class_names, "image_size": self.image_size},
            "split": {},
            "training": {
                "native_random_crop": True, "native_random_crop_probability": 1.0,
                "batch_size": 1, "seed": 42, "workers": 0,
            },
        }
        loader = initialize_artifacts(Namespace(splits=source), run, config, self.root, world_size=1)
        self.assertEqual(loader.dataset.paths, [fits_exactly, fractional_zoom, negative])
        self.assertEqual(loader.dataset[0][1]["crop_origin"], (0, 0))
        _, zoomed_target, _, zoomed_geometry = loader.dataset[1]
        self.assertAlmostEqual(zoomed_target["crop_origin"][0], 0.2)
        torch.testing.assert_close(zoomed_target["boxes"], torch.tensor([[0., 0., 10., 10.]]))
        self.assertEqual(zoomed_geometry.scale, (1.25, 1.25))
        self.assertEqual((source / "val.txt").read_bytes(), (run / "val.txt").read_bytes())
        audit_path = run / "native_crop_audit.json"
        audit = json.loads(audit_path.read_text(encoding="utf-8"))
        self.assertEqual(audit["source_split_hashes"], split_hashes(source))
        self.assertEqual(audit["split_hashes"], split_hashes(run))
        self.assertEqual(audit["excluded_positive_paths"], [too_wide, fractional, too_wide_after_zoom])
        self.assertEqual(audit["training_listed_requiring_upscale"], 3)
        self.assertEqual(audit["training_retained_requiring_upscale"], 2)
        self.assertEqual(audit["training_confirmed_negatives"], 1)
        self.assertEqual(audit["validation_retained"], 1)
        self.assertTrue(_is_prepared_native_crop_split(run / "train.txt", self.image_size))
        del audit["crop_policy"]
        audit_path.write_text(json.dumps(audit), encoding="utf-8")
        self.assertFalse(_is_prepared_native_crop_split(run / "train.txt", self.image_size))
        for split, path, pixels in (("val", val, short), ("train", fits_exactly, self.pixels)):
            expected, geometry = prepare_input(Image.fromarray(pixels), self.image_size)
            dataset = make_loader(config, run, self.root, split).dataset
            image, target, sample_path, actual_geometry = dataset[0]
            self.assertEqual(sample_path, path)
            self.assertNotIn("crop_origin", target)
            self.assertEqual(actual_geometry, geometry)
            torch.testing.assert_close(image, expected)
        config["training"]["native_random_crop_probability"] = 0.0
        training = make_loader(config, run, self.root, "train", training=True).dataset
        self.assertEqual(training.native_random_crop_probability, 0.0)
        self.assertNotIn("crop_origin", training[0][1])
