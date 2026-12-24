import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from dataloader import build_loader, set_loader_epoch
from utils.dataset_layout import label_path
from utils.moving_crops import moving_crop_frames
from utils.temporal_feedback import GRAY3_HEATMAP, ground_truth_batch_inputs


class MovingCropTests(unittest.TestCase):
    width, height = 120, 80
    image_size = (76, 114)

    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.workspace = Path(temporary.name)
        self.root = self.workspace / "data"
        self.texture = np.random.default_rng(19).integers(24, 220, size=(self.height, self.width), dtype=np.uint8)

    def frame(self, sequence, index=0, *, lane=None, pixels=None, labels=None):
        path = Path("images", "example", sequence, f"frame{index}.png")
        if lane:
            path = Path(lane, path)
        (self.root / path).parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(self.texture if pixels is None else pixels).convert("RGB").save(self.root / path)
        if labels is not None:
            annotation = label_path(self.root, path)
            annotation.parent.mkdir(parents=True, exist_ok=True)
            annotation.write_text(json.dumps(labels), encoding="utf-8")
        return path.as_posix()

    def loader(self, paths, *, split="train", augment=True, workers=0, input_channels=3, **temporal):
        split_file = self.workspace / f"{split}.txt"
        split_file.write_text("\n".join(paths) + "\n", encoding="utf-8")
        return build_loader(
            self.root, split_file, ["bird", "nonbird"], self.image_size, shuffle=False, split=split,
            seed=19, batch_size=16, workers=workers, input_channels=input_channels,
            singleton_moving_crops=augment, **temporal,
        )

    def test_expands_true_training_singletons_only(self):
        singleton = self.frame("still", lane="train", labels={})
        truncated = self.frame("video", lane="train")
        self.frame("video", 5, lane="train")
        retained = self.frame("partitioned_video", lane="train")
        held_out = self.frame("partitioned_video", lane="test")
        metadata = self.workspace / "data_metadata"
        metadata.mkdir()
        mapping = {
            "images/example/partitioned_video/frame0.png": retained,
            "images/example/partitioned_video/frame1.png": held_out,
        }
        (metadata / "split_manifest.json").write_text(
            json.dumps({"schema_version": 1, "image_paths": mapping}), encoding="utf-8",
        )
        paths = [singleton, truncated, retained]

        train = next(iter(self.loader(paths)))
        self.assertEqual(train["paths"], [singleton] * 3 + [truncated, retained])
        for index in range(3):
            self.assertTrue(train["targets"][index]["annotated"])
            self.assertEqual(train["targets"][index]["boxes"].shape, (0, 4))
        self.assertFalse(train["targets"][3]["annotated"])
        self.assertEqual(next(iter(self.loader(paths, augment=False)))["paths"], paths)
        self.assertEqual(next(iter(self.loader([singleton], split="val")))["paths"], [singleton])
        self.assertEqual(next(iter(self.loader([held_out], split="test")))["paths"], [held_out])

    def test_crop_trajectory_is_reproducible_across_epoch_reloads_and_workers(self):
        path = self.frame("still")
        first = self.loader([path])
        workers = self.loader([path], workers=1)
        set_loader_epoch(first, 31)
        set_loader_epoch(workers, 31)
        batch = next(iter(first))
        actual = batch["images"]
        torch.testing.assert_close(actual, next(iter(workers))["images"], rtol=0, atol=0)
        for target in batch["targets"]:
            self.assertFalse(target["annotated"])
        self.assertFalse(torch.equal(actual[0], actual[1]))
        self.assertFalse(torch.equal(actual[1], actual[2]))

        for seed in range(32, 36):
            set_loader_epoch(first, seed)
            if not torch.equal(actual, next(iter(first))["images"]):
                break
        else:
            self.fail("Crop trajectory did not change across epoch seeds")
        set_loader_epoch(first, 31)
        torch.testing.assert_close(actual, next(iter(first))["images"], rtol=0, atol=0)

    def test_motion_channel_compensates_crop_and_preserves_moved_objects(self):
        pixels = np.full((self.height, self.width), 48, dtype=np.uint8)
        left, top, size = 55, 34, 8
        pixels[top:top + size, left:left + size] = 255
        labels = {"object_0": {"class": "bird", "bbox": [
            (left + size / 2) / self.width, (top + size / 2) / self.height,
            size / self.width, size / self.height,
        ]}}
        moving = self.frame("moving", pixels=pixels, labels=labels)
        negative = self.frame("background_only", labels={})
        batch = next(iter(self.loader([moving, negative], input_channels=4)))
        self.assertEqual(batch["paths"], [moving] * 3 + [negative] * 3)
        self.assertEqual(batch["images"].shape, (6, 4, *self.image_size))

        difference = batch["images"][:, 3]
        torch.testing.assert_close(difference[0], torch.zeros_like(difference[0]), rtol=0, atol=0)
        torch.testing.assert_close(difference[3:], torch.zeros_like(difference[3:]), rtol=0, atol=0)
        for difference_frame in difference[1:3]:
            self.assertGreater(float(difference_frame.max()), 0.3)
            self.assertLess(float(difference_frame.min()), -0.3)

        for image, target in zip(batch["images"][:3], batch["targets"][:3], strict=True):
            bright = (image[0] > 0.8).nonzero()
            top, left = bright.amin(dim=0).tolist()
            bottom, right = (bright.amax(dim=0) + 1).tolist()
            self.assertEqual(target["labels"].tolist(), [0])
            self.assertEqual(target["is_bird"].tolist(), [True])
            torch.testing.assert_close(target["boxes"], torch.tensor([[left, top, right, bottom]], dtype=torch.float32))

    def test_temporal_still_uses_each_frame_and_its_transformed_history_targets(self):
        pixels = np.full((self.height, self.width), 48, dtype=np.uint8)
        pixels[34:42, 55:63] = 255
        labels = {"object_0": {"class": "nonbird", "bbox": [59 / self.width, 38 / self.height, 8 / self.width, 8 / self.height]}}
        still = self.frame("moving", pixels=pixels, labels=labels)
        video = [self.frame("video", index, labels=labels) for index in range(3)]
        options = dict(input_mode=GRAY3_HEATMAP, input_channels=4, native_random_crop=True)
        loader = self.loader([still, *video], ground_truth_history=True, **options)
        batch = next(iter(loader))
        self.assertEqual(batch["paths"], [still] * 3 + video)
        self.assertEqual(batch["history_valid"].tolist(), [[False, False], [False, True], [True, True]] * 2)
        stills = batch["images"][:3]
        for step, (clip, target) in enumerate(zip(stills, batch["targets"][:3], strict=True)):
            bright = (clip[-1] > 0.8).nonzero()
            top, left = bright.amin(dim=0).tolist()
            bottom, right = (bright.amax(dim=0) + 1).tolist()
            torch.testing.assert_close(target["boxes"], torch.tensor([[left, top, right, bottom]], dtype=torch.float32))
            self.assertEqual(target["crop_step"], step)
            torch.testing.assert_close(clip[-1 - step:], stills[:step + 1, -1])
        self.assertFalse(torch.equal(stills[2, 0], stills[2, 1]))
        self.assertFalse(torch.equal(stills[2, 1], stills[2, 2]))
        older, recent = batch["history_targets"]
        for past in (older[0], recent[0], older[1]):
            self.assertFalse(past["annotated"])
        for past, earlier_sample in ((recent[1], 0), (older[2], 0), (recent[2], 1)):
            self.assertTrue(past["annotated"])
            self.assertFalse(past["is_bird"].any())
            torch.testing.assert_close(past["boxes"], batch["targets"][earlier_sample]["boxes"])
        self.assertTrue(all("crop_origin" in target for target in batch["targets"][3:]))

        inputs = ground_truth_batch_inputs(batch, heatmap_stride=4, diameter_scale=3.0)
        self.assertEqual(torch.count_nonzero(inputs[0, 3]), 0)
        self.assertGreater(float(inputs[2, 3].max()), 0)
        predicted = next(iter(self.loader([still, *video], **options)))
        torch.testing.assert_close(predicted["images"], batch["images"])
        torch.testing.assert_close(predicted["history_valid"], batch["history_valid"])

        latest_only = next(iter(self.loader(
            [still, *video], ground_truth_history=True, temporal_history_count=1, **options,
        )))
        torch.testing.assert_close(latest_only["images"], batch["images"])
        self.assertEqual(latest_only["history_valid"].tolist(), [[False], [True], [True]] * 2)
        self.assertEqual(
            [target["optical_history_valid"] for target in latest_only["targets"]],
            [(False, False), (False, True), (True, True)] * 2,
        )
        latest_targets, = latest_only["history_targets"]
        for actual, expected in zip(latest_targets, recent, strict=True):
            torch.testing.assert_close(actual["boxes"], expected["boxes"])

        three_priors = next(iter(self.loader([still], ground_truth_history=True, temporal_history_count=3, **options)))
        torch.testing.assert_close(three_priors["images"], stills)
        self.assertEqual(three_priors["history_valid"].tolist(), [[False, False, False], [False, False, True],
                                                                [False, True, True]])
        self.assertTrue(all(not target["annotated"] for target in three_priors["history_targets"][0]))
        for extended, original in zip(three_priors["history_targets"][1:], (older[:3], recent[:3]), strict=True):
            for actual, expected in zip(extended, original, strict=True):
                torch.testing.assert_close(actual["boxes"], expected["boxes"])

        validation = next(iter(self.loader([still], split="val", **options)))
        self.assertEqual(validation["paths"], [still])
        self.assertEqual(validation["history_valid"].tolist(), [[False, False]])

        loader.dataset.retain_paths(video)
        self.assertEqual(next(iter(loader))["paths"], video)

    def test_overlapping_boxes_move_together_next_to_image_edge(self):
        image = Image.new("RGB", (self.width, self.height), (48, 48, 48))
        boxes = np.array([[0, 25, 8, 31], [5, 27, 12, 36]])
        markers = [((7, 25), (255, 64, 31)), ((10, 33), (37, 255, 64))]
        for point, color in markers:
            image.putpixel(point, color)

        _, _, _, _, first_offsets = moving_crop_frames(image, boxes, self.image_size, 19, 1, False)
        crop, _, origin, _, final_offsets = moving_crop_frames(image, boxes, self.image_size, 19, 2, False)
        self.assertTrue(first_offsets[0].any())
        np.testing.assert_array_equal(first_offsets[0], first_offsets[1])
        np.testing.assert_array_equal(final_offsets, 2 * first_offsets)
        shifted = boxes + np.tile(final_offsets, 2)
        self.assertTrue((shifted[:, :2] >= 0).all())
        self.assertTrue((shifted[:, 2:] <= image.size).all())

        pixels = np.asarray(crop)
        for (x, y), color in markers:
            moved_x, moved_y = np.array((x, y)) + final_offsets[0] - origin
            np.testing.assert_array_equal(np.argwhere((pixels == color).all(axis=2)), [[moved_y, moved_x]])

    def test_boxes_are_clipped_to_the_crop_before_letterboxing(self):
        path = self.frame("full_frame_box", labels={"object_0": {"class": "bird", "bbox": [0.5, 0.5, 1, 1]}})
        batch = next(iter(self.loader([path])))
        for target, geometry in zip(batch["targets"], batch["geometry"], strict=True):
            height, width = geometry.original_size
            expected = torch.tensor([[0, 0, width, height]], dtype=torch.float64)
            torch.testing.assert_close(target["original_boxes"], expected)
            torch.testing.assert_close(target["boxes"], torch.tensor([geometry.content_bounds], dtype=torch.float32))
