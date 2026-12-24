import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from PIL import Image
import torch

from dataloader import build_loader, prepare_input, render_batch
from utils.dataset_layout import label_path
from utils.temporal_feedback import GRAYSCALE


class MotionInputTests(unittest.TestCase):
    def frames(self):
        texture = np.random.default_rng(19).integers(35, 170, size=(80, 128), dtype=np.uint8)
        previous = np.repeat(texture[..., None], 3, axis=2)
        current = np.roll(previous, 5, axis=1)
        current[22:28, 28:34] = 255
        current[42:48, 72:78] = 0
        return previous, current

    def test_aligned_difference_preserves_local_changes_and_rgb_geometry(self):
        previous, current = self.frames()
        rgb, rgb_geometry = prepare_input(current, (96, 128))
        inputs, geometry = prepare_input(current, (96, 128), input_channels=4, previous_image=previous)
        self.assertEqual(inputs.shape, (4, 96, 128))
        self.assertEqual(geometry, rgb_geometry)
        torch.testing.assert_close(inputs[:3], rgb, rtol=0, atol=0)

        difference = inputs[3]
        self.assertLess(difference[10:28, 8:118].abs().mean().item(), 0.025)
        self.assertGreater(difference[30:36, 28:34].mean().item(), 0.3)
        self.assertLess(difference[50:56, 72:78].mean().item(), -0.2)
        self.assertEqual(difference[:8].count_nonzero().item(), 0)
        self.assertEqual(difference[88:].count_nonzero().item(), 0)
        self.assertEqual(difference[:, :4].count_nonzero().item(), 0)

    def test_missing_and_unusable_history_returns_a_zero_difference(self):
        previous, current = self.frames()
        for history in (None, previous[:-1], np.zeros_like(previous)):
            with self.subTest(history=type(history).__name__):
                inputs, _ = prepare_input(current, (96, 128), input_channels=4, previous_image=history)
                self.assertEqual(inputs[3].count_nonzero().item(), 0)

    def test_single_frame_grayscale_training_crop_and_full_frame_validation(self):
        previous, current = self.frames()
        current = Image.fromarray(current)
        current.paste((255, 0, 0), (0, 0, 64, 80))
        image_size = (64, 64)
        options = {"input_mode": GRAYSCALE, "input_channels": 1, "native_random_crop": True}
        paths = ["images/avid/clip/frame0.png", "images/avid/clip/frame1.png"]
        with TemporaryDirectory() as directory:
            root = Path(directory)
            (root / paths[0]).parent.mkdir(parents=True)
            Image.fromarray(previous).save(root / paths[0])
            current.save(root / paths[1])
            label = label_path(root, paths[1])
            label.parent.mkdir(parents=True)
            label.write_text(json.dumps({"object_0": {"class": "bird", "bbox": [0.5, 0.5, 0.1, 0.1]}}))
            batches = {}
            for split in ("train", "val"):
                split_list = root / f"{split}.txt"
                split_list.write_text("\n".join(paths) + "\n", encoding="utf-8")
                loader = build_loader(root, split_list, ["bird"], image_size, shuffle=False, **options)
                self.assertEqual(loader.dataset.previous_paths, {})
                batches[split] = next(iter(loader))

        expected, geometry = prepare_input(current, image_size, input_channels=1)
        torch.testing.assert_close(batches["val"]["images"][1], expected)
        self.assertEqual(batches["val"]["geometry"][1], geometry)
        self.assertEqual(expected.shape, (1, 64, 64))
        self.assertEqual(expected[0, 0, 0].item(), torch.tensor(114 / 255).item())
        train = batches["train"]
        left, top = train["targets"][1]["crop_origin"]
        grayscale_crop = current.crop((left, top, left + 64, top + 64)).convert("L")
        np.testing.assert_array_equal((train["images"][1, 0] * 255).round().byte().numpy(), grayscale_crop)
        self.assertEqual(train["images"].shape, (2, 1, 64, 64))
        self.assertNotIn("history_valid", train)
        heatmaps = torch.ones((2, 1, 16, 16))
        self.assertEqual(render_batch(train, ["bird"], heatmaps=heatmaps).mode, "RGB")

    def test_pairs_use_frame_numbers_independent_of_split_order(self):
        previous, current = self.frames()
        first = "images/avid/first"
        second = "images/avid/second"
        with TemporaryDirectory() as directory:
            root = Path(directory)
            for sequence, count in ((first, 4), (second, 2)):
                (root / sequence).mkdir(parents=True)
                for index in range(count):
                    Image.fromarray(previous if index % 2 == 0 else current).save(
                        root / sequence / f"frame{index}.png",
                    )
            paths = [f"{first}/frame3.png", f"{second}/frame1.png", f"{first}/frame1.png", f"{first}/frame0.png"]
            split = root / "train.txt"
            split.write_text("\n".join(paths) + "\n", encoding="utf-8")
            batch = next(iter(build_loader(root, split, ["bird"], (96, 128), shuffle=False, input_channels=4)))

        self.assertEqual(batch["paths"], paths)
        nonzero_motion = batch["images"][:, 3].flatten(1).count_nonzero(dim=1) > 0
        self.assertEqual(nonzero_motion.tolist(), [False, False, True, False])
