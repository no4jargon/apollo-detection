"""Regression coverage for source-area AP and per-task supervision."""

import unittest

import numpy as np
import torch

from dataloader import prepare_input
from tasks.bounding_box_class import BoxClassMetrics, pack_targets
from tasks.heatmaps import HeatmapLoss, targets_for_batch


class TaskTests(unittest.TestCase):
    def test_area_buckets_use_original_frame_area_and_exclude_large_false_positives(self):
        metrics = BoxClassMetrics(["airborne"])
        for height, width in ((100, 200), (200, 400)):
            image, geometry = prepare_input(np.zeros((height, width, 3), dtype=np.uint8), (128, 128))
            true_box = geometry.to_input(torch.tensor([[width * 0.1, height * 0.1,
                                                        width * 0.15, height * 0.15]]))
            false_box = geometry.to_input(torch.tensor([[width * 0.4, height * 0.4,
                                                         width * 0.6, height * 0.6]]))
            rows = torch.cat((torch.cat((false_box, torch.tensor([[0.95, 0]])), dim=1),
                              torch.cat((true_box, torch.tensor([[0.7, 0]])), dim=1)))
            metrics.update(rows[None], {
                "images": image[None],
                "targets": [{"boxes": true_box, "labels": torch.tensor([0]), "annotated": True}],
                "geometry": [geometry],
            })
        values = metrics.compute()
        self.assertAlmostEqual(values["bbox/AP50_area_lt_1pct"], 1.0)
        self.assertAlmostEqual(values["bbox/AP50"], 0.5)
        self.assertIsNone(values["bbox/AP50_area_1_5pct"])

    def test_unknown_and_confirmed_negative_have_different_heatmap_supervision(self):
        empty = {"boxes": torch.empty((0, 4)), "labels": torch.empty((0,), dtype=torch.long)}
        batch = {"images": torch.zeros((3, 3, 32, 32)), "targets": [
            {"boxes": torch.tensor([[8.0, 8.0, 16.0, 16.0]]), "labels": torch.tensor([0]), "annotated": True},
            {**empty, "annotated": True},
            {**empty, "annotated": False},
        ]}
        heatmaps = targets_for_batch(batch, (8, 8))
        self.assertEqual(heatmaps[0].max().item(), 1.0)
        self.assertEqual(heatmaps[1:].sum().item(), 0.0)
        packed, mask = pack_targets(batch)
        logits = torch.zeros_like(heatmaps, requires_grad=True)
        HeatmapLoss({})(logits, packed, mask, (32, 32)).backward()
        self.assertGreater(logits.grad[1].sum().item(), 0)
        self.assertEqual(logits.grad[2].abs().sum().item(), 0.0)


if __name__ == "__main__":
    unittest.main()
