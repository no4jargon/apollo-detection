"""Regression coverage for source-area AP and per-task supervision."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from dataloader import Geometry, prepare_input, read_targets
from models.convnext_yolox import DEPLOYMENT_SCORE_FLOOR, EVAL_SCORE_FLOOR, TOP_CANDIDATES, postprocess_candidates
from run import _heatmap_to_source
from tasks.bounding_box_class import BoxClassMetrics, pack_targets
from tasks.heatmaps import HeatmapLoss, HeatmapMetrics, targets_for_batch
from utils.export_onnx import compare_yolox_postprocessing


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

    def test_pixel_metrics_distinguish_source_boxes_and_letterboxed_boxes(self):
        metrics = BoxClassMetrics(["airborne"], pixel_size_metrics=True)
        image, geometry = prepare_input(np.zeros((1080, 1920, 3), dtype=np.uint8), (480, 768))
        boxes = torch.tensor([[100., 100., 108., 108.], [200., 200., 220., 220.], [300., 300., 340., 340.]])
        model_boxes = geometry.to_input(boxes)
        rows = torch.cat((model_boxes[[0, 2]], torch.tensor([[0.8, 0.], [0.7, 0.]])), dim=1)
        metrics.update(rows[None], {
            "images": image[None],
            "targets": [{"boxes": model_boxes, "original_boxes": boxes, "labels": torch.zeros(3, dtype=torch.long)}],
            "geometry": [geometry],
        })
        values = metrics.compute()
        self.assertEqual(values["bbox/gt_count_source_px_lt8"], 0)
        self.assertIsNone(values["bbox/AP50_source_px_lt8"])
        self.assertAlmostEqual(values["bbox/AP50_source_px_8_16"], 1.0)
        self.assertEqual(values["bbox/recall50_source_px_16_32"], 0.0)
        self.assertEqual(values["bbox/gt_count_source_px_ge32"], 1)
        self.assertEqual(values["bbox/gt_count_input_px_lt8"], 1)
        self.assertEqual(values["bbox/recall50_input_px_lt8"], 1.0)
        self.assertEqual(values["bbox/recall50_input_px_8_16"], 0.0)
        self.assertAlmostEqual(values["bbox/AP50_input_px_16_32"], 1.0)
        self.assertEqual(values["bbox/gt_count_input_px_ge32"], 0)

    def test_heatmap_mapping_removes_letterbox_padding(self):
        geometry = Geometry((8, 16), (16, 16), (1.0, 1.0), (0, 4), (0, 4, 16, 12))
        heatmap = np.arange(16 * 16, dtype=np.float32).reshape(16, 16)
        np.testing.assert_array_equal(_heatmap_to_source(heatmap, geometry), heatmap[4:12])

    def test_export_parity_checks_retained_yolox_boxes_at_both_score_floors(self):
        candidates = torch.zeros((1, TOP_CANDIDATES, 6))
        candidates[0, :5] = torch.tensor([
            [0, 0, 10, 10, 0.90, 0],
            [0, 0, 10, 10, 0.80, 0],
            [0, 0, 10, 10, 0.70, 1],
            [25, 25, 35, 35, 0.55, 0],
            [50, 50, 60, 60, 0.49, 0],
        ])
        reordered = candidates.flip(1).numpy()
        for floor, indices in ((EVAL_SCORE_FLOOR, [0, 2, 3]), (DEPLOYMENT_SCORE_FLOOR, [0, 2])):
            retained = postprocess_candidates(candidates, score_floor=floor)[0]
            torch.testing.assert_close(retained[:len(indices)], candidates[0, indices])
            self.assertFalse(retained[len(indices):].any())
            parity = compare_yolox_postprocessing(candidates.numpy(), reordered, floor)
            self.assertEqual(parity["checked_onnx_boxes"], len(indices))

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

    def test_heatmap_uses_source_class_before_detection_class_mapping(self):
        image, geometry = prepare_input(np.zeros((64, 64, 3), dtype=np.uint8), (64, 64))
        bird = {"class": "bird", "bbox": [0.25, 0.25, 0.125, 0.125]}
        drone = {"class": "drone", "bbox": [0.75, 0.75, 0.125, 0.125]}
        class_ids = {"airborne": 0}
        class_map = {"bird": "airborne", "drone": "airborne"}
        with TemporaryDirectory() as directory:
            label = Path(directory) / "frame.json"
            targets = []
            for objects in ((bird,), (bird, drone), (drone,)):
                label.write_text(json.dumps({f"object_{i}": obj for i, obj in enumerate(objects)}))
                targets.append(read_targets(label, geometry, class_ids, class_map))
        batch = {"images": torch.stack([image] * len(targets)), "targets": targets}

        heatmaps = targets_for_batch(batch, (16, 16))
        self.assertEqual(heatmaps[0].count_nonzero().item(), 0)
        torch.testing.assert_close(heatmaps[1], heatmaps[2], rtol=0, atol=0)
        self.assertEqual(heatmaps[1].max().item(), 1.0)

        packed, mask = pack_targets(batch)
        self.assertEqual(packed["cls"].flatten().tolist(), [0, 0, 0, 0])
        logits = torch.zeros_like(heatmaps, requires_grad=True)
        HeatmapLoss({})(logits, packed, mask, (64, 64)).backward()
        self.assertTrue((logits.grad[0] > 0).all().item())
        self.assertGreater(logits.grad[1, 0, 4, 4].item(), 0)
        self.assertLess(logits.grad[1, 0, 12, 12].item(), 0)

        predictions = torch.zeros_like(heatmaps)
        predictions[0].fill_(1)
        metrics = HeatmapMetrics(3.0)
        metrics.update(predictions, packed, mask, (64, 64))
        scores = metrics.compute()
        self.assertEqual(scores["heatmaps/foreground_recall"], 0.0)
        self.assertGreater(scores["heatmaps/background_activation"], 0.0)


if __name__ == "__main__":
    unittest.main()
