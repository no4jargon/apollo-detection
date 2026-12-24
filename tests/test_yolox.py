"""Regression coverage for the compact SimOTA candidate and matching path."""

import unittest

import torch

from tasks.yolox import SimOTA


def feature_grid(image_size, levels):
    height, width = image_size
    centers, strides = [], []
    for stride in levels:
        y, x = torch.meshgrid(torch.arange(height // stride), torch.arange(width // stride), indexing="ij")
        centers.append((torch.stack((x, y), dim=-1).reshape(-1, 2) + 0.5) * stride)
        strides.append(torch.full((x.numel(),), stride, dtype=torch.float32))
    return torch.cat(centers), torch.cat(strides)


class YOLOXAssignmentTests(unittest.TestCase):
    def test_compact_candidate_union_matches_dense_grid_at_boundaries(self):
        image_size = (64, 96)
        ground_truth = torch.tensor([
            [[-100., -100.], [0., 0.], [0., 12.], [4., 10.]],
            [[96., 64.], [95.75, 63.75], [24., 20.], [24., 20.]],
        ])
        for levels in ((4, 8, 16), (4, 8, 16, 32)):
            with self.subTest(levels=levels):
                assign = SimOTA(image_size, levels, torch.device("cpu"))
                centers, strides = feature_grid(image_size, levels)
                distances = (ground_truth[..., None, :] - centers).abs()
                inside = (distances < 1.5 * strides[:, None]).all(dim=-1)
                for batch, target in (~inside.any(dim=-1)).nonzero():
                    normalized = distances[batch, target] / strides[:, None]
                    inside[batch, target, normalized.amax(dim=-1).argmin()] = True
                cells, valid = assign.candidate_cells(ground_truth, len(centers))
                for batch in range(len(ground_truth)):
                    expected = inside[batch].any(dim=0).nonzero(as_tuple=True)[0]
                    torch.testing.assert_close(cells[batch, valid[batch]], expected)

    def test_dynamic_k_and_conflicts_for_two_images(self):
        image_size = (64, 96)
        levels = (4, 8, 16)
        assign = SimOTA(image_size, levels, torch.device("cpu"))
        centers, strides = feature_grid(image_size, levels)
        count = len(centers)
        # These three P2 cells share a perfect box for two competing GT labels.
        expected = torch.tensor([0, 1, image_size[1] // 4])
        box = torch.tensor([0., 0., 8., 8.])
        predictions = {
            "boxes": torch.full((2, count, 4), 100.),
            "objectness": torch.full((2, count), -10.),
            "classes": torch.full((2, count, 2), -10.),
            "centers": centers,
            "strides": strides,
        }
        predictions["boxes"][:, expected] = box
        predictions["objectness"][:, expected] = 8.
        predictions["classes"][0, expected, 0] = 2.
        predictions["classes"][0, expected, 1] = 8.
        predictions["classes"][1, expected, 0] = 8.
        predictions["classes"][1, expected, 1] = 2.
        gt_boxes = box.expand(2, 2, 4)
        gt_labels = torch.tensor([[0, 1], [0, 1]])
        cells, targets, quality, mask = assign(predictions, torch.arange(2), gt_boxes, gt_labels)
        for batch, winner in enumerate((1, 0)):
            matched = mask[batch]
            torch.testing.assert_close(cells[batch, matched], expected)
            torch.testing.assert_close(targets[batch, matched], torch.full((3,), winner))
            torch.testing.assert_close(quality[batch, matched], torch.ones(3))


if __name__ == "__main__":
    unittest.main()
