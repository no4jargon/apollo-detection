"""Gaussian foreground supervision and metrics for nonbird objects."""

import math

import torch
from torch import distributed as dist
from torch.nn import functional as F


@torch.no_grad()
def gaussian_heatmap_targets(
    boxes, batch_indices, batch_size, shape=(64, 80), image_shape=(256, 320), diameter_scale=3.0,
):
    """Rasterize normalized xywh boxes on a feature grid, combining overlaps by max."""
    rows, columns = shape
    height, width = image_shape
    targets = boxes.new_zeros((batch_size, rows, columns), dtype=torch.float32)
    if len(boxes) == 0:
        return targets.unsqueeze(1)
    boxes_px = boxes.float() * boxes.new_tensor((width, height, width, height), dtype=torch.float32)
    center_x, center_y, box_width, box_height = boxes_px.unbind(-1)
    sigma = (box_width * box_height).sqrt() * (diameter_scale / math.sqrt(8 * math.log(2)))
    sigma = sigma.clamp_min(1e-6).unsqueeze(1)
    x = (torch.arange(columns, device=boxes.device, dtype=torch.float32) + 0.5) * (width / columns)
    y = (torch.arange(rows, device=boxes.device, dtype=torch.float32) + 0.5) * (height / rows)
    distance_x = ((x - center_x[:, None]) / sigma).square()
    distance_y = ((y - center_y[:, None]) / sigma).square()
    distance_x -= distance_x.amin(dim=1, keepdim=True)
    distance_y -= distance_y.amin(dim=1, keepdim=True)
    heatmaps = torch.exp(-0.5 * (distance_x[:, None, :] + distance_y[:, :, None]))
    indices = batch_indices.long().reshape(-1, 1, 1).expand_as(heatmaps)
    targets.scatter_reduce_(0, indices, heatmaps, reduce="amax", include_self=True)
    return targets.unsqueeze(1)


def _targets_from_packed(packed, batch_size, shape, image_shape, diameter_scale):
    boxes, batch_indices = packed["bboxes"], packed["batch_idx"]
    is_bird = packed.get("is_bird")
    if is_bird is not None:
        nonbird = (~is_bird).nonzero(as_tuple=True)[0]
        boxes, batch_indices = boxes[nonbird], batch_indices[nonbird]
    return gaussian_heatmap_targets(boxes, batch_indices, batch_size, shape, image_shape, diameter_scale)


def targets_for_batch(batch, shape, diameter_scale=3.0):
    """Build heatmap targets for the nonbird objects in the collated batch."""
    from tasks.bounding_box_class import pack_targets

    packed, _ = pack_targets(batch)
    return _targets_from_packed(
        packed, len(batch["targets"]),
        shape, batch["images"].shape[-2:], diameter_scale,
    )


class HeatmapLoss:
    def __init__(self, settings):
        self.diameter_scale = float(settings.get("diameter_scale", 3.0))
        self.positive_weight = float(settings.get("positive_weight", 8.0))
        if not math.isfinite(self.diameter_scale) or self.diameter_scale <= 0:
            raise ValueError("Heatmap diameter_scale must be finite and positive")
        if not math.isfinite(self.positive_weight) or self.positive_weight < 0:
            raise ValueError("Heatmap positive_weight must be finite and nonnegative")

    def __call__(self, logits, packed, annotation_mask, image_shape):
        target = _targets_from_packed(
            packed, logits.shape[0],
            logits.shape[-2:], image_shape, self.diameter_scale,
        )
        weights = (1.0 + self.positive_weight * target) * annotation_mask[:, None, None, None]
        per_cell = F.binary_cross_entropy_with_logits(logits.float(), target, reduction="none")
        numerator = (per_cell * weights).sum()
        denominator = weights.sum()
        if dist.is_initialized():
            # DDP averages replica gradients. Scale each contribution so the
            # resulting gradient uses the sum of valid weights across ranks.
            dist.all_reduce(denominator, op=dist.ReduceOp.SUM)
            numerator = numerator * dist.get_world_size()
        return numerator / denominator.clamp(min=1.0)


class HeatmapMetrics:
    def __init__(self, diameter_scale):
        self.diameter_scale = diameter_scale
        self.foreground_cells = 0
        self.background_cells = 0
        self.foreground_hits = 0
        self.background_hits = 0

    def update(self, probabilities, packed, annotation_mask, image_shape):
        target = _targets_from_packed(
            packed, probabilities.shape[0],
            probabilities.shape[-2:], image_shape, self.diameter_scale,
        )
        annotated = annotation_mask[:, None, None, None]
        foreground = (target >= 0.5) & annotated
        background = (target <= 0.05) & annotated
        active = probabilities >= 0.5
        self.foreground_cells += int(foreground.sum().item())
        self.background_cells += int(background.sum().item())
        self.foreground_hits += int((active & foreground).sum().item())
        self.background_hits += int((active & background).sum().item())

    def compute(self):
        return {
            "heatmaps/foreground_recall": self.foreground_hits / self.foreground_cells if self.foreground_cells else None,
            "heatmaps/background_activation": self.background_hits / self.background_cells if self.background_cells else None,
        }
