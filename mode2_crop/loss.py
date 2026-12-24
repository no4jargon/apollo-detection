"""YOLOX loss with SimOTA + IoU/NWD blend for tiny airborne target stability."""

from __future__ import annotations

from itertools import accumulate

import torch
import torch.distributed as dist
from torch.nn import functional as F

from tasks.yolox import SimOTA, box_iou


def normalized_wasserstein_distance(first: torch.Tensor, second: torch.Tensor, c: float = 12.0) -> torch.Tensor:
    """NWD between xyxy pixel boxes with scaling constant c=12 px."""
    fcx = 0.5 * (first[..., 0] + first[..., 2])
    fcy = 0.5 * (first[..., 1] + first[..., 3])
    fw = (first[..., 2] - first[..., 0]).clamp_min(0.0)
    fh = (first[..., 3] - first[..., 1]).clamp_min(0.0)

    scx = 0.5 * (second[..., 0] + second[..., 2])
    scy = 0.5 * (second[..., 1] + second[..., 3])
    sw = (second[..., 2] - second[..., 0]).clamp_min(0.0)
    sh = (second[..., 3] - second[..., 1]).clamp_min(0.0)

    w2_sq = (fcx - scx).square() + (fcy - scy).square() + ((fw - sw).square() + (fh - sh).square()) * 0.25
    return torch.exp(-torch.sqrt(w2_sq + 1e-8) / c)


class Mode2YOLOXLoss:
    """SimOTA YOLOX loss blending IoU^2 and Normalized Wasserstein Distance (NWD)."""

    def __init__(self, model, nwd_constant: float = 12.0):
        height, width = model.image_size
        self.box_scale = (width, height, width, height)
        self.assign = SimOTA(model.image_size, model.feature_strides, model.grid.device)
        self.nwd_constant = float(nwd_constant)

    def __call__(self, predictions: dict, packed: dict, annotation_mask: torch.Tensor, target_counts: list[int]):
        boxes = predictions["boxes"]
        objects = predictions["objectness"].float()
        classes = predictions["classes"].float()
        gt = packed["bboxes"] * boxes.new_tensor(self.box_scale)
        gt_centers, gt_half_sizes = gt[:, :2], gt[:, 2:] * 0.5
        gt = torch.cat((gt_centers - gt_half_sizes, gt_centers + gt_half_sizes), dim=-1)
        gt_classes = packed["cls"].flatten()

        groups: dict[int, list[tuple[int, int]]] = {}
        for index, (start, count) in enumerate(zip(accumulate(target_counts, initial=0), target_counts)):
            if count:
                groups.setdefault(count, []).append((index, start))
        images, cells, targets, overlaps, matched = [], [], [], [], []
        for count, samples in groups.items():
            batch_indices, starts = torch.tensor(samples, device=boxes.device).unbind(dim=1)
            target_indices = starts[:, None] + torch.arange(count, device=boxes.device)
            candidates, best_gt, quality, foreground = self.assign(
                predictions, batch_indices, gt[target_indices], gt_classes[target_indices]
            )
            images.append(batch_indices[:, None].expand_as(candidates).flatten())
            cells.append(candidates.flatten())
            targets.append(target_indices.gather(1, best_gt).flatten())
            overlaps.append(quality.flatten())
            matched.append(foreground.flatten())
        if images:
            image, cell, target, quality, foreground = map(torch.cat, (images, cells, targets, overlaps, matched))
        else:
            image = cell = target = packed["batch_idx"]
            quality = boxes.new_empty(0)
            foreground = annotation_mask.new_empty(0)

        object_target = torch.zeros_like(objects, memory_format=torch.contiguous_format)
        object_target.flatten().scatter_add_(0, image * objects.shape[1] + cell, foreground.to(objects))
        class_target = F.one_hot(gt_classes[target], classes.shape[-1]).to(classes) * quality.unsqueeze(1)

        pred_matched = boxes[image, cell]
        gt_matched = gt[target]
        ious = box_iou(pred_matched, gt_matched)
        nwd = normalized_wasserstein_distance(pred_matched, gt_matched, c=self.nwd_constant)
        box_loss = ((2.5 * (1.0 - ious.square()) + 2.5 * (1.0 - nwd)) * foreground).sum()

        object_loss = F.binary_cross_entropy_with_logits(objects, object_target, reduction="none")
        object_loss = (object_loss * annotation_mask[:, None]).sum()
        class_loss = F.binary_cross_entropy_with_logits(classes[image, cell], class_target, reduction="none")
        class_loss = (class_loss.sum(dim=-1) * foreground).sum()

        normalizer = foreground.sum(dtype=torch.float32)
        world_size = 1
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(normalizer)
            world_size = dist.get_world_size()
        scale = world_size / normalizer.clamp_min(1.0)
        terms = {"box": box_loss * scale, "objectness": object_loss * scale, "cls": class_loss * scale}
        return sum(terms.values()), {name: value.detach() for name, value in terms.items()}
