"""YOLOX box, objectness and classification loss with SimOTA assignment."""

from itertools import accumulate

import torch
import torch.distributed as dist
from torch.nn import functional as F


def box_iou(first, second):
    intersection_sizes = torch.minimum(first[..., 2:], second[..., 2:]) - torch.maximum(first[..., :2], second[..., :2])
    intersection = intersection_sizes.clamp_min(0).prod(dim=-1)
    first_area = (first[..., 2:] - first[..., :2]).clamp_min(0).prod(dim=-1)
    second_area = (second[..., 2:] - second[..., :2]).clamp_min(0).prod(dim=-1)
    return intersection / (first_area + second_area - intersection).clamp_min(1e-8)


class SimOTA:
    def __init__(self, image_size, strides, device):
        height, width = image_size
        dimensions = [(width // stride, height // stride) for stride in strides]
        self.level_dimensions = torch.tensor(dimensions, device=device)
        self.level_starts = torch.tensor(list(accumulate((w * h for w, h in dimensions), initial=0))[:-1], device=device)
        self.level_strides = torch.tensor(strides, device=device, dtype=torch.float32)
        offset = torch.arange(-1, 2, device=device)
        self.neighborhood = torch.cartesian_prod(offset, offset)

    def candidate_cells(self, gt_centers, cell_count):
        # A strict 1.5-stride center radius fits inside a 3x3 neighborhood per level.
        strides = self.level_strides[:, None, None]
        nearest = (gt_centers[:, :, None, :] / self.level_strides[:, None] - 0.5).round().long()
        nearest = torch.minimum(nearest.clamp_min(0), self.level_dimensions - 1)
        xy = nearest.unsqueeze(-2) + self.neighborhood
        valid = ((xy >= 0) & (xy < self.level_dimensions[:, None])).all(dim=-1)
        distances = ((xy + 0.5) * strides - gt_centers[:, :, None, None]).abs()
        inside = valid & (distances < 1.5 * strides).all(dim=-1)
        distance = (distances / strides).amax(dim=-1).masked_fill(~valid, torch.inf).flatten(2)
        closest = distance.argmin(dim=-1, keepdim=True)
        inside = inside.flatten(2)
        inside.scatter_(-1, closest, ~inside.any(dim=-1, keepdim=True) | inside.gather(-1, closest))

        indices = self.level_starts[:, None] + xy[..., 1] * self.level_dimensions[:, 0, None] + xy[..., 0]
        indices = indices.flatten(2).masked_fill(~inside, cell_count).flatten(1).sort(dim=1).values
        unique = F.pad(indices[:, 1:] != indices[:, :-1], (1, 0), value=True)
        return indices.clamp_max(cell_count - 1), unique & (indices < cell_count)

    @torch.no_grad()
    def __call__(self, predictions, image_indices, gt_boxes, gt_classes):
        gt_centers = (gt_boxes[..., :2] + gt_boxes[..., 2:]) * 0.5
        candidates, valid = self.candidate_cells(gt_centers, predictions["boxes"].shape[1])
        batch = image_indices[:, None]
        boxes = predictions["boxes"][batch, candidates]
        centers = predictions["centers"][candidates]
        strides = predictions["strides"][candidates][:, None, :, None]
        distances = (gt_centers[:, :, None] - centers[:, None]).abs()
        inside = valid[:, None] & (distances < 1.5 * strides).all(dim=-1)
        closest = (distances / strides).amax(dim=-1).masked_fill(~valid[:, None], torch.inf).argmin(dim=-1, keepdim=True)
        inside.scatter_(-1, closest, ~inside.any(dim=-1, keepdim=True) | inside.gather(-1, closest))

        ious = box_iou(gt_boxes[:, :, None], boxes[:, None]).masked_fill(~valid[:, None], 0)
        objectness = predictions["objectness"][batch, candidates].float().sigmoid()
        probability = (predictions["classes"][batch, candidates].float().sigmoid() * objectness[..., None]).sqrt()
        probability = probability.clamp(1e-7, 1 - 1e-7)
        # Sum BCE against one-hot labels without expanding the batch x GT x cell x class tensor.
        log_negative = (-probability).log1p()
        class_delta = (log_negative - probability.log()).transpose(1, 2)
        class_cost = (class_delta.gather(1, gt_classes[..., None].expand(-1, -1, candidates.shape[1]))
                      - log_negative.sum(dim=-1).unsqueeze(1))
        cost = class_cost - 3 * ious.clamp_min(1e-8).log() + (~inside) * 1000000.0
        cost.masked_fill_(~valid[:, None], torch.inf)

        top_k = min(10, candidates.shape[1])
        count = ious.topk(top_k, dim=-1).values.sum(dim=-1, keepdim=True).long().clamp_min(1)
        preferred = cost.topk(top_k, dim=-1, largest=False).indices
        matches = torch.zeros_like(cost, dtype=torch.bool)
        matches.scatter_(-1, preferred, torch.arange(top_k, device=boxes.device) < count)
        multiplicity = matches.sum(dim=1)
        best_gt = torch.where(multiplicity > 1, cost.argmin(dim=1), matches.long().argmax(dim=1))
        quality = ious.gather(1, best_gt.unsqueeze(1)).squeeze(1)
        return candidates, best_gt, quality, multiplicity > 0


class YOLOXLoss:
    def __init__(self, model):
        height, width = model.image_size
        self.box_scale = width, height, width, height
        self.assign = SimOTA(model.image_size, model.feature_strides, model.grid.device)

    def __call__(self, predictions, packed, annotation_mask, target_counts):
        boxes = predictions["boxes"]
        objects = predictions["objectness"].float()
        classes = predictions["classes"].float()
        gt = packed["bboxes"] * boxes.new_tensor(self.box_scale)
        gt_centers, gt_half_sizes = gt[:, :2], gt[:, 2:] * 0.5
        gt = torch.cat((gt_centers - gt_half_sizes, gt_centers + gt_half_sizes), dim=-1)
        gt_classes = packed["cls"].flatten()

        # Group images by their GT count to batch matching without padded GT rows.
        groups = {}
        for index, (start, count) in enumerate(zip(accumulate(target_counts, initial=0), target_counts)):
            if count:
                groups.setdefault(count, []).append((index, start))
        images, cells, targets, overlaps, matched = [], [], [], [], []
        for count, samples in groups.items():
            batch_indices, starts = torch.tensor(samples, device=boxes.device).unbind(dim=1)
            target_indices = starts[:, None] + torch.arange(count, device=boxes.device)
            candidates, best_gt, quality, foreground = self.assign(
                predictions, batch_indices, gt[target_indices], gt_classes[target_indices],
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
        ious = box_iou(boxes[image, cell], gt[target])
        box_loss = 5.0 * ((1.0 - ious.square()) * foreground).sum()
        object_loss = F.binary_cross_entropy_with_logits(objects, object_target, reduction="none")
        object_loss = (object_loss * annotation_mask[:, None]).sum()
        class_loss = F.binary_cross_entropy_with_logits(classes[image, cell], class_target, reduction="none")
        class_loss = (class_loss.sum(dim=-1) * foreground).sum()

        # DDP averages gradients, so each rank contributes its share of the global loss sum.
        normalizer = foreground.sum(dtype=torch.float32)
        world_size = 1
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(normalizer)
            world_size = dist.get_world_size()
        scale = world_size / normalizer.clamp_min(1)
        terms = {"box": box_loss * scale, "objectness": object_loss * scale, "cls": class_loss * scale}
        return sum(terms.values()), {name: value.detach() for name, value in terms.items()}

    def advance_epoch(self):
        pass

    def state_dict(self):
        return {}

    def load_state_dict(self, state):
        if state:
            raise ValueError("YOLOX assignment and loss have no checkpoint state")
