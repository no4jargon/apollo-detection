"""Run 9 targets and losses (Apollo Detection Project).

- ``gaussian_heatmap_targets`` reproduces ``tasks/heatmaps.py`` numerics
  exactly (the unit test in smoke.py compares the two implementations).
- ``two_class_heatmap_targets`` builds the W32 stride-8 center heatmaps for
  BOTH classes (bird, non-bird) from the corrected box JSONs.
- ``detection_targets`` builds the W48 512x512 crop supervision: objectness
  gaussian, center offset, log2 box size, and the bird/non-bird class index.
- Padding (letterbox) borders and warped-out regions are masked during
  alignment, peak selection and scoring via the masks produced here.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch import Tensor
from torch.nn import functional as F

from . import config

# ------------------------------------------------------------------------- box JSON


def load_box_json(path: Path, shape: tuple[int, int] | None = None) -> list[dict]:
    """Read a corrected box JSON in the REAL release schema:

        {"dataset","sequence","frame","image_width","image_height",
         "original_width","original_height",
         "boxes":[{"x_center","y_center","x_width","y_width","class"}, ...]}

    Coordinates are normalized to image_width/image_height (the STORED image
    size); confirmed empties have ``boxes: []``.  Returns the Run 9 internal
    convention ``[{"class": "bird"|"non-bird", "bbox": [cx, cy, w, h]}, ...]``.
    ``shape`` is used only for extra validation when given."""
    payload = json.loads(Path(path).read_text())
    width = payload.get("image_width")
    height = payload.get("image_height")
    boxes = []
    for box in payload.get("boxes", []):
        cls = box.get("class")
        if cls not in config.CLASS_INDEX:
            raise ValueError(f"{path}: box has unknown class {cls!r}")
        cx = float(box.get("x_center"))
        cy = float(box.get("y_center"))
        bw = float(box.get("x_width"))
        bh = float(box.get("y_width"))
        boxes.append({"class": cls, "bbox": [cx, cy, bw, bh]})
    if shape is not None and (width is not None and height is not None):
        if (width, height) != tuple(shape):
            raise ValueError(f"{path}: stored image is {width}x{height}, expected {shape}")
    for box in boxes:
        cx, cy, w, h = box["bbox"]
        if not (0 <= cx <= 1 and 0 <= cy <= 1 and 0 <= w <= 1 and 0 <= h <= 1):
            raise ValueError(f"{path}: bbox outside [0, 1]: {box['bbox']}")
    return boxes


# ------------------------------------------------------------------------- gaussian heatmaps


@torch.no_grad()
def gaussian_heatmap_targets(
    boxes: Tensor,
    batch_indices: Tensor,
    batch_size: int,
    shape: tuple[int, int] = (64, 80),
    image_shape: tuple[int, int] = (256, 320),
    diameter_scale: float = 3.0,
) -> Tensor:
    """Rasterize normalized xywh boxes on a feature grid, combining overlaps
    by max.  Byte-for-byte the ``tasks/heatmaps.py`` reference numerics."""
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


@torch.no_grad()
def two_class_heatmap_targets(
    boxes_by_image: list[list[dict]],
    image_shape: tuple[int, int],
    stride: int = config.STRIDE,
    diameter_scale: float = 3.0,
) -> Tensor:
    """W32 targets: [B, 2, ceil(H/s), ceil(W/s)] gaussians per class, where
    ``boxes_by_image`` entries are the load_box_json dicts (normalized)."""
    batch = len(boxes_by_image)
    height, width = image_shape
    shape = ((height + stride - 1) // stride, (width + stride - 1) // stride)
    all_boxes: list[list[float]] = []
    all_classes: list[int] = []
    batch_indices: list[int] = []
    for i, boxes in enumerate(boxes_by_image):
        for box in boxes:
            all_boxes.append(box["bbox"])
            all_classes.append(config.CLASS_INDEX[box["class"]])
            batch_indices.append(i)
    targets = torch.zeros((batch, 2, *shape), dtype=torch.float32)
    if all_boxes:
        boxes_t = torch.tensor(all_boxes, dtype=torch.float32)
        indices_t = torch.tensor(batch_indices, dtype=torch.long)
        for class_index in (0, 1):
            keep = [j for j, cls in enumerate(all_classes) if cls == class_index]
            if keep:
                targets[:, class_index] = gaussian_heatmap_targets(
                    boxes_t[keep], indices_t[keep], batch, shape, image_shape, diameter_scale
                )[:, 0]
    return targets


def heatmap_targets_for_batch(
    boxes_by_image: list[list[dict]],
    image_shape: tuple[int, int],
    stride: int = config.STRIDE,
    diameter_scale: float = 3.0,
) -> Tensor:
    """Alias kept for the W32 training loop (same as two_class_heatmap_targets)."""
    return two_class_heatmap_targets(boxes_by_image, image_shape, stride, diameter_scale)


# ------------------------------------------------------------------------- padding masks


def exact_content_rect(
    original_size: tuple[int, int], canvas_shape: tuple[int, int]
) -> tuple[int, int, int, int]:
    """Exact (x0, y0, x1, y1) content rectangle for the Run 9 fixed canvas."""
    ow, oh = float(original_size[0]), float(original_size[1])
    ch, cw = int(canvas_shape[0]), int(canvas_shape[1])
    scale = min(cw / ow, ch / oh)
    nw = min(int(round(ow * scale)), cw)
    nh = min(int(round(oh * scale)), ch)
    x0 = (cw - nw) // 2
    y0 = (ch - nh) // 2
    return (x0, y0, x0 + nw, y0 + nh)


def rect_mask(shape: tuple[int, int], rect: tuple[int, int, int, int]) -> np.ndarray:
    """Boolean (H, W) mask True inside (x0, y0, x1, y1)."""
    mask = np.zeros(shape, dtype=bool)
    x0, y0, x1, y1 = rect
    mask[y0:y1, x0:x1] = True
    return mask


def border_mask(
    image: np.ndarray, tol: int = 3, min_border: int = 8, max_border_val: int = 16
) -> np.ndarray:
    """True where the pixel is image content; False on dark letterbox borders.

    Fallback when ``original_size`` is unavailable: requires the outer edge to be
    dark (95th percentile <= ``max_border_val``) so uniform gray sky is never
    mistaken for letterbox padding.
    """
    height, width = image.shape
    mask = np.ones((height, width), dtype=bool)
    if height < 2 * min_border or width < 2 * min_border:
        return mask
    img16 = image.astype(np.int16)
    if float(np.percentile(img16[0], 95)) <= max_border_val:
        top_match = (np.abs(img16[: height // 2] - img16[0:1]) <= tol).mean(axis=1) >= 0.95
        if top_match.all():
            return np.ones((height, width), dtype=bool)
        top_end = int(np.argmin(top_match))
        if top_end > 0:
            mask[:top_end] = False
    if float(np.percentile(img16[-1], 95)) <= max_border_val:
        bot_slice = img16[height // 2 + 1 :][::-1]
        if len(bot_slice):
            bot_match = (np.abs(bot_slice - img16[-1:]) <= tol).mean(axis=1) >= 0.95
            bot_cnt = len(bot_slice) if bot_match.all() else int(np.argmin(bot_match))
            if bot_cnt > 0:
                mask[height - bot_cnt :] = False
    if float(np.percentile(img16[:, 0], 95)) <= max_border_val:
        left_match = (np.abs(img16[:, : width // 2] - img16[:, 0:1]) <= tol).mean(axis=0) >= 0.95
        if left_match.all():
            return np.ones((height, width), dtype=bool)
        left_end = int(np.argmin(left_match))
        if left_end > 0:
            mask[:, :left_end] = False
    if float(np.percentile(img16[:, -1], 95)) <= max_border_val:
        right_slice = img16[:, width // 2 + 1 :][:, ::-1]
        if right_slice.shape[1]:
            right_match = (np.abs(right_slice - img16[:, -1:]) <= tol).mean(axis=0) >= 0.95
            right_cnt = right_slice.shape[1] if right_match.all() else int(np.argmin(right_match))
            if right_cnt > 0:
                mask[:, width - right_cnt :] = False
    return mask


def stride_mask(valid: np.ndarray, stride: int = config.STRIDE) -> np.ndarray:
    """Downsample a full-res bool mask to the stride-8 grid; a cell is valid
    only if every one of its pixels is valid."""
    height, width = valid.shape
    pad_h = (-height) % stride
    pad_w = (-width) % stride
    if pad_h or pad_w:
        padded = np.zeros((height + pad_h, width + pad_w), dtype=bool)
        padded[:height, :width] = valid
        valid = padded
    return valid.reshape(valid.shape[0] // stride, stride, valid.shape[1] // stride, stride).all(
        axis=(1, 3)
    )


def combined_content_mask(
    aligned: np.ndarray,
    current: np.ndarray,
    warp_valid: np.ndarray | None,
    stride: int = config.STRIDE,
    content_rect: tuple[int, int, int, int] | None = None,
) -> Tensor:
    """[1, H8, W8] float mask for the W32 focal loss: True where the aligned
    pair samples real, unpadded content (warp in-bounds on both frames)."""
    if content_rect is not None:
        content = rect_mask(current.shape, content_rect)
    else:
        content = border_mask(aligned) & border_mask(current)
    if warp_valid is not None:
        content &= warp_valid
    return torch.from_numpy(stride_mask(content, stride)).float().unsqueeze(0)


# ------------------------------------------------------------------------- W48 crop targets


@torch.no_grad()
def detection_targets(
    boxes_in_crop: list[dict],
    crop: int = config.CROP,
    stride: int = config.STRIDE,
    diameter_scale: float = 3.0,
    content: np.ndarray | None = None,
) -> dict[str, Tensor]:
    """W48 crop supervision on the stride-8 grid (crop/8 x crop/8).

    ``boxes_in_crop``: load_box_json dicts whose bbox is converted to crop
    pixel coordinates (center in crop pixels, size in full-frame pixels —
    a 512 crop samples native pixels 1:1).
    """
    grid = crop // stride
    heatmap = torch.zeros((1, grid, grid), dtype=torch.float32)
    offset = torch.zeros((2, grid, grid), dtype=torch.float32)
    size = torch.zeros((2, grid, grid), dtype=torch.float32)
    class_idx = torch.full((grid, grid), -100, dtype=torch.long)
    valid = torch.zeros((1, grid, grid), dtype=torch.float32)
    kept: list[list[float]] = []
    kept_classes: list[int] = []
    kept_cells: list[tuple[int, int]] = []
    for box in boxes_in_crop:
        cx, cy, w, h = box["bbox"]
        if not (0 <= cx < crop and 0 <= cy < crop):
            continue  # center outside the crop window: no supervision here
        ix, iy = int(cx // stride), int(cy // stride)
        if not (0 <= ix < grid and 0 <= iy < grid):
            continue
        kept.append([cx / crop, cy / crop, w / crop, h / crop])  # normalized to the crop
        kept_classes.append(config.CLASS_INDEX[box["class"]])
        kept_cells.append((ix, iy))
    if kept:
        boxes_t = torch.tensor(kept, dtype=torch.float32)
        batch_idx = torch.zeros(len(kept), dtype=torch.long)
        heatmap = gaussian_heatmap_targets(
            boxes_t, batch_idx, 1, (grid, grid), (crop, crop), diameter_scale
        )[0]
        for (ix, iy), cls, (cx, cy, w, h) in zip(kept_cells, kept_classes, kept, strict=True):
            offset[0, iy, ix] = cx * crop / stride - ix - 0.5  # matches pred_to_items decode
            offset[1, iy, ix] = cy * crop / stride - iy - 0.5
            size[0, iy, ix] = math.log2(float(np.clip(w * crop, 8.0, 512.0)))
            size[1, iy, ix] = math.log2(float(np.clip(h * crop, 8.0, 512.0)))
            class_idx[iy, ix] = cls
            valid[0, iy, ix] = 1.0
    targets = {
        "heatmap": heatmap,
        "offset": offset,
        "size": size,
        "class_idx": class_idx,
        "valid": valid,
    }
    if content is not None:
        window = stride_mask(content, stride)
        targets["window_mask"] = torch.from_numpy(window).float().unsqueeze(0)
    else:
        targets["window_mask"] = torch.ones_like(valid)
    return targets


# ------------------------------------------------------------------------- losses


def focal_heatmap_loss(
    logits: Tensor,
    target: Tensor,
    mask: Tensor | None = None,
    alpha: float = 2.0,
    beta: float = 4.0,
) -> Tensor:
    """CornerNet/CenterNet-style focal loss with single positive denominator.

    logits/target: [B, C, H, W]; mask: [B, 1, H, W] or [B, C, H, W].
    Both positive and negative focal terms share the global positive cell count
    (all-reduced across DDP ranks) so background cells are not under-weighted
    by ~30,000x."""
    probabilities = logits.float().sigmoid().clamp(1e-5, 1 - 1e-5)
    t = target.float()
    pos_mask = (t >= 0.999).float()
    neg_mask = 1.0 - pos_mask
    if mask is not None:
        m = mask.float().expand_as(t) if mask.shape[1] == 1 else mask.float()
        pos_mask = pos_mask * m
        neg_mask = neg_mask * m

    positives = pos_mask * (1.0 - probabilities).pow(alpha) * probabilities.log()
    negatives = (
        neg_mask
        * (1.0 - t).pow(beta)
        * probabilities.pow(alpha)
        * (1.0 - probabilities).log()
    )

    n_pos = pos_mask.sum()
    world = 1.0
    if dist.is_initialized():
        dist.all_reduce(n_pos, op=dist.ReduceOp.SUM)
        world = float(dist.get_world_size())
    n_pos = n_pos.clamp_min(1.0)
    return -(positives.sum() + negatives.sum()) * (world / n_pos)


def detection_loss(outputs: dict[str, Tensor], targets: dict[str, Tensor], weights=None) -> tuple[Tensor, dict]:
    """W48 losses: objectness focal + center offset L1 + log-size L1 +
    bird/non-bird cross-entropy at object cells.

    ``weights``: dict with w_focal, w_offset, w_size, w_class (defaults from
    config.RunConfig)."""
    weights = weights or {
        "w_focal": config.RunConfig().w_focal,
        "w_offset": config.RunConfig().w_offset,
        "w_size": config.RunConfig().w_size,
        "w_class": config.RunConfig().w_class,
    }
    focal = focal_heatmap_loss(outputs["objectness"], targets["heatmap"], targets["window_mask"])

    def l1(name: str) -> Tensor:
        expected = targets[name].to(outputs[name].device)
        valid = targets["valid"].to(outputs[name].device).float()
        if valid.ndim == expected.ndim - 1:
            valid = valid.unsqueeze(1)
        if (valid.shape[0] != expected.shape[0] or valid.shape[1] not in (1, expected.shape[1])
                or valid.shape[-2:] != expected.shape[-2:]):
            raise ValueError(f"{name}: valid {tuple(valid.shape)} cannot mask target "
                             f"{tuple(expected.shape)}")
        count = valid.sum().clamp_min(1.0)
        if dist.is_initialized():
            dist.all_reduce(count, op=dist.ReduceOp.SUM)
            return (outputs[name].float() - expected).abs().mul(valid).sum() * dist.get_world_size() / count
        return (outputs[name].float() - expected).abs().mul(valid).sum() / count

    class_logits = outputs["class_logits"].float()
    class_target = targets["class_idx"].to(class_logits.device)
    if class_target.ndim != class_logits.ndim - 1:
        raise ValueError(
            f"class_idx {tuple(class_target.shape)} is not [B,H,W] for logits "
            f"{tuple(class_logits.shape)}")
    class_valid = (class_target >= 0).float()
    class_count = class_valid.sum().clamp_min(1.0)
    if dist.is_initialized():
        dist.all_reduce(class_count, op=dist.ReduceOp.SUM)
    ce = F.cross_entropy(class_logits, class_target, reduction="none", ignore_index=-100)
    if dist.is_initialized():
        class_term = ce.sum() * dist.get_world_size() / class_count
    else:
        class_term = ce.sum() / class_count

    offset = l1("offset")
    size = l1("size")
    total = weights["w_focal"] * focal + weights["w_offset"] * offset + weights["w_size"] * size + weights["w_class"] * class_term
    return total, {
        "focal": focal.detach(),
        "offset": offset.detach(),
        "size": size.detach(),
        "class": class_term.detach(),
    }
