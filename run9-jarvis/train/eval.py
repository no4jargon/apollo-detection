"""Run 9 evaluation (Apollo Detection Project).

Pipeline per validation pair:
1. Align the previous frame with the frozen CamFlow module.
2. W32: stride-8 two-class heatmap -> up to three valid peaks separated
   >= 128 px; shift the 512x512 edge windows inside the image.
3. W48: batch the (aligned previous, current) windows up to [3, 2, 512, 512],
   decode boxes (objectness, center offset, log2 size, bird/non-bird class),
   translate to full-frame coordinates and merge duplicate detections.
4. Score: top-three whole-box & center proposal coverage, end-to-end AP50,
   recall, false positives per scoreable frame, bird/non-bird confusion counts —
   with synthetic stills broken out from real sequences and sky-vs-busy
   background slices reported at both sequence/frame (`by_background`) and
   individual bounding-box (`by_box_background`) granularity.

The greedy box decoder follows the upstream ``seg_prediction_to_items.py``
(Airborne Object Tracking winning solution, CDLA-Sharing-1.0) and the peak
selector follows ``airtrack-heatmap-native/stage2.py`` in the reference
bundle.
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from . import config
from .camflow_align import CamFlowAligner, WarpCache, warp_previous
from .config import RunConfig, load_pairs
from .datasets import FrameSource, crop_pair, pair_key
from .targets import combined_content_mask
from .w32_model import load_w32
from .w48_model import load_w48

MIN_MATCH_IOU = 0.5
MIN_MATCH_AREA = 100  # extended-IoU floor for tiny boxes (score.py convention)
DET_THRESHOLD = 0.35
NMS_IOU = 0.50
SKY_BUSY_THRESHOLD = 0.48
BACKGROUND_BUCKETS = ("sky", "busy")

_BG_MANIFEST_CACHE: dict[tuple[str, int], dict[tuple[str, str], str]] = {}


# ------------------------------------------------------------------------- sky vs busy background


def resolve_backgrounds_manifest(
    path: Path | str | None = None, cfg: RunConfig | None = None
) -> Path | None:
    """Locate ``sequence-backgrounds.json`` from explicit arg, env, or standard dirs."""
    candidates: list[Path] = []
    if path is not None:
        candidates.append(Path(path))
    env_path = os.environ.get("APOLLO_BACKGROUNDS")
    if env_path:
        candidates.append(Path(env_path))
    if cfg is not None:
        candidates.append(Path(cfg.pairs_manifest).parent / "sequence-backgrounds.json")
        candidates.append(Path(cfg.out_dir) / "sequence-backgrounds.json")
    candidates.append(config.RUN9_ROOT / "manifests" / "sequence-backgrounds.json")
    candidates.append(config.RUN9_ROOT / "outputs" / "sequence-backgrounds.json")
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return None


def load_sequence_backgrounds(
    path: Path | str | None = None, cfg: RunConfig | None = None
) -> dict[tuple[str, str], str]:
    """Load ``{(dataset, sequence): 'sky'|'busy'|'no_boxes'}`` if available."""
    resolved = resolve_backgrounds_manifest(path, cfg=cfg)
    if resolved is None:
        return {}
    stat = resolved.stat()
    cache_key = (str(resolved.resolve()), stat.st_mtime_ns)
    cached = _BG_MANIFEST_CACHE.get(cache_key)
    if cached is not None:
        return cached
    payload = json.loads(resolved.read_text())
    mapping: dict[tuple[str, str], str] = {}
    for row in payload.get("sequences", []):
        ds = row.get("dataset")
        sq = row.get("sequence")
        cat = row.get("broad_category")
        if ds and sq and cat in ("sky", "busy", "no_boxes"):
            mapping[(str(ds), str(sq))] = str(cat)
    _BG_MANIFEST_CACHE.clear()
    _BG_MANIFEST_CACHE[cache_key] = mapping
    return mapping


def _read_reduced_bgr(
    source: FrameSource, dataset: str, sequence: str, stem: str, fallback_gray: np.ndarray
) -> np.ndarray:
    """Decode a 1/4-scale BGR thumbnail from disk when possible, else wrap grayscale."""
    if str(getattr(source, "root", "memory:")) != "memory:":
        try:
            img_path = source.image_path(dataset, sequence, stem)
            reduced = cv2.imread(str(img_path), cv2.IMREAD_REDUCED_COLOR_4)
            if reduced is not None:
                return reduced
        except Exception:
            pass
    fh, fw = fallback_gray.shape[:2]
    rw = min(480, max(16, fw))
    rh = max(16, int(round(fh * (rw / max(fw, 1)))))
    small_g = (
        fallback_gray
        if (fw == rw and fh == rh)
        else cv2.resize(fallback_gray, (rw, rh), interpolation=cv2.INTER_AREA)
    )
    return cv2.cvtColor(small_g, cv2.COLOR_GRAY2BGR)


def score_boxes_background(
    bgr_or_gray: np.ndarray,
    boxes_xyxy: list[list[float]],
    image_shape: tuple[int, int],
    content_rect: tuple[int, int, int, int] | None = None,
    mask_boxes_xyxy: list[list[float]] | None = None,
) -> list[float]:
    """Return annular background ``busy_score`` in [0, 2] per box (< 0.48 => sky).

    Ring geometry scales with 1D horizontal content width (inner buffer
    ``max(0.625% horiz width, 0.18 * max(box_w, box_h))``, outer ring radius
    ``2.9%..7.9%`` of 1D horizontal content width) while masking letterbox bars,
    dark rotation wedges, and object interiors.
    """
    if not boxes_xyxy:
        return []
    full_h, full_w = int(image_shape[0]), int(image_shape[1])
    if bgr_or_gray.ndim == 2:
        bgr = cv2.cvtColor(bgr_or_gray, cv2.COLOR_GRAY2BGR)
    else:
        bgr = bgr_or_gray
    target_w = 480 if full_w >= 480 else max(32, full_w)
    target_h = max(32, int(round(full_h * (target_w / max(full_w, 1)))))
    if bgr.shape[1] != target_w or bgr.shape[0] != target_h:
        reduced = cv2.resize(bgr, (target_w, target_h), interpolation=cv2.INTER_AREA)
    else:
        reduced = bgr
    rh, rw = reduced.shape[:2]
    sx = rw / max(float(full_w), 1.0)
    sy = rh / max(float(full_h), 1.0)

    if content_rect is not None:
        x0, y0, x1, y1 = content_rect
        cx1 = max(0, min(rw - 1, int(round(x0 * sx))))
        cy1 = max(0, min(rh - 1, int(round(y0 * sy))))
        cx2 = max(cx1 + 1, min(rw, int(round(x1 * sx))))
        cy2 = max(cy1 + 1, min(rh, int(round(y1 * sy))))
    else:
        cx1, cy1, cx2, cy2 = 0, 0, rw, rh

    sub = reduced[cy1:cy2, cx1:cx2]
    nh, nw = sub.shape[:2]
    if nh < 12 or nw < 12:
        return [1.0] * len(boxes_xyxy)

    b_ch = sub[:, :, 0].astype(np.float32)
    g_ch = sub[:, :, 1].astype(np.float32)
    r_ch = sub[:, :, 2].astype(np.float32)
    gray = 0.114 * b_ch + 0.587 * g_ch + 0.299 * r_ch

    dark_wedge = (r_ch < 10) & (g_ch < 10) & (b_ch < 10)
    valid_bg = np.ones((nh, nw), dtype=bool)
    if (
        np.any(dark_wedge[0, :])
        or np.any(dark_wedge[-1, :])
        or np.any(dark_wedge[:, 0])
        or np.any(dark_wedge[:, -1])
    ):
        _, lbl = cv2.connectedComponents(dark_wedge.astype(np.uint8))
        border_labels = set(lbl[0, :]) | set(lbl[-1, :]) | set(lbl[:, 0]) | set(lbl[:, -1])
        border_labels.discard(0)
        for bl in border_labels:
            valid_bg[lbl == bl] = False

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.hypot(gx, gy)
    rel_grad = grad / np.maximum(gray, 35.0) * 140.0
    blur3 = cv2.GaussianBlur(gray, (3, 3), 0.85)
    fine_hp = np.abs(gray - blur3)

    # Scale ring constants in proportion to 1D horizontal content width (480w reference)
    u = max(nw / 480.0, 0.25)

    all_boxes_mask = np.zeros((nh, nw), dtype=bool)
    exclude_list = mask_boxes_xyxy if mask_boxes_xyxy is not None else boxes_xyxy
    for box in exclude_list:
        x1 = box[0] * sx - cx1
        y1 = box[1] * sy - cy1
        x2 = box[2] * sx - cx1
        y2 = box[3] * sy - cy1
        bdim = max(x2 - x1, y2 - y1, 1.0)
        pad_in = max(3.0 * u, 0.18 * bdim)
        ix1, iy1 = max(0, int(np.floor(x1 - pad_in))), max(0, int(np.floor(y1 - pad_in)))
        ix2, iy2 = min(nw, int(np.ceil(x2 + pad_in))), min(nh, int(np.ceil(y2 + pad_in)))
        all_boxes_mask[iy1:iy2, ix1:ix2] = True

    usable_base = valid_bg & (~all_boxes_mask)

    top_h = max(6, nh // 4)
    top_m = usable_base[:top_h, :]
    top_luma = float(np.percentile(gray[:top_h, :][top_m], 65)) if np.any(top_m) else 128.0
    top_edge_frac = float(np.mean(grad[:top_h, :][top_m] > 6.5)) if np.any(top_m) else 0.5
    top_b_r = (
        float(np.mean((b_ch[:top_h, :] - r_ch[:top_h, :])[top_m])) if np.any(top_m) else 0.0
    )
    bot_m = usable_base[nh - top_h :, :]
    bot_luma = float(np.mean(gray[nh - top_h :, :][bot_m])) if np.any(bot_m) else 128.0

    scores: list[float] = []
    for box in boxes_xyxy:
        x1 = box[0] * sx - cx1
        y1 = box[1] * sy - cy1
        x2 = box[2] * sx - cx1
        y2 = box[3] * sy - cy1
        bwp = max(x2 - x1, 1.0)
        bhp = max(y2 - y1, 1.0)
        bdim = max(bwp, bhp)
        cx = 0.5 * (x1 + x2) / max(nw, 1)
        cy = 0.5 * (y1 + y2) / max(nh, 1)

        pad_in = max(3.0 * u, 0.18 * bdim)
        pad_out = min(38.0 * u, max(14.0 * u, pad_in + max(11.0 * u, 0.55 * bdim)))
        ox1, oy1 = max(0, int(np.floor(x1 - pad_out))), max(0, int(np.floor(y1 - pad_out)))
        ox2, oy2 = min(nw, int(np.ceil(x2 + pad_out))), min(nh, int(np.ceil(y2 + pad_out)))

        # Also ensure the queried box itself (e.g. an unmatched FP detection) is masked inside its ring
        ring_m = usable_base[oy1:oy2, ox1:ox2].copy()
        qx1 = max(0, int(np.floor(x1 - pad_in)) - ox1)
        qy1 = max(0, int(np.floor(y1 - pad_in)) - oy1)
        qx2 = min(ox2 - ox1, int(np.ceil(x2 + pad_in)) - ox1)
        qy2 = min(oy2 - oy1, int(np.ceil(y2 + pad_in)) - oy1)
        if qx2 > qx1 and qy2 > qy1:
            ring_m[qy1:qy2, qx1:qx2] = False
        if np.sum(ring_m) < max(8, int(20 * u * u)):
            ring_m = valid_bg[oy1:oy2, ox1:ox2]
        if np.sum(ring_m) < 6:
            scores.append(1.0)
            continue

        rg = grad[oy1:oy2, ox1:ox2][ring_m]
        rrg = rel_grad[oy1:oy2, ox1:ox2][ring_m]
        rfh = fine_hp[oy1:oy2, ox1:ox2][ring_m]
        rl = gray[oy1:oy2, ox1:ox2][ring_m]
        rr = r_ch[oy1:oy2, ox1:ox2][ring_m]
        rgr = g_ch[oy1:oy2, ox1:ox2][ring_m]
        rb = b_ch[oy1:oy2, ox1:ox2][ring_m]

        eff_grad = np.maximum(rg, 0.75 * rrg)
        grad_p50 = float(np.percentile(eff_grad, 50))
        grad_p80 = float(np.percentile(eff_grad, 80))
        edge_frac = float(np.mean(eff_grad > 6.5))
        fine_p80 = float(np.percentile(rfh, 80))

        luma_mean = float(np.mean(rl))
        blue_minus_red = float(np.mean(rb - rr))
        green_frac = float(
            np.mean((rgr - rb > 10.0) & (rgr - rr > 4.0) & ((rb - rr) < 12.0))
        )

        half_col = max(12, int(round(45 * u)))
        col_x1 = max(0, int(cx * nw - half_col))
        col_x2 = min(nw, int(cx * nw + half_col))
        by_px = int(np.clip(cy * nh, 0, nh - 1))
        below_horizon = 0.0
        win_rows = max(4, int(round(10 * u)))
        if by_px > int(0.38 * nh) and top_luma > 135.0 and top_edge_frac < 0.16:
            y_lo = int(0.15 * nh)
            y_hi = max(y_lo + 1, by_px - max(3, int(round(6 * u))))
            strip_m = usable_base[y_lo:y_hi, col_x1:col_x2]
            if strip_m.shape[0] >= win_rows + 2 and np.sum(strip_m) > 40:
                strip_grad = grad[y_lo:y_hi, col_x1:col_x2]
                row_ef_local = np.mean((strip_grad > 6.5) & strip_m, axis=1)
                kernel = np.ones(win_rows, dtype=np.float32) / float(win_rows)
                thick_ef = float(np.max(np.convolve(row_ef_local, kernel, mode="valid")))
                ring_differs_from_sky = (
                    (blue_minus_red < -8.0)
                    or ((top_b_r - blue_minus_red) > 10.0)
                    or (luma_mean < top_luma - 28.0)
                    or (green_frac > 0.03)
                )
                if thick_ef > 0.25 and ring_differs_from_sky:
                    below_horizon = 0.55

        clutter = (
            0.30 * np.clip((grad_p50 - 1.8) / 4.2, 0, 1.5)
            + 0.25 * np.clip((grad_p80 - 4.2) / 8.5, 0, 1.5)
            + 0.25 * np.clip((fine_p80 - 1.6) / 3.2, 0, 1.5)
            + 0.20 * np.clip((edge_frac - 0.08) / 0.22, 0, 1.5)
        )
        if luma_mean > 148.0 and blue_minus_red > 5.0 and green_frac < 0.03 and fine_p80 < 2.6:
            clutter *= 0.42

        veg_pen = np.clip(green_frac / 0.18, 0, 1.3)
        non_sky_tone = 0.0
        if top_luma > 140.0 and luma_mean < top_luma - 38.0 and luma_mean < 126.0:
            non_sky_tone += np.clip((top_luma - 30.0 - luma_mean) / 55.0, 0.35, 1.0)
        if luma_mean < 95.0 and not (blue_minus_red > 22.0 and fine_p80 < 1.3):
            non_sky_tone += np.clip((95.0 - luma_mean) / 45.0, 0.25, 1.1)
        is_smooth_overcast_above_ground = (
            (fine_p80 < 1.25)
            and (grad_p50 < 1.25)
            and (luma_mean > 112.0)
            and (luma_mean > bot_luma + 18.0)
            and (blue_minus_red >= -3.0)
            and (top_edge_frac < 0.12)
        )
        if blue_minus_red < 6.0 and luma_mean < 150.0 and not is_smooth_overcast_above_ground:
            non_sky_tone += np.clip((150.0 - luma_mean) / 52.0, 0.0, 0.85)
        if blue_minus_red < -12.0:
            is_smooth_sunset = (
                (fine_p80 < 1.8)
                and (edge_frac < 0.12)
                and (top_edge_frac < 0.14)
                and (below_horizon == 0.0)
                and (luma_mean > 120.0)
            )
            if not is_smooth_sunset:
                non_sky_tone += np.clip((-blue_minus_red - 10.0) / 30.0, 0.25, 0.95)
        if top_edge_frac > 0.20 and blue_minus_red < 10.0 and luma_mean < 165.0:
            non_sky_tone += 0.35

        sky_bonus = (
            0.20
            if (blue_minus_red > 15.0 and luma_mean > 120.0 and green_frac < 0.03 and fine_p80 < 2.2)
            else 0.0
        )
        busy_score = float(
            np.clip(
                clutter + 0.90 * veg_pen + 0.80 * non_sky_tone + below_horizon - sky_bonus,
                0.0,
                2.0,
            )
        )
        scores.append(busy_score)
    return scores


def classify_boxes_background(
    bgr_or_gray: np.ndarray,
    boxes_xyxy: list[list[float]],
    image_shape: tuple[int, int],
    content_rect: tuple[int, int, int, int] | None = None,
    mask_boxes_xyxy: list[list[float]] | None = None,
) -> list[str]:
    """Classify each box's annular background as ``'sky'`` or ``'busy'``."""
    return [
        "sky" if score < SKY_BUSY_THRESHOLD else "busy"
        for score in score_boxes_background(
            bgr_or_gray,
            boxes_xyxy,
            image_shape=image_shape,
            content_rect=content_rect,
            mask_boxes_xyxy=mask_boxes_xyxy,
        )
    ]


def infer_frame_background(
    bgr_or_gray: np.ndarray,
    gt_box_backgrounds: list[str],
    image_shape: tuple[int, int],
    content_rect: tuple[int, int, int, int] | None = None,
) -> str:
    """Fallback frame-level ``'sky'|'busy'`` when no sequence manifest entry exists."""
    if gt_box_backgrounds:
        sky_n = sum(1 for bg in gt_box_backgrounds if bg == "sky")
        return "sky" if sky_n >= (len(gt_box_backgrounds) - sky_n) else "busy"
    h, w = int(image_shape[0]), int(image_shape[1])
    x0, y0, x1, y1 = content_rect if content_rect is not None else (0, 0, w, h)
    probe = [
        x0 + 0.45 * (x1 - x0),
        y0 + 0.45 * (y1 - y0),
        x0 + 0.55 * (x1 - x0),
        y0 + 0.55 * (y1 - y0),
    ]
    scores = score_boxes_background(
        bgr_or_gray, [probe], image_shape=image_shape, content_rect=content_rect, mask_boxes_xyxy=[]
    )
    return "sky" if (scores and scores[0] < SKY_BUSY_THRESHOLD) else "busy"


# ------------------------------------------------------------------------- proposals


def select_proposals(
    score: np.ndarray,
    class_map: np.ndarray,
    image_shape: tuple[int, int],
    count: int = config.PROPOSAL_COUNT,
    separation: int = config.PROPOSAL_SEPARATION,
    valid_mask: np.ndarray | None = None,
    crop: int = config.CROP,
) -> list[dict]:
    """Find genuine 3x3 maxima, one per plateau plus a native-pixel radius."""
    height, width = image_shape
    scores = np.asarray(score, dtype=np.float32)
    if scores.shape != (height, width) or not np.isfinite(scores).all():
        raise ValueError("Expected a finite probability map on the original pixel grid")
    if count < 1 or separation < 1:
        raise ValueError("Count and separation must be positive")
    valid = np.ones_like(scores, dtype=bool) if valid_mask is None else np.asarray(valid_mask, dtype=bool)
    if valid.shape != scores.shape:
        raise ValueError("Validity mask and heatmap shapes differ")
    if not valid.any():
        return []
    scores = np.where(valid, scores, -1.0)
    maxima = valid & (scores == cv2.dilate(scores, np.ones((3, 3), np.uint8))) & (scores > scores[valid].min())
    _, labels, _, centers = cv2.connectedComponentsWithStats(maxima.astype(np.uint8), connectivity=8)
    available = maxima.astype(np.uint8)
    proposals = []
    seen_regions = set()
    while len(proposals) < count and available.any():
        _, peak_score, _, (x, y) = cv2.minMaxLoc(scores, mask=available)
        component = labels[y, x]
        cx, cy = np.rint(centers[component]).astype(int)
        if available[cy, cx] and labels[cy, cx] == component:
            x, y = int(cx), int(cy)
        left = max(0, min(x - crop // 2, width - crop)) if width > crop else 0
        top = max(0, min(y - crop // 2, height - crop)) if height > crop else 0
        right = min(width, left + crop)
        bottom = min(height, top + crop)
        region = (left, top, right, bottom)
        if region not in seen_regions:
            proposals.append({
                "rank": len(proposals) + 1,
                "peak_xy": [int(x), int(y)],
                "score": float(peak_score),
                "class": int(class_map[y, x]),
                "crop_xyxy": list(region),
            })
            seen_regions.add(region)
        if width <= crop and height <= crop:
            break
        available[labels == component] = 0
        cv2.circle(available, (x, y), separation, 0, thickness=-1)
    return proposals


def w32_predict(
    model, aligned: np.ndarray, current: np.ndarray, device: str | torch.device = "cpu"
) -> dict:
    """Full-frame two-class heatmap; score = max over classes at native pixels."""
    if aligned.shape != current.shape:
        raise ValueError("Aligned previous and current images must have identical sizes")
    height, width = current.shape
    pair = torch.from_numpy(np.stack([aligned, current])).unsqueeze(0).float().div_(255)
    pair = pair.to(device)
    with torch.inference_mode():
        output = model(pair)
        probabilities = output["heatmap"][0].sigmoid().cpu().numpy()  # [2, H8, W8]
    if not np.isfinite(probabilities).all():
        raise ValueError("Nonfinite W32 heatmap")
    score = probabilities.max(axis=0)
    classes = probabilities.argmax(axis=0)
    score = cv2.resize(score, None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)[:height, :width]
    classes = cv2.resize(classes.astype(np.uint8), None, fx=8, fy=8,
                         interpolation=cv2.INTER_NEAREST)[:height, :width]
    return {"score": score, "class": classes, "probabilities": probabilities}


def frame_windows(image_shape: tuple[int, int], proposals: list[dict],
                  crop: int = config.CROP) -> list[tuple[int, int, int, int]]:
    """Proposal windows shifted fully inside the image (x0, y0, x1, y1)."""
    height, width = image_shape
    windows = []
    for proposal in proposals:
        x, y = proposal["peak_xy"]
        left = 0 if width <= crop else max(0, min(x - crop // 2, width - crop))
        top = 0 if height <= crop else max(0, min(y - crop // 2, height - crop))
        windows.append((left, top, min(width, left + crop), min(height, top + crop)))
    return windows


# ------------------------------------------------------------------------- W48 decode


def _iou(first, second):
    x0, y0 = max(first[0], second[0]), max(first[1], second[1])
    x1, y1 = min(first[2], second[2]), min(first[3], second[3])
    intersection = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    a = (first[2] - first[0]) * (first[3] - first[1])
    b = (second[2] - second[0]) * (second[3] - second[1])
    return intersection / max(a + b - intersection, 1e-9)


def _gaussian2d(shape, sigma_x, sigma_y):
    m, n = [(s - 1.0) / 2.0 for s in shape]
    y, x = np.ogrid[-m : m + 1, -n : n + 1]
    h = np.exp(-x * x / (2 * sigma_x * sigma_x) - y * y / (2 * sigma_y * sigma_y))
    h[h < 1e-4] = 0
    cy, cx = (shape[0] - 1) // 2, (shape[1] - 1) // 2
    h[max(0, cy - 2) : cy + 3, max(0, cx - 2) : cx + 3] = 1.0
    return h


def _greedy_decode(probs: np.ndarray, offset: np.ndarray, size: np.ndarray,
                   class_logits: np.ndarray, threshold: float, x_offset: int = 0,
                   y_offset: int = 0, pred_scale: int = 8) -> list[dict]:
    """Greedy peak decode on one 64x64 crop (upstream pred_to_items port)."""
    scores = probs.copy()
    height, width = scores.shape
    items = []
    while True:
        y, x = np.unravel_index(scores.argmax(), scores.shape)
        conf = scores[y, x]
        if conf < threshold:
            break
        w = float(2 ** size[0, y, x])
        h = float(2 ** size[1, y, x])
        w = min(512.0, max(8.0, w))
        h = min(512.0, max(8.0, h))
        cx = (x + 0.5 + offset[0, y, x]) * pred_scale + x_offset
        cy = (y + 0.5 + offset[1, y, x]) * pred_scale + y_offset
        item = {"confidence": float(conf), "cx": cx, "cy": cy, "w": w, "h": h,
                "cell": [int(x), int(y)]}
        overlaps = any(_iou([it["cx"] - it["w"] / 2, it["cy"] - it["h"] / 2,
                             it["cx"] + it["w"] / 2, it["cy"] + it["h"] / 2],
                            [cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2]) > 0.025
                       for it in items)
        if not overlaps:
            class_conf = _softmax(class_logits[:, y, x])
            item["class"] = int(np.argmax(class_conf))
            item["class_conf"] = float(class_conf.max())
            items.append(item)
        w_cells = math.ceil(w * 2 / pred_scale)
        h_cells = math.ceil(h * 2 / pred_scale)
        w_cells = max(5, w_cells // 2 * 2 + 1)
        h_cells = max(5, h_cells // 2 * 2 + 1)
        mask = _gaussian2d((h_cells, w_cells), sigma_x=w_cells / 2, sigma_y=h_cells / 2)
        dx, dy = x - (w_cells - 1) // 2, y - (h_cells - 1) // 2
        sx0, sy0 = max(0, -dx), max(0, -dy)
        ex0, ey0 = max(0, dx), max(0, dy)
        ex1, ey1 = min(width, dx + w_cells), min(height, dy + h_cells)
        scores[ey0:ey1, ex0:ex1] -= mask[sy0 : sy0 + (ey1 - ey0), sx0 : sx0 + (ex1 - ex0)]
    return items


def _softmax(values: np.ndarray) -> np.ndarray:
    values = values - values.max()
    exp = np.exp(values)
    return exp / exp.sum()


def w48_predict_batch(
    model,
    aligned: np.ndarray,
    current: np.ndarray,
    windows: list[tuple[int, int, int, int]],
    threshold: float = DET_THRESHOLD,
    nms_iou: float = NMS_IOU,
    device: str | torch.device = "cpu",
) -> list[dict]:
    """Batch the paired windows up to [K, 2, 512, 512] and decode boxes in
    full-frame coordinates; duplicate detections are merged."""
    if not windows:
        return []
    height, width = current.shape
    crop = config.CROP
    batch = np.zeros((len(windows), 2, crop, crop), dtype=np.uint8)
    areas: list[tuple[int, int, int, int]] = []
    ranks: list[int] = []
    for rank, (x0, y0, x1, y1) in enumerate(windows, start=1):
        if not (0 <= x0 < x1 <= width and 0 <= y0 < y1 <= height):
            raise ValueError("Invalid crop bounds")
        patches, _ = crop_pair(aligned, current, x0, y0, crop)
        batch[len(areas)] = patches
        areas.append((x0, y0, x1, y1))
        ranks.append(rank)
    pair = torch.from_numpy(batch).to(device).float().div_(255)
    with torch.inference_mode():
        output = model(pair)
    probs = output["objectness"].sigmoid().cpu().numpy()[:, 0]
    offset = output["offset"].cpu().numpy()
    size = output["size"].cpu().numpy()
    class_logits = output["class_logits"].cpu().numpy()
    if not np.isfinite(probs).all() or not np.isfinite(offset).all() \
            or not np.isfinite(size).all() or not np.isfinite(class_logits).all():
        raise ValueError("Nonfinite crop network outputs")
    detections = []
    grid_y, grid_x = np.indices(probs.shape[1:])
    for i, (x0, y0, x1, y1) in enumerate(areas):
        inside = ((grid_x * 8 < x1 - x0) & (grid_y * 8 < y1 - y0)
                  & ((grid_x + 0.5 + offset[i, 0]) * 8 >= 0)
                  & ((grid_y + 0.5 + offset[i, 1]) * 8 >= 0)
                  & ((grid_x + 0.5 + offset[i, 0]) * 8 < x1 - x0)
                  & ((grid_y + 0.5 + offset[i, 1]) * 8 < y1 - y0))
        for item in _greedy_decode(np.where(inside, probs[i], 0.0), offset[i], size[i],
                                   class_logits[i], threshold, x_offset=x0, y_offset=y0):
            x = float(item["cx"])
            y = float(item["cy"])
            bbox = [max(0.0, x - item["w"] / 2), max(0.0, y - item["h"] / 2),
                    min(float(width), x + item["w"] / 2), min(float(height), y + item["h"] / 2)]
            detections.append({
                "label": config.CLASS_NAMES[item["class"]],
                "bbox_xyxy": bbox,
                "center_xy": [x, y],
                "confidence": float(item["confidence"]),
                "class_conf": float(item["class_conf"]),
                "class": int(item["class"]),
                "proposal_ranks": [ranks[i]],
            })
    kept = []
    for detection in sorted(detections, key=lambda d: -d["confidence"]):
        duplicate = next((q for q in kept if _iou(q["bbox_xyxy"], detection["bbox_xyxy"]) >= nms_iou), None)
        if duplicate is None:
            kept.append(dict(detection))
        else:
            duplicate["proposal_ranks"] = sorted(set(duplicate["proposal_ranks"]) | set(detection["proposal_ranks"]))
            if detection["confidence"] > duplicate["confidence"]:
                duplicate.update(detection, proposal_ranks=duplicate["proposal_ranks"])
    return kept


# ------------------------------------------------------------------------- scoring


def iou_extended(first, second, minimum_area: int = MIN_MATCH_AREA):
    """IoU with the tiny-box expansion used by the AOT scoring rules."""
    x0, y0, x1, y1 = first
    a0, b0, a1, b1 = second
    area_first = (x1 - x0) * (y1 - y0)
    area_second = (a1 - a0) * (b1 - b0)
    if area_first < minimum_area or area_second < minimum_area:
        scale_first = max(1.0, math.sqrt(minimum_area / max(1e-6, area_first)))
        scale_second = max(1.0, math.sqrt(minimum_area / max(1e-6, area_second)))
        dx, dy = (x1 - x0) * (scale_first - 1) / 2, (y1 - y0) * (scale_first - 1) / 2
        x0, y0, x1, y1 = x0 - dx, y0 - dy, x1 + dx, y1 + dy
        dx, dy = (a1 - a0) * (scale_second - 1) / 2, (b1 - b0) * (scale_second - 1) / 2
        a0, b0, a1, b1 = a0 - dx, b0 - dy, a1 + dx, b1 + dy
    overlap = max(0.0, min(x1, a1) - max(x0, a0)) * max(0.0, min(y1, b1) - max(y0, b0))
    return overlap / max(1e-6, (x1 - x0) * (y1 - y0) + (a1 - a0) * (b1 - b0) - overlap)


def match_boxes(gt_boxes: list[dict], detections: list[dict], iou_thresh: float = MIN_MATCH_IOU):
    """Greedy one-to-one matching by extended IoU (detections sorted by
    confidence).  Returns (assignments gt->det, unmatched_det_indices)."""
    unmatched_gt = list(range(len(gt_boxes)))
    assignments: dict[int, int] = {}
    unmatched = []
    for di, det in enumerate(detections):
        best = None
        best_iou = 0.0
        for gi in unmatched_gt:
            value = iou_extended(gt_boxes[gi]["bbox_xyxy"], det["bbox_xyxy"])
            if value >= iou_thresh and value > best_iou:
                best, best_iou = gi, value
        if best is not None:
            assignments[best] = di
            unmatched_gt.remove(best)
        else:
            unmatched.append(di)
    return assignments, unmatched


def box_covered_by_windows(box_xyxy: list[float], windows: list[tuple]) -> bool:
    """Whole-box coverage: the box lies fully inside at least one window."""
    x0, y0, x1, y1 = box_xyxy
    return any(w[0] <= x0 and w[1] <= y0 and w[2] >= x1 and w[3] >= y1 for w in windows)


def box_center_in_windows(box_xyxy: list[float], windows: list[tuple]) -> bool:
    """Center coverage: the box center lies inside at least one window."""
    cx = 0.5 * (box_xyxy[0] + box_xyxy[2])
    cy = 0.5 * (box_xyxy[1] + box_xyxy[3])
    return any(w[0] <= cx <= w[2] and w[1] <= cy <= w[3] for w in windows)


# ------------------------------------------------------------------------- evaluation


@torch.inference_mode()
def evaluate_frames(
    cfg: RunConfig,
    model32,
    model48,
    frames: list[dict],
    device: str | torch.device = "cpu",
) -> dict:
    """Score a list of prepared frames.

    Each frame: {"aligned": uint8, "current": uint8, "gt_boxes":
    [{"class", "bbox_xyxy"}], "synthetic": bool, optional "background":
    "sky"|"busy"|"no_boxes", optional "bgr_reduced": uint8}.  Returns aggregate
    metrics with real/synthetic breakdown, sequence/frame ``by_background``
    slice, per-box annular ``by_box_background`` slice, and AP50."""
    counters = Counter()
    detections_all: list[dict] = []  # for AP (class-agnostic, conf-sorted)
    breakdown = defaultdict(lambda: defaultdict(lambda: Counter()))
    bg_counters: dict[str, Counter] = {b: Counter() for b in BACKGROUND_BUCKETS}
    bg_detections: dict[str, list[dict]] = {b: [] for b in BACKGROUND_BUCKETS}
    box_bg_counters: dict[str, Counter] = {b: Counter() for b in BACKGROUND_BUCKETS}
    box_bg_detections: dict[str, list[dict]] = {b: [] for b in BACKGROUND_BUCKETS}

    for frame in frames:
        group = "synthetic" if frame["synthetic"] else "real"
        aligned, current = frame["aligned"], frame["current"]
        content_rect = frame.get("content_rect")
        bg_image = frame.get("bgr_reduced")
        if bg_image is None:
            bg_image = current
        valid = combined_content_mask(
            aligned, current, frame.get("warp_valid"),
            stride=config.STRIDE, content_rect=content_rect,
        ).numpy()[0].astype(bool)
        valid_full = cv2.resize(valid.astype(np.uint8), None, fx=8, fy=8,
                                interpolation=cv2.INTER_NEAREST).astype(bool)
        valid_full = valid_full[: current.shape[0], : current.shape[1]]
        w32 = w32_predict(model32, aligned, current, device=device)
        proposals = select_proposals(w32["score"], w32["class"], current.shape,
                                     valid_mask=valid_full)
        windows = frame_windows(current.shape, proposals)
        detections = w48_predict_batch(model48, aligned, current, windows, device=device)
        gt_boxes = frame["gt_boxes"]
        gt_xyxy = [box["bbox_xyxy"] for box in gt_boxes]
        gt_box_bgs = [
            box.get("background")
            for box in gt_boxes
        ]
        if any(bg not in BACKGROUND_BUCKETS for bg in gt_box_bgs):
            computed_bgs = classify_boxes_background(
                bg_image,
                gt_xyxy,
                image_shape=current.shape,
                content_rect=content_rect,
                mask_boxes_xyxy=gt_xyxy,
            )
            gt_box_bgs = [
                bg if bg in BACKGROUND_BUCKETS else comp
                for bg, comp in zip(gt_box_bgs, computed_bgs)
            ]

        frame_bg = frame.get("background")
        if frame_bg not in ("sky", "busy", "no_boxes"):
            frame_bg = infer_frame_background(
                bg_image, gt_box_bgs, image_shape=current.shape, content_rect=content_rect
            )
        if frame_bg not in bg_counters:
            bg_counters[frame_bg] = Counter()
            bg_detections[frame_bg] = []

        assignments, unmatched = match_boxes(gt_boxes, detections)
        counters.update(frames=1, gt=len(gt_boxes), tp=len(assignments),
                        fp=len(unmatched), fn=len(gt_boxes) - len(assignments),
                        detections=len(detections))
        breakdown[group]["totals"].update(frames=1, gt=len(gt_boxes),
                                          tp=len(assignments), fp=len(unmatched),
                                          fn=len(gt_boxes) - len(assignments))
        bg_counters[frame_bg].update(
            frames=1,
            gt=len(gt_boxes),
            tp=len(assignments),
            fp=len(unmatched),
            fn=len(gt_boxes) - len(assignments),
            detections=len(detections),
        )

        unmatched_xyxy = [detections[di]["bbox_xyxy"] for di in unmatched]
        unmatched_bgs = (
            classify_boxes_background(
                bg_image,
                unmatched_xyxy,
                image_shape=current.shape,
                content_rect=content_rect,
                mask_boxes_xyxy=gt_xyxy,
            )
            if unmatched_xyxy
            else []
        )

        for gi, bg_tag in enumerate(gt_box_bgs):
            box_bg_counters[bg_tag]["gt"] += 1
            if gi not in assignments:
                box_bg_counters[bg_tag]["fn"] += 1
        for bg_tag in set(gt_box_bgs):
            box_bg_counters[bg_tag]["frames_with_gt"] += 1

        for gi, di in assignments.items():
            gt_class = gt_boxes[gi]["class"]
            pred_class = detections[di]["label"]
            gt_bg_tag = gt_box_bgs[gi]
            box_bg_counters[gt_bg_tag]["tp"] += 1
            if gt_class != pred_class:
                key = f"{gt_class}_as_{pred_class}"
                counters[key] += 1
                breakdown[group]["totals"][key] += 1
                bg_counters[frame_bg][key] += 1
                box_bg_counters[gt_bg_tag][key] += 1
            matched_det = {
                **detections[di],
                "matched": True,
                "group": group,
                "background": frame_bg,
                "box_background": gt_bg_tag,
            }
            detections_all.append(matched_det)
            bg_detections[frame_bg].append(matched_det)
            box_bg_detections[gt_bg_tag].append(matched_det)

        for di, det_bg_tag in zip(unmatched, unmatched_bgs):
            box_bg_counters[det_bg_tag]["fp"] += 1
            unmatched_det = {
                **detections[di],
                "matched": False,
                "group": group,
                "background": frame_bg,
                "box_background": det_bg_tag,
            }
            detections_all.append(unmatched_det)
            bg_detections[frame_bg].append(unmatched_det)
            box_bg_detections[det_bg_tag].append(unmatched_det)

        box_whole_cov = [box_covered_by_windows(box["bbox_xyxy"], windows) for box in gt_boxes]
        box_center_cov = [box_center_in_windows(box["bbox_xyxy"], windows) for box in gt_boxes]
        covered = sum(box_whole_cov)
        center_covered = sum(box_center_cov)
        for bg_tag, wc, cc in zip(gt_box_bgs, box_whole_cov, box_center_cov):
            box_bg_counters[bg_tag]["gt_covered"] += int(wc)
            box_bg_counters[bg_tag]["gt_center_covered"] += int(cc)

        counters.update(gt_covered=covered, gt_center_covered=center_covered)
        breakdown[group]["totals"].update(gt_covered=covered, gt_center_covered=center_covered)
        bg_counters[frame_bg].update(gt_covered=covered, gt_center_covered=center_covered)
        if gt_boxes:
            counters.update(frames_with_gt=1)
            breakdown[group]["totals"].update(frames_with_gt=1)
            bg_counters[frame_bg].update(frames_with_gt=1)
            if covered == len(gt_boxes):
                counters.update(frames_all_covered=1)
                breakdown[group]["totals"].update(frames_all_covered=1)
                bg_counters[frame_bg].update(frames_all_covered=1)
            if center_covered == len(gt_boxes):
                counters.update(frames_all_centers_covered=1)
                breakdown[group]["totals"].update(frames_all_centers_covered=1)
                bg_counters[frame_bg].update(frames_all_centers_covered=1)
    metrics = {
        "totals": dict(counters),
        "proposal_top3_center_coverage": ratio(counters["gt_center_covered"], counters["gt"]),
        "frames_with_all_gt_centers_covered": ratio(counters["frames_all_centers_covered"],
                                                    counters["frames_with_gt"]),
        "proposal_top3_whole_box_coverage": ratio(counters["gt_covered"], counters["gt"]),
        "frames_with_all_gt_covered": ratio(counters["frames_all_covered"],
                                            counters["frames_with_gt"]),
        "ap50": compute_ap(detections_all, counters["gt"]),
        "recall": ratio(counters["tp"], counters["gt"]),
        "precision": ratio(counters["tp"], counters["tp"] + counters["fp"]),
        "false_positives_per_scoreable_frame": ratio(counters["fp"], counters["frames"]),
    }
    for group, parts in breakdown.items():
        totals = parts["totals"]
        metrics[group] = {
            "frames": totals.get("frames", 0),
            "gt": totals.get("gt", 0),
            "tp": totals.get("tp", 0),
            "fp": totals.get("fp", 0),
            "fn": totals.get("fn", 0),
            "recall": ratio(totals.get("tp", 0), totals.get("gt", 0)),
            "false_positives_per_scoreable_frame": ratio(totals.get("fp", 0),
                                                         totals.get("frames", 0)),
            "proposal_top3_center_coverage": ratio(totals.get("gt_center_covered", 0),
                                                   totals.get("gt", 0)),
            "proposal_top3_whole_box_coverage": ratio(totals.get("gt_covered", 0),
                                                      totals.get("gt", 0)),
            "confusion": {key: value for key, value in totals.items()
                          if key.endswith("_as_bird") or key.endswith("_as_non-bird")},
        }
    metrics["by_background"] = {
        bg_key: {
            "frames": bg_tot.get("frames", 0),
            "frames_with_gt": bg_tot.get("frames_with_gt", 0),
            "gt": bg_tot.get("gt", 0),
            "tp": bg_tot.get("tp", 0),
            "fp": bg_tot.get("fp", 0),
            "fn": bg_tot.get("fn", 0),
            "detections": bg_tot.get("detections", 0),
            "ap50": compute_ap(bg_detections[bg_key], bg_tot.get("gt", 0)),
            "recall": ratio(bg_tot.get("tp", 0), bg_tot.get("gt", 0)),
            "precision": ratio(bg_tot.get("tp", 0), bg_tot.get("tp", 0) + bg_tot.get("fp", 0)),
            "false_positives_per_scoreable_frame": ratio(
                bg_tot.get("fp", 0), bg_tot.get("frames", 0)
            ),
            "proposal_top3_center_coverage": ratio(
                bg_tot.get("gt_center_covered", 0), bg_tot.get("gt", 0)
            ),
            "frames_with_all_gt_centers_covered": ratio(
                bg_tot.get("frames_all_centers_covered", 0), bg_tot.get("frames_with_gt", 0)
            ),
            "proposal_top3_whole_box_coverage": ratio(
                bg_tot.get("gt_covered", 0), bg_tot.get("gt", 0)
            ),
            "frames_with_all_gt_covered": ratio(
                bg_tot.get("frames_all_covered", 0), bg_tot.get("frames_with_gt", 0)
            ),
            "confusion": {
                key: value
                for key, value in bg_tot.items()
                if key.endswith("_as_bird") or key.endswith("_as_non-bird")
            },
        }
        for bg_key, bg_tot in bg_counters.items()
    }
    metrics["by_box_background"] = {
        bg_key: {
            "frames_with_gt": b_tot.get("frames_with_gt", 0),
            "gt": b_tot.get("gt", 0),
            "tp": b_tot.get("tp", 0),
            "fp": b_tot.get("fp", 0),
            "fn": b_tot.get("fn", 0),
            "ap50": compute_ap(box_bg_detections[bg_key], b_tot.get("gt", 0)),
            "recall": ratio(b_tot.get("tp", 0), b_tot.get("gt", 0)),
            "precision": ratio(b_tot.get("tp", 0), b_tot.get("tp", 0) + b_tot.get("fp", 0)),
            "proposal_top3_center_coverage": ratio(
                b_tot.get("gt_center_covered", 0), b_tot.get("gt", 0)
            ),
            "proposal_top3_whole_box_coverage": ratio(
                b_tot.get("gt_covered", 0), b_tot.get("gt", 0)
            ),
            "confusion": {
                key: value
                for key, value in b_tot.items()
                if key.endswith("_as_bird") or key.endswith("_as_non-bird")
            },
        }
        for bg_key, b_tot in box_bg_counters.items()
    }
    return metrics


def ratio(top, bottom):
    return (top / bottom) if bottom else None


def compute_ap(detections: list[dict], gt_total: int, iou_thresh: float = MIN_MATCH_IOU) -> float | None:
    """Class-agnostic AP at IoU 0.5 (101-point interpolated).

    ``detections`` carry ``matched`` flags produced by the per-frame greedy
    matcher in confidence order; the global PR curve follows the same order."""
    if not detections or not gt_total:
        return None
    order = sorted(range(len(detections)), key=lambda i: -detections[i]["confidence"])
    tp = np.asarray([detections[i]["matched"] for i in order], dtype=bool)
    cumulative_tp = np.cumsum(tp)
    cumulative_fp = np.cumsum(~tp)
    precision = cumulative_tp / np.maximum(cumulative_tp + cumulative_fp, 1)
    recall = cumulative_tp / gt_total
    ap = 0.0
    for target in np.linspace(0, 1, 101):
        hits = np.where(recall >= target)[0]
        ap += (precision[hits].max() if len(hits) else 0.0) / 101.0
    return float(ap)


def stratified_select(
    pairs: list[dict], split: str, limit: int | None, seed: int = 20261211
) -> list[dict]:
    """Deterministically select up to ``limit`` pairs stratified across datasets
    and round-robined across recordings so quick validation covers all 8 sources."""
    filtered = [
        p for p in pairs
        if p.get("split") == split and p.get("curr_status", "annotated") != "unknown"
    ]
    if not limit or limit >= len(filtered):
        return filtered
    rng = random.Random(seed)
    by_dataset: dict[str, list[dict]] = {}
    for ds in sorted({p["dataset"] for p in filtered}):
        ds_pairs = [p for p in filtered if p["dataset"] == ds]
        by_seq: dict[str, list[dict]] = defaultdict(list)
        for p in ds_pairs:
            by_seq[p["sequence"]].append(p)
        seq_keys = sorted(by_seq)
        rng.shuffle(seq_keys)
        for sk in seq_keys:
            rng.shuffle(by_seq[sk])
        ordered: list[dict] = []
        idx = 0
        while len(ordered) < len(ds_pairs):
            for sk in seq_keys:
                bucket = by_seq[sk]
                if idx < len(bucket):
                    ordered.append(bucket[idx])
            idx += 1
        by_dataset[ds] = ordered
    datasets = sorted(by_dataset)
    selected: list[dict] = []
    pos = 0
    while len(selected) < limit:
        added = False
        for ds in datasets:
            if pos < len(by_dataset[ds]):
                selected.append(by_dataset[ds][pos])
                added = True
                if len(selected) >= limit:
                    break
        if not added:
            break
        pos += 1
    return selected


@torch.inference_mode()
def evaluate_proposals_split(
    cfg: RunConfig,
    model32,
    pairs: list[dict],
    source: FrameSource,
    aligner: CamFlowAligner | None,
    warp_cache: WarpCache | None = None,
    split: str = "val",
    limit: int | None = None,
    device: str | torch.device = "cpu",
    backgrounds: dict[tuple[str, str], str] | Path | str | None = None,
) -> dict:
    """W32 checkpoint-selection metric: center-in-crop coverage (alongside
    whole-box coverage) of the top-three windows on validation recordings (no W48 required),
    including sequence/frame ``by_background`` and per-box ``by_box_background`` slices."""
    selected = stratified_select(pairs, split, limit, cfg.seed)
    seq_bgs = (
        backgrounds
        if isinstance(backgrounds, dict)
        else load_sequence_backgrounds(backgrounds, cfg=cfg)
    )
    counters = Counter()
    bg_counters: dict[str, Counter] = {b: Counter() for b in BACKGROUND_BUCKETS}
    box_bg_counters: dict[str, Counter] = {b: Counter() for b in BACKGROUND_BUCKETS}
    for pair in selected:
        if pair.get("curr_status", "annotated") == "unknown":
            continue
        prev = source.read_gray(pair["dataset"], pair["sequence"], pair["prev"])
        curr = source.read_gray(pair["dataset"], pair["sequence"], pair["curr"])
        prev_rect = source.content_rect(pair["dataset"], pair["sequence"], pair["prev"], prev.shape)
        curr_rect = source.content_rect(pair["dataset"], pair["sequence"], pair["curr"], curr.shape)
        if pair.get("identity") or pair["prev"] == pair["curr"]:
            aligned, valid = prev, np.ones(prev.shape, dtype=bool)
        else:
            key = WarpCache.key(pair["dataset"], pair["sequence"], pair["prev"],
                                pair["curr"], *prev.shape)
            affine = warp_cache.get(key) if warp_cache is not None else None
            if affine is not None:
                aligned, valid = warp_previous(prev, affine, content_rect=prev_rect)
            else:
                result = aligner.align_pair(prev, curr, content_rect=prev_rect)
                aligned, valid = result.aligned, result.valid
                if warp_cache is not None:
                    warp_cache.put(key, result.affine, result.qc)
        if pair.get("curr_status", "annotated") == "confirmed_empty":
            continue
        boxes = source.read_boxes(pair["dataset"], pair["sequence"], pair["curr"])
        if not boxes:
            continue
        valid_full = combined_content_mask(
            aligned, curr, valid, stride=config.STRIDE, content_rect=curr_rect
        )
        valid_full = cv2.resize(valid_full.numpy()[0].astype(np.uint8), None, fx=8, fy=8,
                                interpolation=cv2.INTER_NEAREST).astype(bool)
        valid_full = valid_full[: curr.shape[0], : curr.shape[1]]
        w32 = w32_predict(model32, aligned, curr, device=device)
        proposals = select_proposals(w32["score"], w32["class"], curr.shape,
                                     valid_mask=valid_full)
        windows = frame_windows(curr.shape, proposals)
        height, width = curr.shape
        boxes_xyxy = []
        box_whole = []
        box_center = []
        for box in boxes:
            cx, cy, bw, bh = box["bbox"]
            box_xyxy = [(cx - bw / 2) * width, (cy - bh / 2) * height,
                        (cx + bw / 2) * width, (cy + bh / 2) * height]
            boxes_xyxy.append(box_xyxy)
            box_whole.append(int(box_covered_by_windows(box_xyxy, windows)))
            box_center.append(int(box_center_in_windows(box_xyxy, windows)))
        covered = sum(box_whole)
        center_covered = sum(box_center)

        bgr_reduced = _read_reduced_bgr(
            source, pair["dataset"], pair["sequence"], pair["curr"], curr
        )
        gt_box_bgs = classify_boxes_background(
            bgr_reduced,
            boxes_xyxy,
            image_shape=curr.shape,
            content_rect=curr_rect,
            mask_boxes_xyxy=boxes_xyxy,
        )
        frame_bg = seq_bgs.get((pair["dataset"], pair["sequence"]))
        if frame_bg not in ("sky", "busy", "no_boxes"):
            frame_bg = infer_frame_background(
                bgr_reduced, gt_box_bgs, image_shape=curr.shape, content_rect=curr_rect
            )
        if frame_bg not in bg_counters:
            bg_counters[frame_bg] = Counter()

        update_vals = dict(
            frames=1,
            gt=len(boxes),
            gt_covered=covered,
            gt_center_covered=center_covered,
            frames_all_covered=int(covered == len(boxes)),
            frames_all_centers_covered=int(center_covered == len(boxes)),
        )
        counters.update(**update_vals)
        bg_counters[frame_bg].update(**update_vals)
        for bg_tag, wc, cc in zip(gt_box_bgs, box_whole, box_center):
            box_bg_counters[bg_tag].update(gt=1, gt_covered=wc, gt_center_covered=cc)
        for bg_tag in set(gt_box_bgs):
            box_bg_counters[bg_tag]["frames_with_gt"] += 1

    return {
        "split": split,
        "frames": counters["frames"],
        "gt": counters["gt"],
        "proposal_top3_center_coverage": ratio(counters["gt_center_covered"], counters["gt"]),
        "frames_with_all_gt_centers_covered": ratio(counters["frames_all_centers_covered"],
                                                    counters["frames"]),
        "proposal_top3_whole_box_coverage": ratio(counters["gt_covered"], counters["gt"]),
        "frames_with_all_gt_covered": ratio(counters["frames_all_covered"],
                                            counters["frames"]),
        "pairs_evaluated": len(selected),
        "by_background": {
            bg_key: {
                "frames": bg_tot.get("frames", 0),
                "gt": bg_tot.get("gt", 0),
                "proposal_top3_center_coverage": ratio(
                    bg_tot.get("gt_center_covered", 0), bg_tot.get("gt", 0)
                ),
                "frames_with_all_gt_centers_covered": ratio(
                    bg_tot.get("frames_all_centers_covered", 0), bg_tot.get("frames", 0)
                ),
                "proposal_top3_whole_box_coverage": ratio(
                    bg_tot.get("gt_covered", 0), bg_tot.get("gt", 0)
                ),
                "frames_with_all_gt_covered": ratio(
                    bg_tot.get("frames_all_covered", 0), bg_tot.get("frames", 0)
                ),
            }
            for bg_key, bg_tot in bg_counters.items()
        },
        "by_box_background": {
            bg_key: {
                "frames_with_gt": b_tot.get("frames_with_gt", 0),
                "gt": b_tot.get("gt", 0),
                "proposal_top3_center_coverage": ratio(
                    b_tot.get("gt_center_covered", 0), b_tot.get("gt", 0)
                ),
                "proposal_top3_whole_box_coverage": ratio(
                    b_tot.get("gt_covered", 0), b_tot.get("gt", 0)
                ),
            }
            for bg_key, b_tot in box_bg_counters.items()
        },
    }


@torch.inference_mode()
def mine_proposal_pool(
    cfg: RunConfig,
    model32,
    pairs: list[dict],
    source: FrameSource,
    aligner: CamFlowAligner | None,
    warp_cache: WarpCache | None,
    limit: int,
    device: str | torch.device = "cpu",
    step: int = 0,
) -> dict[str, list[dict]]:
    """W32 proposals for the W48 crop sampler's 25% proposal mixture.

    Returns a pool keyed by ``pair_key``; entries carry the crop window, peak,
    score, class and the source pair (false positives included)."""
    pool: dict[str, list[dict]] = {}
    eligible = [
        p for p in pairs
        if p.get("prev_status", "annotated") != "unknown"
        and p.get("curr_status", "annotated") in ("annotated", "confirmed_empty")
    ]
    selected = eligible if limit >= len(eligible) else random.Random(cfg.seed + step).sample(eligible, limit)
    for pair in selected:
        if pair.get("curr_status", "annotated") == "unknown":
            continue
        prev = source.read_gray(pair["dataset"], pair["sequence"], pair["prev"])
        curr = source.read_gray(pair["dataset"], pair["sequence"], pair["curr"])
        prev_rect = source.content_rect(pair["dataset"], pair["sequence"], pair["prev"], prev.shape)
        curr_rect = source.content_rect(pair["dataset"], pair["sequence"], pair["curr"], curr.shape)
        if pair.get("identity") or pair["prev"] == pair["curr"]:
            aligned, valid = prev, np.ones(prev.shape, dtype=bool)
        else:
            key = WarpCache.key(pair["dataset"], pair["sequence"], pair["prev"],
                                pair["curr"], *prev.shape)
            affine = warp_cache.get(key) if warp_cache is not None else None
            if affine is not None:
                aligned, valid = warp_previous(prev, affine, content_rect=prev_rect)
            else:
                result = aligner.align_pair(prev, curr, content_rect=prev_rect)
                aligned, valid = result.aligned, result.valid
                if warp_cache is not None:
                    warp_cache.put(key, result.affine, result.qc)
        valid_full = combined_content_mask(
            aligned, curr, valid, stride=config.STRIDE, content_rect=curr_rect
        )
        valid_full = cv2.resize(valid_full.numpy()[0].astype(np.uint8), None, fx=8, fy=8,
                                interpolation=cv2.INTER_NEAREST).astype(bool)
        valid_full = valid_full[: curr.shape[0], : curr.shape[1]]
        w32 = w32_predict(model32, aligned, curr, device=device)
        proposals = select_proposals(w32["score"], w32["class"], curr.shape,
                                     valid_mask=valid_full)
        windows = frame_windows(curr.shape, proposals)
        if proposals:
            pool[pair_key(pair)] = [
                {"crop": windows[i], "peak": proposals[i]["peak_xy"],
                 "score": proposals[i]["score"], "class": proposals[i]["class"],
                 "pair": pair}
                for i in range(len(proposals))
            ]
    return pool


@torch.inference_mode()
def evaluate_split(
    cfg: RunConfig,
    model32,
    model48,
    pairs: list[dict],
    source: FrameSource,
    aligner: CamFlowAligner | None,
    warp_cache: WarpCache | None = None,
    split: str = "val",
    limit: int | None = None,
    device: str | torch.device = "cpu",
    backgrounds: dict[tuple[str, str], str] | Path | str | None = None,
) -> dict:
    """Align and score validation pairs with real/synthetic and sky/busy slices."""
    frames = []
    selected = stratified_select(pairs, split, limit, cfg.seed)
    seq_bgs = (
        backgrounds
        if isinstance(backgrounds, dict)
        else load_sequence_backgrounds(backgrounds, cfg=cfg)
    )
    started = time.monotonic()
    for pair in selected:
        if pair.get("curr_status", "annotated") == "unknown":
            continue
        prev = source.read_gray(pair["dataset"], pair["sequence"], pair["prev"])
        curr = source.read_gray(pair["dataset"], pair["sequence"], pair["curr"])
        if prev.shape != curr.shape:
            raise ValueError(f"Pair frames differ in size: {pair_key(pair)}")
        prev_rect = source.content_rect(pair["dataset"], pair["sequence"], pair["prev"], prev.shape)
        curr_rect = source.content_rect(pair["dataset"], pair["sequence"], pair["curr"], curr.shape)
        if pair.get("identity") or pair["prev"] == pair["curr"]:
            aligned, valid = prev, np.ones(prev.shape, dtype=bool)
        else:
            key = WarpCache.key(pair["dataset"], pair["sequence"], pair["prev"],
                                pair["curr"], *prev.shape)
            affine = warp_cache.get(key) if warp_cache is not None else None
            if affine is not None:
                aligned, valid = warp_previous(prev, affine, content_rect=prev_rect)
            else:
                result = aligner.align_pair(prev, curr, content_rect=prev_rect)
                aligned, valid = result.aligned, result.valid
                if warp_cache is not None:
                    warp_cache.put(key, result.affine, result.qc)
        if pair.get("curr_status", "annotated") == "confirmed_empty":
            gt_boxes: list[dict] = []
        else:
            boxes = source.read_boxes(pair["dataset"], pair["sequence"], pair["curr"])
            height, width = curr.shape
            gt_boxes = [{
                "class": box["class"],
                "bbox_xyxy": [
                    (box["bbox"][0] - box["bbox"][2] / 2) * width,
                    (box["bbox"][1] - box["bbox"][3] / 2) * height,
                    (box["bbox"][0] + box["bbox"][2] / 2) * width,
                    (box["bbox"][1] + box["bbox"][3] / 2) * height,
                ],
            } for box in boxes]
        bgr_reduced = _read_reduced_bgr(
            source, pair["dataset"], pair["sequence"], pair["curr"], curr
        )
        frames.append({
            "aligned": aligned, "current": curr, "warp_valid": valid,
            "content_rect": curr_rect,
            "bgr_reduced": bgr_reduced,
            "background": seq_bgs.get((pair["dataset"], pair["sequence"])),
            "gt_boxes": gt_boxes, "synthetic": bool(pair.get("synthetic")),
        })
    metrics = evaluate_frames(cfg, model32, model48, frames, device=device)
    metrics["pairs_evaluated"] = len(frames)
    metrics["split"] = split
    metrics["seconds"] = round(time.monotonic() - started, 2)
    return metrics


def load_eval_models(cfg: RunConfig, checkpoints_dir: Path, device) -> tuple:
    """Load the selected W32/W48 checkpoints (best when present, else latest)."""
    w32_dir = checkpoints_dir / "w32"
    w48_dir = checkpoints_dir / "w48"
    w32_path = w32_dir / ("best.pt" if (w32_dir / "best.pt").is_file() else "latest.pt")
    w48_path = w48_dir / ("best.pt" if (w48_dir / "best.pt").is_file() else "latest.pt")
    if not w32_path.is_file() or not w48_path.is_file():
        raise FileNotFoundError(f"Missing evaluation checkpoints under {checkpoints_dir}")
    model32, _ = load_w32(device=device)
    payload = torch.load(w32_path, map_location="cpu", weights_only=True)
    model32.load_state_dict(payload["model"])
    model32.eval().to(device)
    model48, _ = load_w48(device=device)
    payload = torch.load(w48_path, map_location="cpu", weights_only=True)
    model48.load_state_dict(payload["model"])
    model48.eval().to(device)
    return model32, model48


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=config.OUT_DIR,
                        help="Directory containing checkpoints/{w32,w48}/")
    parser.add_argument("--pairs", type=Path, default=config.PAIRS_MANIFEST)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--device", default="cpu")
    parser.add_argument("--warp-cache", type=Path, default=None)
    parser.add_argument(
        "--backgrounds",
        type=Path,
        default=None,
        help="Optional sequence-backgrounds.json manifest (auto-discovered when omitted)",
    )
    args = parser.parse_args()
    cfg = RunConfig(model="w32")
    device = torch.device(args.device)
    pairs = load_pairs(args.pairs, split=args.split)
    source = FrameSource(cfg.trainable_root)
    aligner = CamFlowAligner()
    warp_cache = WarpCache(args.warp_cache) if args.warp_cache else WarpCache()
    model32, model48 = load_eval_models(cfg, args.model_dir, device)
    metrics = evaluate_split(
        cfg,
        model32,
        model48,
        pairs,
        source,
        aligner,
        warp_cache,
        split=args.split,
        limit=args.limit or None,
        device=device,
        backgrounds=args.backgrounds,
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(metrics, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
