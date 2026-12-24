#!/usr/bin/env python3
"""Held-out v2 test evaluation & visual report for Run 9 W32 v2 vs. W32 v1.

Uses a fixed, non-cherry-picked RNG (``seed=20261217``) over all eligible
``test`` pairs (``split == "test"``, ``curr_status != "unknown"``, ``eligible``
True) to run exact IEEE FP32 evaluation across three reproducible slices:

  1. Slice A — Broad Random Sample (1,000 test pairs):
     Uniform sample without replacement scored identically to
     ``eval_w32_efficacy`` (overall, sky vs. busy, angular size buckets as % of
     1920 H width, bird vs. non-bird, per-dataset, signal-to-clutter, and
     ``limited_negative`` peak calibration).
  2. Slice B — Stratified Random Single-Frame Stills (24 annotated stills):
     Proportional draw across test stills (12 DUT-Anti-UAV, 8 UB-SOD, 4 AOD-4)
     with rendered 4x3 first-12 grid, v2-vs-v1 6-row comparison plate, and
     4x2 failure gallery.
  3. Slice C — Dataset-Balanced Random Multi-Frame Sequences (8 clips, <=60f):
     Randomly drawn multi-frame sequences (2 AOD-4 >=30f, 2 ARD-MAV >=30f,
     2 LRDD_v1 >=30f, and 2 from {DDD, MIDGARD, MMFW-UAV}), scored frame-by-frame
     for coverage, signal-to-clutter, hit continuity, and miss streaks, plus a
     1080p H.264 showcase MP4 and 4x2 sequence contact sheet.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw

from . import config
from .camflow_align import CamFlowAligner, WarpCache, warp_previous
from .config import RunConfig, load_pairs
from .datasets import FrameSource
from .eval import (
    _read_reduced_bgr,
    box_center_in_windows,
    box_covered_by_windows,
    classify_boxes_background,
    frame_windows,
    infer_frame_background,
    load_sequence_backgrounds,
    select_proposals,
    w32_predict,
)
from .eval_test_and_videos import (
    AMBER_PRED,
    BG,
    CANVAS_H,
    CANVAS_W,
    CARD_BG,
    CYAN_GT,
    DIM,
    GREEN_LOCK,
    LIGHT,
    LINE,
    CORAL_LOST,
    PROP_COLORS,
    VID_FPS,
    VID_H,
    VID_W,
    H264PipeWriter,
    _clamp_box_xyxy,
    _draw_dashed_rect,
    _font,
    _make_chapter_card,
    _overlay_heatmap,
    write_progress,
)
from .eval_w32_efficacy import (
    KS,
    SIZE_BUCKETS,
    aggregate_records,
    max_background_probability,
    min_peak_center_distance,
    size_bucket,
    target_peak_probability,
)
from .targets import combined_content_mask
from .w32_model import W32Proposal

SEED = 20261217


def sha256_prefix(path: Path, n: int = 12) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()[:n]


def load_w32_strict(path: Path, device: torch.device) -> tuple[W32Proposal, dict]:
    """Load W32Proposal in strict mode allowing dict config metadata inside ckpt."""
    model = W32Proposal()
    payload = torch.load(path, map_location="cpu", weights_only=False)
    model.load_state_dict(payload["model"], strict=True)
    model.eval().to(device)
    meta = {
        "path": str(path),
        "sha256_prefix": sha256_prefix(path),
        "step": payload.get("step"),
        "best_step": payload.get("best_step"),
        "best_metric": payload.get("best_metric"),
    }
    return model, meta


def parse_ckpt_specs(specs: list[str], require_first: bool = True) -> list[tuple[str, Path]]:
    out: list[tuple[str, Path]] = []
    for idx, item in enumerate(specs):
        if "=" not in item:
            p = Path(item)
            label = p.stem
        else:
            label, raw = item.split("=", 1)
            label, p = label.strip(), Path(raw.strip())
        if not p.is_file():
            if idx == 0 and require_first:
                raise FileNotFoundError(f"Primary checkpoint not found: {p}")
            print(f"[warn] optional checkpoint missing, skipping {label}: {p}", flush=True)
            continue
        out.append((label, p))
    if not out:
        raise ValueError("No valid checkpoints resolved")
    return out


def load_test_eligible_pairs(pairs_path: Path) -> list[dict]:
    raw = load_pairs(pairs_path, split="test")
    return [
        r
        for r in raw
        if r.get("curr_status", "annotated") != "unknown" and r.get("eligible", True)
    ]


def lookup_sequence_bg(
    seq_bgs: dict[tuple[str, str], str],
    dataset: str,
    sequence: str,
    bgr_reduced: np.ndarray,
    gt_box_bgs: list[str],
    image_shape: tuple[int, int],
    content_rect: tuple[int, int, int, int] | None,
) -> str:
    """Resolve sequence background across shot-cut suffixes (<seq>__shotNNN)."""
    base_seq = sequence.split("__shot")[0]
    cat = seq_bgs.get((dataset, sequence)) or seq_bgs.get((dataset, base_seq))
    if cat in ("sky", "busy", "no_boxes"):
        return cat
    return infer_frame_background(bgr_reduced, gt_box_bgs, image_shape=image_shape, content_rect=content_rect)


class LazyPairLoader:
    """Loads grayscale pair, applies cached CamFlow warp (or lazy CamFlow fallback), and reads GT."""

    def __init__(
        self,
        source: FrameSource,
        warp_cache: WarpCache | None,
        seq_bgs: dict[tuple[str, str], str],
        device: torch.device,
    ):
        self.source = source
        self.warp_cache = warp_cache
        self.seq_bgs = seq_bgs
        self.device = device
        self._aligner: CamFlowAligner | None = None
        self.cache_hits = 0
        self.cache_misses = 0

    def load(self, pair: dict) -> dict:
        ds, sq, prev_stem, curr_stem = pair["dataset"], pair["sequence"], pair["prev"], pair["curr"]
        prev = self.source.read_gray(ds, sq, prev_stem)
        curr = self.source.read_gray(ds, sq, curr_stem)
        if prev.shape != curr.shape:
            raise ValueError(f"Mismatched pair shapes for {ds}/{sq}: {prev.shape} vs {curr.shape}")
        prev_rect = self.source.content_rect(ds, sq, prev_stem, prev.shape)
        curr_rect = self.source.content_rect(ds, sq, curr_stem, curr.shape)
        status = pair.get("curr_status", "annotated")
        is_identity = bool(pair.get("identity") or prev_stem == curr_stem)
        if is_identity:
            aligned, valid = prev, np.ones(prev.shape, dtype=bool)
        else:
            key = WarpCache.key(ds, sq, prev_stem, curr_stem, *prev.shape)
            affine = self.warp_cache.get(key) if self.warp_cache is not None else None
            if affine is not None:
                self.cache_hits += 1
                aligned, valid = warp_previous(prev, np.asarray(affine, dtype=np.float64), content_rect=prev_rect)
            else:
                self.cache_misses += 1
                if self._aligner is None:
                    self._aligner = CamFlowAligner(device=self.device)
                res = self._aligner.align_pair(prev, curr, content_rect=prev_rect)
                aligned, valid = res.aligned, res.valid

        valid_low = combined_content_mask(
            aligned, curr, valid, stride=config.STRIDE, content_rect=curr_rect
        ).numpy()[0].astype(bool)
        valid_full = cv2.resize(
            valid_low.astype(np.uint8), None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST
        ).astype(bool)[: curr.shape[0], : curr.shape[1]]

        height, width = curr.shape
        if status == "confirmed_empty":
            boxes_xyxy, classes = [], []
        else:
            raw_boxes = self.source.read_boxes(ds, sq, curr_stem)
            boxes_xyxy = [
                [
                    (b["bbox"][0] - b["bbox"][2] / 2) * width,
                    (b["bbox"][1] - b["bbox"][3] / 2) * height,
                    (b["bbox"][0] + b["bbox"][2] / 2) * width,
                    (b["bbox"][1] + b["bbox"][3] / 2) * height,
                ]
                for b in raw_boxes
            ]
            classes = [b["class"] for b in raw_boxes]

        bgr_reduced = _read_reduced_bgr(self.source, ds, sq, curr_stem, curr)
        gt_box_bgs = (
            classify_boxes_background(
                bgr_reduced,
                boxes_xyxy,
                image_shape=curr.shape,
                content_rect=curr_rect,
                mask_boxes_xyxy=boxes_xyxy,
            )
            if boxes_xyxy
            else []
        )
        frame_bg = lookup_sequence_bg(
            self.seq_bgs, ds, sq, bgr_reduced, gt_box_bgs, curr.shape, curr_rect
        )
        return {
            "pair": pair,
            "dataset": ds,
            "sequence": sq,
            "prev": prev_stem,
            "curr_stem": curr_stem,
            "status": status,
            "is_identity": is_identity,
            "aligned": aligned,
            "curr": curr,
            "valid": valid,
            "valid_full": valid_full,
            "boxes_xyxy": boxes_xyxy,
            "classes": classes,
            "gt_box_bgs": gt_box_bgs,
            "frame_bg": frame_bg,
        }


def score_w32_loaded(model: W32Proposal, item: dict, device: torch.device, return_maps: bool = False) -> dict:
    """Run one W32 pass and produce both eval_w32_efficacy record and peak/window details."""
    curr = item["curr"]
    aligned = item["aligned"]
    valid_full = item["valid_full"]
    boxes_xyxy = item["boxes_xyxy"]
    classes = item["classes"]
    gt_box_bgs = item["gt_box_bgs"]
    status = item["status"]
    frame_bg = item["frame_bg"]
    ds = item["dataset"]

    w32 = w32_predict(model, aligned, curr, device=device)
    score_map = w32["score"]
    proposals = select_proposals(
        score_map,
        w32["class"],
        curr.shape,
        count=max(KS),
        separation=config.PROPOSAL_SEPARATION,
        valid_mask=valid_full,
    )
    valid_max_peak = float(score_map[valid_full].max()) if np.any(valid_full) else 0.0

    if status == "confirmed_empty" or not boxes_xyxy:
        rec = {
            "empty": status == "confirmed_empty",
            "limited_negative": status == "limited_negative" or (not boxes_xyxy and status != "confirmed_empty"),
            "frame_bg": frame_bg,
            "dataset": ds,
            "max_peak": valid_max_peak,
            "n_proposals_top3": min(3, len(proposals)),
            "boxes": [],
        }
        top3_props = proposals[:3]
        top3_wins = frame_windows(curr.shape, top3_props, crop=512)
    else:
        p_max_bg = max_background_probability(score_map, boxes_xyxy, valid_full, exclude_radius_px=64)
        wins_512 = frame_windows(curr.shape, proposals, crop=512)
        wins_324 = frame_windows(curr.shape, proposals, crop=324)
        top3_props = proposals[:3]
        top3_wins = wins_512[:3]
        prop_hits_512 = sum(1 for w in top3_wins if any(box_center_in_windows(b, [w]) for b in boxes_xyxy))
        prop_hits_324 = sum(1 for w in wins_324[:3] if any(box_center_in_windows(b, [w]) for b in boxes_xyxy))

        box_records = []
        for b_xyxy, cls_name, box_bg in zip(boxes_xyxy, classes, gt_box_bgs):
            p_tgt = target_peak_probability(score_map, b_xyxy, valid_full, pad_px=8)
            top3_dist = min_peak_center_distance(b_xyxy, top3_props)
            box_w_px = max(b_xyxy[2] - b_xyxy[0], b_xyxy[3] - b_xyxy[1])
            box_records.append(
                {
                    "bg": box_bg,
                    "cls": cls_name,
                    "size_bucket": size_bucket(b_xyxy),
                    "max_dim_pct_horizW": round(100.0 * box_w_px / CANVAS_W, 3),
                    "p_target": p_tgt,
                    "p_max_bg": p_max_bg,
                    "top3_dist_px": top3_dist if math.isfinite(top3_dist) else None,
                    "c512": {str(k): box_center_in_windows(b_xyxy, wins_512[:k]) for k in KS},
                    "w512": {str(k): box_covered_by_windows(b_xyxy, wins_512[:k]) for k in KS},
                    "c324": {str(k): box_center_in_windows(b_xyxy, wins_324[:k]) for k in KS},
                    "w324": {str(k): box_covered_by_windows(b_xyxy, wins_324[:k]) for k in KS},
                }
            )
        rec = {
            "empty": False,
            "limited_negative": False,
            "frame_bg": frame_bg,
            "dataset": ds,
            "p_max_bg": p_max_bg,
            "max_peak": valid_max_peak,
            "n_top3_props": len(top3_wins),
            "prop_hits_512": prop_hits_512,
            "prop_hits_324": prop_hits_324,
            "boxes": box_records,
        }

    out = {
        "record": rec,
        "top3_props": [
            {"score": float(p["score"]), "peak_xy": [int(p["peak_xy"][0]), int(p["peak_xy"][1])]}
            for p in top3_props
        ],
        "top3_wins": [list(w) for w in top3_wins],
    }
    if return_maps:
        out["score_map"] = score_map
    return out


def summarize_limited_negatives(records: list[dict]) -> dict:
    peaks = [r["max_peak"] for r in records if r.get("limited_negative")]
    if not peaks:
        return {"frames": 0}
    return {
        "frames": len(peaks),
        "max_peak_p50": float(np.percentile(peaks, 50)),
        "max_peak_p90": float(np.percentile(peaks, 90)),
        "max_peak_p99": float(np.percentile(peaks, 99)),
        "max_peak_max": float(max(peaks)),
        "frac_ge_0.10": sum(p >= 0.10 for p in peaks) / len(peaks),
        "frac_ge_0.35": sum(p >= 0.35 for p in peaks) / len(peaks),
        "frac_ge_0.50": sum(p >= 0.50 for p in peaks) / len(peaks),
    }


def compact_frame_entry(item: dict, eval_out: dict) -> dict:
    rec = eval_out["record"]
    boxes = rec["boxes"]
    return {
        "dataset": item["dataset"],
        "sequence": item["sequence"],
        "curr": item["curr_stem"],
        "prev": item["prev"],
        "status": item["status"],
        "frame_bg": item["frame_bg"],
        "gt_count": len(boxes),
        "boxes_xyxy": [[round(v, 1) for v in b] for b in item["boxes_xyxy"]],
        "classes": item["classes"],
        "box_bgs": item["gt_box_bgs"],
        "max_dim_pct_horizW": max((b["max_dim_pct_horizW"] for b in boxes), default=None),
        "min_p_target": min((b["p_target"] for b in boxes), default=None),
        "p_target_first": boxes[0]["p_target"] if boxes else None,
        "p_max_bg": rec.get("p_max_bg", rec.get("max_peak")),
        "top1_512": all(b["c512"]["1"] for b in boxes) if boxes else None,
        "top3_512": all(b["c512"]["3"] for b in boxes) if boxes else None,
        "top3_any_512": any(b["c512"]["3"] for b in boxes) if boxes else None,
        "top3_whole_512": all(b["w512"]["3"] for b in boxes) if boxes else None,
        "top3_324": all(b["c324"]["3"] for b in boxes) if boxes else None,
        "min_dist_px": min((b["top3_dist_px"] for b in boxes if b["top3_dist_px"] is not None), default=None),
        "top3_props": eval_out["top3_props"],
        "top3_wins": eval_out["top3_wins"],
    }


def _draw_still_tile(
    item: dict,
    score_map: np.ndarray,
    props: list[dict],
    wins: list[tuple[int, int, int, int]],
    tile_w: int,
    tile_h: int,
    header_line1: str,
    header_line2: str,
    badge_text: str,
    badge_color: str,
) -> np.ndarray:
    """Render one crisp card containing header bar, heatmap+windows, and zoomed target inset."""
    header_h = 54
    img_h = tile_h - header_h
    canvas = Image.new("RGB", (tile_w, tile_h), CARD_BG)
    dc = ImageDraw.Draw(canvas)

    # Heatmap image scaled cleanly into bottom panel
    panel = _overlay_heatmap(item["curr"], score_map, (tile_w, img_h))
    dp = ImageDraw.Draw(panel)
    sx, sy = tile_w / float(CANVAS_W), img_h / float(CANVAS_H)

    for r_idx, w in enumerate(wins[:3]):
        col = PROP_COLORS[r_idx % len(PROP_COLORS)]
        rect = _clamp_box_xyxy(w[0] * sx, w[1] * sy, w[2] * sx, w[3] * sy, tile_w, img_h)
        if rect is not None:
            dp.rectangle(rect, outline=col, width=2)
    for r_idx, p in enumerate(props[:3]):
        col = PROP_COLORS[r_idx % len(PROP_COLORS)]
        px = int(round(p["peak_xy"][0] * sx))
        py = int(round(p["peak_xy"][1] * sy))
        dp.ellipse((px - 4, py - 4, px + 4, py + 4), fill=col, outline=BG, width=1)
        dp.text((px + 6, max(2, py - 8)), f"#{r_idx + 1}:{p['score']:.2f}", font=_font(12, True), fill=col)

    for bx in item["boxes_xyxy"]:
        rect = _clamp_box_xyxy(bx[0] * sx, bx[1] * sy, bx[2] * sx, bx[3] * sy, tile_w, img_h)
        if rect is not None:
            # Draw slightly padded outer halo + cyan box for tiny target visibility
            dp.rectangle(rect, outline=CYAN_GT, width=2)

    # Target Zoom Inset in bottom-right corner
    if item["boxes_xyxy"]:
        ref = item["boxes_xyxy"][0]
        rcx, rcy = 0.5 * (ref[0] + ref[2]), 0.5 * (ref[1] + ref[3])
        bdim = max(ref[2] - ref[0], ref[3] - ref[1])
        zw = min(480, max(128, int(round(4.0 * bdim))))
        zx0 = max(0, min(CANVAS_W - zw, int(round(rcx - zw * 0.5))))
        zy0 = max(0, min(CANVAS_H - zw, int(round(rcy - zw * 0.5))))
        inset_sz = min(132, max(96, img_h // 3))
        crop_im = cv2.resize(
            item["curr"][zy0 : zy0 + zw, zx0 : zx0 + zw],
            (inset_sz, inset_sz),
            interpolation=cv2.INTER_NEAREST if zw <= 192 else cv2.INTER_LINEAR,
        )
        inset = Image.fromarray(crop_im).convert("RGB")
        di = ImageDraw.Draw(inset)
        isx, isy = inset_sz / float(zw), inset_sz / float(zw)
        for bx in item["boxes_xyxy"]:
            if bx[2] > zx0 and bx[0] < zx0 + zw and bx[3] > zy0 and bx[1] < zy0 + zw:
                zrect = _clamp_box_xyxy(
                    (bx[0] - zx0) * isx, (bx[1] - zy0) * isy, (bx[2] - zx0) * isx, (bx[3] - zy0) * isy, inset_sz, inset_sz
                )
                if zrect is not None:
                    di.rectangle(zrect, outline=CYAN_GT, width=2)
        for r_idx, p in enumerate(props[:3]):
            px, py = p["peak_xy"]
            if zx0 <= px <= zx0 + zw and zy0 <= py <= zy0 + zw:
                ix, iy = int(round((px - zx0) * isx)), int(round((py - zy0) * isy))
                di.ellipse((ix - 4, iy - 4, ix + 4, iy + 4), fill=PROP_COLORS[r_idx], outline=BG, width=1)
        ix0 = tile_w - inset_sz - 8
        iy0 = img_h - inset_sz - 8
        panel.paste(inset, (ix0, iy0))
        dp.rectangle((ix0, iy0, ix0 + inset_sz, iy0 + inset_sz), outline=CYAN_GT, width=2)
        dp.text((ix0 + 4, iy0 + 3), f"Zoom {zw}px", font=_font(12, True), fill=CYAN_GT)

    canvas.paste(panel, (0, header_h))
    dc.rectangle((0, 0, tile_w - 1, tile_h - 1), outline=LINE, width=1)
    dc.text((10, 7), header_line1, font=_font(15, True), fill=LIGHT)
    dc.text((10, 29), header_line2, font=_font(13, False), fill=DIM)
    # Badge on top-right
    bw = min(130, max(78, len(badge_text) * 9 + 16))
    dc.rounded_rectangle((tile_w - bw - 8, 9, tile_w - 8, 37), radius=6, fill=BG, outline=badge_color, width=2)
    dc.text((tile_w - 8 - bw // 2, 23), badge_text, font=_font(13, True), fill=badge_color, anchor="mm")
    return np.asarray(canvas, dtype=np.uint8)


def save_grid(tiles: list[np.ndarray], cols: int, rows: int, out_path: Path, title: str, subtitle: str) -> None:
    if not tiles:
        return
    tw, th = tiles[0].shape[1], tiles[0].shape[0]
    gap = 12
    top_h = 76
    W = cols * tw + (cols + 1) * gap
    H = top_h + rows * th + (rows + 1) * gap
    sheet = Image.new("RGB", (W, H), BG)
    draw = ImageDraw.Draw(sheet)
    draw.text((gap, 14), title, font=_font(24, True), fill=LIGHT)
    draw.text((gap, 44), subtitle, font=_font(15, False), fill=DIM)
    for idx, tile in enumerate(tiles[: cols * rows]):
        r, c = divmod(idx, cols)
        x = gap + c * (tw + gap)
        y = top_h + gap + r * (th + gap)
        sheet.paste(Image.fromarray(tile), (x, y))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, quality=92)


def sample_random_stills_24(test_pairs: list[dict], rng: random.Random) -> tuple[list[dict], list[dict]]:
    """Proportional stratified random draw of 24 test stills: 12 DUT-Anti-UAV, 8 UB-SOD, 4 AOD-4."""
    by_seq = defaultdict(list)
    for p in test_pairs:
        by_seq[(p["dataset"], p["sequence"])].append(p)
    stills_by_ds: dict[str, list[dict]] = defaultdict(list)
    for (ds, _sq), ps in by_seq.items():
        if len(ps) == 1 and ps[0].get("curr_status") == "annotated":
            stills_by_ds[ds].append(ps[0])
    targets = [("DUT-Anti-UAV", 12), ("UB-SOD", 8), ("AOD-4", 4)]
    first12_buckets: list[list[dict]] = []
    second12_buckets: list[list[dict]] = []
    all_24: list[dict] = []
    for ds, n in targets:
        pool = sorted(stills_by_ds[ds], key=lambda x: (x["sequence"], x["curr"]))
        chosen = rng.sample(pool, min(n, len(pool)))
        half = n // 2
        first12_buckets.extend(chosen[:half])
        second12_buckets.extend(chosen[half:])
    rng.shuffle(first12_buckets)
    rng.shuffle(second12_buckets)
    all_24 = first12_buckets + second12_buckets
    return all_24, first12_buckets


def sample_random_sequences_8(
    test_pairs: list[dict],
    source: FrameSource,
    rng: random.Random,
    clip_len: int = 60,
) -> list[dict]:
    """Dataset-balanced random draw of 8 multi-frame test sequences + random <=60f GT windows."""
    by_seq: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in test_pairs:
        by_seq[(p["dataset"], p["sequence"])].append(p)

    multi_by_ds: dict[str, list[tuple[str, str]]] = defaultdict(list)
    for (ds, sq), ps in by_seq.items():
        if len(ps) >= 30:
            multi_by_ds[ds].append((ds, sq))

    drawn: list[tuple[str, str]] = []
    for ds in ("AOD-4", "ARD-MAV", "LRDD_v1"):
        pool = sorted(multi_by_ds[ds])
        drawn.extend(rng.sample(pool, min(2, len(pool))))

    other_pool = sorted(
        multi_by_ds["DroneDetectionData-training"] + multi_by_ds["MIDGARD"] + multi_by_ds["MMFW-UAV"]
    )
    drawn.extend(rng.sample(other_pool, min(2, len(other_pool))))

    selected = []
    for ds, sq in drawn:
        seq_ps = by_seq[(ds, sq)]
        n_total = len(seq_ps)
        wlen = min(clip_len, n_total)
        # Check which frames have >=1 GT box so the random <=60f window contains targets
        gt_flags = []
        for p in seq_ps:
            if p.get("curr_status") == "confirmed_empty":
                gt_flags.append(False)
            else:
                gt_flags.append(len(source.read_boxes(ds, sq, p["curr"])) > 0)
        valid_starts = [
            s for s in range(0, n_total - wlen + 1) if any(gt_flags[s : s + wlen])
        ]
        if not valid_starts:
            valid_starts = [0]
        start = rng.choice(valid_starts)
        selected.append(
            {
                "dataset": ds,
                "sequence": sq,
                "total_frames": n_total,
                "window": [start, start + wlen],
                "pairs": seq_ps[start : start + wlen],
            }
        )
    return selected


def _draw_sparkline(
    draw: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    pts_tgt: list[float | None],
    pts_bg: list[float],
    cur_idx: int,
    title: str,
) -> None:
    draw.rectangle((x0, y0, x0 + w, y0 + h), fill=CARD_BG, outline=LINE, width=1)
    draw.text((x0 + 10, y0 + 8), title, font=_font(15, True), fill=LIGHT)
    pl, pr, pt, pb = x0 + 42, x0 + w - 14, y0 + 34, y0 + h - 22
    pw, ph = max(10, pr - pl), max(10, pb - pt)
    for tick in (0.0, 0.5, 1.0):
        yy = int(round(pb - tick * ph))
        draw.line((pl, yy, pr, yy), fill=LINE, width=1)
        draw.text((x0 + 6, yy - 7), f"{tick:.1f}", font=_font(12, False), fill=DIM)
    n = max(1, len(pts_bg) - 1)
    bg_xy = [(int(round(pl + (i / n) * pw)), int(round(pb - np.clip(v, 0.0, 1.0) * ph))) for i, v in enumerate(pts_bg)]
    if len(bg_xy) >= 2:
        draw.line(bg_xy, fill=AMBER_PRED, width=2)
    seg: list[tuple[int, int]] = []
    for i, v in enumerate(pts_tgt):
        if v is None:
            if len(seg) >= 2:
                draw.line(seg, fill=GREEN_LOCK, width=2)
            seg = []
        else:
            seg.append((int(round(pl + (i / n) * pw)), int(round(pb - np.clip(v, 0.0, 1.0) * ph))))
    if len(seg) >= 2:
        draw.line(seg, fill=GREEN_LOCK, width=2)
    cx = int(round(pl + (cur_idx / n) * pw))
    draw.line((cx, pt, cx, pb), fill=CYAN_GT, width=1)


def render_sequence_dashboard_frame(
    ds: str,
    sq: str,
    f_idx: int,
    n_win: int,
    win_start: int,
    total_seq_len: int,
    bg_cat: str,
    item: dict,
    out_primary: dict,
    out_compare: dict | None,
    primary_label: str,
    compare_label: str | None,
    tgt_hist: list[float | None],
    bg_hist: list[float],
) -> np.ndarray:
    """Compose a 1920x1080 4-panel sequence frame comparing v2 best against v1/latest."""
    c = Image.new("RGB", (VID_W, VID_H), BG)
    d = ImageDraw.Draw(c)
    rec_p = out_primary["record"]
    boxes = rec_p["boxes"]
    hit_flag = all(b["c512"]["3"] for b in boxes) if boxes else None
    cat_col = CYAN_GT if bg_cat == "SKY" else AMBER_PRED
    status_txt = "EMPTY/NEG" if hit_flag is None else ("TOP-3 HIT" if hit_flag else "TOP-3 MISS")
    status_col = DIM if hit_flag is None else (GREEN_LOCK if hit_flag else CORAL_LOST)

    d.text((32, 16), f"W32 v2 Random Test Sequence: {ds} / {sq}", font=_font(26, True), fill=LIGHT)
    p_t = boxes[0]["p_target"] if boxes else 0.0
    p_b = rec_p.get("p_max_bg", rec_p.get("max_peak", 0.0))
    d.text(
        (32, 50),
        f"Clip Frame {f_idx + 1}/{n_win} (Seq #{win_start + f_idx + 1}/{total_seq_len})  ·  p_target={p_t:.3f} vs p_max_bg={p_b:.3f}",
        font=_font(18, False),
        fill=DIM,
    )
    d.text((1888, 20), f"{bg_cat}  ·  {status_txt}", font=_font(24, True), fill=status_col, anchor="rt")

    PW, PH = 696, 440
    CW3 = 416
    x_l, x_r, x_c3 = 32, 752, 1472
    y_t, y_b = 108, 584

    # Top-Left: Aligned CamFlow + GT
    a_rs = cv2.resize(item["aligned"], (PW, PH), interpolation=cv2.INTER_AREA)
    c_rs = cv2.resize(item["curr"], (PW, PH), interpolation=cv2.INTER_AREA)
    v_rs = cv2.resize(item["valid"].astype(np.uint8), (PW, PH), interpolation=cv2.INTER_NEAREST) > 0
    ov = np.stack([a_rs, c_rs, c_rs], axis=2)
    ov[~v_rs] = (46, 54, 62)
    p_tl = Image.fromarray(ov)
    dtl = ImageDraw.Draw(p_tl)
    sx, sy = PW / float(CANVAS_W), PH / float(CANVAS_H)
    for bx in item["boxes_xyxy"]:
        rect = _clamp_box_xyxy(bx[0] * sx, bx[1] * sy, bx[2] * sx, bx[3] * sy, PW, PH)
        if rect is not None:
            dtl.rectangle(rect, outline=CYAN_GT, width=2)
    d.text((x_l, y_t - 24), "1. CamFlow Aligned Pair + Cyan GT", font=_font(17, True), fill=LIGHT)
    c.paste(p_tl, (x_l, y_t))
    d.rectangle((x_l, y_t, x_l + PW, y_t + PH), outline=LINE, width=1)

    def draw_heat_panel(out_dict: dict) -> Image.Image:
        hm = _overlay_heatmap(item["curr"], out_dict["score_map"], (PW, PH))
        dh = ImageDraw.Draw(hm)
        for r_idx, w in enumerate(out_dict["top3_wins"]):
            rect = _clamp_box_xyxy(w[0] * sx, w[1] * sy, w[2] * sx, w[3] * sy, PW, PH)
            if rect is not None:
                dh.rectangle(rect, outline=PROP_COLORS[r_idx], width=2)
        for r_idx, p in enumerate(out_dict["top3_props"]):
            px, py = int(round(p["peak_xy"][0] * sx)), int(round(p["peak_xy"][1] * sy))
            dh.ellipse((px - 4, py - 4, px + 4, py + 4), fill=PROP_COLORS[r_idx], outline=BG, width=1)
        for bx in item["boxes_xyxy"]:
            rect = _clamp_box_xyxy(bx[0] * sx, bx[1] * sy, bx[2] * sx, bx[3] * sy, PW, PH)
            if rect is not None:
                dh.rectangle(rect, outline=CYAN_GT, width=2)
        return hm

    # Top-Center: Primary W32 v2 Best
    p_tr = draw_heat_panel(out_primary)
    d.text(
        (x_r, y_t - 24),
        f"2. {primary_label} Heatmap + Top-3 512x512 (26.7% horizW)",
        font=_font(17, True),
        fill=cat_col,
    )
    c.paste(p_tr, (x_r, y_t))
    d.rectangle((x_r, y_t, x_r + PW, y_t + PH), outline=LINE, width=1)

    # Top-Right (Col 3): Primary GT Zoom (square aspect preserved)
    if item["boxes_xyxy"]:
        ref = item["boxes_xyxy"][0]
        rcx, rcy = 0.5 * (ref[0] + ref[2]), 0.5 * (ref[1] + ref[3])
        zw = min(640, max(160, int(round(4.0 * max(ref[2] - ref[0], ref[3] - ref[1])))))
    else:
        rcx, rcy, zw = CANVAS_W * 0.5, CANVAS_H * 0.5, 320
    zx0 = max(0, min(CANVAS_W - zw, int(round(rcx - zw * 0.5))))
    zy0 = max(0, min(CANVAS_H - zw, int(round(rcy - zw * 0.5))))
    z_im = Image.fromarray(
        cv2.resize(
            item["curr"][zy0 : zy0 + zw, zx0 : zx0 + zw],
            (CW3, CW3),
            interpolation=cv2.INTER_NEAREST if zw <= 220 else cv2.INTER_LINEAR,
        )
    ).convert("RGB")
    dz = ImageDraw.Draw(z_im)
    zsx = CW3 / float(zw)
    for bx in item["boxes_xyxy"]:
        if bx[2] > zx0 and bx[0] < zx0 + zw and bx[3] > zy0 and bx[1] < zy0 + zw:
            zr = _clamp_box_xyxy(
                (bx[0] - zx0) * zsx, (bx[1] - zy0) * zsx, (bx[2] - zx0) * zsx, (bx[3] - zy0) * zsx, CW3, CW3
            )
            if zr is not None:
                dz.rectangle(zr, outline=CYAN_GT, width=2)
    for r_idx, p in enumerate(out_primary["top3_props"]):
        px, py = p["peak_xy"]
        if zx0 <= px <= zx0 + zw and zy0 <= py <= zy0 + zw:
            ix, iy = int(round((px - zx0) * zsx)), int(round((py - zy0) * zsx))
            dz.ellipse((ix - 5, iy - 5, ix + 5, iy + 5), fill=PROP_COLORS[r_idx], outline=BG, width=1)
    d.text((x_c3, y_t - 24), f"3. Primary GT Zoom ({zw}x{zw} px)", font=_font(17, True), fill=LIGHT)
    c.paste(z_im, (x_c3, y_t))
    d.rectangle((x_c3, y_t, x_c3 + CW3, y_t + CW3), outline=CYAN_GT, width=1)

    # Bottom-Left: Compare model
    if out_compare is not None:
        p_bl = draw_heat_panel(out_compare)
        comp_boxes = out_compare["record"]["boxes"]
        comp_p = comp_boxes[0]["p_target"] if comp_boxes else 0.0
        comp_bg = out_compare["record"].get("p_max_bg", out_compare["record"].get("max_peak", 0.0))
        d.text(
            (x_l, y_b - 24),
            f"4. {compare_label} (p_tgt={comp_p:.3f}, bg={comp_bg:.3f})",
            font=_font(17, True),
            fill=LIGHT,
        )
    else:
        p_bl = Image.new("RGB", (PW, PH), CARD_BG)
        d.text((x_l, y_b - 24), "4. Comparison N/A", font=_font(17, True), fill=DIM)
    c.paste(p_bl, (x_l, y_b))
    d.rectangle((x_l, y_b, x_l + PW, y_b + PH), outline=LINE, width=1)

    # Bottom-Center: Live Timeline Sparkline
    d.text((x_r, y_b - 24), f"5. {primary_label} Signal vs Clutter Timeline", font=_font(17, True), fill=LIGHT)
    _draw_sparkline(
        d,
        x_r,
        y_b,
        PW,
        PH,
        tgt_hist,
        bg_hist,
        f_idx,
        f"{primary_label}: p_target (green) vs p_max_bg (amber)",
    )

    # Bottom-Right (Col 3): Info box
    d.text((x_c3, y_b - 24), "6. Frame Readout", font=_font(17, True), fill=LIGHT)
    d.rectangle((x_c3, y_b, x_c3 + CW3, y_b + PH), fill=CARD_BG, outline=LINE, width=1)
    cmp_txt = "Comparison: N/A"
    if out_compare is not None:
        cb = out_compare["record"]["boxes"]
        chit = "HIT" if (cb and all(b["c512"]["3"] for b in cb)) else ("MISS" if cb else "NEG")
        cmp_txt = f"{compare_label}: {chit} (p={cb[0]['p_target']:.3f})" if cb else f"{compare_label}: {chit}"
    info_lines = [
        (f"Dataset: {ds}", DIM, False),
        (f"BG Type: {bg_cat}", cat_col, True),
        (f"GT boxes in frame: {len(boxes)}", DIM, False),
        (
            f"Max GT dim: {boxes[0]['max_dim_pct_horizW']:.2f}% horizW" if boxes else "No GT in frame",
            LIGHT,
            False,
        ),
        (
            f"{primary_label} #1 peak: {out_primary['top3_props'][0]['score']:.3f}" if out_primary["top3_props"] else "No peaks",
            GREEN_LOCK,
            False,
        ),
        (f"{primary_label} p_tgt: {p_t:.3f}", GREEN_LOCK, False),
        (f"{primary_label} p_max_bg: {p_b:.3f}", AMBER_PRED, False),
        (cmp_txt, LIGHT, False),
    ]
    iy = y_b + 20
    for txt, col, bold in info_lines:
        d.text((x_c3 + 16, iy), txt, font=_font(17 if bold else 15, bold), fill=col)
        iy += 42
    d.text(
        (32, 1044),
        "Cyan = GT  |  Green/Amber/Mauve = Top-3 W32 512x512 proposals (26.67% horizW x 42.11% vertH)",
        font=_font(16, False),
        fill=DIM,
    )
    return np.asarray(c, dtype=np.uint8)


def evaluate_all(args: argparse.Namespace) -> None:
    started = time.monotonic()
    args.out.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    specs = parse_ckpt_specs(args.checkpoints)
    models: dict[str, W32Proposal] = {}
    ckpt_metas: dict[str, dict] = {}
    for label, cpath in specs:
        models[label], ckpt_metas[label] = load_w32_strict(cpath, device)
    primary_label = specs[0][0]
    latest_label = specs[1][0] if len(specs) > 1 else None
    v1_label = specs[2][0] if len(specs) > 2 else None

    test_pairs = load_test_eligible_pairs(args.pairs)
    source = FrameSource(args.trainable, manifest_jsonl=args.manifest if args.manifest.is_file() else None)
    warp_cache = WarpCache(args.warp_cache, read_only=True) if args.warp_cache.is_file() else None
    seq_bgs = load_sequence_backgrounds(args.backgrounds)
    loader = LazyPairLoader(source, warp_cache, seq_bgs, device)
    progress_path = args.out / "progress.json"

    by_seq_all = defaultdict(list)
    for p in test_pairs:
        by_seq_all[(p["dataset"], p["sequence"])].append(p)
    split_counts = {
        "eligible_pairs": len(test_pairs),
        "annotated": sum(1 for p in test_pairs if p.get("curr_status", "annotated") == "annotated"),
        "limited_negative": sum(1 for p in test_pairs if p.get("curr_status") == "limited_negative"),
        "unique_sequences": len(by_seq_all),
        "multi_frame_sequences": sum(1 for v in by_seq_all.values() if len(v) > 1),
        "still_sequences": sum(1 for v in by_seq_all.values() if len(v) == 1),
    }

    rng = random.Random(SEED)

    # ---------------- Slice A: Broad Random 1,000-pair Test Sample ----------------
    slice_a_n = min(args.slice_a_limit, len(test_pairs))
    slice_a_pairs = rng.sample(test_pairs, slice_a_n)
    slice_a_records: dict[str, list[dict]] = {lbl: [] for lbl in models}
    slice_a_frames: dict[str, list[dict]] = {lbl: [] for lbl in models}

    for idx, pair in enumerate(slice_a_pairs, start=1):
        item = loader.load(pair)
        for lbl, model in models.items():
            out = score_w32_loaded(model, item, device, return_maps=False)
            slice_a_records[lbl].append(out["record"])
            slice_a_frames[lbl].append(compact_frame_entry(item, out))
        if idx % 50 == 0 or idx == slice_a_n:
            write_progress(
                progress_path,
                {"stage": "slice_a", "completed": idx, "total": slice_a_n, "elapsed_s": round(time.monotonic() - started, 1)},
            )
            print(f"[Slice A] {idx}/{slice_a_n} pairs ({time.monotonic() - started:.1f}s)", flush=True)

    # Identify misses & largest v2 vs v1 differences cleanly
    prim_frames = slice_a_frames[primary_label]
    cmp_lbl = v1_label or latest_label
    misses_a = [
        (i, f)
        for i, f in enumerate(prim_frames)
        if f["gt_count"] > 0 and f["top3_512"] is False
    ]
    misses_a.sort(key=lambda x: (x[1]["min_p_target"] if x[1]["min_p_target"] is not None else 1.0))

    # ---------------- Slice B: Stratified Random 24 Stills ----------------
    stills_24, _ = sample_random_stills_24(test_pairs, rng)
    slice_b_records: dict[str, list[dict]] = {lbl: [] for lbl in models}
    slice_b_frames: dict[str, list[dict]] = {lbl: [] for lbl in models}
    tiles_12: list[np.ndarray] = []

    for idx, pair in enumerate(stills_24):
        item = loader.load(pair)
        for lbl, model in models.items():
            need_map = (idx < 12 and lbl == primary_label)
            out = score_w32_loaded(model, item, device, return_maps=need_map)
            slice_b_records[lbl].append(out["record"])
            entry = compact_frame_entry(item, out)
            slice_b_frames[lbl].append(entry)
            if idx < 12 and lbl == primary_label:
                dim_pct = entry["max_dim_pct_horizW"] or 0.0
                pt = entry["min_p_target"] or 0.0
                pb = entry["p_max_bg"] or 0.0
                dist_pct = (100.0 * entry["min_dist_px"] / CANVAS_W) if entry["min_dist_px"] is not None else 99.9
                hit = bool(entry["top3_512"])
                tiles_12.append(
                    _draw_still_tile(
                        item,
                        out["score_map"],
                        out["top3_props"],
                        out["top3_wins"],
                        640,
                        450,
                        f"#{idx + 1} {item['dataset']}  ({item['frame_bg'].upper()})  dim={dim_pct:.2f}%W",
                        f"p_tgt={pt:.3f} vs bg={pb:.3f} | dist={dist_pct:.2f}%W | #1={out['top3_props'][0]['score']:.2f}" if out["top3_props"] else f"p_tgt={pt:.3f}",
                        "HIT @3" if hit else "MISS @3",
                        GREEN_LOCK if hit else CORAL_LOST,
                    )
                )

    save_grid(
        tiles_12,
        3,
        4,
        args.out / "w32_v2_random_stills_grid_12.png",
        f"W32 v2 ({primary_label}) on First 12 Unmodified Random Held-Out Test Stills",
        f"Seed={SEED} | Stratified draw (6 DUT-Anti-UAV, 4 UB-SOD, 2 AOD-4) | Cyan=GT, Green/Amber/Mauve=Top-3 512x512 (26.67% horizW)",
    )

    # Render Failure Gallery (up to 8 misses sorted by lowest p_target across Slice A + Slice B)
    fail_pool = [dict(f, _pair=slice_a_pairs[i]) for i, f in misses_a]
    for j, f in enumerate(slice_b_frames[primary_label]):
        if f["gt_count"] > 0 and f["top3_512"] is False:
            fail_pool.append(dict(f, _pair=stills_24[j]))
    # Deduplicate by (dataset, sequence, curr)
    seen_fail = set()
    fail_unique = []
    for f in sorted(fail_pool, key=lambda x: x["min_p_target"] if x["min_p_target"] is not None else 1.0):
        fk = (f["dataset"], f["sequence"], f["curr"])
        if fk not in seen_fail:
            seen_fail.add(fk)
            fail_unique.append(f)
    fail_tiles = []
    for f_idx, f in enumerate(fail_unique[:8]):
        item = loader.load(f["_pair"])
        out = score_w32_loaded(models[primary_label], item, device, return_maps=True)
        pt = f["min_p_target"] or 0.0
        pb = f["p_max_bg"] or 0.0
        dim_pct = f["max_dim_pct_horizW"] or 0.0
        dist_pct = (100.0 * f["min_dist_px"] / CANVAS_W) if f["min_dist_px"] is not None else 99.9
        fail_tiles.append(
            _draw_still_tile(
                item,
                out["score_map"],
                out["top3_props"],
                out["top3_wins"],
                940,
                500,
                f"Miss #{f_idx + 1}: {f['dataset']} / {f['sequence']} ({f['frame_bg'].upper()})",
                f"dim={dim_pct:.2f}%W | p_tgt={pt:.4f} vs p_max_bg={pb:.3f} | nearest peak={dist_pct:.2f}%W",
                "TOP-3 MISS",
                CORAL_LOST,
            )
        )
    save_grid(
        fail_tiles,
        2,
        4,
        args.out / "w32_v2_random_failure_gallery.png",
        f"W32 v2 ({primary_label}) Top-3 @512 Failure Gallery from Random Test Sample (Seed={SEED})",
        f"{len(misses_a)} total GT frames missed in 1,000 random pairs ({sum(f['gt_count']>0 for f in prim_frames)} annotated GT frames); sorted by lowest p_target",
    )

    # Render 6-row x N-col Model Comparison Plate (v1 vs v2_best vs v2_latest)
    plate_candidates = []
    seen_plate = set()
    annotated_pool = [(slice_a_pairs[i], prim_frames[i], (slice_a_frames[cmp_lbl][i] if cmp_lbl else None)) for i in range(slice_a_n)]
    annotated_pool += [(stills_24[i], slice_b_frames[primary_label][i], (slice_b_frames[cmp_lbl][i] if cmp_lbl else None)) for i in range(len(stills_24))]
    annotated_pool = [t for t in annotated_pool if t[1]["gt_count"] > 0]

    def add_plate_row(tag: str, tpl: tuple) -> None:
        key = (tpl[0]["dataset"], tpl[0]["sequence"], tpl[0]["curr"])
        if key not in seen_plate:
            seen_plate.add(key)
            plate_candidates.append((tag, tpl[0]))

    if cmp_lbl:
        v2_wins = sorted(
            [t for t in annotated_pool if t[1]["top3_512"] and not t[2]["top3_512"]],
            key=lambda t: -(t[1]["min_p_target"] or 0.0),
        )
        if len(v2_wins) < 2:
            v2_wins = sorted(
                annotated_pool,
                key=lambda t: -(((t[1]["min_p_target"] or 0.0) - (t[1]["p_max_bg"] or 0.0)) - ((t[2]["min_p_target"] or 0.0) - (t[2]["p_max_bg"] or 0.0))),
            )
        for idx_w, t in enumerate(v2_wins[:2]):
            add_plate_row(f"v2 Gain #{idx_w + 1}", t)

        v1_wins = sorted(
            [t for t in annotated_pool if (not t[1]["top3_512"]) and t[2]["top3_512"]],
            key=lambda t: (t[1]["min_p_target"] or 1.0),
        )
        if len(v1_wins) < 2:
            v1_wins = sorted(
                [t for t in annotated_pool if (t[0]["dataset"], t[0]["sequence"], t[0]["curr"]) not in seen_plate],
                key=lambda t: ((t[1]["min_p_target"] or 0.0) - (t[2]["min_p_target"] or 0.0)),
            )
        for idx_r, t in enumerate(v1_wins[:2]):
            add_plate_row(f"v2 Regression/Miss #{idx_r + 1}", t)

    busy_tiny_hits = sorted(
        [
            t
            for t in annotated_pool
            if (t[0]["dataset"], t[0]["sequence"], t[0]["curr"]) not in seen_plate
            and t[1]["top3_512"]
            and (t[1]["frame_bg"] == "busy" or (t[1]["max_dim_pct_horizW"] or 99) < 1.67)
        ],
        key=lambda t: (t[1]["max_dim_pct_horizW"] or 99.0, t[0]["curr"]),
    )
    if busy_tiny_hits:
        add_plate_row("Busy/Tiny Hit (median)", busy_tiny_hits[len(busy_tiny_hits) // 2])
        if len(busy_tiny_hits) > 2:
            add_plate_row("Busy/Tiny Hit (hard)", busy_tiny_hits[min(1, len(busy_tiny_hits) - 1)])

    col_order = [lbl for lbl in (v1_label, primary_label, latest_label) if lbl is not None]
    plate_tiles = []
    for row_tag, pair in plate_candidates[:6]:
        item = loader.load(pair)
        for lbl in col_order:
            out = score_w32_loaded(models[lbl], item, device, return_maps=True)
            entry = compact_frame_entry(item, out)
            hit = bool(entry["top3_512"])
            pt = entry["min_p_target"] or 0.0
            pb = entry["p_max_bg"] or 0.0
            plate_tiles.append(
                _draw_still_tile(
                    item,
                    out["score_map"],
                    out["top3_props"],
                    out["top3_wins"],
                    620,
                    410,
                    f"{row_tag} · {lbl}",
                    f"{item['dataset']} ({item['frame_bg']}) dim={entry['max_dim_pct_horizW'] or 0:.2f}%W | p_tgt={pt:.3f} bg={pb:.3f}",
                    "HIT" if hit else "MISS",
                    GREEN_LOCK if hit else CORAL_LOST,
                )
            )
    if plate_tiles:
        save_grid(
            plate_tiles,
            len(col_order),
            len(plate_tiles) // len(col_order),
            args.out / "w32_v2_random_v2_vs_v1_plate.png",
            f"Head-to-Head Comparison Plate: {' vs '.join(col_order)}",
            f"Drawn deterministically from Random Test Sample (Seed={SEED}): top v2 gains, misses/regressions, and busy/tiny hits",
        )

    # ---------------- Slice C: 8 Random Multi-Frame Sequences + 1080p MP4 ----------------
    seqs_8 = sample_random_sequences_8(test_pairs, source, rng, clip_len=args.clip_frames)
    vid_path = args.out / "w32_v2_random_sequences_showcase.mp4"
    vw = H264PipeWriter(vid_path)
    seq_contact_tiles: list[np.ndarray] = []
    seq_summaries = []
    pooled_seq_records: dict[str, list[dict]] = {lbl: [] for lbl in models}

    for s_idx, s_spec in enumerate(seqs_8, start=1):
        ds, sq = s_spec["dataset"], s_spec["sequence"]
        win_start, win_end = s_spec["window"]
        pairs_win = s_spec["pairs"]
        loaded_win = [loader.load(p) for p in pairs_win]
        bg_cat = Counter(it["frame_bg"] for it in loaded_win).most_common(1)[0][0].upper()
        cat_col = CYAN_GT if bg_cat == "SKY" else AMBER_PRED

        per_model_outs: dict[str, list[dict]] = {lbl: [] for lbl in models}
        for f_i, it in enumerate(loaded_win):
            for lbl, model in models.items():
                keep_map = lbl in (primary_label, cmp_lbl)
                out = score_w32_loaded(model, it, device, return_maps=keep_map)
                per_model_outs[lbl].append(out)
                pooled_seq_records[lbl].append(out["record"])
            if (f_i + 1) % 20 == 0 or f_i + 1 == len(loaded_win):
                write_progress(
                    progress_path,
                    {
                        "stage": "slice_c_sequences",
                        "seq_index": s_idx,
                        "total_seqs": len(seqs_8),
                        "seq": f"{ds}/{sq}",
                        "frame": f_i + 1,
                        "total_frames": len(loaded_win),
                    },
                )

        seq_model_metrics = {}
        for lbl, outs in per_model_outs.items():
            recs = [o["record"] for o in outs]
            agg = aggregate_records(recs)["overall"]
            gt_frame_hits = [all(b["c512"]["3"] for b in r["boxes"]) for r in recs if r["boxes"]]
            consec_pairs = sum(1 for a, b in zip(gt_frame_hits, gt_frame_hits[1:]) if a)
            consec_hits = sum(1 for a, b in zip(gt_frame_hits, gt_frame_hits[1:]) if a and b)
            streak, max_streak = 0, 0
            for h_flag in gt_frame_hits:
                streak = 0 if h_flag else streak + 1
                max_streak = max(max_streak, streak)
            dist_p50 = agg.get("top3_peak_dist_px_p50")
            seq_model_metrics[lbl] = {
                "gt_frames": len(gt_frame_hits),
                "gt_boxes": agg.get("gt", 0),
                "gt_frame_top3_hit_rate": sum(gt_frame_hits) / len(gt_frame_hits) if gt_frame_hits else None,
                "consec_hit_continuity": (consec_hits / consec_pairs) if consec_pairs else None,
                "max_miss_streak": max_streak,
                "peak_dist_p50_pct_horizW": round(100.0 * dist_p50 / CANVAS_W, 3) if dist_p50 is not None else None,
                "coverage": agg.get("coverage", {}),
                "p_target_p50": agg.get("p_target_p50"),
                "p_max_bg_p50": agg.get("p_max_bg_p50"),
                "uncontested_top1_rate": agg.get("uncontested_top1_rate"),
            }

        dims = [b["max_dim_pct_horizW"] for o in per_model_outs[primary_label] for b in o["record"]["boxes"]]
        med_dim_pct = float(np.median(dims)) if dims else None
        seq_entry = {
            "dataset": ds,
            "sequence": sq,
            "bg": bg_cat.lower(),
            "total_frames_in_seq": s_spec["total_frames"],
            "window": [win_start, win_end],
            "window_frames": len(loaded_win),
            "median_box_pct_horizW": round(med_dim_pct, 3) if med_dim_pct is not None else None,
            "models": seq_model_metrics,
        }
        seq_summaries.append(seq_entry)

        pm = seq_model_metrics[primary_label]
        cov3 = pm["coverage"].get("top3_center_512", 0.0)
        card = _make_chapter_card(
            f"W32 v2 Random Test Sequence {s_idx} / {len(seqs_8)}",
            f"{ds}  /  {sq}",
            f"{bg_cat} SEQUENCE",
            cat_col,
            [
                f"Random Window: frames {win_start + 1}..{win_end} of {s_spec['total_frames']} (seed={SEED})",
                f"{primary_label}: Top-3@512={cov3:.2%}, Top-1={pm['coverage'].get('top1_center_512', 0):.2%}, p_tgt_p50={pm['p_target_p50'] or 0:.3f}, max_miss_streak={pm['max_miss_streak']}f",
                (
                    f"{cmp_lbl}: Top-3@512={seq_model_metrics[cmp_lbl]['coverage'].get('top3_center_512', 0):.2%}, p_tgt_p50={seq_model_metrics[cmp_lbl]['p_target_p50'] or 0:.3f}"
                    if cmp_lbl
                    else ""
                ),
            ],
        )
        vw.write_frame(card, repeat=18)

        tgt_hist = [
            o["record"]["boxes"][0]["p_target"] if o["record"]["boxes"] else None
            for o in per_model_outs[primary_label]
        ]
        bg_hist = [
            o["record"].get("p_max_bg", o["record"].get("max_peak", 0.0))
            for o in per_model_outs[primary_label]
        ]

        mid_candidates = [i for i, o in enumerate(per_model_outs[primary_label]) if o["record"]["boxes"]]
        mid_idx = mid_candidates[len(mid_candidates) // 2] if mid_candidates else len(loaded_win) // 2

        for f_i, it in enumerate(loaded_win):
            frame_rgb = render_sequence_dashboard_frame(
                ds,
                sq,
                f_i,
                len(loaded_win),
                win_start,
                s_spec["total_frames"],
                bg_cat,
                it,
                per_model_outs[primary_label][f_i],
                per_model_outs[cmp_lbl][f_i] if cmp_lbl else None,
                primary_label,
                cmp_lbl,
                tgt_hist,
                bg_hist,
            )
            vw.write_frame(frame_rgb)
            if f_i == mid_idx:
                cmp_cov = (
                    seq_model_metrics[cmp_lbl]["coverage"].get("top3_center_512", 0.0)
                    if cmp_lbl and seq_model_metrics[cmp_lbl]["coverage"]
                    else None
                )
                tile_sub = f"{primary_label} Top-3={cov3:.1%} (Top-1={pm['coverage'].get('top1_center_512', 0):.1%}, p50={pm['p_target_p50'] or 0:.3f})"
                if cmp_cov is not None:
                    tile_sub += f" | {cmp_lbl}={cmp_cov:.1%}"
                out_m = per_model_outs[primary_label][f_i]
                seq_contact_tiles.append(
                    _draw_still_tile(
                        it,
                        out_m["score_map"],
                        out_m["top3_props"],
                        out_m["top3_wins"],
                        940,
                        470,
                        f"Seq #{s_idx}: {ds} / {sq} (f{win_start + f_i + 1}, {bg_cat}, dim={med_dim_pct or 0:.2f}%W)",
                        tile_sub,
                        f"{cov3:.1%} @3",
                        GREEN_LOCK if cov3 >= 0.85 else (AMBER_PRED if cov3 >= 0.65 else CORAL_LOST),
                    )
                )
            # Free score maps immediately after rendering frame to keep RAM low
            for lbl in models:
                per_model_outs[lbl][f_i].pop("score_map", None)

    vw.close()
    save_grid(
        seq_contact_tiles,
        2,
        4,
        args.out / "w32_v2_random_sequences_contact_sheet.png",
        f"W32 v2 ({primary_label}) Across 8 Randomly Sampled Multi-Frame Test Sequences",
        f"Seed={SEED} | Contiguous <=60-frame windows | Mid-window snapshots with Top-3 512x512 windows & zoomed GT insets",
    )

    # Assemble structured report JSON
    report = {
        "seed": SEED,
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_s": round(time.monotonic() - started, 2),
        "protocol": {
            "canvas_px": [CANVAS_W, CANVAS_H],
            "allow_tf32": False,
            "crop_512_pct_frame": [round(100 * 512 / CANVAS_W, 2), round(100 * 512 / CANVAS_H, 2)],
            "crop_324_pct_frame": [round(100 * 324 / CANVAS_W, 2), round(100 * 324 / CANVAS_H, 2)],
            "proposal_separation_px": config.PROPOSAL_SEPARATION,
            "proposal_separation_pct_horizW": round(100 * config.PROPOSAL_SEPARATION / CANVAS_W, 2),
            "warp_cache_hits": loader.cache_hits,
            "warp_cache_misses": loader.cache_misses,
        },
        "test_split_counts": split_counts,
        "checkpoints": ckpt_metas,
        "slice_a_random_1000": {
            "sampled_pairs": slice_a_n,
            "annotated_pairs": sum(1 for f in prim_frames if f["status"] == "annotated"),
            "limited_negative_pairs": sum(1 for f in prim_frames if f["status"] == "limited_negative"),
            "dataset_counts": dict(sorted(Counter(f["dataset"] for f in prim_frames).items())),
            "background_counts": dict(sorted(Counter(f["frame_bg"] for f in prim_frames).items())),
            "models": {
                lbl: {
                    **aggregate_records(slice_a_records[lbl]),
                    "limited_negative": summarize_limited_negatives(slice_a_records[lbl]),
                }
                for lbl in models
            },
            "misses_count_by_model": {
                lbl: sum(1 for f in slice_a_frames[lbl] if f["gt_count"] > 0 and f["top3_512"] is False)
                for lbl in models
            },
            "top_misses_primary": [
                {k: v for k, v in f.items() if k != "_pair"} for f in fail_unique[:12]
            ],
        },
        "slice_b_random_stills_24": {
            "count": len(stills_24),
            "dataset_counts": dict(sorted(Counter(p["dataset"] for p in stills_24).items())),
            "models": {lbl: aggregate_records(slice_b_records[lbl]) for lbl in models},
            "per_still": {lbl: slice_b_frames[lbl] for lbl in models},
        },
        "slice_c_random_sequences_8": {
            "count": len(seqs_8),
            "pooled_models": {lbl: aggregate_records(pooled_seq_records[lbl]) for lbl in models},
            "sequences": seq_summaries,
        },
        "artifacts": {
            "json": str(args.out / "random-test-eval.json"),
            "stills_grid_12": str(args.out / "w32_v2_random_stills_grid_12.png"),
            "failure_gallery": str(args.out / "w32_v2_random_failure_gallery.png"),
            "v2_vs_v1_plate": str(args.out / "w32_v2_random_v2_vs_v1_plate.png"),
            "sequences_contact_sheet": str(args.out / "w32_v2_random_sequences_contact_sheet.png"),
            "sequences_mp4": str(vid_path),
        },
    }
    out_json = args.out / "random-test-eval.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    write_progress(progress_path, {"stage": "complete", "elapsed_s": report["elapsed_s"], "out_json": str(out_json)})
    print(f"[COMPLETE] elapsed={report['elapsed_s']}s -> {out_json}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="label=path entries; first is primary")
    parser.add_argument("--pairs", type=Path, default=Path("/home/run9-jarvis/manifests/run9-pairs.jsonl"))
    parser.add_argument("--trainable", type=Path, default=Path("/home/run9-jarvis/trainable"))
    parser.add_argument("--manifest", type=Path, default=Path("/home/run9-jarvis/manifests/train.jsonl"))
    parser.add_argument("--warp-cache", type=Path, default=Path("/home/run9-jarvis/outputs/warp-cache.jsonl"))
    parser.add_argument("--backgrounds", type=Path, default=Path("/home/run9-jarvis/manifests/sequence-backgrounds.json"))
    parser.add_argument("--out", type=Path, default=Path("/home/run9-jarvis/outputs/w32-v2-run1/random-test-report"))
    parser.add_argument("--slice-a-limit", type=int, default=1000)
    parser.add_argument("--clip-frames", type=int, default=60)
    args = parser.parse_args()
    evaluate_all(args)


if __name__ == "__main__":
    main()
