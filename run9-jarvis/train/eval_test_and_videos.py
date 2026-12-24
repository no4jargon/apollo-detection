#!/usr/bin/env python3
"""Held-out test-split evaluation & video suite for Run 9 and Mode-2 Run 7.

Executes in one coordinated pass on GPU/ONNX:
  Part A: Run 9 W32 sky-vs-busy heatmap efficacy + W48 end-to-end AP50 across all
          11,384 held-out `test` pairs (by overall, frame bg, box bg, dataset, seq).
  Part B: Mode-2 Run 7 causal target-locked Kalman tracker across all 40 multi-frame
          `test` recordings (9,342 frames) under both image-plane and ego-compensated
          Kalman prediction, plus perturbed-handoff evaluation on 2,033 stills.
  Part C: Renders 1080p H.264 MP4 visualization videos + 3x2 contact sheets on 6
          representative sky & busy held-out test clips for both Run 9 and Mode-2.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

try:
    import onnxruntime as ort
except ImportError:  # pragma: no cover - optional in --render-run9-7panel-only
    ort = None  # type: ignore[assignment]

from . import config
from .camflow_align import CamFlowAligner, WarpCache, warp_previous
from .config import RunConfig, load_pairs
from .datasets import FrameSource, crop_pair, pair_key
from .eval import (
    BACKGROUND_BUCKETS,
    DET_THRESHOLD,
    MIN_MATCH_AREA,
    MIN_MATCH_IOU,
    NMS_IOU,
    _read_reduced_bgr,
    box_center_in_windows,
    box_covered_by_windows,
    classify_boxes_background,
    compute_ap,
    frame_windows,
    infer_frame_background,
    iou_extended,
    load_eval_models,
    load_sequence_backgrounds,
    match_boxes,
    ratio,
    select_proposals,
    stratified_select,
    w32_predict,
    w48_predict_batch,
)
from .eval_w32_efficacy import (
    KS,
    SIZE_BUCKETS,
    aggregate_records as aggregate_w32_records,
    format_markdown as format_w32_markdown,
    max_background_probability,
    min_peak_center_distance,
    size_bucket,
    target_peak_probability,
)
from .targets import combined_content_mask

CANVAS_W = 1920
CANVAS_H = 1216

# Video styling constants (#10171c theme)
VID_W, VID_H = 1920, 1080
VID_FPS = 12
BG = "#10171c"
CARD_BG = "#172128"
LIGHT = "#f2f5f5"
DIM = "#a9b9c3"
LINE = "#35454d"
CYAN_GT = "#5ae3e6"
AMBER_PRED = "#ffb454"
GREEN_LOCK = "#96e8b3"
CORAL_LOST = "#ff6b6b"
PROP_COLORS = ("#96e8b3", "#ffb454", "#b48ead")

TARGET_VIDEO_CLIPS = (
    ("MMFW-UAV", "Fixed-wing-UAV-B__Bottom_Up__Wide_Imgs"),
    ("LRDD_v1", "DRONE_020_-_Trim__000000-001371"),
    ("ARD-MAV", "phantom16"),
    ("ARD-MAV", "phantom13"),
    ("MIDGARD", "countryside-natural__south-fisheye"),
    ("DroneDetectionData-training", "campus"),
)


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_progress(path: Path | None, payload: dict) -> None:
    if path is None:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    payload = {**payload, "updated_utc": utc_now()}
    tmp.write_text(json.dumps(payload, indent=2) + "\n")
    os.replace(tmp, path)


def find_ffmpeg() -> str:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).is_file():
            return exe
    except Exception:
        pass
    raise FileNotFoundError("Neither system ffmpeg nor imageio-ffmpeg binary is available")


class H264PipeWriter:
    """Stream 1920x1080 RGB uint8 frames cleanly to an H.264 MP4 (+faststart)."""

    def __init__(self, out_path: Path, width: int = VID_W, height: int = VID_H, fps: int = VID_FPS):
        self.out_path = Path(out_path)
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.ffmpeg = find_ffmpeg()
        self.tmp_path = self.out_path.with_suffix(".tmp.mp4")
        self.frames_written = 0
        cmd = [
            self.ffmpeg,
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-vcodec",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(self.tmp_path),
        ]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)

    def write_frame(self, rgb: np.ndarray, repeat: int = 1) -> None:
        if rgb.shape != (self.height, self.width, 3) or rgb.dtype != np.uint8:
            raise ValueError(f"Expected uint8 ({self.height},{self.width},3), got {rgb.shape} {rgb.dtype}")
        raw = np.ascontiguousarray(rgb).tobytes()
        assert self.proc.stdin is not None
        for _ in range(repeat):
            self.proc.stdin.write(raw)
            self.frames_written += 1

    def close(self) -> None:
        if self.proc.stdin:
            self.proc.stdin.close()
        stderr = self.proc.stderr.read().decode(errors="ignore") if self.proc.stderr else ""
        ret = self.proc.wait()
        if ret != 0:
            raise RuntimeError(f"ffmpeg failed (code {ret}) for {self.out_path}: {stderr}")
        os.replace(self.tmp_path, self.out_path)


# ------------------------------------------------------------------------- Shared Pair Prefetching


def load_pair_data(
    pair: dict,
    source: FrameSource,
    warp_cache: WarpCache | None,
    aligner: CamFlowAligner | None,
) -> dict:
    """CPU-side image/box decode and cached warp execution (thread-safe read)."""
    ds, sq, prev_stem, curr_stem = pair["dataset"], pair["sequence"], pair["prev"], pair["curr"]
    prev = source.read_gray(ds, sq, prev_stem)
    curr = source.read_gray(ds, sq, curr_stem)
    if prev.shape != curr.shape:
        raise ValueError(f"Pair frames differ in size: {pair_key(pair)}")
    prev_rect = source.content_rect(ds, sq, prev_stem, prev.shape)
    curr_rect = source.content_rect(ds, sq, curr_stem, curr.shape)
    status = pair.get("curr_status", "annotated")
    affine = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)
    is_identity = bool(pair.get("identity") or prev_stem == curr_stem)
    if is_identity:
        aligned, valid = prev, np.ones(prev.shape, dtype=bool)
    else:
        key = WarpCache.key(ds, sq, prev_stem, curr_stem, *prev.shape)
        cached = warp_cache.get(key) if warp_cache is not None else None
        if cached is not None:
            affine = np.asarray(cached, dtype=np.float64)
            aligned, valid = warp_previous(prev, affine, content_rect=prev_rect)
        elif aligner is not None:
            result = aligner.align_pair(prev, curr, content_rect=prev_rect)
            aligned, valid, affine = result.aligned, result.valid, result.affine
        else:
            aligned, valid = prev, np.ones(prev.shape, dtype=bool)

    if status == "confirmed_empty":
        gt_boxes = []
    else:
        raw_boxes = source.read_boxes(ds, sq, curr_stem)
        h, w = curr.shape
        gt_boxes = [
            {
                "class": box["class"],
                "bbox_xyxy": [
                    (box["bbox"][0] - box["bbox"][2] / 2) * w,
                    (box["bbox"][1] - box["bbox"][3] / 2) * h,
                    (box["bbox"][0] + box["bbox"][2] / 2) * w,
                    (box["bbox"][1] + box["bbox"][3] / 2) * h,
                ],
                "bbox_norm": box["bbox"],
            }
            for box in raw_boxes
        ]
    bgr_reduced = _read_reduced_bgr(source, ds, sq, curr_stem, curr)
    return {
        "pair": pair,
        "prev": prev,
        "curr": curr,
        "aligned": aligned,
        "valid": valid,
        "affine": affine,
        "is_identity": is_identity,
        "prev_rect": prev_rect,
        "curr_rect": curr_rect if curr_rect is not None else (0, 0, curr.shape[1], curr.shape[0]),
        "bgr_reduced": bgr_reduced,
        "gt_boxes": gt_boxes,
    }


def score_w32_from_prediction(
    w32_out: dict,
    curr: np.ndarray,
    valid_full: np.ndarray,
    curr_status: str,
    gt_boxes_xyxy: list[list[float]],
    gt_classes: list[str],
    gt_box_bgs: list[str],
    frame_bg: str,
    dataset: str,
) -> tuple[dict, list[dict]]:
    """Compute W32 sky-vs-busy efficacy record AND top-3 proposals from one W32 pass."""
    score_map = w32_out["score"]
    proposals = select_proposals(
        score_map,
        w32_out["class"],
        curr.shape,
        count=max(KS),
        separation=config.PROPOSAL_SEPARATION,
        valid_mask=valid_full,
    )
    if curr_status == "confirmed_empty" or not gt_boxes_xyxy:
        bg_peak = float(score_map[valid_full].max()) if np.any(valid_full) else 0.0
        rec = {
            "empty": curr_status == "confirmed_empty",
            "frame_bg": frame_bg,
            "dataset": dataset,
            "max_peak": bg_peak,
            "n_proposals_top3": min(3, len(proposals)),
            "boxes": [],
        }
        return rec, proposals[: config.PROPOSAL_COUNT]

    p_max_bg = max_background_probability(score_map, gt_boxes_xyxy, valid_full, exclude_radius_px=64)
    windows_512_all = frame_windows(curr.shape, proposals, crop=512)
    windows_324_all = frame_windows(curr.shape, proposals, crop=324)
    top3_512 = windows_512_all[:3]
    top3_324 = windows_324_all[:3]
    prop_hits_512 = sum(1 for w in top3_512 if any(box_center_in_windows(b, [w]) for b in gt_boxes_xyxy))
    prop_hits_324 = sum(1 for w in top3_324 if any(box_center_in_windows(b, [w]) for b in gt_boxes_xyxy))

    box_records = []
    for b_xyxy, cls_name, box_bg in zip(gt_boxes_xyxy, gt_classes, gt_box_bgs):
        p_tgt = target_peak_probability(score_map, b_xyxy, valid_full, pad_px=8)
        top3_dist = min_peak_center_distance(b_xyxy, proposals[:3])
        box_records.append(
            {
                "bg": box_bg,
                "cls": cls_name,
                "size_bucket": size_bucket(b_xyxy),
                "p_target": p_tgt,
                "p_max_bg": p_max_bg,
                "top3_dist_px": top3_dist if math.isfinite(top3_dist) else None,
                "c512": {str(k): box_center_in_windows(b_xyxy, windows_512_all[:k]) for k in KS},
                "w512": {str(k): box_covered_by_windows(b_xyxy, windows_512_all[:k]) for k in KS},
                "c324": {str(k): box_center_in_windows(b_xyxy, windows_324_all[:k]) for k in KS},
                "w324": {str(k): box_covered_by_windows(b_xyxy, windows_324_all[:k]) for k in KS},
            }
        )
    rec = {
        "empty": False,
        "frame_bg": frame_bg,
        "dataset": dataset,
        "p_max_bg": p_max_bg,
        "n_top3_props": len(top3_512),
        "prop_hits_512": prop_hits_512,
        "prop_hits_324": prop_hits_324,
        "boxes": box_records,
    }
    return rec, proposals[: config.PROPOSAL_COUNT]


# ------------------------------------------------------------------------- Part A: Run 9 Test Eval


def evaluate_run9_test(
    pairs: list[dict],
    source: FrameSource,
    model32,
    model48,
    warp_cache: WarpCache | None,
    aligner: CamFlowAligner | None,
    seq_bgs: dict[tuple[str, str], str],
    seq_meta: dict[tuple[str, str], dict],
    device: torch.device,
    out_dir: Path,
    progress_path: Path | None,
    chunk_size: int = 256,
    io_workers: int = 12,
) -> tuple[dict, dict]:
    selected = stratified_select(pairs, "test", limit=None, seed=20261211)
    total_pairs = len(selected)
    started = time.monotonic()

    counters = Counter()
    detections_all: list[dict] = []
    bg_counters: dict[str, Counter] = {b: Counter() for b in ("sky", "busy", "no_boxes")}
    bg_detections: dict[str, list[dict]] = {b: [] for b in ("sky", "busy", "no_boxes")}
    box_bg_counters: dict[str, Counter] = {b: Counter() for b in BACKGROUND_BUCKETS}
    box_bg_detections: dict[str, list[dict]] = {b: [] for b in BACKGROUND_BUCKETS}
    ds_counters: dict[str, Counter] = defaultdict(Counter)
    ds_detections: dict[str, list[dict]] = defaultdict(list)
    ds_bg_counters: dict[tuple[str, str], Counter] = defaultdict(Counter)
    ds_bg_detections: dict[tuple[str, str], list[dict]] = defaultdict(list)
    seq_counters: dict[tuple[str, str], Counter] = defaultdict(Counter)
    seq_detections: dict[tuple[str, str], list[dict]] = defaultdict(list)

    w32_records: list[dict] = []
    w32_strat_records: list[dict] = []
    strat256_keys = {(p["dataset"], p["sequence"], p["curr"]) for p in stratified_select(selected, "test", 256, 20261211)}
    warp_cache_misses = 0

    with ThreadPoolExecutor(max_workers=io_workers) as pool:
        for start in range(0, total_pairs, chunk_size):
            batch_pairs = selected[start : start + chunk_size]
            loaded_items = list(pool.map(lambda p: load_pair_data(p, source, warp_cache, aligner), batch_pairs))

            for item in loaded_items:
                pair = item["pair"]
                ds, sq = pair["dataset"], pair["sequence"]
                status = pair.get("curr_status", "annotated")
                aligned, curr = item["aligned"], item["curr"]
                curr_rect = item["curr_rect"]
                bgr_reduced = item["bgr_reduced"]
                gt_boxes = item["gt_boxes"]
                gt_xyxy = [b["bbox_xyxy"] for b in gt_boxes]
                gt_classes = [b["class"] for b in gt_boxes]

                valid_low = combined_content_mask(
                    aligned, curr, item["valid"], stride=config.STRIDE, content_rect=curr_rect
                ).numpy()[0].astype(bool)
                valid_full = cv2.resize(valid_low.astype(np.uint8), None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST).astype(bool)
                valid_full = valid_full[: curr.shape[0], : curr.shape[1]]

                gt_box_bgs = (
                    classify_boxes_background(
                        bgr_reduced, gt_xyxy, image_shape=curr.shape, content_rect=curr_rect, mask_boxes_xyxy=gt_xyxy
                    )
                    if gt_xyxy
                    else []
                )
                frame_bg = seq_bgs.get((ds, sq))
                if frame_bg not in ("sky", "busy", "no_boxes"):
                    frame_bg = infer_frame_background(bgr_reduced, gt_box_bgs, image_shape=curr.shape, content_rect=curr_rect)

                w32_out = w32_predict(model32, aligned, curr, device=device)
                w32_rec, top3_props = score_w32_from_prediction(
                    w32_out, curr, valid_full, status, gt_xyxy, gt_classes, gt_box_bgs, frame_bg, ds
                )
                w32_records.append(w32_rec)
                if (ds, sq, pair["curr"]) in strat256_keys:
                    w32_strat_records.append(w32_rec)

                windows = frame_windows(curr.shape, top3_props)
                detections = w48_predict_batch(model48, aligned, curr, windows, device=device)

                assignments, unmatched = match_boxes(gt_boxes, detections)
                unmatched_xyxy = [detections[di]["bbox_xyxy"] for di in unmatched]
                unmatched_bgs = (
                    classify_boxes_background(
                        bgr_reduced, unmatched_xyxy, image_shape=curr.shape, content_rect=curr_rect, mask_boxes_xyxy=gt_xyxy
                    )
                    if unmatched_xyxy
                    else []
                )

                tp, fp, fn = len(assignments), len(unmatched), len(gt_boxes) - len(assignments)
                counters.update(frames=1, gt=len(gt_boxes), tp=tp, fp=fp, fn=fn, detections=len(detections))
                bg_counters[frame_bg].update(frames=1, gt=len(gt_boxes), tp=tp, fp=fp, fn=fn, detections=len(detections))
                ds_counters[ds].update(frames=1, gt=len(gt_boxes), tp=tp, fp=fp, fn=fn, detections=len(detections))
                ds_bg_counters[(ds, frame_bg)].update(frames=1, gt=len(gt_boxes), tp=tp, fp=fp, fn=fn)
                seq_counters[(ds, sq)].update(frames=1, gt=len(gt_boxes), tp=tp, fp=fp, fn=fn)

                for gi, btag in enumerate(gt_box_bgs):
                    box_bg_counters[btag]["gt"] += 1
                    if gi not in assignments:
                        box_bg_counters[btag]["fn"] += 1
                for btag in set(gt_box_bgs):
                    box_bg_counters[btag]["frames_with_gt"] += 1

                for gi, di in assignments.items():
                    gt_cls, pred_cls = gt_boxes[gi]["class"], detections[di]["label"]
                    gt_btag = gt_box_bgs[gi]
                    box_bg_counters[gt_btag]["tp"] += 1
                    if gt_cls != pred_cls:
                        ckey = f"{gt_cls}_as_{pred_cls}"
                        counters[ckey] += 1
                        bg_counters[frame_bg][ckey] += 1
                        box_bg_counters[gt_btag][ckey] += 1
                    det_rec = {**detections[di], "matched": True}
                    detections_all.append(det_rec)
                    bg_detections[frame_bg].append(det_rec)
                    box_bg_detections[gt_btag].append(det_rec)
                    ds_detections[ds].append(det_rec)
                    ds_bg_detections[(ds, frame_bg)].append(det_rec)
                    seq_detections[(ds, sq)].append(det_rec)

                for di, u_btag in zip(unmatched, unmatched_bgs):
                    box_bg_counters[u_btag]["fp"] += 1
                    det_rec = {**detections[di], "matched": False}
                    detections_all.append(det_rec)
                    bg_detections[frame_bg].append(det_rec)
                    box_bg_detections[u_btag].append(det_rec)
                    ds_detections[ds].append(det_rec)
                    ds_bg_detections[(ds, frame_bg)].append(det_rec)
                    seq_detections[(ds, sq)].append(det_rec)

                whole_cov = [box_covered_by_windows(b, windows) for b in gt_xyxy]
                cent_cov = [box_center_in_windows(b, windows) for b in gt_xyxy]
                cov_n, cent_n = sum(whole_cov), sum(cent_cov)
                for btag, wc, cc in zip(gt_box_bgs, whole_cov, cent_cov):
                    box_bg_counters[btag]["gt_covered"] += int(wc)
                    box_bg_counters[btag]["gt_center_covered"] += int(cc)
                counters.update(gt_covered=cov_n, gt_center_covered=cent_n)
                bg_counters[frame_bg].update(gt_covered=cov_n, gt_center_covered=cent_n)
                ds_counters[ds].update(gt_covered=cov_n, gt_center_covered=cent_n)
                seq_counters[(ds, sq)].update(gt_covered=cov_n, gt_center_covered=cent_n)
                if gt_boxes:
                    counters.update(frames_with_gt=1)
                    bg_counters[frame_bg].update(frames_with_gt=1)
                    if cov_n == len(gt_boxes):
                        counters.update(frames_all_covered=1)
                        bg_counters[frame_bg].update(frames_all_covered=1)
                    if cent_n == len(gt_boxes):
                        counters.update(frames_all_centers_covered=1)
                        bg_counters[frame_bg].update(frames_all_centers_covered=1)

            done = min(start + len(batch_pairs), total_pairs)
            elapsed = time.monotonic() - started
            rate = done / max(elapsed, 1e-6)
            eta = (total_pairs - done) / max(rate, 1e-6)
            write_progress(
                progress_path,
                {
                    "stage": "part_a_run9_full_test",
                    "completed": done,
                    "total": total_pairs,
                    "rate_pairs_per_s": round(rate, 2),
                    "elapsed_s": round(elapsed, 1),
                    "eta_s": round(eta, 1),
                },
            )
            print(f"[Part A Run9 Test] {done}/{total_pairs} ({rate:.1f} pairs/s, elapsed {elapsed:.1f}s)", flush=True)

    elapsed_total = round(time.monotonic() - started, 2)
    run9_report = {
        "split": "test",
        "pairs_evaluated": counters["frames"],
        "seconds": elapsed_total,
        "thresholds": {"det_score": DET_THRESHOLD, "nms_iou": NMS_IOU, "match_iou": MIN_MATCH_IOU, "min_match_area": MIN_MATCH_AREA},
        "totals": dict(counters),
        "proposal_top3_center_coverage": ratio(counters["gt_center_covered"], counters["gt"]),
        "frames_with_all_gt_centers_covered": ratio(counters["frames_all_centers_covered"], counters["frames_with_gt"]),
        "proposal_top3_whole_box_coverage": ratio(counters["gt_covered"], counters["gt"]),
        "frames_with_all_gt_covered": ratio(counters["frames_all_covered"], counters["frames_with_gt"]),
        "ap50": compute_ap(detections_all, counters["gt"]),
        "recall": ratio(counters["tp"], counters["gt"]),
        "precision": ratio(counters["tp"], counters["tp"] + counters["fp"]),
        "false_positives_per_scoreable_frame": ratio(counters["fp"], counters["frames"]),
        "by_background": {
            k: {
                "frames": c.get("frames", 0),
                "frames_with_gt": c.get("frames_with_gt", 0),
                "gt": c.get("gt", 0),
                "tp": c.get("tp", 0),
                "fp": c.get("fp", 0),
                "fn": c.get("fn", 0),
                "detections": c.get("detections", 0),
                "ap50": compute_ap(bg_detections[k], c.get("gt", 0)),
                "recall": ratio(c.get("tp", 0), c.get("gt", 0)),
                "precision": ratio(c.get("tp", 0), c.get("tp", 0) + c.get("fp", 0)),
                "false_positives_per_scoreable_frame": ratio(c.get("fp", 0), c.get("frames", 0)),
                "proposal_top3_center_coverage": ratio(c.get("gt_center_covered", 0), c.get("gt", 0)),
                "proposal_top3_whole_box_coverage": ratio(c.get("gt_covered", 0), c.get("gt", 0)),
                "confusion": {ck: cv for ck, cv in c.items() if ck.endswith("_as_bird") or ck.endswith("_as_non-bird")},
            }
            for k, c in bg_counters.items()
        },
        "by_box_background": {
            k: {
                "frames_with_gt": c.get("frames_with_gt", 0),
                "gt": c.get("gt", 0),
                "tp": c.get("tp", 0),
                "fp": c.get("fp", 0),
                "fn": c.get("fn", 0),
                "ap50": compute_ap(box_bg_detections[k], c.get("gt", 0)),
                "recall": ratio(c.get("tp", 0), c.get("gt", 0)),
                "precision": ratio(c.get("tp", 0), c.get("tp", 0) + c.get("fp", 0)),
                "proposal_top3_center_coverage": ratio(c.get("gt_center_covered", 0), c.get("gt", 0)),
                "proposal_top3_whole_box_coverage": ratio(c.get("gt_covered", 0), c.get("gt", 0)),
                "confusion": {ck: cv for ck, cv in c.items() if ck.endswith("_as_bird") or ck.endswith("_as_non-bird")},
            }
            for k, c in box_bg_counters.items()
        },
        "by_dataset": {
            ds: {
                "frames": c.get("frames", 0),
                "gt": c.get("gt", 0),
                "tp": c.get("tp", 0),
                "fp": c.get("fp", 0),
                "fn": c.get("fn", 0),
                "ap50": compute_ap(ds_detections[ds], c.get("gt", 0)),
                "recall": ratio(c.get("tp", 0), c.get("gt", 0)),
                "precision": ratio(c.get("tp", 0), c.get("tp", 0) + c.get("fp", 0)),
                "fp_per_frame": ratio(c.get("fp", 0), c.get("frames", 0)),
                "top3_center_coverage": ratio(c.get("gt_center_covered", 0), c.get("gt", 0)),
                "by_frame_background": {
                    b: {
                        "frames": ds_bg_counters[(ds, b)].get("frames", 0),
                        "gt": ds_bg_counters[(ds, b)].get("gt", 0),
                        "ap50": compute_ap(ds_bg_detections[(ds, b)], ds_bg_counters[(ds, b)].get("gt", 0)),
                        "recall": ratio(ds_bg_counters[(ds, b)].get("tp", 0), ds_bg_counters[(ds, b)].get("gt", 0)),
                        "precision": ratio(
                            ds_bg_counters[(ds, b)].get("tp", 0),
                            ds_bg_counters[(ds, b)].get("tp", 0) + ds_bg_counters[(ds, b)].get("fp", 0),
                        ),
                    }
                    for b in ("sky", "busy")
                    if ds_bg_counters[(ds, b)].get("frames", 0) > 0
                },
            }
            for ds, c in sorted(ds_counters.items())
        },
        "multi_frame_sequences": [],
    }

    for (ds, sq), c in sorted(seq_counters.items(), key=lambda item: -item[1]["frames"]):
        if c["frames"] < 5:
            continue
        meta = seq_meta.get((ds, sq), {})
        run9_report["multi_frame_sequences"].append(
            {
                "dataset": ds,
                "sequence": sq,
                "broad_category": meta.get("broad_category", seq_bgs.get((ds, sq), "unknown")),
                "subtype": meta.get("subtype"),
                "sky_box_fraction": meta.get("sky_box_fraction"),
                "frames": c["frames"],
                "gt": c["gt"],
                "tp": c["tp"],
                "fp": c["fp"],
                "fn": c["fn"],
                "ap50": compute_ap(seq_detections[(ds, sq)], c["gt"]),
                "recall": ratio(c["tp"], c["gt"]),
                "precision": ratio(c["tp"], c["tp"] + c["fp"]),
                "fp_per_frame": ratio(c["fp"], c["frames"]),
                "top3_center_coverage": ratio(c["gt_center_covered"], c["gt"]),
                "top3_whole_box_coverage": ratio(c["gt_covered"], c["gt"]),
            }
        )

    w32_eff_report = {
        "split": "test",
        "pairs_evaluated": len(w32_records),
        "stratified_256_count": len(w32_strat_records),
        "elapsed_s": elapsed_total,
        "checkpoints": {
            "w32_best": {
                "path": str(out_dir.parent / "checkpoints/w32/best.pt"),
                "step": 160000,
                "best_step": 160000,
            }
        },
        "scopes": {
            "full": {"w32_best": aggregate_w32_records(w32_records)},
            "stratified_256": {"w32_best": aggregate_w32_records(w32_strat_records)},
        },
    }

    (out_dir / "run9-test-full-eval.json").write_text(json.dumps(run9_report, indent=2) + "\n")
    (out_dir / "w32-test-sky-busy-efficacy.json").write_text(json.dumps(w32_eff_report, indent=2) + "\n")
    (out_dir / "w32-test-sky-busy-efficacy.md").write_text(format_w32_markdown(w32_eff_report) + "\n")
    return run9_report, w32_eff_report


# ------------------------------------------------------------------------- Part B: Mode-2 Causal Kalman Tracker


class CausalKalmanTracker:
    """4-state [x, y, vx, vy] causal target-locked Mode-2 crop tracker."""

    def __init__(
        self,
        init_cx: float,
        init_cy: float,
        init_w: float,
        init_h: float,
        *,
        start_locked: bool = True,
        score_floor: float = 0.25,
        coast_budget_frames: int = 15,
        sigma_accel: float = 18.0,
        sigma_meas: float = 4.0,
    ):
        self.x = np.array([float(init_cx), float(init_cy), 0.0, 0.0], dtype=np.float64)
        self.P = np.diag([16.0, 16.0, 900.0, 900.0])
        self.smooth_w = max(4.0, float(init_w))
        self.smooth_h = max(4.0, float(init_h))
        self.score_floor = float(score_floor)
        self.coast_budget = int(coast_budget_frames)
        self.sigma_accel = float(sigma_accel)
        self.R = np.diag([sigma_meas**2, sigma_meas**2])
        self.H = np.array([[1.0, 0.0, 0.0, 0.0], [0.0, 1.0, 0.0, 0.0]], dtype=np.float64)

        self.state = "LOCKED" if start_locked else "COASTING"
        self.miss_count = 0
        self.ever_lost = not start_locked
        self.first_lost_step: int | None = None
        self.first_miss_gt5_step: int | None = None
        self.first_miss_gt30_step: int | None = None
        self.step_idx = 0
        self.max_miss_streak_after_first_hit = 0
        self.current_miss_streak = 0

    def crop_side(self) -> int:
        dim = max(self.smooth_w, self.smooth_h)
        if dim <= 129.6:  # <= 6.75% of 1920 horizW (40% of 324 crop)
            return 324
        return int(min(1216, max(324, round(2.5 * dim))))

    def predict(self, affine_prev_to_curr: np.ndarray | None = None) -> tuple[float, float, int, float]:
        self.step_idx += 1
        gamma = 1.0 if self.state == "LOCKED" else 0.85

        if affine_prev_to_curr is not None:
            # affine maps curr -> prev; invert 2x3 to map prev -> curr
            M = np.vstack([affine_prev_to_curr, [0.0, 0.0, 1.0]])
            M_inv = np.linalg.inv(M)[:2, :]
            p_prev = np.array([self.x[0], self.x[1], 1.0], dtype=np.float64)
            p_derot = M_inv @ p_prev
            self.x[0], self.x[1] = float(p_derot[0]), float(p_derot[1])
            v_derot = M_inv[:, :2] @ self.x[2:4]
            self.x[2], self.x[3] = float(v_derot[0]), float(v_derot[1])

        F = np.array(
            [[1.0, 0.0, gamma, 0.0], [0.0, 1.0, 0.0, gamma], [0.0, 0.0, gamma, 0.0], [0.0, 0.0, 0.0, gamma]],
            dtype=np.float64,
        )
        sa2 = self.sigma_accel**2
        Q = np.array(
            [[0.25 * sa2, 0.0, 0.5 * sa2, 0.0], [0.0, 0.25 * sa2, 0.0, 0.5 * sa2],
             [0.5 * sa2, 0.0, sa2, 0.0], [0.0, 0.5 * sa2, 0.0, sa2]],
            dtype=np.float64,
        )
        self.x = F @ self.x
        self.x[0] = float(np.clip(self.x[0], 0.0, CANVAS_W - 1.0))
        self.x[1] = float(np.clip(self.x[1], 0.0, CANVAS_H - 1.0))
        self.P = F @ self.P @ F.T + Q

        side = self.crop_side()
        S_cov = self.H @ self.P @ self.H.T + self.R
        pos_std = math.sqrt(max(1e-6, 0.5 * (S_cov[0, 0] + S_cov[1, 1])))
        r_gate = float(np.clip(3.0 * pos_std, 48.0, 0.45 * side))
        return float(self.x[0]), float(self.x[1]), side, r_gate

    def update(self, detections_full: list[dict], side: int, r_gate: float) -> dict | None:
        pred_cx, pred_cy = float(self.x[0]), float(self.x[1])
        prev_dim = max(self.smooth_w, self.smooth_h)
        eligible = []
        for det in detections_full:
            if det["score"] < self.score_floor:
                continue
            bx = det["bbox_xyxy"]
            dcx = 0.5 * (bx[0] + bx[2])
            dcy = 0.5 * (bx[1] + bx[3])
            dw = max(1.0, bx[2] - bx[0])
            dh = max(1.0, bx[3] - bx[1])
            dist = math.hypot(dcx - pred_cx, dcy - pred_cy)
            dim_ratio = max(dw, dh) / max(1.0, prev_dim)
            if dist <= r_gate and 0.28 <= dim_ratio <= 3.6:
                eligible.append((det, dcx, dcy, dw, dh))

        if eligible:
            det, zcx, zcy, zw, zh = max(eligible, key=lambda item: item[0]["score"])
            z = np.array([zcx, zcy], dtype=np.float64)
            y_inn = z - self.H @ self.x
            S_cov = self.H @ self.P @ self.H.T + self.R
            K = self.P @ self.H.T @ np.linalg.inv(S_cov)
            self.x = self.x + K @ y_inn
            I_KH = np.eye(4, dtype=np.float64) - K @ self.H
            self.P = I_KH @ self.P
            self.smooth_w = 0.75 * self.smooth_w + 0.25 * zw
            self.smooth_h = 0.75 * self.smooth_h + 0.25 * zh
            self.miss_count = 0
            self.current_miss_streak = 0
            self.state = "LOCKED"
            return det

        self.miss_count += 1
        self.current_miss_streak += 1
        self.max_miss_streak_after_first_hit = max(self.max_miss_streak_after_first_hit, self.current_miss_streak)
        if self.miss_count > 5 and self.first_miss_gt5_step is None:
            self.first_miss_gt5_step = self.step_idx
        if self.miss_count > 30 and self.first_miss_gt30_step is None:
            self.first_miss_gt30_step = self.step_idx
        if self.miss_count <= self.coast_budget:
            self.state = "COASTING"
        else:
            self.state = "LOST"
            if not self.ever_lost:
                self.ever_lost = True
                self.first_lost_step = self.step_idx
        return None


def extract_mode2_crop_only(gray: np.ndarray, content_rect: tuple[int, int, int, int], pred_cx: float, pred_cy: float, side: int):
    """Exact 114-padded 336x336 Mode-2 crop extraction + tensor normalization."""
    from mode2_crop.dataset import CONTENT, PAD, PAD_VAL, SIDE, clamp_square_window

    bounds = content_rect if content_rect is not None else (0, 0, CANVAS_W, CANVAS_H)
    left, top = clamp_square_window(pred_cx, pred_cy, side, bounds)
    x0, y0, x1, y1 = bounds
    img_h, img_w = gray.shape[:2]
    crop_h = min(side, img_h - top)
    crop_w = min(side, img_w - left)
    patch = np.full((side, side), PAD_VAL, dtype=np.uint8)
    ix0, iy0 = max(left, x0), max(top, y0)
    ix1, iy1 = min(left + crop_w, x1), min(top + crop_h, y1)
    if ix1 > ix0 and iy1 > iy0:
        patch[iy0 - top : iy1 - top, ix0 - left : ix1 - left] = gray[iy0:iy1, ix0:ix1]

    if side != CONTENT:
        content_img = cv2.resize(patch, (CONTENT, CONTENT), interpolation=cv2.INTER_LINEAR)
    else:
        content_img = patch
    canvas = np.full((SIDE, SIDE), PAD_VAL, dtype=np.uint8)
    canvas[PAD : PAD + CONTENT, PAD : PAD + CONTENT] = content_img
    tensor = canvas.astype(np.float32)[None, None, :, :] / np.float32(255.0)
    return canvas, tensor, left, top


def decode_mode2_candidates(candidates_np: np.ndarray, left: int, top: int, side: int, score_floor: float = 0.05) -> list[dict]:
    """Apply NMS in crop coords (IoU 0.65) and map boxes back to 1920x1216 pixels."""
    from models.convnext_yolox import postprocess_candidates
    from mode2_crop.dataset import CONTENT, PAD

    with torch.no_grad():
        cands_t = torch.from_numpy(candidates_np).float()
        kept_t = postprocess_candidates(cands_t, score_floor=score_floor)[0].numpy()

    scale_back = float(side) / float(CONTENT)
    dets = []
    for row in kept_t:
        x1, y1, x2, y2, sc, cls_id = map(float, row)
        if sc < score_floor or x2 <= x1 or y2 <= y1:
            continue
        cx_c, cy_c = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        if not (PAD <= cx_c < PAD + CONTENT and PAD <= cy_c < PAD + CONTENT):
            continue
        gx1 = left + max(0.0, min(float(CONTENT), x1 - PAD)) * scale_back
        gy1 = top + max(0.0, min(float(CONTENT), y1 - PAD)) * scale_back
        gx2 = left + max(0.0, min(float(CONTENT), x2 - PAD)) * scale_back
        gy2 = top + max(0.0, min(float(CONTENT), y2 - PAD)) * scale_back
        if gx2 <= gx1 or gy2 <= gy1:
            continue
        cid = int(round(cls_id))
        dets.append(
            {
                "bbox_xyxy": [gx1, gy1, gx2, gy2],
                "crop_xyxy": [x1, y1, x2, y2],
                "score": sc,
                "class": cid,
                "label": "bird" if cid == 0 else "non-bird",
            }
        )
    dets.sort(key=lambda d: -d["score"])
    return dets


def mode2_spatial_heatmap(model, tensor_np: np.ndarray, device: torch.device) -> np.ndarray:
    """Fuse P2(84x84), P3(42x42), P4(21x21) objectness*class maps into 336x336 heatmap."""
    with torch.inference_mode():
        t = torch.from_numpy(tensor_np).to(device)
        raw, _ = model.raw_outputs(t)  # [1, N, 7]
        obj = raw[..., 4].float().sigmoid()
        cls_p = raw[..., 5:].float().sigmoid().max(dim=-1).values
        conf = (obj * cls_p)[0]
        maps = []
        offset = 0
        for stride in model.feature_strides:
            gh, gw = 336 // stride, 336 // stride
            n = gh * gw
            grid_map = conf[offset : offset + n].reshape(1, 1, gh, gw)
            up = torch.nn.functional.interpolate(grid_map, size=(336, 336), mode="bilinear", align_corners=False)
            maps.append(up[0, 0].cpu().numpy())
            offset += n
        return np.maximum.reduce(maps)


def compare_detections(reference: np.ndarray, actual: np.ndarray, *, allow_cutoff_ties: bool = True) -> dict:
    """Allow top-k reorderings and cutoff ties while verifying ONNX vs PyTorch parity."""
    score_tol = 2e-4
    box_tol_px = 0.2
    cutoff_tie_tol = 1e-7
    if reference.shape != actual.shape or not np.isfinite(reference).all() or not np.isfinite(actual).all():
        raise ValueError("Invalid detection shape or non-finite values in parity check")
    ref, act = reference[0], actual[0]
    if not len(ref):
        return {"max_score_delta": 0.0, "max_box_delta_px": 0.0, "checked_reference_boxes": 0, "checked_onnx_boxes": 0}
    score_delta = float(np.abs(np.sort(ref[:, 4]) - np.sort(act[:, 4])).max())
    if score_delta > score_tol:
        raise ValueError(f"ONNX top-k scores changed by up to {score_delta:.6g}")
    max_delta = 0.0
    matches_per_dir = []
    for expected, candidates in ((ref, act), (act, ref)):
        cutoff = float(expected[:, 4].min())
        unmatched = np.ones(len(candidates), dtype=bool)
        for row in expected:
            box_dists = np.abs(candidates[:, :4] - row[:4]).max(axis=1)
            matches = np.flatnonzero(
                unmatched & (candidates[:, 5] == row[5]) & (np.abs(candidates[:, 4] - row[4]) <= score_tol) & (box_dists <= box_tol_px)
            )
            if not len(matches):
                if allow_cutoff_ties and row[4] <= cutoff + cutoff_tie_tol:
                    continue
                raise ValueError(f"Missing corresponding ONNX box for class {row[5]} at score {row[4]:.6g}")
            idx = matches[box_dists[matches].argmin()]
            unmatched[idx] = False
            max_delta = max(max_delta, float(box_dists[idx]))
        matches_per_dir.append(int((~unmatched).sum()))
    if min(matches_per_dir) == 0:
        raise ValueError("No ONNX box matched, including tied top-k scores")
    return {
        "max_score_delta": score_delta,
        "max_box_delta_px": max_delta,
        "checked_reference_boxes": matches_per_dir[0],
        "checked_onnx_boxes": matches_per_dir[1],
    }


def check_mode2_onnx_parity(model, sess: ort.InferenceSession, device: torch.device) -> dict:
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    model.eval()
    rng = np.random.default_rng(20261212)
    inp_name = sess.get_inputs()[0].name
    max_sc = 0.0
    max_bx = 0.0
    for _ in range(16):
        arr = rng.random((1, 1, 336, 336), dtype=np.float32)
        (ort_out,) = sess.run(None, {inp_name: arr})
        with torch.inference_mode():
            pt_out, _ = model.export_candidates(torch.from_numpy(arr).to(device))
            pt_np = pt_out.cpu().numpy()
        diff = compare_detections(pt_np, ort_out)
        max_sc = max(max_sc, float(diff["max_score_delta"]))
        max_bx = max(max_bx, float(diff["max_box_delta_px"]))
    if max_sc >= 1e-4 or max_bx >= 1e-2:
        raise RuntimeError(f"Mode-2 PyTorch vs ONNX parity failed: score={max_sc}, box={max_bx}")
    return {"checked_crops": 16, "max_score_delta": max_sc, "max_box_delta_px": max_bx}


def track_primary_gt_trajectory(gt_frames: list[list[dict]]) -> list[tuple[int, dict | None]]:
    """Follow the t0 primary target forward cleanly (post-hoc scoring only)."""
    first_idx = next((i for i, bs in enumerate(gt_frames) if bs), None)
    if first_idx is None:
        return [(i, None) for i in range(len(gt_frames))]
    first_boxes = gt_frames[first_idx]
    b0 = min(
        first_boxes,
        key=lambda b: math.hypot(
            0.5 * (b["bbox_xyxy"][0] + b["bbox_xyxy"][2]) - CANVAS_W * 0.5,
            0.5 * (b["bbox_xyxy"][1] + b["bbox_xyxy"][3]) - CANVAS_H * 0.5,
        ),
    )
    traj: list[tuple[int, dict | None]] = [(i, None) for i in range(first_idx)] + [(first_idx, b0)]
    prev_box = b0["bbox_xyxy"]
    gap = 0
    for i in range(first_idx + 1, len(gt_frames)):
        bs = gt_frames[i]
        if not bs:
            gap += 1
            traj.append((i, None))
            continue
        pcx, pcy = 0.5 * (prev_box[0] + prev_box[2]), 0.5 * (prev_box[1] + prev_box[3])
        best_b = min(
            bs,
            key=lambda b: math.hypot(
                0.5 * (b["bbox_xyxy"][0] + b["bbox_xyxy"][2]) - pcx,
                0.5 * (b["bbox_xyxy"][1] + b["bbox_xyxy"][3]) - pcy,
            ),
        )
        bcx = 0.5 * (best_b["bbox_xyxy"][0] + best_b["bbox_xyxy"][2])
        bcy = 0.5 * (best_b["bbox_xyxy"][1] + best_b["bbox_xyxy"][3])
        if gap <= 15 and math.hypot(bcx - pcx, bcy - pcy) <= max(260.0, 2.5 * max(prev_box[2] - prev_box[0], prev_box[3] - prev_box[1])):
            traj.append((i, best_b))
            prev_box = best_b["bbox_xyxy"]
            gap = 0
        else:
            gap += 1
            traj.append((i, None))
    return traj


def evaluate_mode2_test(
    pairs: list[dict],
    source: FrameSource,
    model_mode2,
    onnx_sess: ort.InferenceSession,
    warp_cache: WarpCache | None,
    seq_bgs: dict[tuple[str, str], str],
    seq_meta: dict[tuple[str, str], dict],
    device: torch.device,
    out_dir: Path,
    progress_path: Path | None,
) -> dict:
    parity = check_mode2_onnx_parity(model_mode2, onnx_sess, device)
    print(f"[Part B Mode-2] ONNX parity OK: {parity}", flush=True)

    test_pairs = [p for p in pairs if p.get("split") == "test" and p.get("curr_status", "annotated") != "unknown"]
    by_seq: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in test_pairs:
        by_seq[(p["dataset"], p["sequence"])].append(p)

    multi_seqs = [(k, ps) for k, ps in by_seq.items() if len(ps) >= 5]
    single_seqs = [(k, ps) for k, ps in by_seq.items() if len(ps) < 5]
    multi_seqs.sort(key=lambda x: -len(x[1]))

    inp_name = onnx_sess.get_inputs()[0].name
    started = time.monotonic()

    def infer_b1(tensor_np: np.ndarray) -> np.ndarray:
        if "CUDAExecutionProvider" in onnx_sess.get_providers():
            return onnx_sess.run(None, {inp_name: tensor_np})[0]
        with torch.inference_mode():
            pts, _ = model_mode2.export_candidates(torch.from_numpy(tensor_np).to(device))
            return pts.cpu().numpy()

    real_parity_sc = []
    real_parity_bx = []

    def run_sequence_mode(items: list[dict], traj: list[tuple[int, dict | None]], use_ego: bool) -> dict:
        first_idx = next((i for i, (_, b) in enumerate(traj) if b is not None), None)
        if first_idx is None:
            tracker = CausalKalmanTracker(CANVAS_W * 0.5, CANVAS_H * 0.5, 32.0, 32.0, start_locked=False)
            seq_start = 0
        else:
            b0 = traj[first_idx][1]["bbox_xyxy"]
            tracker = CausalKalmanTracker(
                0.5 * (b0[0] + b0[2]), 0.5 * (b0[1] + b0[3]), b0[2] - b0[0], b0[3] - b0[1], start_locked=True
            )
            seq_start = first_idx + 1

        trace = []
        raw_err_x, raw_err_y = [], []
        kal_err_x, kal_err_y = [], []
        raw_jit_x, raw_jit_y = [], []
        kal_jit_x, kal_jit_y = [], []
        prev_raw_xy = None
        prev_kal_xy = (float(tracker.x[0]), float(tracker.x[1]))
        prev_gt_xy = (
            (0.5 * (traj[first_idx][1]["bbox_xyxy"][0] + traj[first_idx][1]["bbox_xyxy"][2]),
             0.5 * (traj[first_idx][1]["bbox_xyxy"][1] + traj[first_idx][1]["bbox_xyxy"][3]))
            if first_idx is not None
            else None
        )

        ap_recs = []
        gt_after_t0 = 0
        tp_target = 0
        tp_any = 0
        fp_det = 0
        hijacks = 0
        coast_total = 0
        coast_bridged_1pct = 0
        empty_false_locks = 0
        empty_eval_frames = 0
        state_counts = Counter()
        frames_survived_15 = 0
        total_tracked_frames = max(0, len(items) - seq_start)
        lost_yet = False

        for i in range(seq_start, len(items)):
            item = items[i]
            aff = None if (not use_ego or item["is_identity"]) else item["affine"]
            pred_cx, pred_cy, side, r_gate = tracker.predict(aff)
            _, tensor, left, top = extract_mode2_crop_only(item["curr"], item["curr_rect"], pred_cx, pred_cy, side)
            cands_np = infer_b1(tensor)
            if len(real_parity_sc) < 32 and (i % 17 == 0):
                (ort_np,) = onnx_sess.run(None, {inp_name: tensor})
                diff = compare_detections(cands_np, ort_np)
                real_parity_sc.append(float(diff["max_score_delta"]))
                real_parity_bx.append(float(diff["max_box_delta_px"]))
            dets_05 = decode_mode2_candidates(cands_np, left, top, side, score_floor=0.05)
            dets_25 = [d for d in dets_05 if d["score"] >= 0.25]

            hit = tracker.update(dets_25, side, r_gate)
            state_counts[tracker.state] += 1
            if not lost_yet:
                if tracker.state != "LOST":
                    frames_survived_15 += 1
                else:
                    lost_yet = True

            kcx, kcy = float(tracker.x[0]), float(tracker.x[1])
            _, prim_gt = traj[i]
            all_gt = item["gt_boxes"]

            if not all_gt:
                empty_eval_frames += 1
                if hit is not None:
                    empty_false_locks += 1
            else:
                # Score all detections >= 0.05 inside crop for in-crop AP50
                used_g = set()
                for d in dets_05:
                    best_gi, best_v = None, 0.0
                    for gi, gb in enumerate(all_gt):
                        if gi in used_g:
                            continue
                        v = iou_extended(gb["bbox_xyxy"], d["bbox_xyxy"])
                        if v >= 0.50 and v > best_v:
                            best_v, best_gi = v, gi
                    if best_gi is not None:
                        used_g.add(best_gi)
                    ap_recs.append((d["score"], best_gi is not None))

            if prim_gt is not None:
                gt_after_t0 += 1
                gbx = prim_gt["bbox_xyxy"]
                gcx, gcy = 0.5 * (gbx[0] + gbx[2]), 0.5 * (gbx[1] + gbx[3])
                if tracker.state != "LOST":
                    kal_err_x.append(abs(kcx - gcx) / CANVAS_W * 100.0)
                    kal_err_y.append(abs(kcy - gcy) / CANVAS_H * 100.0)
                    if prev_kal_xy is not None and prev_gt_xy is not None:
                        dk = (kcx - prev_kal_xy[0]) - (gcx - prev_gt_xy[0])
                        dky = (kcy - prev_kal_xy[1]) - (gcy - prev_gt_xy[1])
                        kal_jit_x.append(dk / CANVAS_W * 100.0)
                        kal_jit_y.append(dky / CANVAS_H * 100.0)
                if hit is not None:
                    hbx = hit["bbox_xyxy"]
                    hcx, hcy = 0.5 * (hbx[0] + hbx[2]), 0.5 * (hbx[1] + hbx[3])
                    raw_err_x.append(abs(hcx - gcx) / CANVAS_W * 100.0)
                    raw_err_y.append(abs(hcy - gcy) / CANVAS_H * 100.0)
                    if prev_raw_xy is not None and prev_gt_xy is not None:
                        raw_jit_x.append(((hcx - prev_raw_xy[0]) - (gcx - prev_gt_xy[0])) / CANVAS_W * 100.0)
                        raw_jit_y.append(((hcy - prev_raw_xy[1]) - (gcy - prev_gt_xy[1])) / CANVAS_H * 100.0)
                    prev_raw_xy = (hcx, hcy)
                    if iou_extended(gbx, hbx) >= 0.50:
                        tp_target += 1
                        tp_any += 1
                    else:
                        # Check if hit locked onto a distractor GT
                        if any(iou_extended(ob["bbox_xyxy"], hbx) >= 0.50 for ob in all_gt):
                            hijacks += 1
                            tp_any += 1
                        else:
                            fp_det += 1
                elif tracker.state == "COASTING":
                    coast_total += 1
                    if abs(kcx - gcx) / CANVAS_W * 100.0 <= 1.0:
                        coast_bridged_1pct += 1
                prev_gt_xy = (gcx, gcy)
            else:
                if hit is not None:
                    fp_det += 1
                prev_gt_xy = None
            prev_kal_xy = (kcx, kcy)

        surv = (frames_survived_15 / total_tracked_frames) if total_tracked_frames else 1.0
        surv_5 = ((tracker.first_miss_gt5_step - 1) / total_tracked_frames) if (tracker.first_miss_gt5_step and total_tracked_frames) else 1.0
        surv_30 = ((tracker.first_miss_gt30_step - 1) / total_tracked_frames) if (tracker.first_miss_gt30_step and total_tracked_frames) else 1.0
        return {
            "total_frames": len(items),
            "tracked_frames": total_tracked_frames,
            "gt_after_t0": gt_after_t0,
            "survival_pct": surv,
            "survival_pct_5f": surv_5,
            "survival_pct_30f": surv_30,
            "state_counts": dict(state_counts),
            "tp_target": tp_target,
            "tp_any": tp_any,
            "fp": fp_det,
            "hijacks": hijacks,
            "coast_total": coast_total,
            "coast_bridged_1pct": coast_bridged_1pct,
            "empty_eval_frames": empty_eval_frames,
            "empty_false_locks": empty_false_locks,
            "ap_recs": ap_recs,
            "raw_err_x": raw_err_x,
            "raw_err_y": raw_err_y,
            "kal_err_x": kal_err_x,
            "kal_err_y": kal_err_y,
            "raw_jit_x": raw_jit_x,
            "raw_jit_y": raw_jit_y,
            "kal_jit_x": kal_jit_x,
            "kal_jit_y": kal_jit_y,
        }

    # Aggregate results across both modes
    mode_results = {"image_plane_kalman": [], "ego_compensated_kalman": []}
    with ThreadPoolExecutor(max_workers=12) as pool:
        for s_idx, ((ds, sq), seq_ps) in enumerate(multi_seqs, start=1):
            loaded = list(pool.map(lambda p: load_pair_data(p, source, warp_cache, None), seq_ps))
            gt_frames = [it["gt_boxes"] for it in loaded]
            traj = track_primary_gt_trajectory(gt_frames)
            cat = seq_bgs.get((ds, sq), "unknown")
            meta = seq_meta.get((ds, sq), {})
            for mode_name, use_ego in (("image_plane_kalman", False), ("ego_compensated_kalman", True)):
                res = run_sequence_mode(loaded, traj, use_ego)
                res["dataset"] = ds
                res["sequence"] = sq
                res["broad_category"] = cat
                res["subtype"] = meta.get("subtype")
                mode_results[mode_name].append(res)

            elapsed = time.monotonic() - started
            write_progress(
                progress_path,
                {
                    "stage": "part_b_mode2_sequences",
                    "completed": s_idx,
                    "total": len(multi_seqs),
                    "last_seq": f"{ds}/{sq}",
                    "elapsed_s": round(elapsed, 1),
                },
            )
            print(f"[Part B Seq {s_idx}/{len(multi_seqs)}] {ds}/{sq} ({cat}, {len(seq_ps)} fr) elapsed {elapsed:.1f}s", flush=True)

    def summarize_mode(seq_list: list[dict]) -> dict:
        def agg(subset: list[dict]) -> dict:
            if not subset:
                return {"sequences": 0}
            tot_tr = sum(r["tracked_frames"] for r in subset)
            tot_gt = sum(r["gt_after_t0"] for r in subset)
            tp_t = sum(r["tp_target"] for r in subset)
            tp_a = sum(r["tp_any"] for r in subset)
            fp = sum(r["fp"] for r in subset)
            hj = sum(r["hijacks"] for r in subset)
            c_tot = sum(r["coast_total"] for r in subset)
            c_br = sum(r["coast_bridged_1pct"] for r in subset)
            emp_f = sum(r["empty_eval_frames"] for r in subset)
            emp_fl = sum(r["empty_false_locks"] for r in subset)
            sc = Counter()
            for r in subset:
                sc.update(r["state_counts"])
            all_ap = [rec for r in subset for rec in r["ap_recs"]]
            rx = [v for r in subset for v in r["raw_err_x"]]
            ry = [v for r in subset for v in r["raw_err_y"]]
            kx = [v for r in subset for v in r["kal_err_x"]]
            ky = [v for r in subset for v in r["kal_err_y"]]
            rjx = np.asarray([v for r in subset for v in r["raw_jit_x"]], dtype=np.float64)
            rjy = np.asarray([v for r in subset for v in r["raw_jit_y"]], dtype=np.float64)
            kjx = np.asarray([v for r in subset for v in r["kal_jit_x"]], dtype=np.float64)
            kjy = np.asarray([v for r in subset for v in r["kal_jit_y"]], dtype=np.float64)

            def ap101(recs, gt_n):
                if not recs or not gt_n:
                    return None
                recs_s = sorted(recs, key=lambda x: -x[0])
                tp_arr = np.asarray([x[1] for x in recs_s], dtype=bool)
                ctp = np.cumsum(tp_arr)
                cfp = np.cumsum(~tp_arr)
                pr = ctp / np.maximum(ctp + cfp, 1)
                rc = ctp / float(gt_n)
                return float(sum((float(pr[hits].max()) if len(hits := np.where(rc >= t)[0]) else 0.0) / 101.0 for t in np.linspace(0, 1, 101)))

            return {
                "sequences": len(subset),
                "total_frames": sum(r["total_frames"] for r in subset),
                "tracked_frames": tot_tr,
                "gt_after_t0": tot_gt,
                "mean_survival_pct": float(np.mean([r["survival_pct"] for r in subset])),
                "mean_survival_pct_5f": float(np.mean([r["survival_pct_5f"] for r in subset])),
                "mean_survival_pct_30f": float(np.mean([r["survival_pct_30f"] for r in subset])),
                "frame_weighted_locked_pct": ratio(sc.get("LOCKED", 0), tot_tr),
                "frame_weighted_coasting_pct": ratio(sc.get("COASTING", 0), tot_tr),
                "frame_weighted_lost_pct": ratio(sc.get("LOST", 0), tot_tr),
                "in_crop_ap50_ext": ap101(all_ap, tot_gt),
                "target_recall": ratio(tp_t, tot_gt),
                "in_track_precision": ratio(tp_a, tp_a + fp),
                "hijacks": hj,
                "hijack_rate_per_hit": ratio(hj, tp_a + fp),
                "coast_frames": c_tot,
                "coast_bridged_within_1pct_horizW": ratio(c_br, c_tot),
                "empty_frames": emp_f,
                "empty_false_lock_rate": ratio(emp_fl, emp_f),
                "raw_err_x_p50_pct_horizW": float(np.percentile(rx, 50)) if rx else None,
                "raw_err_y_p50_pct_vertH": float(np.percentile(ry, 50)) if ry else None,
                "kal_err_x_p50_pct_horizW": float(np.percentile(kx, 50)) if kx else None,
                "kal_err_x_p90_pct_horizW": float(np.percentile(kx, 90)) if kx else None,
                "kal_err_y_p50_pct_vertH": float(np.percentile(ky, 50)) if ky else None,
                "kal_err_y_p90_pct_vertH": float(np.percentile(ky, 90)) if ky else None,
                "raw_jitter_rms_x_pct_horizW": float(np.sqrt(np.mean(rjx**2))) if len(rjx) else None,
                "raw_jitter_rms_y_pct_vertH": float(np.sqrt(np.mean(rjy**2))) if len(rjy) else None,
                "kal_jitter_rms_x_pct_horizW": float(np.sqrt(np.mean(kjx**2))) if len(kjx) else None,
                "kal_jitter_rms_y_pct_vertH": float(np.sqrt(np.mean(kjy**2))) if len(kjy) else None,
            }

        per_seq_compact = [
            {
                "dataset": r["dataset"],
                "sequence": r["sequence"],
                "broad_category": r["broad_category"],
                "frames": r["total_frames"],
                "gt_after_t0": r["gt_after_t0"],
                "survival_pct": r["survival_pct"],
                "locked_pct": ratio(r["state_counts"].get("LOCKED", 0), r["tracked_frames"]),
                "target_recall": ratio(r["tp_target"], r["gt_after_t0"]),
                "hijacks": r["hijacks"],
                "kal_err_x_p50_pct_horizW": float(np.percentile(r["kal_err_x"], 50)) if r["kal_err_x"] else None,
            }
            for r in seq_list
        ]
        return {
            "overall": agg(seq_list),
            "by_background": {
                bg: agg([r for r in seq_list if r["broad_category"] == bg])
                for bg in ("sky", "busy", "no_boxes")
                if any(r["broad_category"] == bg for r in seq_list)
            },
            "per_sequence": per_seq_compact,
        }

    # Secondary held-out singleton check (perturbed handoff: +-5% horizW = +-96 px)
    single_flat = [p for _, ps in single_seqs for p in ps]
    rng = random.Random(20261212)
    single_stats = defaultdict(lambda: {"gt": 0, "crops": 0, "empty_crops": 0, "empty_fp50": 0, "empty_fp25": 0,
                                        "tp50": 0, "fp50": 0, "tp25": 0, "fp25": 0, "recs": [], "err_x": [], "err_y": []})
    with ThreadPoolExecutor(max_workers=12) as pool:
        for start in range(0, len(single_flat), 256):
            batch_ps = single_flat[start : start + 256]
            loaded = list(pool.map(lambda p: load_pair_data(p, source, None, None), batch_ps))
            for it in loaded:
                p = it["pair"]
                ds, sq = p["dataset"], p["sequence"]
                cat = seq_bgs.get((ds, sq), "unknown")
                if cat not in ("sky", "busy", "no_boxes"):
                    bgr_r = it["bgr_reduced"]
                    bxs = [b["bbox_xyxy"] for b in it["gt_boxes"]]
                    cat = infer_frame_background(bgr_r, classify_boxes_background(bgr_r, bxs, it["curr"].shape, it["curr_rect"], bxs) if bxs else [], it["curr"].shape, it["curr_rect"])
                gts = it["gt_boxes"]
                if gts:
                    b0 = gts[0]["bbox_xyxy"]
                    cx0, cy0 = 0.5 * (b0[0] + b0[2]), 0.5 * (b0[1] + b0[3])
                    side = 324 if max(b0[2] - b0[0], b0[3] - b0[1]) <= 129.6 else int(min(1216, max(324, round(2.5 * max(b0[2] - b0[0], b0[3] - b0[1])))))
                    jx = rng.uniform(-96.0, 96.0)
                    jy = rng.uniform(-96.0, 96.0)
                    _, tensor, left, top = extract_mode2_crop_only(it["curr"], it["curr_rect"], cx0 + jx, cy0 + jy, side)
                else:
                    _, tensor, left, top = extract_mode2_crop_only(it["curr"], it["curr_rect"], CANVAS_W * 0.5, CANVAS_H * 0.5, 324)

                cands_np = infer_b1(tensor)
                dets = decode_mode2_candidates(cands_np, left, top, side if gts else 324, score_floor=0.05)

                for bucket in ("overall", cat):
                    st = single_stats[bucket]
                    st["crops"] += 1
                    st["gt"] += len(gts)
                    if not gts:
                        st["empty_crops"] += 1
                        if any(d["score"] >= 0.50 for d in dets):
                            st["empty_fp50"] += 1
                        if any(d["score"] >= 0.25 for d in dets):
                            st["empty_fp25"] += 1
                    used = set()
                    for d in dets:
                        bi, bv = None, 0.0
                        for gi, gb in enumerate(gts):
                            if gi in used:
                                continue
                            v = iou_extended(gb["bbox_xyxy"], d["bbox_xyxy"])
                            if v >= 0.50 and v > bv:
                                bv, bi = v, gi
                        matched = bi is not None
                        if matched:
                            used.add(bi)
                            if d["score"] >= 0.50:
                                st["tp50"] += 1
                            if d["score"] >= 0.25:
                                st["tp25"] += 1
                                gbx = gts[bi]["bbox_xyxy"]
                                st["err_x"].append(abs(0.5 * (d["bbox_xyxy"][0] + d["bbox_xyxy"][2]) - 0.5 * (gbx[0] + gbx[2])) / CANVAS_W * 100.0)
                                st["err_y"].append(abs(0.5 * (d["bbox_xyxy"][1] + d["bbox_xyxy"][3]) - 0.5 * (gbx[1] + gbx[3])) / CANVAS_H * 100.0)
                        else:
                            if d["score"] >= 0.50:
                                st["fp50"] += 1
                            if d["score"] >= 0.25:
                                st["fp25"] += 1
                        st["recs"].append((d["score"], matched))

    def finish_singleton(st: dict) -> dict:
        recs = sorted(st["recs"], key=lambda x: -x[0])
        gt_n = st["gt"]
        ap50 = None
        if recs and gt_n:
            tp_a = np.asarray([r[1] for r in recs], dtype=bool)
            ctp, cfp = np.cumsum(tp_a), np.cumsum(~tp_a)
            pr = ctp / np.maximum(ctp + cfp, 1)
            rc = ctp / float(gt_n)
            ap50 = float(sum((float(pr[h].max()) if len(h := np.where(rc >= t)[0]) else 0.0) / 101.0 for t in np.linspace(0, 1, 101)))
        return {
            "crops": st["crops"],
            "gt": gt_n,
            "ap50_ext": ap50,
            "recall_at_0.50": ratio(st["tp50"], gt_n),
            "precision_at_0.50": ratio(st["tp50"], st["tp50"] + st["fp50"]),
            "recall_at_0.25": ratio(st["tp25"], gt_n),
            "precision_at_0.25": ratio(st["tp25"], st["tp25"] + st["fp25"]),
            "empty_crops": st["empty_crops"],
            "empty_fp_rate_at_0.50": ratio(st["empty_fp50"], st["empty_crops"]),
            "err_x_p50_pct_horizW": float(np.percentile(st["err_x"], 50)) if st["err_x"] else None,
            "err_y_p50_pct_vertH": float(np.percentile(st["err_y"], 50)) if st["err_y"] else None,
        }

    report = {
        "split": "test",
        "parity": {
            **parity,
            "real_crop_audit_count": len(real_parity_sc),
            "real_crop_max_score_delta": max(real_parity_sc) if real_parity_sc else None,
            "real_crop_max_box_delta_px": max(real_parity_bx) if real_parity_bx else None,
        },
        "elapsed_s": round(time.monotonic() - started, 2),
        "tracker_params": {"score_floor": 0.25, "coast_budget_frames": 15, "jitter_init_singletons_px": 96},
        "multi_frame_tracking": {
            mode_name: summarize_mode(seq_list) for mode_name, seq_list in mode_results.items()
        },
        "singletons_perturbed_handoff": {k: finish_singleton(v) for k, v in single_stats.items()},
    }
    (out_dir / "mode2-test-tracking-eval.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


# ------------------------------------------------------------------------- Part C: Video Rendering


def _font(size: int, bold: bool = False):
    candidates = [
        Path("/System/Library/Fonts/Supplemental") / ("Arial Bold.ttf" if bold else "Arial.ttf"),
        Path("/usr/share/fonts/truetype/dejavu") / ("DejaVuSans-Bold.ttf" if bold else "DejaVuSans.ttf"),
        Path("/usr/share/fonts/truetype/liberation") / ("LiberationSans-Bold.ttf" if bold else "LiberationSans-Regular.ttf"),
    ]
    for p in candidates:
        if p.exists():
            return ImageFont.truetype(str(p), size)
    return ImageFont.load_default(size=size)


def _overlay_heatmap(gray_u8: np.ndarray, heat_01: np.ndarray, out_size: tuple[int, int]) -> Image.Image:
    ow, oh = out_size
    g_rs = cv2.resize(gray_u8, (ow, oh), interpolation=cv2.INTER_AREA)
    h_rs = np.clip(cv2.resize(heat_01.astype(np.float32), (ow, oh), interpolation=cv2.INTER_LINEAR), 0.0, 1.0)
    backdrop = np.repeat((g_rs.astype(np.float32) * 0.72)[:, :, None], 3, axis=2)
    tint = cv2.applyColorMap(np.uint8(255.0 * h_rs), cv2.COLORMAP_INFERNO)[:, :, ::-1].astype(np.float32)
    alpha = np.minimum(0.88, 2.2 * h_rs[:, :, None])
    comp = np.uint8(np.clip(backdrop * (1.0 - alpha) + tint * alpha, 0, 255))
    return Image.fromarray(comp)


def _draw_dashed_rect(draw: ImageDraw.ImageDraw, xy: tuple[int, int, int, int], color: str, width: int = 2) -> None:
    x0, y0, x1, y1 = [int(round(v)) for v in xy]
    for x in range(x0, x1 + 1, 14):
        draw.line((x, y0, min(x + 8, x1), y0), fill=color, width=width)
        draw.line((x, y1, min(x + 8, x1), y1), fill=color, width=width)
    for y in range(y0, y1 + 1, 14):
        draw.line((x0, y, x0, min(y + 8, y1)), fill=color, width=width)
        draw.line((x1, y, x1, min(y + 8, y1)), fill=color, width=width)


def _make_chapter_card(title: str, subtitle: str, badge: str, badge_color: str, lines: list[str]) -> np.ndarray:
    canvas = Image.new("RGB", (VID_W, VID_H), BG)
    d = ImageDraw.Draw(canvas)
    d.text((90, 180), title, font=_font(56, True), fill=LIGHT)
    d.text((90, 260), subtitle, font=_font(32, False), fill=DIM)
    d.rounded_rectangle((90, 340, 320, 405), radius=10, fill=CARD_BG, outline=badge_color, width=3)
    d.text((205, 372), badge, font=_font(28, True), fill=badge_color, anchor="mm")
    d.line((90, 445, 1830, 445), fill=LINE, width=2)
    y = 490
    for ln in lines:
        d.text((90, y), ln, font=_font(28, False), fill=LIGHT)
        y += 52
    return np.asarray(canvas, dtype=np.uint8)


def select_video_window(seq_pairs: list[dict], gt_counts: list[int], length: int = 90) -> int:
    """Choose deterministic 90-frame window starting at first active target near start."""
    first_gt = next((i for i, n in enumerate(gt_counts) if n > 0), 0)
    if len(seq_pairs) <= length:
        return 0
    return min(first_gt, max(0, len(seq_pairs) - length))


def _clamp_box_xyxy(
    x0: float, y0: float, x1: float, y1: float, max_w: int, max_h: int
) -> tuple[int, int, int, int] | None:
    """Clamp float xyxy coordinates to [0, max_w-1] x [0, max_h-1]; return None if empty."""
    cx0 = max(0, min(max_w - 1, int(round(x0))))
    cy0 = max(0, min(max_h - 1, int(round(y0))))
    cx1 = max(0, min(max_w - 1, int(round(x1))))
    cy1 = max(0, min(max_h - 1, int(round(y1))))
    if cx1 <= cx0 or cy1 <= cy0:
        return None
    return cx0, cy0, cx1, cy1


def _save_contact_sheet(tiles: list[np.ndarray], out_path: Path) -> None:
    if not tiles:
        return
    tw, th = 960, 540
    sheet = Image.new("RGB", (tw * 3, th * 2), BG)
    for idx, t in enumerate(tiles[:6]):
        rs = cv2.resize(t, (tw, th), interpolation=cv2.INTER_AREA)
        sheet.paste(Image.fromarray(rs), ((idx % 3) * tw, (idx // 3) * th))
    sheet.save(out_path, quality=92)


def render_run9_7panel_frame(
    ds: str,
    sq: str,
    frame_idx: int,
    total_frames: int,
    cat: str,
    cat_col: str,
    aligned: np.ndarray,
    curr: np.ndarray,
    valid_mask: np.ndarray,
    w32_score: np.ndarray,
    props: list[dict],
    wins: list[tuple[int, int, int, int]],
    gt_boxes: list[dict],
    dets: list[dict],
    r9_tp: int,
    r9_fp: int,
    r9_fn: int,
    r9_cov: int,
    r9_gt: int,
) -> np.ndarray:
    """Compose a 1920x1080 7-panel Run 9 frame showing all 3 W32->W48 crops plus target zoom."""
    c9 = Image.new("RGB", (VID_W, VID_H), BG)
    d9 = ImageDraw.Draw(c9)
    d9.text((32, 18), f"Run 9 Test: {ds} / {sq}", font=_font(28, True), fill=LIGHT)
    d9.text(
        (32, 54),
        f"Frame {frame_idx + 1} / {total_frames}   ·   Running TP {r9_tp}  FP {r9_fp}  FN {r9_fn}   ·   Top-3 Cov {r9_cov}/{max(r9_gt, 1)}",
        font=_font(19),
        fill=DIM,
    )
    d9.text((1888, 24), f"{cat}   ·   W32 Peak {float(w32_score.max()):.2f}", font=_font(24, True), fill=cat_col, anchor="rt")

    # Row 1: 3 full-frame panels (596 x 377)
    TW1, TH1 = 596, 377
    xs1 = (32, 662, 1292)

    a_rs = cv2.resize(aligned, (TW1, TH1), interpolation=cv2.INTER_AREA)
    c_rs = cv2.resize(curr, (TW1, TH1), interpolation=cv2.INTER_AREA)
    v_rs = cv2.resize(valid_mask.astype(np.uint8), (TW1, TH1), interpolation=cv2.INTER_NEAREST) > 0
    ov = np.stack([a_rs, c_rs, c_rs], axis=2)
    ov[~v_rs] = (46, 54, 62)
    p1 = Image.fromarray(ov)

    p2 = _overlay_heatmap(curr, w32_score, (TW1, TH1))
    dp2 = ImageDraw.Draw(p2)
    for r_idx, (wx0, wy0, wx1, wy1) in enumerate(wins):
        box_p2 = _clamp_box_xyxy(
            wx0 * TW1 / CANVAS_W, wy0 * TH1 / CANVAS_H, wx1 * TW1 / CANVAS_W, wy1 * TH1 / CANVAS_H, TW1, TH1
        )
        if box_p2 is not None:
            dp2.rectangle(box_p2, outline=PROP_COLORS[r_idx % len(PROP_COLORS)], width=2)

    p3 = Image.fromarray(c_rs).convert("RGB")
    dp3 = ImageDraw.Draw(p3)
    for b in gt_boxes:
        x0, y0, x1, y1 = b["bbox_xyxy"]
        box_gt = _clamp_box_xyxy(x0 * TW1 / CANVAS_W, y0 * TH1 / CANVAS_H, x1 * TW1 / CANVAS_W, y1 * TH1 / CANVAS_H, TW1, TH1)
        if box_gt is not None:
            dp3.rectangle(box_gt, outline=CYAN_GT, width=2)
    for dt in dets:
        x0, y0, x1, y1 = dt["bbox_xyxy"]
        box_dt = _clamp_box_xyxy(x0 * TW1 / CANVAS_W, y0 * TH1 / CANVAS_H, x1 * TW1 / CANVAS_W, y1 * TH1 / CANVAS_H, TW1, TH1)
        if box_dt is not None:
            _draw_dashed_rect(dp3, box_dt, AMBER_PRED, width=2)

    row1_panels = [
        ("1. CamFlow Aligned Pair", p1),
        ("2. W32 Heatmap + Top-3 512x512 (26.7%W)", p2),
        ("3. Full 1920x1216 (Cyan=GT, Amber=W48)", p3),
    ]
    for pidx, (ttl, pim) in enumerate(row1_panels):
        px = xs1[pidx]
        d9.text((px, 92), ttl, font=_font(19, True), fill=LIGHT)
        c9.paste(pim, (px, 120))
        d9.rectangle((px, 120, px + TW1, 120 + TH1), outline=LINE, width=1)

    # Row 2: 4 square 1:1 panels (446 x 446) -> Proposals #1, #2, #3 + Target Zoom
    CW2, CH2 = 446, 446
    xs2 = (32, 502, 972, 1442)
    row2_panels: list[tuple[str, Image.Image, str, int]] = []
    for k in range(3):
        pcol = PROP_COLORS[k % len(PROP_COLORS)]
        if k < len(wins):
            wx0, wy0, wx1, wy1 = wins[k]
            cw = max(wx1 - wx0, 1)
            ch = max(wy1 - wy0, 1)
            patch_rs = cv2.resize(curr[wy0:wy1, wx0:wx1], (CW2, CH2), interpolation=cv2.INTER_AREA)
            im_c = Image.fromarray(patch_rs).convert("RGB")
            dc = ImageDraw.Draw(im_c)
            sx = CW2 / float(cw)
            sy = CH2 / float(ch)
            for b in gt_boxes:
                bx0, by0, bx1, by1 = b["bbox_xyxy"]
                if bx1 > wx0 and bx0 < wx1 and by1 > wy0 and by0 < wy1:
                    cbox = _clamp_box_xyxy((bx0 - wx0) * sx, (by0 - wy0) * sy, (bx1 - wx0) * sx, (by1 - wy0) * sy, CW2, CH2)
                    if cbox is not None:
                        dc.rectangle(cbox, outline=CYAN_GT, width=2)
            for dt in dets:
                if (k + 1) in dt.get("proposal_ranks", []):
                    bx0, by0, bx1, by1 = dt["bbox_xyxy"]
                    if bx1 > wx0 and bx0 < wx1 and by1 > wy0 and by0 < wy1:
                        cbox = _clamp_box_xyxy((bx0 - wx0) * sx, (by0 - wy0) * sy, (bx1 - wx0) * sx, (by1 - wy0) * sy, CW2, CH2)
                        if cbox is not None:
                            _draw_dashed_rect(dc, cbox, AMBER_PRED, width=2)
            ttl = f"{4 + k}. Proposal #{k + 1} (p={props[k]['score']:.2f})" if k < len(props) else f"{4 + k}. Proposal #{k + 1} (512x512)"
            row2_panels.append((ttl, im_c, pcol, 2))
        else:
            row2_panels.append((f"{4 + k}. Proposal #{k + 1} (none)", Image.new("RGB", (CW2, CH2), CARD_BG), LINE, 1))

    # Panel 7: Square Target Zoom
    ref_box = (
        gt_boxes[0]["bbox_xyxy"]
        if gt_boxes
        else (dets[0]["bbox_xyxy"] if dets else [CANVAS_W * 0.4, CANVAS_H * 0.4, CANVAS_W * 0.6, CANVAS_H * 0.6])
    )
    rcx, rcy = 0.5 * (ref_box[0] + ref_box[2]), 0.5 * (ref_box[1] + ref_box[3])
    zw = min(CANVAS_H, max(180, int(round(4.0 * max(ref_box[2] - ref_box[0], ref_box[3] - ref_box[1])))))
    zh = zw
    zx0 = max(0, min(CANVAS_W - zw, int(round(rcx - zw * 0.5))))
    zy0 = max(0, min(CANVAS_H - zh, int(round(rcy - zh * 0.5))))
    z_rs = cv2.resize(
        curr[zy0 : zy0 + zh, zx0 : zx0 + zw],
        (CW2, CH2),
        interpolation=cv2.INTER_NEAREST if zw < 280 else cv2.INTER_LINEAR,
    )
    p7 = Image.fromarray(z_rs).convert("RGB")
    dp7 = ImageDraw.Draw(p7)
    for b in gt_boxes:
        bx0, by0, bx1, by1 = b["bbox_xyxy"]
        if bx1 > zx0 and bx0 < zx0 + zw and by1 > zy0 and by0 < zy0 + zh:
            zbox = _clamp_box_xyxy((bx0 - zx0) * CW2 / zw, (by0 - zy0) * CH2 / zh, (bx1 - zx0) * CW2 / zw, (by1 - zy0) * CH2 / zh, CW2, CH2)
            if zbox is not None:
                dp7.rectangle(zbox, outline=CYAN_GT, width=3)
    for dt in dets:
        bx0, by0, bx1, by1 = dt["bbox_xyxy"]
        if bx1 > zx0 and bx0 < zx0 + zw and by1 > zy0 and by0 < zy0 + zh:
            zbox = _clamp_box_xyxy((bx0 - zx0) * CW2 / zw, (by0 - zy0) * CH2 / zh, (bx1 - zx0) * CW2 / zw, (by1 - zy0) * CH2 / zh, CW2, CH2)
            if zbox is not None:
                _draw_dashed_rect(dp7, zbox, AMBER_PRED, width=3)
    row2_panels.append((f"7. Target Zoom ({zw}x{zh} px)", p7, LINE, 1))

    for pidx, (ttl, pim, bcol, bw) in enumerate(row2_panels):
        px = xs2[pidx]
        d9.text((px, 522), ttl, font=_font(19, True), fill=LIGHT)
        c9.paste(pim, (px, 550))
        d9.rectangle((px, 550, px + CW2, 550 + CH2), outline=bcol, width=bw)

    d9.text(
        (32, 1024),
        "Cyan solid = GT  |  Amber dashed = W48 score>=0.35  |  Green / Amber / Mauve = W32 Top-3 512x512 proposals (26.67% horizW x 42.11% vertH)",
        font=_font(19),
        fill=DIM,
    )
    return np.asarray(c9, dtype=np.uint8)


def _step_run9_video_frame(
    ds: str,
    sq: str,
    frame_idx: int,
    total_frames: int,
    cat: str,
    cat_col: str,
    it: dict,
    model32,
    model48,
    device: torch.device,
    stats: dict[str, int],
) -> np.ndarray:
    """Run Run 9 inference for one frame, accumulate stats in-place, and render its 7-panel image."""
    aligned, curr = it["aligned"], it["curr"]
    valid_mask, curr_rect, gt_boxes = it["valid"], it["curr_rect"], it["gt_boxes"]
    valid_low = combined_content_mask(aligned, curr, valid_mask, stride=config.STRIDE, content_rect=curr_rect).numpy()[0].astype(bool)
    valid_full = cv2.resize(valid_low.astype(np.uint8), None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST).astype(bool)[
        : curr.shape[0], : curr.shape[1]
    ]
    w32_out = w32_predict(model32, aligned, curr, device=device)
    props = select_proposals(
        w32_out["score"], w32_out["class"], curr.shape, count=3, separation=config.PROPOSAL_SEPARATION, valid_mask=valid_full
    )
    wins = frame_windows(curr.shape, props)
    dets = w48_predict_batch(model48, aligned, curr, wins, device=device)
    asg, unm = match_boxes(gt_boxes, dets)
    stats["tp"] += len(asg)
    stats["fp"] += len(unm)
    stats["fn"] += len(gt_boxes) - len(asg)
    stats["gt"] += len(gt_boxes)
    stats["cov"] += sum(box_center_in_windows(b["bbox_xyxy"], wins) for b in gt_boxes)
    return render_run9_7panel_frame(
        ds, sq, frame_idx, total_frames, cat, cat_col,
        aligned, curr, valid_mask, w32_out["score"], props, wins, gt_boxes, dets,
        stats["tp"], stats["fp"], stats["fn"], stats["cov"], stats["gt"],
    )


def render_run9_video_only(
    pairs: list[dict],
    source: FrameSource,
    model32,
    model48,
    warp_cache: WarpCache | None,
    aligner: CamFlowAligner | None,
    seq_bgs: dict[tuple[str, str], str],
    device: torch.device,
    out_dir: Path,
    progress_path: Path | None,
    clip_frames: int = 90,
) -> dict:
    """Render only the 7-panel Run 9 held-out test video and refreshed 3x2 contact sheet."""
    by_seq: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in pairs:
        if p.get("split") == "test" and p.get("curr_status", "annotated") != "unknown":
            by_seq[(p["dataset"], p["sequence"])].append(p)

    run9_mp4 = out_dir / "run9-test-heatmap-bbox-sky-vs-busy-7panel.mp4"
    vw_run9 = H264PipeWriter(run9_mp4)
    cs_run9_tiles: list[np.ndarray] = []
    clip_summaries = []

    for c_idx, (ds, sq) in enumerate(TARGET_VIDEO_CLIPS, start=1):
        seq_ps = by_seq.get((ds, sq), [])
        if not seq_ps:
            continue
        loaded = [load_pair_data(p, source, warp_cache, aligner) for p in seq_ps[: max(clip_frames, 120)]]
        gt_frames = [it["gt_boxes"] for it in loaded]
        win_start = select_video_window(seq_ps[: len(loaded)], [len(g) for g in gt_frames], length=clip_frames)
        win_end = min(len(loaded), win_start + clip_frames)
        cat = seq_bgs.get((ds, sq), "unknown").upper()
        cat_col = CYAN_GT if cat == "SKY" else AMBER_PRED

        write_progress(
            progress_path,
            {"stage": "rendering_run9_7panel", "completed": c_idx - 1, "total": len(TARGET_VIDEO_CLIPS), "clip": f"{ds}/{sq}"},
        )
        card9 = _make_chapter_card(
            f"Run 9 Test Showcase  ·  Clip {c_idx} / {len(TARGET_VIDEO_CLIPS)}",
            f"{ds}  /  {sq}",
            f"{cat} SEQUENCE",
            cat_col,
            [
                f"Window: frames {win_start + 1}..{win_end} of {len(seq_ps)} held-out test frames (1920x1216)",
                "Models: CamFlow + W32 best.pt (step 160,000) + W48 best.pt (step 146,875)",
                "7-panel view: CamFlow, W32 heatmap, full detections, all 3 W48 512x512 crops & target zoom",
            ],
        )
        vw_run9.write_frame(card9, repeat=VID_FPS * 2)

        stats = {"tp": 0, "fp": 0, "fn": 0, "cov": 0, "gt": 0}
        mid_idx = (win_start + win_end) // 2
        for i in range(win_start, win_end):
            arr9 = _step_run9_video_frame(
                ds, sq, i, len(seq_ps), cat, cat_col, loaded[i], model32, model48, device, stats
            )
            vw_run9.write_frame(arr9)
            if i == mid_idx:
                cs_run9_tiles.append(arr9.copy())
        clip_summaries.append({
            "dataset": ds, "sequence": sq, "category": cat, "window": [win_start, win_end],
            "run9_tp": stats["tp"], "run9_fp": stats["fp"], "run9_fn": stats["fn"],
        })

    vw_run9.close()
    _save_contact_sheet(cs_run9_tiles, out_dir / "contact_sheet_run9_test.png")
    return {"clips": clip_summaries, "run9_mp4": str(run9_mp4)}


def render_videos(
    pairs: list[dict],
    source: FrameSource,
    model32,
    model48,
    model_mode2,
    onnx_sess,
    warp_cache: WarpCache | None,
    aligner: CamFlowAligner | None,
    seq_bgs: dict[tuple[str, str], str],
    device: torch.device,
    out_dir: Path,
    progress_path: Path | None,
    clip_frames: int = 90,
) -> dict:
    by_seq: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in pairs:
        if p.get("split") == "test" and p.get("curr_status", "annotated") != "unknown":
            by_seq[(p["dataset"], p["sequence"])].append(p)

    run9_mp4 = out_dir / "run9-test-heatmap-bbox-sky-vs-busy-7panel.mp4"
    mode2_mp4 = out_dir / "mode2-run7-test-locked-tracker-sky-vs-busy.mp4"
    vw_run9 = H264PipeWriter(run9_mp4)
    vw_m2 = H264PipeWriter(mode2_mp4)
    cs_run9_tiles = []
    cs_m2_tiles = []

    inp_name = onnx_sess.get_inputs()[0].name
    clip_summaries = []

    for c_idx, (ds, sq) in enumerate(TARGET_VIDEO_CLIPS, start=1):
        seq_ps = by_seq.get((ds, sq), [])
        if not seq_ps:
            continue
        loaded = [load_pair_data(p, source, warp_cache, aligner) for p in seq_ps[: max(clip_frames, 120)]]
        gt_frames = [it["gt_boxes"] for it in loaded]
        traj = track_primary_gt_trajectory(gt_frames)
        win_start = select_video_window(seq_ps[: len(loaded)], [len(g) for g in gt_frames], length=clip_frames)
        win_end = min(len(loaded), win_start + clip_frames)
        cat = seq_bgs.get((ds, sq), "unknown").upper()
        cat_col = CYAN_GT if cat == "SKY" else AMBER_PRED

        write_progress(
            progress_path,
            {"stage": "part_c_rendering_videos", "completed": c_idx - 1, "total": len(TARGET_VIDEO_CLIPS), "clip": f"{ds}/{sq}"},
        )

        # Write 2s chapter cards to both videos
        card9 = _make_chapter_card(
            f"Run 9 Test Showcase  ·  Clip {c_idx} / {len(TARGET_VIDEO_CLIPS)}",
            f"{ds}  /  {sq}",
            f"{cat} SEQUENCE",
            cat_col,
            [
                f"Window: frames {win_start + 1}..{win_end} of {len(seq_ps)} held-out test frames (1920x1216)",
                "Models: CamFlow + W32 best.pt (step 160,000) + W48 best.pt (step 146,875)",
                "7-panel view: CamFlow, W32 heatmap, full detections, all 3 W48 512x512 crops & target zoom",
            ],
        )
        card2 = _make_chapter_card(
            f"Mode-2 Run 7 Tracker Showcase  ·  Clip {c_idx} / {len(TARGET_VIDEO_CLIPS)}",
            f"{ds}  /  {sq}",
            f"{cat} SEQUENCE",
            cat_col,
            [
                f"Window: frames {win_start + 1}..{win_end} of {len(seq_ps)} held-out test frames (1920x1216)",
                "Model: gray-boxes-b1-small.onnx (Epoch 13, 336x336 single-frame grayscale crop)",
                "Causal launch-locked Kalman filter: 324x324 crop (16.88% horizW x 26.64% vertH), 1s coast",
            ],
        )
        vw_run9.write_frame(card9, repeat=VID_FPS * 2)
        vw_m2.write_frame(card2, repeat=VID_FPS * 2)

        # Run causal Mode-2 tracker from sequence t0 cleanly
        first_idx = next((i for i, (_, b) in enumerate(traj) if b is not None), 0)
        b0 = traj[first_idx][1]["bbox_xyxy"] if traj[first_idx][1] is not None else [CANVAS_W * 0.5 - 16, CANVAS_H * 0.5 - 16, CANVAS_W * 0.5 + 16, CANVAS_H * 0.5 + 16]
        tracker = CausalKalmanTracker(
            0.5 * (b0[0] + b0[2]), 0.5 * (b0[1] + b0[3]), b0[2] - b0[0], b0[3] - b0[1], start_locked=True
        )

        # Track telemetry history for strip plot + running Run 9 stats
        stats = {"tp": 0, "fp": 0, "fn": 0, "cov": 0, "gt": 0}
        m2_hist_gt_x, m2_hist_k_x, m2_hist_r_x, m2_hist_conf, m2_hist_state = [], [], [], [], []
        mid_idx = (win_start + win_end) // 2

        for i in range(win_end):
            it = loaded[i]
            curr = it["curr"]
            curr_rect = it["curr_rect"]
            gt_boxes = it["gt_boxes"]
            _, prim_gt = traj[i]

            # Update tracker causally for t > first_idx
            m2_det_all = []
            m2_hit = None
            pred_cx, pred_cy, side, r_gate = (float(tracker.x[0]), float(tracker.x[1]), tracker.crop_side(), 80.0)
            m2_canvas = np.full((336, 336), 114, dtype=np.uint8)
            m2_tensor = np.zeros((1, 1, 336, 336), dtype=np.float32)
            crop_left, crop_top = 0, 0
            if i == first_idx:
                pass
            elif i > first_idx:
                pred_cx, pred_cy, side, r_gate = tracker.predict(None)
                m2_canvas, m2_tensor, crop_left, crop_top = extract_mode2_crop_only(curr, curr_rect, pred_cx, pred_cy, side)
                (cands_np,) = onnx_sess.run(None, {inp_name: m2_tensor})
                m2_det_all = decode_mode2_candidates(cands_np, crop_left, crop_top, side, score_floor=0.25)
                m2_hit = tracker.update(m2_det_all, side, r_gate)

            if i < win_start:
                continue

            # ---- Run 9 Inference + 7-panel 1080p Render ----
            arr9 = _step_run9_video_frame(
                ds, sq, i, len(seq_ps), cat, cat_col, it, model32, model48, device, stats
            )
            vw_run9.write_frame(arr9)
            if i == mid_idx:
                cs_run9_tiles.append(arr9.copy())

            # ---- Mode-2 Locked Tracker 1080p Render ----
            hm_m2 = mode2_spatial_heatmap(model_mode2, m2_tensor, device) if i > first_idx else np.zeros((336, 336), dtype=np.float32)
            cm2 = Image.new("RGB", (VID_W, VID_H), BG)
            dm2 = ImageDraw.Draw(cm2)
            st_col = GREEN_LOCK if tracker.state == "LOCKED" else (AMBER_PRED if tracker.state == "COASTING" else CORAL_LOST)
            kcx, kcy = float(tracker.x[0]), float(tracker.x[1])
            err_pct_w = abs(kcx - 0.5 * (prim_gt["bbox_xyxy"][0] + prim_gt["bbox_xyxy"][2])) / CANVAS_W * 100.0 if prim_gt else 0.0
            err_pct_h = abs(kcy - 0.5 * (prim_gt["bbox_xyxy"][1] + prim_gt["bbox_xyxy"][3])) / CANVAS_H * 100.0 if prim_gt else 0.0

            dm2.text((32, 22), f"Mode-2 Run 7 Locked Tracker: {ds} / {sq}", font=_font(30, True), fill=LIGHT)
            dm2.text((32, 58), f"Frame {i + 1} / {len(seq_ps)}   ·   Crop {side}x{side} ({100*side/CANVAS_W:.1f}% horizW)   ·   Bearing err ({err_pct_w:.2f}%W, {err_pct_h:.2f}%H)", font=_font(20), fill=DIM)
            dm2.text((1888, 30), f"{cat}   ·   STATE: {tracker.state}", font=_font(24, True), fill=st_col, anchor="rt")

            # Left main scene (1120 x 709)
            MW, MH = 1120, 709
            scene = Image.fromarray(cv2.resize(curr, (MW, MH), interpolation=cv2.INTER_AREA)).convert("RGB")
            ds_sc = ImageDraw.Draw(scene)
            # Draw causal moving window
            if i > first_idx:
                ds_sc.rectangle((crop_left * MW / CANVAS_W, crop_top * MH / CANVAS_H, (crop_left + side) * MW / CANVAS_W, (crop_top + side) * MH / CANVAS_H), outline=st_col, width=3)
                gx_r = r_gate * MW / CANVAS_W
                gy_r = r_gate * MH / CANVAS_H
                ds_sc.ellipse((pred_cx * MW / CANVAS_W - gx_r, pred_cy * MH / CANVAS_H - gy_r, pred_cx * MW / CANVAS_W + gx_r, pred_cy * MH / CANVAS_H + gy_r), outline=st_col, width=1)
            for b in gt_boxes:
                bx0, by0, bx1, by1 = b["bbox_xyxy"]
                ds_sc.rectangle((bx0 * MW / CANVAS_W, by0 * MH / CANVAS_H, bx1 * MW / CANVAS_W, by1 * MH / CANVAS_H), outline=CYAN_GT, width=2)
            if m2_hit is not None:
                hx0, hy0, hx1, hy1 = m2_hit["bbox_xyxy"]
                _draw_dashed_rect(ds_sc, (hx0 * MW / CANVAS_W, hy0 * MH / CANVAS_H, hx1 * MW / CANVAS_W, hy1 * MH / CANVAS_H), AMBER_PRED, width=2)
            # Smoothed bearing crosshair
            kmx, kmy = kcx * MW / CANVAS_W, kcy * MH / CANVAS_H
            ds_sc.line((kmx - 14, kmy, kmx + 14, kmy), fill=st_col, width=2)
            ds_sc.line((kmx, kmy - 14, kmx, kmy + 14), fill=st_col, width=2)
            cm2.paste(scene, (32, 98))
            dm2.rectangle((32, 98, 32 + MW, 98 + MH), outline=LINE, width=1)

            # Top-right A: 336x336 Mode-2 crop input + detections + gate circle
            CR_W = 336
            cr_im = Image.fromarray(m2_canvas).convert("RGB")
            dcr = ImageDraw.Draw(cr_im)
            dcr.rectangle((6, 6, 330, 330), outline=LINE, width=1)
            if i > first_idx:
                sc_c = 324.0 / float(side)
                gcx_c = 6.0 + (pred_cx - crop_left) * sc_c
                gcy_c = 6.0 + (pred_cy - crop_top) * sc_c
                gr_c = r_gate * sc_c
                dcr.ellipse((gcx_c - gr_c, gcy_c - gr_c, gcx_c + gr_c, gcy_c + gr_c), outline=st_col, width=1)
            for dt in m2_det_all:
                cxy = dt["crop_xyxy"]
                _draw_dashed_rect(dcr, tuple(cxy), AMBER_PRED, width=2)
                dcr.text((int(cxy[0]), max(2, int(cxy[1]) - 14)), f"{dt['score']:.2f}", font=_font(12, True), fill=AMBER_PRED)
            dm2.text((1190, 96), f"336x336 b1 Crop Input ({side}x{side} + 6px 114 pad)", font=_font(18, True), fill=LIGHT)
            cm2.paste(cr_im, (1190, 124))
            dm2.rectangle((1190, 124, 1190 + CR_W, 124 + CR_W), outline=LINE, width=1)

            # Top-right B: 336x336 YOLOX spatial confidence heatmap
            hm_im = _overlay_heatmap(m2_canvas, hm_m2, (CR_W, CR_W))
            dm2.text((1552, 96), f"Mode-2 YOLOX Map (peak {float(hm_m2.max()):.2f})", font=_font(18, True), fill=LIGHT)
            cm2.paste(hm_im, (1552, 124))
            dm2.rectangle((1552, 124, 1552 + CR_W, 124 + CR_W), outline=LINE, width=1)

            # Right telemetry box
            dm2.rounded_rectangle((1190, 480, 1888, 807), radius=8, fill=CARD_BG, outline=LINE, width=2)
            dm2.text((1210, 496), "Causal Mode-2 Tracker Telemetry", font=_font(22, True), fill=LIGHT)
            t_lines = [
                f"Kalman Bearing : {kcx / CANVAS_W * 100:.2f}% horizW  |  {kcy / CANVAS_H * 100:.2f}% vertH",
                f"Velocity Est.  : {tracker.x[2]:+.1f} px/fr X  |  {tracker.x[3]:+.1f} px/fr Y",
                f"Est. Box Size  : {tracker.smooth_w:.1f}x{tracker.smooth_h:.1f} px ({tracker.smooth_w / CANVAS_W * 100:.2f}% horizW)",
                f"Raw b1 Hit     : {m2_hit['label']} ({m2_hit['score']:.2f})" if m2_hit else f"Raw b1 Hit     : NONE (miss {tracker.miss_count} / 15)",
                f"Gate Radius    : +/- {r_gate:.1f} px (+/- {r_gate / CANVAS_W * 100:.2f}% horizW)",
                f"Legend         : Cyan=GT | Green/Amber=Crop & Bearing | Amber dash=b1",
            ]
            ty = 538
            for tl in t_lines:
                dm2.text((1210, ty), tl, font=_font(18), fill=DIM if "Legend" in tl else LIGHT)
                ty += 42

            # Bottom strip chart: Bearing % horizW & Confidence
            m2_hist_gt_x.append((0.5 * (prim_gt["bbox_xyxy"][0] + prim_gt["bbox_xyxy"][2]) / CANVAS_W * 100.0) if prim_gt else None)
            m2_hist_k_x.append(kcx / CANVAS_W * 100.0)
            m2_hist_r_x.append((0.5 * (m2_hit["bbox_xyxy"][0] + m2_hit["bbox_xyxy"][2]) / CANVAS_W * 100.0) if m2_hit else None)
            m2_hist_conf.append(float(m2_hit["score"]) if m2_hit else 0.0)
            m2_hist_state.append(tracker.state)

            sx0, sy0, sx1, sy1 = 32, 830, 1888, 1045
            dm2.rounded_rectangle((sx0, sy0, sx1, sy1), radius=8, fill=CARD_BG, outline=LINE, width=2)
            dm2.text((50, 838), "Horizontal Bearing (% of 1920 horizW): Cyan=GT, Green=Kalman Smoothed, Amber=Raw b1, Shaded=COASTING", font=_font(18, True), fill=LIGHT)
            n_h = len(m2_hist_k_x)
            for k in range(n_h):
                xp = sx0 + 40 + int(k * (sx1 - sx0 - 80) / max(clip_frames - 1, 1))
                if m2_hist_state[k] == "COASTING":
                    dm2.line((xp, sy0 + 36, xp, sy1 - 14), fill="#3b2f1c", width=10)
            for k in range(1, n_h):
                x_prev = sx0 + 40 + int((k - 1) * (sx1 - sx0 - 80) / max(clip_frames - 1, 1))
                x_cur = sx0 + 40 + int(k * (sx1 - sx0 - 80) / max(clip_frames - 1, 1))
                if m2_hist_gt_x[k - 1] is not None and m2_hist_gt_x[k] is not None:
                    dm2.line((x_prev, sy1 - 16 - m2_hist_gt_x[k - 1] * 1.65, x_cur, sy1 - 16 - m2_hist_gt_x[k] * 1.65), fill=CYAN_GT, width=3)
                dm2.line((x_prev, sy1 - 16 - m2_hist_k_x[k - 1] * 1.65, x_cur, sy1 - 16 - m2_hist_k_x[k] * 1.65), fill=GREEN_LOCK, width=2)
            for k in range(n_h):
                if m2_hist_r_x[k] is not None:
                    xp = sx0 + 40 + int(k * (sx1 - sx0 - 80) / max(clip_frames - 1, 1))
                    yp = sy1 - 16 - m2_hist_r_x[k] * 1.65
                    dm2.ellipse((xp - 3, yp - 3, xp + 3, yp + 3), fill=AMBER_PRED)

            arrm2 = np.asarray(cm2, dtype=np.uint8)
            vw_m2.write_frame(arrm2)
            if i == mid_idx:
                cs_m2_tiles.append(arrm2.copy())

        clip_summaries.append({"dataset": ds, "sequence": sq, "category": cat, "window": [win_start, win_end], "run9_tp": stats["tp"], "run9_fp": stats["fp"], "run9_fn": stats["fn"], "m2_end_state": tracker.state})

    vw_run9.close()
    vw_m2.close()

    _save_contact_sheet(cs_run9_tiles, out_dir / "contact_sheet_run9_test.png")
    _save_contact_sheet(cs_m2_tiles, out_dir / "contact_sheet_mode2_test.png")
    return {"clips": clip_summaries, "run9_mp4": str(run9_mp4), "mode2_mp4": str(mode2_mp4)}


# ------------------------------------------------------------------------- Local Self-Test & CLI


def run_smoke_test() -> None:
    """Fast CPU unit check of Kalman tracker, H.264 encoder, and heatmap drawing."""
    print("[smoke-test] checking CausalKalmanTracker...", flush=True)
    tr = CausalKalmanTracker(500.0, 400.0, 20.0, 20.0, start_locked=True)
    for t in range(1, 10):
        px, py, side, rg = tr.predict()
        assert side == 324 and 48.0 <= rg <= 0.45 * side
        if t == 5:
            tr.update([], side, rg)
            assert tr.state == "COASTING"
        else:
            tx = 500.0 + 18.0 * t
            tr.update([{"bbox_xyxy": [tx - 10, 390, tx + 10, 410], "score": 0.85, "class": 1, "label": "non-bird"}], side, rg)
            assert tr.state == "LOCKED"
    assert abs(tr.x[2] - 18.0) < 4.0, f"Unexpected estimated vx={tr.x[2]}"

    # Regression check: empty/no_boxes sequence with zero LOCKED frames
    tr_empty = CausalKalmanTracker(CANVAS_W * 0.5, CANVAS_H * 0.5, 32.0, 32.0, start_locked=False)
    empty_counts = {}
    px, py, s_e, rg_e = tr_empty.predict()
    tr_empty.update([], s_e, rg_e)
    empty_counts[tr_empty.state] = 1
    assert ratio(empty_counts.get("LOCKED", 0), 1) == 0.0

    print("[smoke-test] checking _overlay_heatmap and _make_chapter_card...", flush=True)
    ov = _overlay_heatmap(np.full((64, 64), 120, dtype=np.uint8), np.random.rand(16, 16).astype(np.float32), (320, 180))
    assert ov.size == (320, 180)
    card = _make_chapter_card("Title", "Sub", "SKY", CYAN_GT, ["Line 1", "Line 2"])
    assert card.shape == (VID_H, VID_W, 3)

    print("[smoke-test] checking render_run9_7panel_frame...", flush=True)
    syn_img = np.full((CANVAS_H, CANVAS_W), 96, dtype=np.uint8)
    syn_valid = np.ones((CANVAS_H, CANVAS_W), dtype=bool)
    syn_score = np.zeros((CANVAS_H, CANVAS_W), dtype=np.float32)
    syn_score[300, 500] = 0.91
    syn_props = [
        {"rank": 1, "peak_xy": [500, 300], "score": 0.91, "class": 1, "crop_xyxy": [244, 44, 756, 556]},
        {"rank": 2, "peak_xy": [1100, 600], "score": 0.42, "class": 1, "crop_xyxy": [844, 344, 1356, 856]},
    ]
    syn_wins = [(244, 44, 756, 556), (844, 344, 1356, 856)]
    syn_gt = [{"class": "non-bird", "bbox_xyxy": [488.0, 290.0, 512.0, 310.0]}]
    syn_det = [{"bbox_xyxy": [489.0, 291.0, 513.0, 311.0], "confidence": 0.88, "class": 1, "label": "non-bird", "proposal_ranks": [1]}]
    syn_panel = render_run9_7panel_frame(
        "SYNTH", "seq0", 5, 90, "SKY", CYAN_GT,
        syn_img, syn_img, syn_valid, syn_score, syn_props, syn_wins, syn_gt, syn_det,
        4, 1, 0, 5, 5,
    )
    assert syn_panel.shape == (VID_H, VID_W, 3) and syn_panel.dtype == np.uint8

    print("[smoke-test] checking H264PipeWriter...", flush=True)
    with tempfile.TemporaryDirectory() as tmp:
        out_mp4 = Path(tmp) / "smoke.mp4"
        vw = H264PipeWriter(out_mp4, width=320, height=180, fps=6)
        frame = np.zeros((180, 320, 3), dtype=np.uint8)
        frame[:, :, 1] = 140
        vw.write_frame(frame, repeat=3)
        vw.close()
        cap = cv2.VideoCapture(str(out_mp4))
        assert cap.isOpened() and int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) == 3
        cap.release()
    print("[smoke-test] ALL PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--checkpoints-dir", type=Path, default=Path("/home/run9-jarvis/outputs/checkpoints"))
    parser.add_argument("--pairs", type=Path, default=Path("/home/run9-jarvis/manifests/run9-pairs.jsonl"))
    parser.add_argument("--trainable", type=Path, default=Path("/home/run9-jarvis/trainable"))
    parser.add_argument("--manifest", type=Path, default=Path("/home/run9-jarvis/manifests/train.jsonl"))
    parser.add_argument("--warp-cache", type=Path, default=Path("/home/run9-jarvis/outputs/warp-cache.jsonl"))
    parser.add_argument("--backgrounds", type=Path, default=Path("/home/run9-jarvis/manifests/sequence-backgrounds.json"))
    parser.add_argument("--mode2-ckpt", type=Path, default=Path("/home/mode2-eval/best_checkpoint.pt"))
    parser.add_argument("--mode2-onnx", type=Path, default=Path("/home/mode2-eval/gray-boxes-b1-small.onnx"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/run9-jarvis/outputs/test-report"))
    parser.add_argument("--clip-frames", type=int, default=90)
    parser.add_argument("--skip-part-a", action="store_true")
    parser.add_argument("--render-run9-7panel-only", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return

    args.out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False

    pairs = load_pairs(args.pairs, split="test")
    source = FrameSource(args.trainable, manifest_jsonl=args.manifest if args.manifest.is_file() else None)
    warp_cache = WarpCache(args.warp_cache) if args.warp_cache.is_file() else None
    seq_bgs = load_sequence_backgrounds(args.backgrounds)

    aligner = CamFlowAligner(device=device)
    model32, model48 = load_eval_models(RunConfig(), args.checkpoints_dir, device)

    if args.render_run9_7panel_only:
        progress_7p = args.out_dir / "progress-run9-7panel.json"
        print(f"[run9-7panel-only] device={device}, pairs={len(pairs)}", flush=True)
        vid_res = render_run9_video_only(
            pairs, source, model32, model48, warp_cache, aligner, seq_bgs, device, args.out_dir, progress_7p, clip_frames=args.clip_frames
        )
        write_progress(progress_7p, {"stage": "complete", "videos": vid_res})
        print("[RUN9 7-PANEL COMPLETE]", json.dumps(vid_res, indent=2), flush=True)
        return

    from models import build_model

    progress_path = args.out_dir / "progress.json"
    bg_payload = json.loads(args.backgrounds.read_text()) if args.backgrounds.is_file() else {}
    seq_meta = {(r["dataset"], r["sequence"]): r for r in bg_payload.get("sequences", [])}

    m2_payload = torch.load(args.mode2_ckpt, map_location="cpu", weights_only=True)
    model_mode2 = build_model(m2_payload["config"])
    model_mode2.load_state_dict(m2_payload["model"], strict=True)
    model_mode2.eval().to(device)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 8
    opts.inter_op_num_threads = 1
    providers = [p for p in ("CUDAExecutionProvider", "CPUExecutionProvider") if p in ort.get_available_providers()]
    onnx_sess = ort.InferenceSession(str(args.mode2_onnx), sess_options=opts, providers=providers)
    print(f"[setup] device={device}, ort_providers={onnx_sess.get_providers()}, pairs={len(pairs)}", flush=True)

    if args.skip_part_a:
        run9_res = json.loads((args.out_dir / "run9-test-full-eval.json").read_text())
        print(f"[Part A skipped] loaded existing run9-test-full-eval.json (ap50={run9_res['ap50']:.4f})", flush=True)
    else:
        run9_res, _w32_res = evaluate_run9_test(
            pairs, source, model32, model48, warp_cache, aligner, seq_bgs, seq_meta, device, args.out_dir, progress_path
        )
    m2_res = evaluate_mode2_test(
        pairs, source, model_mode2, onnx_sess, warp_cache, seq_bgs, seq_meta, device, args.out_dir, progress_path
    )
    vid_res = render_videos(
        pairs, source, model32, model48, model_mode2, onnx_sess, warp_cache, aligner, seq_bgs, device, args.out_dir, progress_path, clip_frames=args.clip_frames
    )

    write_progress(
        progress_path,
        {
            "stage": "complete",
            "run9_ap50": run9_res["ap50"],
            "mode2_sky_survival": m2_res["multi_frame_tracking"]["image_plane_kalman"]["by_background"].get("sky", {}).get("mean_survival_pct"),
            "mode2_busy_survival": m2_res["multi_frame_tracking"]["image_plane_kalman"]["by_background"].get("busy", {}).get("mean_survival_pct"),
            "videos": vid_res,
        },
    )
    print("[ALL COMPLETE]", json.dumps({"run9_ap50": run9_res["ap50"], "videos": vid_res}, indent=2), flush=True)


if __name__ == "__main__":
    main()
