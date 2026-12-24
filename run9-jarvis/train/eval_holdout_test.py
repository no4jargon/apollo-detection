#!/usr/bin/env python3
"""Held-out `test`-split evaluation for Run 9 (W32+W48) and Mode-2 (336x336).

Part A: Single-pass Run 9 evaluation across the frozen `test` split (~11,384
pairs) scored in memory at both `score >= 0.40` (locked deployment threshold)
and `score >= 0.35` (apples-to-apples comparison with `val`), broken down by
overall, frame background (`sky`/`busy`/`no_boxes`), annular box background
(`sky`/`busy`), dataset, and horizontal-FOV angular size buckets (`<0.83%`,
`0.83%–1.67%`, `1.67%–3.33%`, `>=3.33%` of `1920` horizontal width).

Part B: Deterministic Mode-2 `test`-split crop suite (`1,536` native `324x324` +
`1,024` looming multi-scale + `1,536` background = `4,096` crops) scored via
`evaluate_mode2_val` (`0.50` locked threshold and `0.20` recall comparison).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import DataLoader

RUN9_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = RUN9_DIR.parent
if str(RUN9_DIR) not in sys.path:
    sys.path.insert(0, str(RUN9_DIR))

from train import config as r9_config
from train.camflow_align import CamFlowAligner, WarpCache, warp_previous
from train.config import RunConfig, load_pairs
from train.datasets import FrameSource, pair_key
from train.eval import (
    BACKGROUND_BUCKETS,
    DET_THRESHOLD,
    MIN_MATCH_IOU,
    NMS_IOU,
    _read_reduced_bgr,
    box_center_in_windows,
    box_covered_by_windows,
    classify_boxes_background,
    compute_ap,
    frame_windows,
    infer_frame_background,
    load_sequence_backgrounds,
    match_boxes,
    ratio,
    select_proposals,
    w32_predict,
    w48_predict_batch,
)
from train.targets import combined_content_mask
from train.w32_model import W32Proposal
from train.w48_model import W48CropDetector

SIZE_BUCKETS = (
    ("tiny_lt_0.83pct_16px", 0.0, 16.0),
    ("small_0.83_to_1.67pct_16_32px", 16.0, 32.0),
    ("medium_1.67_to_3.33pct_32_64px", 32.0, 64.0),
    ("large_ge_3.33pct_64px", 64.0, float("inf")),
)


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
    os.replace(tmp, path)


def size_bucket_xyxy(box_xyxy: list[float]) -> str:
    dim = max(float(box_xyxy[2]) - float(box_xyxy[0]), float(box_xyxy[3]) - float(box_xyxy[1]))
    for name, lo, hi in SIZE_BUCKETS:
        if lo <= dim < hi:
            return name
    return SIZE_BUCKETS[-1][0]


class OperatingPointScorer:
    """Accumulates Run 9 metrics at one detection confidence threshold."""

    def __init__(self, threshold: float):
        self.threshold = float(threshold)
        self.counters = Counter()
        self.detections_all: list[dict] = []
        self.bg_counters: dict[str, Counter] = {b: Counter() for b in BACKGROUND_BUCKETS}
        self.bg_detections: dict[str, list[dict]] = {b: [] for b in BACKGROUND_BUCKETS}
        self.box_bg_counters: dict[str, Counter] = {b: Counter() for b in BACKGROUND_BUCKETS}
        self.box_bg_detections: dict[str, list[dict]] = {b: [] for b in BACKGROUND_BUCKETS}
        self.size_counters: dict[str, Counter] = {name: Counter() for name, _, _ in SIZE_BUCKETS}
        self.size_detections: dict[str, list[dict]] = {name: [] for name, _, _ in SIZE_BUCKETS}
        self.ds_counters: dict[str, Counter] = defaultdict(Counter)
        self.ds_detections: dict[str, list[dict]] = defaultdict(list)

    def add_frame(
        self,
        *,
        dataset: str,
        raw_detections: list[dict],
        gt_boxes: list[dict],
        gt_box_bgs: list[str],
        frame_bg: str,
        box_whole_cov: list[bool],
        box_center_cov: list[bool],
        bg_image: np.ndarray,
        image_shape: tuple[int, int],
        content_rect: tuple[int, int, int, int] | None,
    ) -> None:
        detections = [d for d in raw_detections if d["confidence"] >= self.threshold]
        assignments, unmatched = match_boxes(gt_boxes, detections, iou_thresh=MIN_MATCH_IOU)

        covered = sum(box_whole_cov)
        center_covered = sum(box_center_cov)
        tp = len(assignments)
        fp = len(unmatched)
        fn = len(gt_boxes) - tp

        self.counters.update(
            frames=1,
            gt=len(gt_boxes),
            tp=tp,
            fp=fp,
            fn=fn,
            detections=len(detections),
            gt_covered=covered,
            gt_center_covered=center_covered,
        )
        self.ds_counters[dataset].update(
            frames=1,
            gt=len(gt_boxes),
            tp=tp,
            fp=fp,
            fn=fn,
            detections=len(detections),
            gt_covered=covered,
            gt_center_covered=center_covered,
        )

        if frame_bg not in self.bg_counters:
            self.bg_counters[frame_bg] = Counter()
            self.bg_detections[frame_bg] = []
        self.bg_counters[frame_bg].update(
            frames=1,
            gt=len(gt_boxes),
            tp=tp,
            fp=fp,
            fn=fn,
            detections=len(detections),
            gt_covered=covered,
            gt_center_covered=center_covered,
        )

        if gt_boxes:
            all_cov = int(covered == len(gt_boxes))
            all_ccov = int(center_covered == len(gt_boxes))
            self.counters.update(
                frames_with_gt=1,
                frames_all_covered=all_cov,
                frames_all_centers_covered=all_ccov,
            )
            self.bg_counters[frame_bg].update(
                frames_with_gt=1,
                frames_all_covered=all_cov,
                frames_all_centers_covered=all_ccov,
            )

        gt_xyxy = [b["bbox_xyxy"] for b in gt_boxes]
        unmatched_xyxy = [detections[di]["bbox_xyxy"] for di in unmatched]
        unmatched_bgs = (
            classify_boxes_background(
                bg_image,
                unmatched_xyxy,
                image_shape=image_shape,
                content_rect=content_rect,
                mask_boxes_xyxy=gt_xyxy,
            )
            if unmatched_xyxy
            else []
        )

        gt_size_tags = [size_bucket_xyxy(b["bbox_xyxy"]) for b in gt_boxes]
        for gi, (bg_tag, sz_tag, wc, cc) in enumerate(
            zip(gt_box_bgs, gt_size_tags, box_whole_cov, box_center_cov)
        ):
            self.box_bg_counters[bg_tag]["gt"] += 1
            self.box_bg_counters[bg_tag]["gt_covered"] += int(wc)
            self.box_bg_counters[bg_tag]["gt_center_covered"] += int(cc)
            self.size_counters[sz_tag]["gt"] += 1
            self.size_counters[sz_tag]["gt_covered"] += int(wc)
            self.size_counters[sz_tag]["gt_center_covered"] += int(cc)
            if gi not in assignments:
                self.box_bg_counters[bg_tag]["fn"] += 1
                self.size_counters[sz_tag]["fn"] += 1
        for bg_tag in set(gt_box_bgs):
            self.box_bg_counters[bg_tag]["frames_with_gt"] += 1

        for gi, di in assignments.items():
            gt_class = gt_boxes[gi]["class"]
            pred_class = detections[di]["label"]
            gt_bg_tag = gt_box_bgs[gi]
            gt_sz_tag = gt_size_tags[gi]
            self.box_bg_counters[gt_bg_tag]["tp"] += 1
            self.size_counters[gt_sz_tag]["tp"] += 1
            if gt_class != pred_class:
                key = f"{gt_class}_as_{pred_class}"
                self.counters[key] += 1
                self.bg_counters[frame_bg][key] += 1
                self.box_bg_counters[gt_bg_tag][key] += 1
                self.ds_counters[dataset][key] += 1
            det_rec = {"confidence": float(detections[di]["confidence"]), "matched": True}
            self.detections_all.append(det_rec)
            self.bg_detections[frame_bg].append(det_rec)
            self.box_bg_detections[gt_bg_tag].append(det_rec)
            self.size_detections[gt_sz_tag].append(det_rec)
            self.ds_detections[dataset].append(det_rec)

        for di, det_bg_tag in zip(unmatched, unmatched_bgs):
            det_sz_tag = size_bucket_xyxy(detections[di]["bbox_xyxy"])
            self.box_bg_counters[det_bg_tag]["fp"] += 1
            self.size_counters[det_sz_tag]["fp"] += 1
            det_rec = {"confidence": float(detections[di]["confidence"]), "matched": False}
            self.detections_all.append(det_rec)
            self.bg_detections[frame_bg].append(det_rec)
            self.box_bg_detections[det_bg_tag].append(det_rec)
            self.size_detections[det_sz_tag].append(det_rec)
            self.ds_detections[dataset].append(det_rec)

    def summarize(self) -> dict:
        c = self.counters
        return {
            "score_threshold": self.threshold,
            "totals": dict(c),
            "ap50": compute_ap(self.detections_all, c["gt"]),
            "recall": ratio(c["tp"], c["gt"]),
            "precision": ratio(c["tp"], c["tp"] + c["fp"]),
            "false_positives_per_scoreable_frame": ratio(c["fp"], c["frames"]),
            "proposal_top3_center_coverage": ratio(c["gt_center_covered"], c["gt"]),
            "frames_with_all_gt_centers_covered": ratio(
                c["frames_all_centers_covered"], c["frames_with_gt"]
            ),
            "proposal_top3_whole_box_coverage": ratio(c["gt_covered"], c["gt"]),
            "frames_with_all_gt_covered": ratio(c["frames_all_covered"], c["frames_with_gt"]),
            "by_background": {
                bg_key: {
                    "frames": bg_tot.get("frames", 0),
                    "frames_with_gt": bg_tot.get("frames_with_gt", 0),
                    "gt": bg_tot.get("gt", 0),
                    "tp": bg_tot.get("tp", 0),
                    "fp": bg_tot.get("fp", 0),
                    "fn": bg_tot.get("fn", 0),
                    "detections": bg_tot.get("detections", 0),
                    "ap50": compute_ap(self.bg_detections[bg_key], bg_tot.get("gt", 0)),
                    "recall": ratio(bg_tot.get("tp", 0), bg_tot.get("gt", 0)),
                    "precision": ratio(bg_tot.get("tp", 0), bg_tot.get("tp", 0) + bg_tot.get("fp", 0)),
                    "false_positives_per_scoreable_frame": ratio(
                        bg_tot.get("fp", 0), bg_tot.get("frames", 0)
                    ),
                    "proposal_top3_center_coverage": ratio(
                        bg_tot.get("gt_center_covered", 0), bg_tot.get("gt", 0)
                    ),
                    "proposal_top3_whole_box_coverage": ratio(
                        bg_tot.get("gt_covered", 0), bg_tot.get("gt", 0)
                    ),
                    "confusion": {
                        k: v for k, v in bg_tot.items() if k.endswith("_as_bird") or k.endswith("_as_non-bird")
                    },
                }
                for bg_key, bg_tot in self.bg_counters.items()
            },
            "by_box_background": {
                bg_key: {
                    "frames_with_gt": b_tot.get("frames_with_gt", 0),
                    "gt": b_tot.get("gt", 0),
                    "tp": b_tot.get("tp", 0),
                    "fp": b_tot.get("fp", 0),
                    "fn": b_tot.get("fn", 0),
                    "ap50": compute_ap(self.box_bg_detections[bg_key], b_tot.get("gt", 0)),
                    "recall": ratio(b_tot.get("tp", 0), b_tot.get("gt", 0)),
                    "precision": ratio(b_tot.get("tp", 0), b_tot.get("tp", 0) + b_tot.get("fp", 0)),
                    "proposal_top3_center_coverage": ratio(
                        b_tot.get("gt_center_covered", 0), b_tot.get("gt", 0)
                    ),
                    "proposal_top3_whole_box_coverage": ratio(
                        b_tot.get("gt_covered", 0), b_tot.get("gt", 0)
                    ),
                    "confusion": {
                        k: v for k, v in b_tot.items() if k.endswith("_as_bird") or k.endswith("_as_non-bird")
                    },
                }
                for bg_key, b_tot in self.box_bg_counters.items()
            },
            "by_size_bucket_1920_horiz": {
                name: {
                    "gt": self.size_counters[name].get("gt", 0),
                    "tp": self.size_counters[name].get("tp", 0),
                    "fp": self.size_counters[name].get("fp", 0),
                    "fn": self.size_counters[name].get("fn", 0),
                    "ap50": compute_ap(
                        self.size_detections[name], self.size_counters[name].get("gt", 0)
                    ),
                    "recall": ratio(
                        self.size_counters[name].get("tp", 0), self.size_counters[name].get("gt", 0)
                    ),
                    "precision": ratio(
                        self.size_counters[name].get("tp", 0),
                        self.size_counters[name].get("tp", 0) + self.size_counters[name].get("fp", 0),
                    ),
                    "proposal_top3_center_coverage": ratio(
                        self.size_counters[name].get("gt_center_covered", 0),
                        self.size_counters[name].get("gt", 0),
                    ),
                    "proposal_top3_whole_box_coverage": ratio(
                        self.size_counters[name].get("gt_covered", 0),
                        self.size_counters[name].get("gt", 0),
                    ),
                }
                for name, _, _ in SIZE_BUCKETS
            },
            "by_dataset": {
                ds: {
                    "frames": self.ds_counters[ds].get("frames", 0),
                    "gt": self.ds_counters[ds].get("gt", 0),
                    "tp": self.ds_counters[ds].get("tp", 0),
                    "fp": self.ds_counters[ds].get("fp", 0),
                    "fn": self.ds_counters[ds].get("fn", 0),
                    "ap50": compute_ap(self.ds_detections[ds], self.ds_counters[ds].get("gt", 0)),
                    "recall": ratio(self.ds_counters[ds].get("tp", 0), self.ds_counters[ds].get("gt", 0)),
                    "precision": ratio(
                        self.ds_counters[ds].get("tp", 0),
                        self.ds_counters[ds].get("tp", 0) + self.ds_counters[ds].get("fp", 0),
                    ),
                    "fp_per_frame": ratio(
                        self.ds_counters[ds].get("fp", 0), self.ds_counters[ds].get("frames", 0)
                    ),
                    "top3_center_coverage": ratio(
                        self.ds_counters[ds].get("gt_center_covered", 0),
                        self.ds_counters[ds].get("gt", 0),
                    ),
                }
                for ds in sorted(self.ds_counters)
            },
        }


def _prepare_pair(
    pair: dict,
    source: FrameSource,
    warp_cache: WarpCache | None,
    seq_bgs: dict[tuple[str, str], str],
) -> dict:
    ds, sq, prev_stem, curr_stem = pair["dataset"], pair["sequence"], pair["prev"], pair["curr"]
    prev = source.read_gray(ds, sq, prev_stem)
    curr = source.read_gray(ds, sq, curr_stem)
    if prev.shape != curr.shape:
        raise ValueError(f"Pair frames differ in size: {pair_key(pair)}")
    prev_rect = source.content_rect(ds, sq, prev_stem, prev.shape)
    curr_rect = source.content_rect(ds, sq, curr_stem, curr.shape)
    aligned = None
    valid = None
    needs_camflow = False
    if pair.get("identity") or prev_stem == curr_stem:
        aligned, valid = prev, np.ones(prev.shape, dtype=bool)
    else:
        key = WarpCache.key(ds, sq, prev_stem, curr_stem, *prev.shape)
        affine = warp_cache.get(key) if warp_cache is not None else None
        if affine is not None:
            aligned, valid = warp_previous(prev, affine, content_rect=prev_rect)
        else:
            needs_camflow = True

    if pair.get("curr_status", "annotated") == "confirmed_empty":
        gt_boxes: list[dict] = []
    else:
        boxes = source.read_boxes(ds, sq, curr_stem)
        height, width = curr.shape
        gt_boxes = [
            {
                "class": box["class"],
                "bbox_xyxy": [
                    (box["bbox"][0] - box["bbox"][2] / 2) * width,
                    (box["bbox"][1] - box["bbox"][3] / 2) * height,
                    (box["bbox"][0] + box["bbox"][2] / 2) * width,
                    (box["bbox"][1] + box["bbox"][3] / 2) * height,
                ],
            }
            for box in boxes
        ]

    bgr_reduced = _read_reduced_bgr(source, ds, sq, curr_stem, curr)
    gt_xyxy = [b["bbox_xyxy"] for b in gt_boxes]
    gt_box_bgs = (
        classify_boxes_background(
            bgr_reduced,
            gt_xyxy,
            image_shape=curr.shape,
            content_rect=curr_rect,
            mask_boxes_xyxy=gt_xyxy,
        )
        if gt_xyxy
        else []
    )
    frame_bg = seq_bgs.get((ds, sq))
    if frame_bg not in ("sky", "busy", "no_boxes"):
        frame_bg = infer_frame_background(
            bgr_reduced, gt_box_bgs, image_shape=curr.shape, content_rect=curr_rect
        )

    return {
        "dataset": ds,
        "prev": prev,
        "curr": curr,
        "prev_rect": prev_rect,
        "curr_rect": curr_rect,
        "aligned": aligned,
        "valid": valid,
        "needs_camflow": needs_camflow,
        "gt_boxes": gt_boxes,
        "gt_box_bgs": gt_box_bgs,
        "frame_bg": frame_bg,
        "bgr_reduced": bgr_reduced,
    }


@torch.inference_mode()
def evaluate_run9_holdout(
    *,
    w32_ckpt: Path,
    w48_ckpt: Path,
    pairs_path: Path,
    trainable_root: Path,
    manifest_path: Path | None,
    warp_cache_path: Path | None,
    backgrounds_path: Path | None,
    device: torch.device,
    split: str = "test",
    limit: int = 0,
    io_workers: int = 4,
    out_path: Path,
) -> dict:
    started = time.monotonic()
    pairs = [
        p
        for p in load_pairs(pairs_path, split=split)
        if p.get("curr_status", "annotated") != "unknown"
    ]
    if limit and limit > 0:
        pairs = pairs[:limit]

    source = FrameSource(trainable_root, manifest_jsonl=manifest_path)
    warp_cache = WarpCache(warp_cache_path, read_only=True) if (warp_cache_path and warp_cache_path.is_file()) else None
    seq_bgs = load_sequence_backgrounds(backgrounds_path) if (backgrounds_path and backgrounds_path.is_file()) else {}

    w32_payload = torch.load(w32_ckpt, map_location="cpu", weights_only=True)
    model32 = W32Proposal()
    model32.load_state_dict(w32_payload["model"], strict=True)
    model32.eval().to(device)

    w48_payload = torch.load(w48_ckpt, map_location="cpu", weights_only=True)
    model48 = W48CropDetector()
    model48.load_state_dict(w48_payload["model"], strict=True)
    model48.eval().to(device)

    aligner: CamFlowAligner | None = None
    scorers = {
        "0.40": OperatingPointScorer(0.40),
        "0.35": OperatingPointScorer(0.35),
    }

    total = len(pairs)
    camflow_fallbacks = 0
    print(f"[run9-{split}] starting {total} pairs on {device} (warp_cache={len(warp_cache.memory) if warp_cache else 0})", flush=True)

    with ThreadPoolExecutor(max_workers=max(1, io_workers)) as pool:
        chunk_size = 64
        done = 0
        for start_idx in range(0, total, chunk_size):
            batch_pairs = pairs[start_idx : start_idx + chunk_size]
            prepared_list = list(
                pool.map(lambda p: _prepare_pair(p, source, warp_cache, seq_bgs), batch_pairs)
            )
            for item in prepared_list:
                if item["needs_camflow"]:
                    if aligner is None:
                        aligner = CamFlowAligner(device=device)
                    res = aligner.align_pair(item["prev"], item["curr"], content_rect=item["prev_rect"])
                    aligned, valid = res.aligned, res.valid
                    camflow_fallbacks += 1
                else:
                    aligned, valid = item["aligned"], item["valid"]

                curr = item["curr"]
                curr_rect = item["curr_rect"]
                valid_full = combined_content_mask(
                    aligned, curr, valid, stride=r9_config.STRIDE, content_rect=curr_rect
                ).numpy()[0].astype(bool)
                valid_full = cv2.resize(
                    valid_full.astype(np.uint8), None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST
                ).astype(bool)[: curr.shape[0], : curr.shape[1]]

                w32 = w32_predict(model32, aligned, curr, device=device)
                proposals = select_proposals(
                    w32["score"], w32["class"], curr.shape, valid_mask=valid_full
                )
                windows = frame_windows(curr.shape, proposals)
                raw_dets = w48_predict_batch(
                    model48,
                    aligned,
                    curr,
                    windows,
                    threshold=DET_THRESHOLD,
                    nms_iou=NMS_IOU,
                    device=device,
                )

                gt_boxes = item["gt_boxes"]
                box_whole_cov = [box_covered_by_windows(b["bbox_xyxy"], windows) for b in gt_boxes]
                box_center_cov = [box_center_in_windows(b["bbox_xyxy"], windows) for b in gt_boxes]

                for scorer in scorers.values():
                    scorer.add_frame(
                        dataset=item["dataset"],
                        raw_detections=raw_dets,
                        gt_boxes=gt_boxes,
                        gt_box_bgs=item["gt_box_bgs"],
                        frame_bg=item["frame_bg"],
                        box_whole_cov=box_whole_cov,
                        box_center_cov=box_center_cov,
                        bg_image=item["bgr_reduced"],
                        image_shape=curr.shape,
                        content_rect=curr_rect,
                    )
                done += 1
                if done % 500 == 0 or done == total:
                    dt = max(1e-3, time.monotonic() - started)
                    rate = done / dt
                    eta = (total - done) / max(rate, 1e-6)
                    print(
                        f"[run9-{split}] {done}/{total} ({rate:.2f} pairs/s, elapsed={dt:.1f}s, eta={eta:.1f}s)",
                        flush=True,
                    )

    report = {
        "split": split,
        "pairs_evaluated": total,
        "seconds": round(time.monotonic() - started, 2),
        "camflow_cache_misses": camflow_fallbacks,
        "checkpoints": {
            "w32": {"path": str(w32_ckpt), "step": w32_payload.get("step")},
            "w48": {"path": str(w48_ckpt), "step": w48_payload.get("step")},
        },
        "operating_points": {k: v.summarize() for k, v in scorers.items()},
    }
    atomic_write_json(out_path, report)
    print(f"[run9-{split}] wrote {out_path}", flush=True)
    return report


@torch.inference_mode()
def evaluate_mode2_holdout(
    *,
    mode2_ckpt: Path,
    mode2_root: Path,
    pairs_path: Path,
    trainable_root: Path,
    manifest_path: Path | None,
    backgrounds_path: Path | None,
    device: torch.device,
    split: str = "test",
    n_native: int = 1536,
    n_looming: int = 1024,
    n_bg: int = 1536,
    seed: int = 42,
    workers: int = 8,
    out_path: Path,
) -> dict:
    if str(mode2_root) not in sys.path:
        sys.path.append(str(mode2_root))
    from mode2_crop.dataset import Mode2CropValDataset, collate_mode2_batch, load_frame_records
    from mode2_crop.train_mode2 import evaluate_mode2_val
    from models import build_model

    started = time.monotonic()
    records = load_frame_records(
        trainable_root,
        pairs_path,
        split=split,
        backgrounds_manifest=backgrounds_path,
        frames_manifest=manifest_path,
    )
    ds = Mode2CropValDataset(
        records,
        n_native=n_native,
        n_looming=n_looming,
        n_bg=n_bg,
        seed=seed,
    )
    loader = DataLoader(
        ds,
        batch_size=128,
        shuffle=False,
        num_workers=workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_mode2_batch,
        drop_last=False,
    )
    payload = torch.load(mode2_ckpt, map_location="cpu", weights_only=True)
    model = build_model(payload["config"]).to(device)
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    print(f"[mode2-{split}] evaluating {len(ds)} crops across {len(records)} frames on {device}", flush=True)
    metrics = evaluate_mode2_val(model, loader, device, amp=(device.type == "cuda"))
    report = {
        "split": split,
        "seed": seed,
        "frame_records": len(records),
        "crops_evaluated": len(ds),
        "suite_counts": {"native_324": n_native, "looming_multiscale": n_looming, "background": n_bg},
        "checkpoint": {
            "path": str(mode2_ckpt),
            "epoch": payload.get("epoch"),
            "global_step": payload.get("global_step"),
            "val_best_score": payload.get("best_score"),
        },
        "seconds": round(time.monotonic() - started, 2),
        "metrics": metrics,
    }
    atomic_write_json(out_path, report)
    print(f"[mode2-{split}] wrote {out_path}", flush=True)
    return report


def run_smoke() -> None:
    print("[smoke] testing eval_holdout_test on local CPU synthetic fixtures", flush=True)
    with tempfile.TemporaryDirectory(prefix="holdout-smoke-") as tmp:
        root = Path(tmp)
        trainable = root / "trainable"
        pairs_path = root / "run9-pairs.jsonl"
        manifest_path = root / "train.jsonl"
        bg_path = root / "sequence-backgrounds.json"
        out_dir = root / "out"

        pair_rows = []
        manifest_rows = []
        seq_bgs = []
        for i in range(4):
            sq = f"seq_{i}"
            img_dir = trainable / "images" / "TESTDS" / sq
            box_dir = trainable / "bounding_box_classes" / "TESTDS" / sq
            img_dir.mkdir(parents=True, exist_ok=True)
            box_dir.mkdir(parents=True, exist_ok=True)
            img = np.full((1216, 1920), 170, dtype=np.uint8)
            cv2.rectangle(img, (900, 580), (930, 610), 40, -1)
            cv2.imwrite(str(img_dir / "f0.png"), img)
            boxes = (
                [{"x_center": 915 / 1920, "y_center": 595 / 1216, "x_width": 30 / 1920, "y_width": 30 / 1216, "class": "non-bird"}]
                if i < 3
                else []
            )
            (box_dir / "f0.json").write_text(
                json.dumps(
                    {
                        "dataset": "TESTDS",
                        "sequence": sq,
                        "frame": "f0",
                        "image_width": 1920,
                        "image_height": 1216,
                        "original_width": 1920,
                        "original_height": 1216,
                        "boxes": boxes,
                    }
                )
            )
            status = "annotated" if i < 3 else "confirmed_empty"
            pair_rows.append(
                json.dumps(
                    {
                        "dataset": "TESTDS",
                        "sequence": sq,
                        "prev": "f0",
                        "curr": "f0",
                        "identity": True,
                        "split": "test",
                        "synthetic": False,
                        "curr_status": status,
                    }
                )
            )
            manifest_rows.append(
                json.dumps(
                    {
                        "dataset": "TESTDS",
                        "sequence": sq,
                        "frame": "f0",
                        "image": f"images/TESTDS/{sq}/f0.png",
                        "bbox": f"bounding_box_classes/TESTDS/{sq}/f0.json",
                        "original_size": [1920, 1216],
                        "classes": {"non-bird": 1 if i < 3 else 0},
                    }
                )
            )
            seq_bgs.append({"dataset": "TESTDS", "sequence": sq, "broad_category": "sky"})
        pairs_path.write_text("\n".join(pair_rows) + "\n")
        manifest_path.write_text("\n".join(manifest_rows) + "\n")
        bg_path.write_text(json.dumps({"sequences": seq_bgs}))

        w32_ckpt = REPO_ROOT / "experiments/run9-checkpoints/w32/best.pt"
        w48_ckpt = REPO_ROOT / "experiments/run9-checkpoints/w48/best.pt"
        m2_ckpt = REPO_ROOT / "experiments/gray1-crop336-convnext-tiny-yolox-mode2/best_checkpoint.pt"

        r9 = evaluate_run9_holdout(
            w32_ckpt=w32_ckpt,
            w48_ckpt=w48_ckpt,
            pairs_path=pairs_path,
            trainable_root=trainable,
            manifest_path=manifest_path,
            warp_cache_path=None,
            backgrounds_path=bg_path,
            device=torch.device("cpu"),
            split="test",
            limit=2,
            io_workers=1,
            out_path=out_dir / "run9-test-eval.json",
        )
        assert r9["pairs_evaluated"] == 2
        assert "0.40" in r9["operating_points"] and "0.35" in r9["operating_points"]

        m2 = evaluate_mode2_holdout(
            mode2_ckpt=m2_ckpt,
            mode2_root=REPO_ROOT,
            pairs_path=pairs_path,
            trainable_root=trainable,
            manifest_path=manifest_path,
            backgrounds_path=bg_path,
            device=torch.device("cpu"),
            split="test",
            n_native=4,
            n_looming=2,
            n_bg=2,
            seed=42,
            workers=0,
            out_path=out_dir / "mode2-test-eval.json",
        )
        assert m2["crops_evaluated"] == 8
        print("[smoke] PASSED", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--w32-ckpt", type=Path, default=Path("/home/run9-jarvis/outputs/checkpoints/w32/best.pt"))
    parser.add_argument("--w48-ckpt", type=Path, default=Path("/home/run9-jarvis/outputs/checkpoints/w48/best.pt"))
    parser.add_argument("--mode2-ckpt", type=Path, default=Path("/home/mode2-eval/best_checkpoint.pt"))
    parser.add_argument("--mode2-root", type=Path, default=Path("/home/mode2-eval"))
    parser.add_argument("--trainable", type=Path, default=Path("/home/run9-jarvis/trainable"))
    parser.add_argument("--pairs", type=Path, default=Path("/home/run9-jarvis/manifests/run9-pairs.jsonl"))
    parser.add_argument("--manifest", type=Path, default=Path("/home/run9-jarvis/data/train.jsonl"))
    parser.add_argument("--warp-cache", type=Path, default=Path("/home/run9-jarvis/outputs/warp-cache.jsonl"))
    parser.add_argument("--backgrounds", type=Path, default=Path("/home/run9-jarvis/manifests/sequence-backgrounds.json"))
    parser.add_argument("--out-dir", type=Path, default=Path("/home/run9-jarvis/outputs/test-eval"))
    parser.add_argument("--device", default="auto")
    parser.add_argument("--split", default="test", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--io-workers", type=int, default=4)
    parser.add_argument("--mode2-workers", type=int, default=8)
    args = parser.parse_args()

    if args.smoke:
        run_smoke()
        return

    cv2.setNumThreads(2)
    device = torch.device(args.device if args.device != "auto" else ("cuda:0" if torch.cuda.is_available() else "cpu"))

    evaluate_mode2_holdout(
        mode2_ckpt=args.mode2_ckpt,
        mode2_root=args.mode2_root,
        pairs_path=args.pairs,
        trainable_root=args.trainable,
        manifest_path=args.manifest,
        backgrounds_path=args.backgrounds,
        device=device,
        split=args.split,
        workers=args.mode2_workers,
        out_path=args.out_dir / "mode2-test-eval.json",
    )
    evaluate_run9_holdout(
        w32_ckpt=args.w32_ckpt,
        w48_ckpt=args.w48_ckpt,
        pairs_path=args.pairs,
        trainable_root=args.trainable,
        manifest_path=args.manifest,
        warp_cache_path=args.warp_cache,
        backgrounds_path=args.backgrounds,
        device=device,
        split=args.split,
        limit=args.limit,
        io_workers=args.io_workers,
        out_path=args.out_dir / "run9-test-eval.json",
    )


if __name__ == "__main__":
    main()
