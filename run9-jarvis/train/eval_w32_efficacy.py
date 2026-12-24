#!/usr/bin/env python3
"""Evaluate W32 heatmap proposal efficacy split by sky vs. busy backgrounds.

Measures both per-box annular background (``by_box_background``: ``sky`` vs ``busy``)
and frame/sequence background (``by_frame_background``: ``sky``, ``busy``,
``confirmed_empty``) across:
- Top-K proposal budget coverage (K in 1, 2, 3, 5, 10) at both 512x512 (26.67% horizW
  x 42.11% vertH) and 324x324 (16.88% horizW x 26.64% vertH) windows
- Peak-to-center localization hit rates (<= 32, 64, 128 px; 1.67%, 3.33%, 6.67% horizW)
- Angular box-size buckets (<0.83%, 0.83%-1.67%, 1.67%-3.33%, >=3.33% horizW)
- Class splits (bird vs. non-bird)
- Signal-to-clutter (p_target vs. masked background p_max_bg, uncontested rate,
  Top-3 proposal precision, and confirmed-empty false-peak rates)
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import os
import tempfile
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch

from . import config
from .camflow_align import CamFlowAligner, WarpCache, warp_previous
from .config import RunConfig, load_pairs
from .datasets import FrameSource
from .eval import (
    BACKGROUND_BUCKETS,
    _read_reduced_bgr,
    box_center_in_windows,
    box_covered_by_windows,
    classify_boxes_background,
    frame_windows,
    infer_frame_background,
    load_sequence_backgrounds,
    select_proposals,
    stratified_select,
    w32_predict,
)
from .targets import combined_content_mask
from .w32_model import W32Proposal

KS = (1, 2, 3, 5, 10)
SIZE_BUCKETS = (
    ("tiny_lt_0.83pct_16px", 0.0, 16.0),
    ("small_0.83_to_1.67pct_16_32px", 16.0, 32.0),
    ("medium_1.67_to_3.33pct_32_64px", 32.0, 64.0),
    ("large_ge_3.33pct_64px", 64.0, float("inf")),
)


def size_bucket(box_xyxy: list[float]) -> str:
    dim = max(box_xyxy[2] - box_xyxy[0], box_xyxy[3] - box_xyxy[1])
    for name, lo, hi in SIZE_BUCKETS:
        if lo <= dim < hi:
            return name
    return SIZE_BUCKETS[-1][0]


def min_peak_center_distance(box_xyxy: list[float], proposals: list[dict]) -> float:
    if not proposals:
        return float("inf")
    cx = 0.5 * (box_xyxy[0] + box_xyxy[2])
    cy = 0.5 * (box_xyxy[1] + box_xyxy[3])
    return min(math.hypot(p["peak_xy"][0] - cx, p["peak_xy"][1] - cy) for p in proposals)


def target_peak_probability(
    score_map: np.ndarray,
    box_xyxy: list[float],
    valid_full: np.ndarray,
    pad_px: int = 8,
) -> float:
    h, w = score_map.shape
    x0 = max(0, int(math.floor(box_xyxy[0])) - pad_px)
    y0 = max(0, int(math.floor(box_xyxy[1])) - pad_px)
    x1 = min(w, int(math.ceil(box_xyxy[2])) + pad_px)
    y1 = min(h, int(math.ceil(box_xyxy[3])) + pad_px)
    if x1 <= x0 or y1 <= y0:
        return 0.0
    sub_mask = valid_full[y0:y1, x0:x1]
    if not np.any(sub_mask):
        return 0.0
    return float(score_map[y0:y1, x0:x1][sub_mask].max())


def max_background_probability(
    score_map: np.ndarray,
    gt_boxes_xyxy: list[list[float]],
    valid_full: np.ndarray,
    exclude_radius_px: int = 64,
) -> float:
    mask = valid_full.astype(np.uint8, copy=True)
    for box in gt_boxes_xyxy:
        cx = int(round(0.5 * (box[0] + box[2])))
        cy = int(round(0.5 * (box[1] + box[3])))
        cv2.circle(mask, (cx, cy), exclude_radius_px, 0, thickness=-1)
    if not np.any(mask):
        return 0.0
    return float(score_map[mask > 0].max())


def parse_checkpoint_specs(specs: list[str]) -> list[tuple[str, Path]]:
    parsed = []
    for item in specs:
        if "=" not in item:
            p = Path(item)
            parsed.append((p.stem, p))
        else:
            label, path_str = item.split("=", 1)
            parsed.append((label.strip(), Path(path_str.strip())))
    return parsed


def load_w32_checkpoint(path: Path, device: torch.device):
    model = W32Proposal()
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model.load_state_dict(payload["model"], strict=True)
    model.eval().to(device)
    meta = {
        "path": str(path),
        "step": payload.get("step"),
        "best_step": payload.get("best_step"),
        "best_metric": payload.get("best_metric"),
    }
    return model, meta


def score_pair_for_model(
    model,
    aligned: np.ndarray,
    curr: np.ndarray,
    valid_full: np.ndarray,
    curr_status: str,
    gt_boxes_xyxy: list[list[float]],
    gt_classes: list[str],
    gt_box_bgs: list[str],
    frame_bg: str,
    dataset: str,
    device: torch.device,
) -> dict:
    """Run one W32 forward pass and return compact per-frame & per-box observations."""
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

    if curr_status == "confirmed_empty" or not gt_boxes_xyxy:
        bg_peak = float(score_map[valid_full].max()) if np.any(valid_full) else 0.0
        return {
            "empty": curr_status == "confirmed_empty",
            "frame_bg": frame_bg,
            "dataset": dataset,
            "max_peak": bg_peak,
            "n_proposals_top3": min(3, len(proposals)),
            "boxes": [],
        }

    p_max_bg = max_background_probability(score_map, gt_boxes_xyxy, valid_full, exclude_radius_px=64)
    windows_512_all = frame_windows(curr.shape, proposals, crop=512)
    windows_324_all = frame_windows(curr.shape, proposals, crop=324)

    top3_512 = windows_512_all[:3]
    top3_324 = windows_324_all[:3]
    prop_hits_512 = sum(
        1 for w in top3_512 if any(box_center_in_windows(b, [w]) for b in gt_boxes_xyxy)
    )
    prop_hits_324 = sum(
        1 for w in top3_324 if any(box_center_in_windows(b, [w]) for b in gt_boxes_xyxy)
    )

    box_records = []
    for b_xyxy, cls_name, box_bg in zip(gt_boxes_xyxy, gt_classes, gt_box_bgs):
        p_tgt = target_peak_probability(score_map, b_xyxy, valid_full, pad_px=8)
        top3_dist = min_peak_center_distance(b_xyxy, proposals[:3])
        cov_c512 = {str(k): box_center_in_windows(b_xyxy, windows_512_all[:k]) for k in KS}
        cov_w512 = {str(k): box_covered_by_windows(b_xyxy, windows_512_all[:k]) for k in KS}
        cov_c324 = {str(k): box_center_in_windows(b_xyxy, windows_324_all[:k]) for k in KS}
        cov_w324 = {str(k): box_covered_by_windows(b_xyxy, windows_324_all[:k]) for k in KS}
        box_records.append(
            {
                "bg": box_bg,
                "cls": cls_name,
                "size_bucket": size_bucket(b_xyxy),
                "p_target": p_tgt,
                "p_max_bg": p_max_bg,
                "top3_dist_px": top3_dist if math.isfinite(top3_dist) else None,
                "c512": cov_c512,
                "w512": cov_w512,
                "c324": cov_c324,
                "w324": cov_w324,
            }
        )

    return {
        "empty": False,
        "frame_bg": frame_bg,
        "dataset": dataset,
        "p_max_bg": p_max_bg,
        "n_top3_props": len(top3_512),
        "prop_hits_512": prop_hits_512,
        "prop_hits_324": prop_hits_324,
        "boxes": box_records,
    }


def _pct(values: list[float], q: float) -> float | None:
    if not values:
        return None
    return float(np.percentile(values, q))


def _ratio(num: float, den: float) -> float | None:
    return (num / den) if den else None


def aggregate_records(records: list[dict]) -> dict:
    """Compute structured sky-vs-busy efficacy report from per-frame observations."""
    gt_records = [r for r in records if r["boxes"]]
    empty_records = [r for r in records if r["empty"]]

    def summarize_boxes(box_list: list[dict]) -> dict:
        n = len(box_list)
        if not n:
            return {"gt": 0}
        cov = {}
        for k in KS:
            ks = str(k)
            cov[f"top{k}_center_512"] = sum(b["c512"][ks] for b in box_list) / n
            cov[f"top{k}_whole_512"] = sum(b["w512"][ks] for b in box_list) / n
            cov[f"top{k}_center_324"] = sum(b["c324"][ks] for b in box_list) / n
            cov[f"top{k}_whole_324"] = sum(b["w324"][ks] for b in box_list) / n
        dists = [b["top3_dist_px"] for b in box_list if b["top3_dist_px"] is not None]
        p_tgts = [b["p_target"] for b in box_list]
        p_bgs = [b["p_max_bg"] for b in box_list]
        uncontested = sum(1 for b in box_list if b["p_target"] > b["p_max_bg"]) / n
        return {
            "gt": n,
            "coverage": cov,
            "top3_peak_within_32px_1.67pct_horizW": sum(d <= 32.0 for d in dists) / n,
            "top3_peak_within_64px_3.33pct_horizW": sum(d <= 64.0 for d in dists) / n,
            "top3_peak_within_128px_6.67pct_horizW": sum(d <= 128.0 for d in dists) / n,
            "top3_peak_dist_px_p50": _pct(dists, 50),
            "top3_peak_dist_px_p90": _pct(dists, 90),
            "p_target_p25": _pct(p_tgts, 25),
            "p_target_p50": _pct(p_tgts, 50),
            "p_target_p75": _pct(p_tgts, 75),
            "p_max_bg_p50": _pct(p_bgs, 50),
            "p_max_bg_p90": _pct(p_bgs, 90),
            "uncontested_top1_rate": uncontested,
            "clutter_crowding_gap_512_top10_minus_top3": cov["top10_center_512"] - cov["top3_center_512"],
            "clutter_crowding_gap_324_top10_minus_top3": cov["top10_center_324"] - cov["top3_center_324"],
        }

    all_boxes = [b for r in gt_records for b in r["boxes"]]
    by_box_bg = {}
    for bg in BACKGROUND_BUCKETS:
        bg_boxes = [b for b in all_boxes if b["bg"] == bg]
        summary = summarize_boxes(bg_boxes)
        summary["by_size"] = {
            name: summarize_boxes([b for b in bg_boxes if b["size_bucket"] == name])
            for name, _, _ in SIZE_BUCKETS
        }
        summary["by_class"] = {
            cls: summarize_boxes([b for b in bg_boxes if b["cls"] == cls])
            for cls in config.CLASS_NAMES
        }
        by_box_bg[bg] = summary

    by_frame_bg = {}
    for bg in BACKGROUND_BUCKETS:
        fr_list = [r for r in gt_records if r["frame_bg"] == bg]
        n_fr = len(fr_list)
        n_props = sum(r["n_top3_props"] for r in fr_list)
        fr_boxes = [b for r in fr_list for b in r["boxes"]]
        entry = summarize_boxes(fr_boxes)
        entry["frames_with_gt"] = n_fr
        entry["frames_all_centers_cov_512"] = _ratio(
            sum(1 for r in fr_list if all(b["c512"]["3"] for b in r["boxes"])), n_fr
        )
        entry["frames_all_centers_cov_324"] = _ratio(
            sum(1 for r in fr_list if all(b["c324"]["3"] for b in r["boxes"])), n_fr
        )
        entry["top3_proposal_precision_512"] = _ratio(sum(r["prop_hits_512"] for r in fr_list), n_props)
        entry["top3_proposal_precision_324"] = _ratio(sum(r["prop_hits_324"] for r in fr_list), n_props)
        by_frame_bg[bg] = entry

    empty_peaks = [r["max_peak"] for r in empty_records]
    empty_summary = {
        "frames": len(empty_records),
        "max_peak_p50": _pct(empty_peaks, 50),
        "max_peak_p90": _pct(empty_peaks, 90),
        "max_peak_p99": _pct(empty_peaks, 99),
        "frac_ge_0.35": _ratio(sum(p >= 0.35 for p in empty_peaks), len(empty_peaks)),
        "frac_ge_0.50": _ratio(sum(p >= 0.50 for p in empty_peaks), len(empty_peaks)),
    }

    by_dataset = {}
    for ds in sorted({r["dataset"] for r in gt_records}):
        ds_boxes = [b for r in gt_records if r["dataset"] == ds for b in r["boxes"]]
        by_dataset[ds] = {
            bg: summarize_boxes([b for b in ds_boxes if b["bg"] == bg])
            for bg in BACKGROUND_BUCKETS
        }

    overall_props = sum(r["n_top3_props"] for r in gt_records)
    overall = summarize_boxes(all_boxes)
    overall["frames_with_gt"] = len(gt_records)
    overall["frames_all_centers_cov_512"] = _ratio(
        sum(1 for r in gt_records if all(b["c512"]["3"] for b in r["boxes"])), len(gt_records)
    )
    overall["frames_all_centers_cov_324"] = _ratio(
        sum(1 for r in gt_records if all(b["c324"]["3"] for b in r["boxes"])), len(gt_records)
    )
    overall["top3_proposal_precision_512"] = _ratio(sum(r["prop_hits_512"] for r in gt_records), overall_props)
    overall["top3_proposal_precision_324"] = _ratio(sum(r["prop_hits_324"] for r in gt_records), overall_props)

    return {
        "overall": overall,
        "by_box_background": by_box_bg,
        "by_frame_background": by_frame_bg,
        "confirmed_empty": empty_summary,
        "by_dataset": by_dataset,
    }


def _worker_run(
    gpu_id: int | None,
    shard_pairs: list[dict],
    strat256_keys: set[tuple[str, str, str]],
    ckpt_specs: list[tuple[str, str]],
    trainable_root: str,
    warp_cache_path: str | None,
    backgrounds_path: str | None,
    out_shard_path: str,
) -> None:
    device = torch.device(f"cuda:{gpu_id}") if gpu_id is not None and torch.cuda.is_available() else torch.device("cpu")
    cfg = RunConfig(model="w32", trainable_root=trainable_root)
    source = FrameSource(trainable_root)
    warp_cache = WarpCache(Path(warp_cache_path), read_only=True) if warp_cache_path else None
    aligner = None if (warp_cache is not None and len(warp_cache.memory) >= 60_000) else CamFlowAligner(device=device)
    seq_bgs = load_sequence_backgrounds(backgrounds_path, cfg=cfg)

    models = {}
    metas = {}
    for label, pstr in ckpt_specs:
        models[label], metas[label] = load_w32_checkpoint(Path(pstr), device)

    results = {label: [] for label in models}
    strat_results = {label: [] for label in models}
    for pair in shard_pairs:
        status = pair.get("curr_status", "annotated")
        if status == "unknown":
            continue
        ds, sq, prev_stem, curr_stem = pair["dataset"], pair["sequence"], pair["prev"], pair["curr"]
        prev = source.read_gray(ds, sq, prev_stem)
        curr = source.read_gray(ds, sq, curr_stem)
        prev_rect = source.content_rect(ds, sq, prev_stem, prev.shape)
        curr_rect = source.content_rect(ds, sq, curr_stem, curr.shape)
        if pair.get("identity") or prev_stem == curr_stem:
            aligned, valid = prev, np.ones(prev.shape, dtype=bool)
        else:
            key = WarpCache.key(ds, sq, prev_stem, curr_stem, *prev.shape)
            affine = warp_cache.get(key) if warp_cache is not None else None
            if affine is not None:
                aligned, valid = warp_previous(prev, affine, content_rect=prev_rect)
            else:
                res = aligner.align_pair(prev, curr, content_rect=prev_rect)
                aligned, valid = res.aligned, res.valid
        valid_full = combined_content_mask(aligned, curr, valid, stride=config.STRIDE, content_rect=curr_rect)
        valid_full = cv2.resize(
            valid_full.numpy()[0].astype(np.uint8), None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST
        ).astype(bool)[: curr.shape[0], : curr.shape[1]]

        height, width = curr.shape
        if status == "confirmed_empty":
            boxes_xyxy, classes = [], []
        else:
            raw_boxes = source.read_boxes(ds, sq, curr_stem)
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

        bgr_reduced = _read_reduced_bgr(source, ds, sq, curr_stem, curr)
        gt_box_bgs = (
            classify_boxes_background(
                bgr_reduced, boxes_xyxy, image_shape=curr.shape, content_rect=curr_rect, mask_boxes_xyxy=boxes_xyxy
            )
            if boxes_xyxy
            else []
        )
        frame_bg = seq_bgs.get((ds, sq))
        if frame_bg not in ("sky", "busy", "no_boxes"):
            frame_bg = infer_frame_background(bgr_reduced, gt_box_bgs, image_shape=curr.shape, content_rect=curr_rect)

        is_strat = (ds, sq, curr_stem) in strat256_keys
        for label, model in models.items():
            rec = score_pair_for_model(
                model,
                aligned,
                curr,
                valid_full,
                status,
                boxes_xyxy,
                classes,
                gt_box_bgs,
                frame_bg,
                ds,
                device,
            )
            results[label].append(rec)
            if is_strat:
                strat_results[label].append(rec)

    Path(out_shard_path).write_text(
        json.dumps({"meta": metas, "full": results, "strat256": strat_results})
    )


def format_markdown(report: dict) -> str:
    lines = ["# W32 Heatmap Coverage Efficacy: Sky vs. Busy Boxes", ""]
    lines.append(
        "Spatial units: `512x512` = `26.67% horizW x 42.11% vertH`; `324x324` = `16.88% horizW x 26.64% vertH` on `1920x1216`. "
        "Per-box background uses the annular ring (`2.9%..7.9% horizW`, threshold `0.48`)."
    )
    lines.append("")
    for scope in ("full", "stratified_256"):
        if scope not in report["scopes"]:
            continue
        lines.append(f"## Scope: `{scope}`")
        lines.append("")
        for label, ckpt_data in report["scopes"][scope].items():
            meta = report["checkpoints"][label]
            lines.append(f"### Checkpoint `{label}` (step `{meta.get('step')}`, best_step `{meta.get('best_step')}`)")
            lines.append("")
            lines.append("| Box BG | GT | Top1@512 | Top3@512 | Top5@512 | Top10@512 | Top3@324 | <=64px (3.33%W) | p_target p50 | p_max_bg p50 | Uncontested Top1 |")
            lines.append("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
            for bg in ("sky", "busy"):
                d = ckpt_data["by_box_background"][bg]
                if not d.get("gt"):
                    continue
                c = d["coverage"]
                lines.append(
                    f"| {bg} | {d['gt']} | {c['top1_center_512']:.2%} | {c['top3_center_512']:.2%} | "
                    f"{c['top5_center_512']:.2%} | {c['top10_center_512']:.2%} | {c['top3_center_324']:.2%} | "
                    f"{d['top3_peak_within_64px_3.33pct_horizW']:.2%} | {d['p_target_p50']:.3f} | "
                    f"{d['p_max_bg_p50']:.3f} | {d['uncontested_top1_rate']:.2%} |"
                )
            lines.append("")
            lines.append("#### By Box Angular Size (Top-3 Center Coverage @ 512 / 324)")
            lines.append("")
            lines.append("| Box BG | Size Bucket | GT | Top3 Center 512 | Top3 Whole 512 | Top3 Center 324 | p_target p50 |")
            lines.append("| --- | --- | ---: | ---: | ---: | ---: | ---: |")
            for bg in ("sky", "busy"):
                by_size = ckpt_data["by_box_background"][bg].get("by_size", {})
                for name, _, _ in SIZE_BUCKETS:
                    sd = by_size.get(name, {})
                    if not sd.get("gt"):
                        continue
                    sc = sd["coverage"]
                    lines.append(
                        f"| {bg} | `{name}` | {sd['gt']} | {sc['top3_center_512']:.2%} | "
                        f"{sc['top3_whole_512']:.2%} | {sc['top3_center_324']:.2%} | {sd['p_target_p50']:.3f} |"
                    )
            lines.append("")
            emp = ckpt_data["confirmed_empty"]
            if emp["frames"]:
                lines.append(
                    f"- Confirmed-empty frames ({emp['frames']}): max_peak p50={emp['max_peak_p50']:.3f}, "
                    f"p90={emp['max_peak_p90']:.3f}, p99={emp['max_peak_p99']:.3f}, "
                    f"`>=0.35`: {emp['frac_ge_0.35']:.2%}, `>=0.50`: {emp['frac_ge_0.50']:.2%}"
                )
                lines.append("")
    return "\n".join(lines)


def evaluate_checkpoints(
    ckpt_specs: list[tuple[str, Path]],
    pairs: list[dict],
    trainable_root: Path,
    warp_cache_path: Path | None,
    backgrounds_path: Path | None,
    split: str = "val",
    limit: int = 0,
    gpus: list[int] | None = None,
) -> dict:
    started = time.monotonic()
    split_pairs = [
        p for p in pairs if p.get("split") == split and p.get("curr_status", "annotated") != "unknown"
    ]
    if limit and limit > 0:
        split_pairs = stratified_select(split_pairs, split, limit, seed=20261211)
    strat256 = stratified_select(split_pairs, split, 256, seed=20261211)
    strat256_keys = {(p["dataset"], p["sequence"], p["curr"]) for p in strat256}

    workers = gpus if gpus else [None]
    spec_strs = [(label, str(path)) for label, path in ckpt_specs]
    shards = [split_pairs[i :: len(workers)] for i in range(len(workers))]

    with tempfile.TemporaryDirectory(prefix="w32-efficacy-") as tmpdir:
        shard_paths = [str(Path(tmpdir) / f"shard-{i}.json") for i in range(len(workers))]
        if len(workers) == 1:
            _worker_run(
                workers[0],
                shards[0],
                strat256_keys,
                spec_strs,
                str(trainable_root),
                str(warp_cache_path) if warp_cache_path else None,
                str(backgrounds_path) if backgrounds_path else None,
                shard_paths[0],
            )
        else:
            ctx = mp.get_context("spawn")
            procs = []
            for gpu_id, shard, spath in zip(workers, shards, shard_paths):
                p = ctx.Process(
                    target=_worker_run,
                    args=(
                        gpu_id,
                        shard,
                        strat256_keys,
                        spec_strs,
                        str(trainable_root),
                        str(warp_cache_path) if warp_cache_path else None,
                        str(backgrounds_path) if backgrounds_path else None,
                        spath,
                    ),
                )
                p.start()
                procs.append(p)
            for p in procs:
                p.join()
                if p.exitcode != 0:
                    raise RuntimeError(f"Shard worker exited with code {p.exitcode}")

        merged_full = {label: [] for label, _ in ckpt_specs}
        merged_strat = {label: [] for label, _ in ckpt_specs}
        metas = {}
        for spath in shard_paths:
            payload = json.loads(Path(spath).read_text())
            metas = payload["meta"]
            for label, _ in ckpt_specs:
                merged_full[label].extend(payload["full"][label])
                merged_strat[label].extend(payload["strat256"][label])

    report = {
        "split": split,
        "pairs_evaluated": len(split_pairs),
        "stratified_256_count": len(strat256_keys),
        "elapsed_s": round(time.monotonic() - started, 2),
        "checkpoints": metas,
        "scopes": {
            "full": {label: aggregate_records(merged_full[label]) for label, _ in ckpt_specs},
            "stratified_256": {label: aggregate_records(merged_strat[label]) for label, _ in ckpt_specs},
        },
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoints", nargs="+", required=True, help="label=path/to/ckpt.pt entries")
    parser.add_argument("--pairs", type=Path, default=config.PAIRS_MANIFEST)
    parser.add_argument("--trainable", type=Path, default=config.TRAINABLE_ROOT)
    parser.add_argument("--warp-cache", type=Path, default=None)
    parser.add_argument("--backgrounds", type=Path, default=None)
    parser.add_argument("--split", default="val", choices=["train", "val", "test"])
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--gpus", default="", help="Comma-separated GPU IDs (e.g. 0,1,2); empty for CPU")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--out-md", type=Path, default=None)
    args = parser.parse_args()

    gpus = [int(x) for x in args.gpus.split(",") if x.strip()] if args.gpus.strip() else []
    specs = parse_checkpoint_specs(args.checkpoints)
    pairs = load_pairs(args.pairs, split=args.split)
    report = evaluate_checkpoints(
        specs,
        pairs,
        args.trainable,
        args.warp_cache,
        args.backgrounds,
        split=args.split,
        limit=args.limit,
        gpus=gpus,
    )
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(report, indent=2) + "\n")
    md = format_markdown(report)
    if args.out_md is not None:
        args.out_md.parent.mkdir(parents=True, exist_ok=True)
        args.out_md.write_text(md + "\n")
    print(md)


if __name__ == "__main__":
    main()
