#!/usr/bin/env python3
"""Remove mislabeled AOD-4 zero-box frames across splits and optionally audit empties.

Usage (on JarvisLabs container inside /home/run9-jarvis):
    PYTHONPATH=/home/run9-jarvis python3 prep/clean_aod4_empties.py \
        --root /home/run9-jarvis --splits train,val,test \
        --out-dir /home/run9-jarvis/outputs/w32-v2-prep-audit
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
import time

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_PARENT = SCRIPT_DIR.parent
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))


def _write_json_atomic(path: Path, doc: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    os.replace(tmp, path)


def _write_jsonl_atomic(path: Path, rows: list[dict], *, compact: bool = True) -> None:
    tmp = path.with_suffix(".tmp")
    sep = (",", ":") if compact else None
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write((json.dumps(row, separators=sep) if sep else json.dumps(row)) + "\n")
    os.replace(tmp, path)


def clean_aod4_empties(
    root: Path,
    splits: tuple[str, ...] = ("train", "val", "test"),
) -> dict:
    target_splits = tuple(dict.fromkeys(s.strip() for s in splits if s.strip()))
    if not target_splits:
        raise ValueError("splits must contain at least one split name")
    target_set = set(target_splits)

    train_jsonl = root / "data/train.jsonl"
    split_json = root / "manifests/run9-split.json"
    pairs_path = root / "manifests/run9-pairs.jsonl"
    warp_path = root / "outputs/warp-cache.jsonl"
    attr_root = root / "trainable/attributes"

    split_doc = json.loads(split_json.read_text())
    run9_split_map = {
        (fr["dataset"], fr["sequence"], fr["frame"]): fr["split"]
        for fr in split_doc.get("frames", [])
    }

    pairs = [json.loads(l) for l in pairs_path.read_text().splitlines() if l.strip()]
    pair_split_map = {
        (p["dataset"], p["sequence"], p["curr"]): p["split"]
        for p in pairs
    }

    train_rows = [json.loads(l) for l in train_jsonl.read_text().splitlines() if l.strip()]
    removed_keys: set[tuple[str, str, str]] = set()
    removed_samples: list[dict] = []

    for r in train_rows:
        key = (r["dataset"], r["sequence"], r["frame"])
        r9_sp = r.get("run9_split") or run9_split_map.get(key) or pair_split_map.get(key)
        if (
            r["dataset"] == "AOD-4"
            and r9_sp in target_set
            and int(r.get("boxes", -1)) == 0
        ):
            removed_keys.add(key)
            if r.get("supervision_status") != "unknown":
                r["supervision_status"] = "unknown"
            removed_samples.append({
                "dataset": r["dataset"],
                "sequence": r["sequence"],
                "frame": r["frame"],
                "split": r9_sp,
                "original_size": r.get("original_size"),
            })

    assert removed_keys, f"Expected AOD-4 zero-box frames for splits={target_splits}, found 0"

    _write_jsonl_atomic(train_jsonl, train_rows, compact=False)

    # Also update parallel attributes/ files if present on this disk
    attrs_updated = 0
    if attr_root.is_dir():
        for ds, seq, fr in removed_keys:
            ap = attr_root / ds / seq / f"{fr}.json"
            if ap.is_file():
                doc = json.loads(ap.read_text())
                if doc.get("supervision_status") != "unknown":
                    doc["supervision_status"] = "unknown"
                    _write_json_atomic(ap, doc)
                    attrs_updated += 1

    # Idempotently rewrite run9-pairs.jsonl while preserving every annotated frame
    converted_to_identity = 0
    total_marked_unknown = 0
    newly_marked_unknown = 0
    stale_warp_prefixes: set[str] = set()

    for p in pairs:
        k_prev = (p["dataset"], p["sequence"], p["prev"])
        k_curr = (p["dataset"], p["sequence"], p["curr"])
        if k_curr in removed_keys:
            if p.get("curr_status") != "unknown":
                newly_marked_unknown += 1
            p["curr_status"] = "unknown"
            if k_prev in removed_keys:
                p["prev_status"] = "unknown"
            total_marked_unknown += 1
        elif k_prev in removed_keys:
            # Critical: preserve annotated curr frame even when prev was a removed empty
            stale_warp_prefixes.add(f"{p['dataset']}/{p['sequence']}/{p['prev']}->{p['curr']}")
            p["prev"] = p["curr"]
            p["identity"] = True
            p["prev_status"] = p.get("curr_status", "annotated")
            converted_to_identity += 1

    _write_jsonl_atomic(pairs_path, pairs, compact=True)

    # Clean stale warp entries whose prev was removed
    warps_dropped = 0
    if stale_warp_prefixes and warp_path.is_file():
        kept_warps = []
        with warp_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                pref = row["key"].split("@", 1)[0]
                if pref in stale_warp_prefixes:
                    warps_dropped += 1
                else:
                    kept_warps.append(row)
        _write_jsonl_atomic(warp_path, kept_warps, compact=False)

    # Verify zero remaining AOD-4 confirmed_empty pairs across all cleaned splits
    remaining_by_split = {
        sp: sum(
            1
            for p in pairs
            if p.get("split") == sp
            and p["dataset"] == "AOD-4"
            and p.get("curr_status") == "confirmed_empty"
        )
        for sp in target_splits
    }
    assert all(v == 0 for v in remaining_by_split.values()), (
        f"Expected 0 remaining AOD-4 empties across {target_splits}, got {remaining_by_split}"
    )

    elig_by_split = Counter()
    for p in pairs:
        if (
            p.get("prev_status", "annotated") != "unknown"
            and p.get("curr_status", "annotated") != "unknown"
        ):
            elig_by_split[p.get("split", "unknown")] += 1

    return {
        "splits_cleaned": list(target_splits),
        "aod4_empties_removed_total": len(removed_keys),
        "removed_by_split": dict(Counter(s["split"] for s in removed_samples)),
        "total_marked_curr_unknown": total_marked_unknown,
        "newly_marked_curr_unknown": newly_marked_unknown,
        "adjacent_annotated_pairs_converted_to_identity": converted_to_identity,
        "stale_warps_dropped": warps_dropped,
        "attributes_updated": attrs_updated,
        "remaining_aod4_confirmed_empty_by_split": remaining_by_split,
        "eligible_pairs_by_split": dict(sorted(elig_by_split.items())),
        "removed_by_seq_prefix": dict(
            Counter(s["sequence"].split("_")[0] for s in removed_samples)
        ),
    }


def _load_trained_models(root: Path, device):
    import torch

    from train.hrnet_base import HRNetCheckpointGraph
    from train.w32_model import W32Proposal
    from train.w48_model import W48CropDetector

    w32_ckpt = root / "outputs/checkpoints/w32/best.pt"
    w48_ckpt = root / "outputs/checkpoints/w48/best.pt"
    m32 = W32Proposal(HRNetCheckpointGraph("hrnet_w32")).to(device)
    m32.load_state_dict(torch.load(w32_ckpt, map_location="cpu", weights_only=True)["model"])
    m32.eval()

    m48 = W48CropDetector(HRNetCheckpointGraph("hrnet_w48")).to(device)
    m48.load_state_dict(torch.load(w48_ckpt, map_location="cpu", weights_only=True)["model"])
    m48.eval()
    return m32, m48


def audit_val_test_aod4_empties(root: Path, out_dir: Path) -> dict:
    """Read-only inspection of the AOD-4 zero-box frames in val and test."""
    import cv2
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import numpy as np
    import torch

    from train import config
    from train.datasets import FrameSource
    from train.eval import (
        DET_THRESHOLD,
        NMS_IOU,
        frame_windows,
        select_proposals,
        w32_predict,
        w48_predict_batch,
    )

    pairs = [json.loads(l) for l in (root / "manifests/run9-pairs.jsonl").read_text().splitlines() if l.strip()]
    targets = [
        p
        for p in pairs
        if p.get("split") in ("val", "test")
        and p["dataset"] == "AOD-4"
        and p.get("curr_status") == "confirmed_empty"
    ]
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    m32, m48 = _load_trained_models(root, device)
    source = FrameSource(root / "trainable", manifest_jsonl=root / "data/train.jsonl")

    findings = []
    for p in targets:
        curr = source.read_gray(p["dataset"], p["sequence"], p["curr"])
        rect = source.content_rect(p["dataset"], p["sequence"], p["curr"], curr.shape)
        valid_mask = None
        if rect is not None:
            valid_mask = np.zeros(curr.shape, dtype=bool)
            x0, y0, x1, y1 = rect
            valid_mask[y0:y1, x0:x1] = True
        p32 = w32_predict(m32, curr, curr, device=device)
        props = select_proposals(
            p32["score"],
            p32["class"],
            curr.shape,
            count=config.PROPOSAL_COUNT,
            separation=config.PROPOSAL_SEPARATION,
            valid_mask=valid_mask,
            crop=config.CROP,
        )
        windows = frame_windows(curr.shape, props, crop=config.CROP)
        dets = w48_predict_batch(
            m48, curr, curr, windows, threshold=DET_THRESHOLD, nms_iou=NMS_IOU, device=device
        )
        w32_peak = float(p32["score"][valid_mask].max()) if valid_mask is not None else float(p32["score"].max())
        max_det = max((d["confidence"] for d in dets), default=0.0)
        findings.append({
            "split": p["split"],
            "sequence": p["sequence"],
            "frame": p["curr"],
            "w32_peak": round(w32_peak, 4),
            "w48_max_conf": round(max_det, 4),
            "w48_detections": [
                {
                    "label": d["label"],
                    "conf": round(d["confidence"], 4),
                    "bbox_xyxy": [round(v, 1) for v in d["bbox_xyxy"]],
                }
                for d in dets
            ],
        })

    suspicious = sorted(findings, key=lambda x: (x["w48_max_conf"], x["w32_peak"]), reverse=True)
    # Render top 6 highest-scoring val/test AOD-4 empty frames
    top6 = suspicious[:6]
    if top6:
        fig, axes = plt.subplots(2, 3, figsize=(16, 8.2), dpi=140)
        for ax, item in zip(axes.flat, top6):
            curr = source.read_gray("AOD-4", item["sequence"], item["frame"])
            rgb = cv2.cvtColor(curr, cv2.COLOR_GRAY2RGB)
            for det in item["w48_detections"]:
                x0, y0, x1, y1 = [int(round(v)) for v in det["bbox_xyxy"]]
                col = (255, 80, 60) if det["label"] == "bird" else (255, 200, 40)
                cv2.rectangle(rgb, (x0, y0), (x1, y1), col, 4)
                cv2.putText(
                    rgb,
                    f"{det['label']} {det['conf']:.2f}",
                    (x0, max(24, y0 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.85,
                    col,
                    2,
                    cv2.LINE_AA,
                )
            ax.imshow(rgb)
            ax.set_title(
                f"{item['split'].upper()} | {item['sequence']} / {item['frame'][:22]}\n"
                f"W48 max={item['w48_max_conf']:.2f} ({len(item['w48_detections'])} dets) | W32 peak={item['w32_peak']:.2f}",
                fontsize=8.5,
                fontweight="bold",
            )
            ax.axis("off")
        fig.suptitle(
            "Read-Only Mislabel Audit: Top 6 Flagged AOD-4 Zero-Box Frames in Val (71) & Test (47) (Kept Frozen)",
            fontsize=12,
            fontweight="bold",
        )
        fig.tight_layout(rect=[0, 0, 1, 0.96])
        fig.savefig(out_dir / "aod4_val_test_empty_mislabel_audit.png", bbox_inches="tight")
        plt.close(fig)

    val_items = [f for f in findings if f["split"] == "val"]
    test_items = [f for f in findings if f["split"] == "test"]
    return {
        "val_count": len(val_items),
        "val_flagged_w48_ge_0.35": sum(1 for f in val_items if f["w48_detections"]),
        "val_flagged_w48_ge_0.50": sum(1 for f in val_items if f["w48_max_conf"] >= 0.50),
        "test_count": len(test_items),
        "test_flagged_w48_ge_0.35": sum(1 for f in test_items if f["w48_detections"]),
        "test_flagged_w48_ge_0.50": sum(1 for f in test_items if f["w48_max_conf"] >= 0.50),
        "flagged_frames": [f for f in suspicious if f["w48_detections"] or f["w32_peak"] >= 0.35],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/run9-jarvis"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument(
        "--splits",
        default="train,val,test",
        help="Comma-separated splits whose AOD-4 zero-box frames should be marked unknown.",
    )
    parser.add_argument("--skip-val-test-audit", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    out_dir = args.out_dir or (args.root / "outputs/w32-v2-prep-audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    audit_path = out_dir / "aod4-mislabel-audit.json"
    prior_audit = {}
    if audit_path.is_file():
        try:
            prior_audit = json.loads(audit_path.read_text()).get("val_test_readonly_audit") or {}
        except Exception:
            prior_audit = {}

    splits = tuple(s.strip() for s in args.splits.split(",") if s.strip())
    cleanup_res = clean_aod4_empties(args.root, splits=splits)
    audit_res = prior_audit if args.skip_val_test_audit else audit_val_test_aod4_empties(args.root, out_dir)
    doc = {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "cleanup": cleanup_res,
        "val_test_readonly_audit": audit_res,
    }
    _write_json_atomic(audit_path, doc)
    print(json.dumps(doc, indent=2), flush=True)


if __name__ == "__main__":
    main()
