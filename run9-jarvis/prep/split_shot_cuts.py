#!/usr/bin/env python3
"""Conservative offline CamFlow shot-cut audit and physical sequence splitting.

Inspects precomputed non-identity pairs in ``warp-cache.jsonl`` across ALL splits
(train, val, test). Uses warped pixel MAE, warped normalized cross-correlation,
shift-tolerant coarse template correlation (so fast pans stay intact!), and
histogram distance so continuous pans, rotor flicker, or exposure changes are NOT
over-cut.

When ``--apply`` runs, sequences with cuts are split into ``<seq>__shot000``,
``<seq>__shot001``, ... across all 4 parallel roots while strictly preserving the
parent recording's train/val/test split, dropping cross-cut pairs, and remapping
cached CamFlow affines in ``warp-cache.jsonl`` with zero GPU recomputation.

Usage:
    PYTHONPATH=/home/run9-jarvis python3 prep/split_shot_cuts.py --root /home/run9-jarvis --dry-run
    PYTHONPATH=/home/run9-jarvis python3 prep/split_shot_cuts.py --root /home/run9-jarvis --apply
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import shutil
import sys
import time

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_PARENT = SCRIPT_DIR.parent
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from train.camflow_align import WarpCache, warp_previous  # noqa: E402
from train.datasets import FrameSource  # noqa: E402
from train.targets import exact_content_rect  # noqa: E402

IMAGE_EXTS = (".jpg", ".jpeg", ".png")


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


def _norm_corr(a: np.ndarray, b: np.ndarray) -> float:
    fa = a.astype(np.float32)
    fb = b.astype(np.float32)
    fa -= fa.mean()
    fb -= fb.mean()
    denom = float(np.sqrt(np.square(fa).sum() * np.square(fb).sum()))
    if denom < 1e-6:
        return 1.0 if float(np.abs(fa - fb).max()) < 1.0 else 0.0
    return float((fa * fb).sum() / denom)


def _hist_bhatt(a: np.ndarray, b: np.ndarray) -> float:
    ha = cv2.calcHist([a], [0], None, [32], [0, 256]).astype(np.float32)
    hb = cv2.calcHist([b], [0], None, [32], [0, 256]).astype(np.float32)
    cv2.normalize(ha, ha, 1.0, 0.0, cv2.NORM_L1)
    cv2.normalize(hb, hb, 1.0, 0.0, cv2.NORM_L1)
    return float(cv2.compareHist(ha, hb, cv2.HISTCMP_BHATTACHARYYA))


def _shifted_coarse_ncc(prev_c: np.ndarray, curr_c: np.ndarray) -> float:
    """Shift-tolerant normalized correlation over ~19% horiz / 20% vert pan range."""
    ps = cv2.resize(prev_c, (64, 40), interpolation=cv2.INTER_AREA)
    cs = cv2.resize(curr_c, (64, 40), interpolation=cv2.INTER_AREA)
    tmpl = cs[8:32, 12:52]  # center 40x24 -> searches +/-12 px horiz, +/-8 px vert
    if tmpl.std() < 1.5 or ps.std() < 1.5:
        return 1.0 if float(np.abs(ps.astype(np.float32) - cs.astype(np.float32)).mean()) < 10.0 else 0.0
    res = cv2.matchTemplate(ps, tmpl, cv2.TM_CCOEFF_NORMED)
    return float(res.max())


def evaluate_pair_cut(
    pair: dict,
    source: FrameSource,
    warp_cache: WarpCache,
    *,
    mae_thresh: float,
    wncc_thresh: float,
    shift_ncc_thresh: float,
    hist_bhatt_thresh: float,
) -> dict:
    prev = source.read_gray(pair["dataset"], pair["sequence"], pair["prev"])
    curr = source.read_gray(pair["dataset"], pair["sequence"], pair["curr"])
    prev_rect = source.content_rect(pair["dataset"], pair["sequence"], pair["prev"], prev.shape)
    curr_rect = source.content_rect(pair["dataset"], pair["sequence"], pair["curr"], curr.shape)

    key = WarpCache.key(pair["dataset"], pair["sequence"], pair["prev"], pair["curr"], *prev.shape)
    affine = warp_cache.get(key)
    if affine is not None:
        aligned, valid = warp_previous(prev, affine, content_rect=prev_rect)
    else:
        aligned, valid = prev, np.ones(prev.shape, dtype=bool)

    x0, y0, x1, y1 = curr_rect if curr_rect is not None else (0, 0, curr.shape[1], curr.shape[0])
    content_mask = np.zeros(curr.shape, dtype=bool)
    content_mask[y0:y1, x0:x1] = True
    eval_mask = content_mask & valid
    valid_frac = float(eval_mask.sum() / max(1, content_mask.sum()))

    if eval_mask.any():
        a_vals = aligned[eval_mask]
        c_vals = curr[eval_mask]
        warped_mae = float(np.abs(a_vals.astype(np.float32) - c_vals.astype(np.float32)).mean())
        warped_ncc = _norm_corr(a_vals, c_vals)
    else:
        warped_mae = 255.0
        warped_ncc = 0.0

    px0, py0, px1, py1 = prev_rect if prev_rect is not None else (0, 0, prev.shape[1], prev.shape[0])
    prev_c = prev[py0:py1, px0:px1]
    curr_c = curr[y0:y1, x0:x1]
    shift_ncc = _shifted_coarse_ncc(prev_c, curr_c)
    hist_bhatt = _hist_bhatt(prev_c, curr_c)

    # Conservative multi-signal shot-cut rule:
    is_cut = (
        (warped_mae >= mae_thresh and warped_ncc <= wncc_thresh and shift_ncc <= shift_ncc_thresh)
        or (shift_ncc <= 0.25 and hist_bhatt >= hist_bhatt_thresh)
    )
    return {
        "dataset": pair["dataset"],
        "sequence": pair["sequence"],
        "prev": pair["prev"],
        "curr": pair["curr"],
        "split": pair["split"],
        "warped_mae": round(warped_mae, 2),
        "warped_ncc": round(warped_ncc, 4),
        "shift_ncc": round(shift_ncc, 4),
        "hist_bhatt": round(hist_bhatt, 4),
        "valid_frac": round(valid_frac, 4),
        "is_cut": bool(is_cut),
    }


def render_audit_sheet(items: list[dict], source: FrameSource, out_path: Path, title: str) -> None:
    if not items:
        return
    n = min(16, len(items))
    cols = 2  # 2 pairs per row (prev | curr stacked horizontally per cell) -> 8x2 grid
    rows_g = (n + 1) // 2
    fig, axes = plt.subplots(rows_g, 2, figsize=(17, 2.7 * rows_g), dpi=135)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, item in zip(axes_flat, items[:n]):
        p = source.read_gray(item["dataset"], item["sequence"], item["prev"])
        c = source.read_gray(item["dataset"], item["sequence"], item["curr"])
        ps = cv2.resize(p, (480, 304), interpolation=cv2.INTER_AREA)
        cs = cv2.resize(c, (480, 304), interpolation=cv2.INTER_AREA)
        sep = np.full((304, 8), 220, dtype=np.uint8)
        pair_img = np.hstack([ps, sep, cs])
        ax.imshow(pair_img, cmap="gray", vmin=0, vmax=255)
        ax.set_title(
            f"{item['dataset']}/{item['sequence'][:28]} ({item['split']})\n"
            f"MAE={item['warped_mae']:.1f} wNCC={item['warped_ncc']:.2f} shiftNCC={item['shift_ncc']:.2f} bhatt={item['hist_bhatt']:.2f} CUT={item['is_cut']}",
            fontsize=8.2,
            color="#b30000" if item["is_cut"] else "#1b4332",
            fontweight="bold",
        )
        ax.axis("off")
    for ax in axes_flat[n:]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def apply_physical_split(
    root: Path,
    cut_pairs: set[tuple[str, str, str, str]],
) -> dict:
    trainable = root / "trainable"
    train_jsonl = root / "data/train.jsonl"
    pairs_path = root / "manifests/run9-pairs.jsonl"
    split_path = root / "manifests/run9-split.json"
    warp_path = root / "outputs/warp-cache.jsonl"

    pairs = [json.loads(l) for l in pairs_path.read_text().splitlines() if l.strip()]
    train_rows = [json.loads(l) for l in train_jsonl.read_text().splitlines() if l.strip()]
    split_doc = json.loads(split_path.read_text())

    # Group pairs per (dataset, sequence) in exact sequence order
    by_seq_pairs: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for p in pairs:
        by_seq_pairs[(p["dataset"], p["sequence"])].append(p)

    # Compute child sequence name per (ds, seq, frame) for sequences that have >= 1 cut
    seq_shots: dict[tuple[str, str], list[str]] = {}
    frame_new_seq: dict[tuple[str, str, str], str] = {}
    removed_cross_cut_keys: set[str] = set()
    remap_warp_keys: dict[str, str] = {}

    split_sequences_count = 0
    cuts_applied = 0

    for (ds, seq), plist in sorted(by_seq_pairs.items()):
        # Detect cut positions along plist
        cut_indices = [
            i
            for i, p in enumerate(plist)
            if not p.get("identity") and (ds, seq, p["prev"], p["curr"]) in cut_pairs
        ]
        if not cut_indices:
            continue

        split_sequences_count += 1
        cuts_applied += len(cut_indices)
        # Reconstruct ordered frame stems from plist:
        # Pair 0 is (f0 -> f0, id=True); Pair i>=1 has curr = frames[i].
        stems = [plist[0]["curr"]] + [p["curr"] for p in plist[1:]]
        assert len(stems) == len(plist), f"Unexpected pair/frame count in {ds}/{seq}"

        # Assign shot index m to each pair/frame index i
        shot_of_idx = []
        m = 0
        cut_set = set(cut_indices)
        child_names = []
        for i, p in enumerate(plist):
            if i in cut_set:
                m += 1
            cname = f"{seq}__shot{m:03d}"
            shot_of_idx.append(cname)
            frame_new_seq[(ds, seq, stems[i])] = cname
            if not child_names or child_names[-1] != cname:
                child_names.append(cname)
            # Rewrite pair in place
            old_prev, old_curr = p["prev"], p["curr"]
            if i in cut_set:
                removed_cross_cut_keys.add(f"{ds}/{seq}/{old_prev}->{old_curr}")
                p["prev"] = old_curr
                p["identity"] = True
                p["prev_status"] = p.get("curr_status", "annotated")
            elif not p.get("identity"):
                old_pref = f"{ds}/{seq}/{old_prev}->{old_curr}"
                new_pref = f"{ds}/{cname}/{old_prev}->{old_curr}"
                remap_warp_keys[old_pref] = new_pref
            p["sequence"] = cname
        seq_shots[(ds, seq)] = child_names

    # Physically move image / bbox / heatmap / attributes files for split sequences only
    img_root = trainable / "images"
    box_root = trainable / "bounding_box_classes"
    hm_root = trainable / "heatmap"
    attr_root = trainable / "attributes"
    has_attr = attr_root.is_dir()

    # Build fast lookup of source image paths in split sequences before moving
    moved_files = 0
    for (ds, old_seq), child_names in seq_shots.items():
        old_img_dir = img_root / ds / old_seq
        ext_by_stem = {}
        for fpath in old_img_dir.iterdir():
            if fpath.is_file() and fpath.suffix.lower() in IMAGE_EXTS:
                ext_by_stem[fpath.stem] = fpath.suffix

        for cname in child_names:
            (img_root / ds / cname).mkdir(parents=True, exist_ok=True)
            (box_root / ds / cname).mkdir(parents=True, exist_ok=True)
            (hm_root / ds / cname).mkdir(parents=True, exist_ok=True)
            if has_attr:
                (attr_root / ds / cname).mkdir(parents=True, exist_ok=True)

        # Find every stem belonging to old_seq
        for stem, ext in ext_by_stem.items():
            cname = frame_new_seq[(ds, old_seq, stem)]
            shutil.move(str(old_img_dir / f"{stem}{ext}"), str(img_root / ds / cname / f"{stem}{ext}"))

            old_box = box_root / ds / old_seq / f"{stem}.json"
            if old_box.is_file():
                bdoc = json.loads(old_box.read_text())
                bdoc["sequence"] = cname
                new_box = box_root / ds / cname / f"{stem}.json"
                _write_json_atomic(new_box, bdoc)
                old_box.unlink()

            old_hm = hm_root / ds / old_seq / f"{stem}.npy"
            if old_hm.is_file():
                shutil.move(str(old_hm), str(hm_root / ds / cname / f"{stem}.npy"))

            if has_attr:
                old_at = attr_root / ds / old_seq / f"{stem}.json"
                if old_at.is_file():
                    adoc = json.loads(old_at.read_text())
                    adoc["sequence"] = cname
                    new_at = attr_root / ds / cname / f"{stem}.json"
                    _write_json_atomic(new_at, adoc)
                    old_at.unlink()
            moved_files += 1

        # Remove now-empty old directories
        for d in (old_img_dir, box_root / ds / old_seq, hm_root / ds / old_seq, attr_root / ds / old_seq):
            if d.is_dir() and not any(d.iterdir()):
                d.rmdir()

    # Update train.jsonl rows
    for r in train_rows:
        key = (r["dataset"], r["sequence"], r["frame"])
        if key in frame_new_seq:
            ds, old_seq, fr = key
            new_seq = frame_new_seq[key]
            ext = Path(r["image"]).suffix
            r["sequence"] = new_seq
            r["image"] = f"images/{ds}/{new_seq}/{fr}{ext}"
            r["bbox"] = f"bounding_box_classes/{ds}/{new_seq}/{fr}.json"
            r["heatmap"] = f"heatmap/{ds}/{new_seq}/{fr}.npy"
            if r.get("attributes"):
                r["attributes"] = f"attributes/{ds}/{new_seq}/{fr}.json"

    # Update run9-split.json
    for fr_row in split_doc.get("frames", []):
        k = (fr_row["dataset"], fr_row["sequence"], fr_row["frame"])
        if k in frame_new_seq:
            fr_row["sequence"] = frame_new_seq[k]
    recs = split_doc.get("recordings", {})
    for ds, buckets in recs.items():
        for sp, seq_list in buckets.items():
            new_list = []
            for seq in seq_list:
                if (ds, seq) in seq_shots:
                    new_list.extend(seq_shots[(ds, seq)])
                else:
                    new_list.append(seq)
            buckets[sp] = new_list

    # Write updated manifests atomically
    _write_jsonl_atomic(pairs_path, pairs, compact=True)
    _write_jsonl_atomic(train_jsonl, train_rows, compact=False)
    _write_json_atomic(split_path, split_doc)

    # Remap warp-cache.jsonl with zero CamFlow recomputation
    warps_kept = 0
    warps_remapped = 0
    warps_dropped = 0
    if warp_path.is_file():
        new_warps = []
        with warp_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                pref, shape_sfx = row["key"].split("@", 1)
                if pref in removed_cross_cut_keys:
                    warps_dropped += 1
                    continue
                if pref in remap_warp_keys:
                    row["key"] = f"{remap_warp_keys[pref]}@{shape_sfx}"
                    warps_remapped += 1
                else:
                    warps_kept += 1
                new_warps.append(row)
        _write_jsonl_atomic(warp_path, new_warps, compact=False)

    # Verify 100% file and warp-cache integrity after split
    missing_files = 0
    missing_warps = 0
    wc = WarpCache(warp_path, read_only=True) if warp_path.is_file() else None
    src_check = FrameSource(trainable, manifest_jsonl=train_jsonl)
    for r in train_rows:
        if not (trainable / r["image"]).is_file() or not (trainable / r["bbox"]).is_file():
            missing_files += 1
    for p in pairs:
        if p.get("identity") or p["prev"] == p["curr"]:
            continue
        k = WarpCache.key(p["dataset"], p["sequence"], p["prev"], p["curr"], 1216, 1920)
        if wc is not None and wc.get(k) is None:
            missing_warps += 1

    assert missing_files == 0, f"Integrity error: {missing_files} missing files after shot-cut split!"
    assert missing_warps == 0, f"Integrity error: {missing_warps} missing warp-cache entries after remap!"
    return {
        "split_sequences": split_sequences_count,
        "cuts_applied": cuts_applied,
        "frames_moved": moved_files,
        "warps_remapped": warps_remapped,
        "warps_dropped_crosscut": warps_dropped,
        "warps_kept_unchanged": warps_kept,
        "missing_files_postcheck": missing_files,
        "missing_warps_postcheck": missing_warps,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/run9-jarvis"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--workers", type=int, default=24)
    parser.add_argument("--mae-thresh", type=float, default=28.0)
    parser.add_argument("--wncc-thresh", type=float, default=0.35)
    parser.add_argument("--shift-ncc-thresh", type=float, default=0.48)
    parser.add_argument("--hist-bhatt-thresh", type=float, default=0.30)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--apply", action="store_true")
    args = parser.parse_args()
    if not args.dry_run and not args.apply:
        args.dry_run = True

    t0 = time.monotonic()
    root = args.root
    out_dir = args.out_dir or (root / "outputs/w32-v2-prep-audit")
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs = [json.loads(l) for l in (root / "manifests/run9-pairs.jsonl").read_text().splitlines() if l.strip()]
    non_id = [p for p in pairs if not p.get("identity") and p["prev"] != p["curr"]]
    source = FrameSource(root / "trainable", manifest_jsonl=root / "data/train.jsonl")
    warp_cache = WarpCache(root / "outputs/warp-cache.jsonl", read_only=True)

    cv2.setNumThreads(1)
    print(f"Scanning {len(non_id):,} non-identity pairs across train/val/test...", flush=True)
    with ThreadPoolExecutor(max_workers=args.workers) as pool:
        results = list(
            pool.map(
                lambda p: evaluate_pair_cut(
                    p,
                    source,
                    warp_cache,
                    mae_thresh=args.mae_thresh,
                    wncc_thresh=args.wncc_thresh,
                    shift_ncc_thresh=args.shift_ncc_thresh,
                    hist_bhatt_thresh=args.hist_bhatt_thresh,
                ),
                non_id,
            )
        )

    by_ds_tot = Counter(r["dataset"] for r in results)
    by_ds_cut = Counter(r["dataset"] for r in results if r["is_cut"])
    by_split_cut = Counter(r["split"] for r in results if r["is_cut"])
    aod_sub_tot = Counter(
        r["sequence"].split("_")[0] for r in results if r["dataset"] == "AOD-4"
    )
    aod_sub_cut = Counter(
        r["sequence"].split("_")[0] for r in results if r["dataset"] == "AOD-4" and r["is_cut"]
    )

    cuts = [r for r in results if r["is_cut"]]
    borderline = sorted(
        [r for r in results if not r["is_cut"]],
        key=lambda x: (x["warped_mae"], -x["shift_ncc"]),
        reverse=True,
    )

    # Render audit contact sheets on dry-run OR before moving files in apply!
    render_audit_sheet(
        sorted(cuts, key=lambda x: x["warped_mae"], reverse=True)[:16],
        source,
        out_dir / "shot_cut_audit_detected_16.png",
        "Shot-Cut Audit — Top 16 Detected Editorial Cuts (Split Into __shotNNN Scenes)",
    )
    render_audit_sheet(
        borderline[:16],
        source,
        out_dir / "shot_cut_audit_borderline_16.png",
        "Shot-Cut Audit — Top 16 Borderline High-MAE Non-Cuts (Kept Intact — Zero Over-Cutting)",
    )

    per_ds_summary = {
        ds: {
            "non_identity_pairs": by_ds_tot[ds],
            "cuts": by_ds_cut[ds],
            "cut_pct": round(by_ds_cut[ds] / max(1, by_ds_tot[ds]) * 100.0, 3),
        }
        for ds in sorted(by_ds_tot)
    }

    # Over-correction safeguard on continuous single-take datasets
    guard_failures = []
    for ds in ("ARD-MAV", "MMFW-UAV"):
        pct = per_ds_summary.get(ds, {}).get("cut_pct", 0.0)
        if pct > 0.2:
            guard_failures.append(f"{ds} cut_pct={pct:.3f}% > 0.2%")

    audit_doc = {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "thresholds": {
            "mae_thresh": args.mae_thresh,
            "wncc_thresh": args.wncc_thresh,
            "shift_ncc_thresh": args.shift_ncc_thresh,
            "hist_bhatt_thresh": args.hist_bhatt_thresh,
        },
        "total_non_identity_pairs": len(results),
        "total_cuts_detected": len(cuts),
        "cuts_by_split": dict(by_split_cut),
        "per_dataset": per_ds_summary,
        "aod4_by_prefix": {
            k: {"pairs": aod_sub_tot[k], "cuts": aod_sub_cut[k]}
            for k in sorted(aod_sub_tot)
        },
        "overcorrection_guard_warnings": guard_failures,
        "sample_cuts_top25": sorted(cuts, key=lambda x: x["warped_mae"], reverse=True)[:25],
    }

    if args.apply:
        if guard_failures:
            _write_json_atomic(out_dir / "shot-cut-audit.json", audit_doc)
            raise SystemExit(
                f"ABORTED --apply by over-correction guard: {guard_failures}. "
                "Inspect shot_cut_audit_detected_16.png and tighten thresholds."
            )
        cut_set = {(r["dataset"], r["sequence"], r["prev"], r["curr"]) for r in cuts}
        apply_res = apply_physical_split(root, cut_set)
        audit_doc["applied"] = apply_res
    else:
        audit_doc["applied"] = False

    _write_json_atomic(out_dir / "shot-cut-audit.json", audit_doc)
    print(json.dumps({k: v for k, v in audit_doc.items() if k != "sample_cuts_top25"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
