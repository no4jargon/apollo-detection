#!/usr/bin/env python3
"""Synchronize Run 9 v2 backgrounds, shot-cut moves, AOD-4 exclusions, and warps
onto persistent JarvisLabs disk 12942 (/mnt/disk-12942/run9).

Run this on run9-cpu-prep after streaming v2 files from run9-gpu over VPC LAN.

Usage:
    python3 /mnt/disk-12942/run9/staging/sync_v2_to_disk12942.py \
        --disk-root /mnt/disk-12942/run9 \
        --gpu-train-jsonl /mnt/disk-12942/run9/staging/gpu-v2-train.jsonl
"""

from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import re
import shutil
import time

SHOT_RE = re.compile(r"^(.+)__shot\d{3}$")


def _write_json_atomic(path: Path, doc: dict, *, compact: bool = True) -> None:
    tmp = path.with_suffix(".tmp")
    text = json.dumps(doc, separators=(",", ":")) if compact else json.dumps(doc, indent=2) + "\n"
    tmp.write_text(text, encoding="utf-8")
    os.replace(tmp, path)


def _write_jsonl_atomic(path: Path, rows: list[dict], *, compact: bool = True) -> None:
    tmp = path.with_suffix(".tmp")
    sep = (",", ":") if compact else None
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write((json.dumps(row, separators=sep) if sep else json.dumps(row)) + "\n")
    os.replace(tmp, path)


def _move_file_if_needed(src: Path, dst: Path) -> bool:
    if dst.is_file():
        if src.is_file() and src != dst:
            src.unlink()
        return False
    if src.is_file():
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(src), str(dst))
        return True
    raise FileNotFoundError(f"Missing expected source file during shot-cut sync: {src} (dst={dst})")


def sync_disk(disk_root: Path, gpu_train_jsonl: Path) -> dict:
    t0 = time.monotonic()
    trainable = disk_root / "trainable"
    t_manifests = trainable / "manifests"
    disk_train_jsonl = t_manifests / "train.jsonl"
    disk_train_v1 = t_manifests / "train.v1.jsonl"
    assert disk_train_jsonl.is_file(), f"Missing disk manifest: {disk_train_jsonl}"
    assert gpu_train_jsonl.is_file(), f"Missing GPU v2 manifest: {gpu_train_jsonl}"

    # 1. Back up v1 disk manifest once before mutating
    if not disk_train_v1.is_file():
        shutil.copy2(disk_train_jsonl, disk_train_v1)

    v1_rows = [json.loads(l) for l in disk_train_v1.read_text(encoding="utf-8").splitlines() if l.strip()]
    v1_by_key: dict[tuple[str, str, str], dict] = {
        (r["dataset"], r["sequence"], r["frame"]): r for r in v1_rows
    }

    gpu_rows = [json.loads(l) for l in gpu_train_jsonl.read_text(encoding="utf-8").splitlines() if l.strip()]

    img_root = trainable / "images"
    box_root = trainable / "bounding_box_classes"
    hm_root = trainable / "heatmap"
    attr_root = trainable / "attributes"

    moved_triplets = 0
    attr_unknown_updated = 0
    bg_attrs_written = 0
    old_dirs_to_prune: set[Path] = set()
    merged_rows: list[dict] = []
    bg_rows: list[dict] = []

    for gr in gpu_rows:
        ds = gr["dataset"]
        seq = gr["sequence"]
        fr = gr["frame"]

        if ds == "backgrounds":
            orig_w, orig_h = (gr.get("original_size") or [1920, 1216])[:2]
            attr_rel = f"attributes/backgrounds/{seq}/{fr}.json"
            attr_path = trainable / attr_rel
            attr_path.parent.mkdir(parents=True, exist_ok=True)
            attr_doc = {
                "dataset": "backgrounds",
                "sequence": seq,
                "frame": fr,
                "image_width": 1920,
                "image_height": 1216,
                "original_width": int(orig_w),
                "original_height": int(orig_h),
                "supervision_status": "confirmed_empty",
                "run9_split": "train",
                "sequence_background": "no_boxes",
                "sequence_subtype": "no_boxes",
                "sequence_sky_box_fraction": None,
                "frame_background": "no_boxes",
                "sky_boxes": 0,
                "busy_boxes": 0,
                "boxes": [],
            }
            if not attr_path.is_file():
                _write_json_atomic(attr_path, attr_doc, compact=True)
                bg_attrs_written += 1

            row = dict(gr)
            row["attributes"] = attr_rel
            row["supervision_status"] = "confirmed_empty"
            row["run9_split"] = "train"
            row["frame_background"] = "no_boxes"
            row["sky_boxes"] = 0
            row["busy_boxes"] = 0
            merged_rows.append(row)
            bg_rows.append(row)
            continue

        m = SHOT_RE.match(seq)
        old_seq = m.group(1) if m else seq
        v1 = v1_by_key.get((ds, old_seq, fr))
        assert v1 is not None, f"Could not find v1 row for ({ds}, {old_seq}, {fr})"

        row = dict(v1)
        ext = Path(gr["image"]).suffix
        row["sequence"] = seq
        row["image"] = f"images/{ds}/{seq}/{fr}{ext}"
        row["bbox"] = f"bounding_box_classes/{ds}/{seq}/{fr}.json"
        row["heatmap"] = f"heatmap/{ds}/{seq}/{fr}.npy"
        row["attributes"] = f"attributes/{ds}/{seq}/{fr}.json"
        if gr.get("supervision_status"):
            row["supervision_status"] = gr["supervision_status"]
        if not row.get("run9_split") and gr.get("run9_split"):
            row["run9_split"] = gr["run9_split"]

        if seq != old_seq:
            old_img = img_root / ds / old_seq / f"{fr}{ext}"
            new_img = img_root / ds / seq / f"{fr}{ext}"
            if _move_file_if_needed(old_img, new_img):
                moved_triplets += 1
            old_dirs_to_prune.add(old_img.parent)

            old_box = box_root / ds / old_seq / f"{fr}.json"
            new_box = box_root / ds / seq / f"{fr}.json"
            _move_file_if_needed(old_box, new_box)
            old_dirs_to_prune.add(old_box.parent)
            bdoc = json.loads(new_box.read_text(encoding="utf-8"))
            if bdoc.get("sequence") != seq:
                bdoc["sequence"] = seq
                _write_json_atomic(new_box, bdoc, compact=False)

            old_hm = hm_root / ds / old_seq / f"{fr}.npy"
            new_hm = hm_root / ds / seq / f"{fr}.npy"
            _move_file_if_needed(old_hm, new_hm)
            old_dirs_to_prune.add(old_hm.parent)

            old_at = attr_root / ds / old_seq / f"{fr}.json"
            new_at = attr_root / ds / seq / f"{fr}.json"
            _move_file_if_needed(old_at, new_at)
            old_dirs_to_prune.add(old_at.parent)
            adoc = json.loads(new_at.read_text(encoding="utf-8"))
            if adoc.get("sequence") != seq or (ds == "AOD-4" and row.get("supervision_status") == "unknown"):
                adoc["sequence"] = seq
                if ds == "AOD-4" and row.get("supervision_status") == "unknown":
                    adoc["supervision_status"] = "unknown"
                _write_json_atomic(new_at, adoc, compact=True)

        if ds == "AOD-4" and row.get("supervision_status") == "unknown":
            at_path = trainable / row["attributes"]
            adoc = json.loads(at_path.read_text(encoding="utf-8"))
            if adoc.get("supervision_status") != "unknown":
                adoc["supervision_status"] = "unknown"
                _write_json_atomic(at_path, adoc, compact=True)
                attr_unknown_updated += 1

        merged_rows.append(row)

    for d in sorted(old_dirs_to_prune):
        if d.is_dir() and not any(d.iterdir()):
            d.rmdir()

    _write_jsonl_atomic(disk_train_jsonl, merged_rows, compact=True)
    _write_jsonl_atomic(t_manifests / "backgrounds.jsonl", bg_rows, compact=True)

    # Strict post-sync verification across all 4 parallel roots, manifests, and warps
    assert len(merged_rows) == 121_115, f"Expected 121115 train.jsonl rows, got {len(merged_rows)}"
    assert len(bg_rows) == 20_000, f"Expected 20000 backgrounds rows, got {len(bg_rows)}"

    missing_modality_files = 0
    for r in merged_rows:
        for key in ("image", "bbox", "heatmap", "attributes"):
            if not (trainable / r[key]).is_file():
                missing_modality_files += 1
    assert missing_modality_files == 0, f"Missing {missing_modality_files} modality files under {trainable}"

    bg_counts = {
        sub: sum(1 for _ in (trainable / sub / "backgrounds").rglob("*") if _.is_file())
        for sub in ("images", "bounding_box_classes", "heatmap", "attributes")
    }
    assert all(v == 20_000 for v in bg_counts.values()), f"Unexpected backgrounds file counts: {bg_counts}"

    pairs_path = disk_root / "manifests/run9-pairs.jsonl"
    warp_path = disk_root / "outputs/warp-cache.jsonl"
    assert pairs_path.is_file(), f"Missing pairs manifest: {pairs_path}"
    assert warp_path.is_file(), f"Missing warp cache: {warp_path}"

    pairs = [json.loads(l) for l in pairs_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(pairs) == 121_115, f"Expected 121115 run9-pairs rows, got {len(pairs)}"

    rem_aod_ce = sum(1 for p in pairs if p["dataset"] == "AOD-4" and p.get("curr_status") == "confirmed_empty")
    assert rem_aod_ce == 0, f"Remaining AOD-4 confirmed_empty pairs: {rem_aod_ce}"

    elig_by_split = Counter(
        p["split"]
        for p in pairs
        if p.get("prev_status", "annotated") != "unknown"
        and p.get("curr_status", "annotated") != "unknown"
    )
    assert dict(elig_by_split) == {"train": 99505, "val": 9519, "test": 11337}, (
        f"Unexpected eligible split counts: {dict(elig_by_split)}"
    )

    wc_keys = {json.loads(l)["key"].split("@", 1)[0] for l in warp_path.read_text(encoding="utf-8").splitlines() if l.strip()}
    missing_warps = sum(
        1
        for p in pairs
        if not p.get("identity")
        and p["prev"] != p["curr"]
        and p.get("prev_status", "annotated") != "unknown"
        and p.get("curr_status", "annotated") != "unknown"
        and f"{p['dataset']}/{p['sequence']}/{p['prev']}->{p['curr']}" not in wc_keys
    )
    assert missing_warps == 0, f"Missing {missing_warps} warps in {warp_path}"

    summary = {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "merged_train_jsonl_rows": len(merged_rows),
        "total_modality_files_verified": len(merged_rows) * 4,
        "missing_modality_files": missing_modality_files,
        "shot_cut_triplets_moved": moved_triplets,
        "aod4_attributes_marked_unknown": attr_unknown_updated,
        "background_attributes_written": bg_attrs_written,
        "backgrounds_counts": bg_counts,
        "run9_pairs_rows": len(pairs),
        "eligible_pairs_by_split": dict(sorted(elig_by_split.items())),
        "warp_cache_rows": len(wc_keys),
        "missing_warps": missing_warps,
    }
    _write_json_atomic(disk_root / "staging/v2-disk-sync-report.json", summary, compact=False)
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--disk-root", type=Path, default=Path("/mnt/disk-12942/run9"))
    parser.add_argument(
        "--gpu-train-jsonl",
        type=Path,
        default=Path("/mnt/disk-12942/run9/staging/gpu-v2-train.jsonl"),
    )
    args = parser.parse_args()
    sync_disk(args.disk_root, args.gpu_train_jsonl)


if __name__ == "__main__":
    main()
