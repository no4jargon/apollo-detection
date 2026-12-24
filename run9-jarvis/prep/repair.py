#!/usr/bin/env python3
"""Run 9 geometry repair (module M2a, agent A).

For every affected row in the geometry audit:
  * rebuild the pixel content on the fixed 1920x1216 canvas (scale =
    min(1920/w, 1216/h), aspect preserved, centered, upscaling allowed) and
    overwrite the stored image;
  * regenerate the box JSON normalized to the canvas (padding offsets
    included), keeping the object count equal to the manifest `boxes` value;
  * regenerate the stride-4 float32 heatmap npy (gaussians at box centers,
    the tasks/heatmaps.py gaussian, diameter_scale=3.0).

Box source order per row:
  1. source annotation from the source archive (DUT-Anti-UAV: PASCAL-VOC XML
     in <split>/xml/<frame>.xml; "UAV" -> "non-bird", per source-class-map).
     If the XML object count differs from the manifest, the stored-box
     affine inverse is used instead and a warning is logged.
  2. affine inverse of the stored box JSON through the (verified) release
     resize+letterbox transform -- used when the archive/annotation is
     unavailable. This preserves object counts and works for every dataset.

Pixel source order per row:
  1. the original member from the source archive (lossless rebuild);
  2. content-crop fallback: crop the letterboxed stored frame with the
     reconstructed transform and rescale (used when the archive is missing
     or does not contain the member).

Unaffected rows are never touched. Receipts (one JSON per rebuilt file):
  {"path","before_md5","after_md5","new_size":[w,h],"source_member"}.

Usage:
  python prep/repair.py --audit staging/geometry-audit.json \
      --manifest data/train.jsonl --archive-root <raw dir> \
      --trainable-root <dir> --out staging/repair-receipt.jsonl \
      [--limit N] [--dry-run]

A machine-readable summary is written next to the receipt
(<out>.summary.json).
"""
from __future__ import annotations

import argparse
import io as _io
import json
import os
import re
import sys
import time

import numpy as np
from PIL import Image

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prep import io  # noqa: E402

PAD_CROSSCHECK_PX = 6  # JPEG edge ringing eats up to ~4 px per edge


def xml_member_for_dut(source):
    """DUT layout: <split>/img/00001.jpg -> <split>/xml/00001.xml."""
    parts = source.split("/")
    if len(parts) >= 2 and parts[-2] == "img":
        parts[-2] = "xml"
    return re.sub(r"\.(jpg|jpeg|png)$", ".xml", "/".join(parts), flags=re.I)


def load_manifest_index(path):
    index = {}
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            index.setdefault(row["image"], row)
    return index


def repair_one(entry, row, pool, trainable_root):
    """Rebuild image + box JSON + heatmap for one affected row.

    Returns (receipt_dict, status_dict) or raises on irrecoverable failure.
    """
    rel = entry["path"]
    img_path = os.path.join(trainable_root, rel)
    dataset = row["dataset"]
    source = row["source"]
    orig = [int(x) for x in row["original_size"]]
    stored = [int(x) for x in entry["stored_size"]]
    expected = [int(x) for x in entry["expected_size"]]

    status = {"dataset": dataset, "image_mode": "?", "box_mode": "?"}

    before_md5 = io.md5_file(img_path)
    archive = pool.locate(dataset)

    # ------- pixel content -------------------------------------------------
    src_bytes = None
    new_im = None
    if archive:
        try:
            src_bytes = pool.extract_member(archive, source)
        except KeyError:
            src_bytes = None
        if src_bytes is not None:
            try:
                with Image.open(_io.BytesIO(src_bytes)) as probe:
                    probe.verify()
                    if [probe.width, probe.height] != orig:
                        raise ValueError(
                            f"source member size {[probe.width, probe.height]} "
                            f"!= manifest original_size {orig}")
                new_im = Image.open(_io.BytesIO(src_bytes))
            except Exception as exc:
                src_bytes = None
                print(f"repair: {rel}: source member unusable: {exc}",
                      flush=True)

    if src_bytes is not None and new_im is not None:
        status["image_mode"] = f"archive:{os.path.basename(archive)}"
        source_member = f"{os.path.basename(archive)}::{source}"
    else:
        status["image_mode"] = "fallback:content-crop"
        source_member = "fallback:content-crop"
        k, pL, pT, nw, nh = io.release_old_transform(orig, stored)
        # cross-check the reconstructed letterbox against measured pad runs
        gray = io.read_gray(img_path)
        top, bottom, left, right = io.pad_margins(gray)
        think_w, think_h = stored
        warns = []
        if abs(left - pL) > PAD_CROSSCHECK_PX:
            warns.append(f"left pad {left} != {pL}")
        if abs(right - (think_w - nw - pL)) > PAD_CROSSCHECK_PX:
            warns.append(f"right pad {right} != {think_w - nw - pL}")
        if abs(top - pT) > PAD_CROSSCHECK_PX:
            warns.append(f"top pad {top} != {pT}")
        if abs(bottom - (think_h - nh - pT)) > PAD_CROSSCHECK_PX:
            warns.append(f"bottom pad {bottom} != {think_h - nh - pT}")
        if warns:
            print(f"repair: {rel}: pad cross-check mismatch: {warns}",
                  flush=True)
            status["pad_mismatch"] = warns
        with Image.open(img_path) as stored_im:
            crop = stored_im.crop((pL, pT, pL + nw, pT + nh))
        _, fit_w, fit_h, _, _ = io.fit_canvas(orig, tuple(expected))
        new_im = crop.resize((fit_w, fit_h), Image.LANCZOS)

    if [new_im.width, new_im.height] != expected:
        # Fixed canvas: fit the source with scale = min(cw/w, ch/h), keep the
        # aspect ratio, center it, and leave the release's black bars. (The
        # old native-size rule resized straight to `expected`; that would
        # stretch letterboxed frames.)
        s, nw, nh, pad_left, pad_top = io.fit_canvas(orig, expected)
        content = new_im.resize((nw, nh), Image.LANCZOS) \
            if (new_im.width, new_im.height) != (nw, nh) else new_im
        canvas = Image.new("RGB", tuple(expected), (0, 0, 0))
        canvas.paste(content, (pad_left, pad_top))
        new_im = canvas

    new_bytes = io.save_image_bytes(new_im, rel)
    with Image.open(_io.BytesIO(new_bytes)) as check:
        if [check.width, check.height] != expected:
            raise RuntimeError(
                f"encoded image {[check.width, check.height]} != {expected}")

    # ------- boxes ---------------------------------------------------------
    boxes_src_px = []
    if dataset == "DUT-Anti-UAV" and archive and src_bytes is not None:
        xml_member = xml_member_for_dut(source)
        try:
            xml_bytes = pool.extract_member(archive, xml_member)
            parsed = io.parse_pascal_voc(xml_bytes)
        except KeyError:
            print(f"repair: {rel}: XML {xml_member} missing in archive; "
                  f"using stored-box affine inverse", flush=True)
            parsed = None
        if parsed is not None:
            if len(parsed) != int(row["boxes"]):
                print(f"repair: {rel}: XML object count {len(parsed)} != "
                      f"manifest boxes {row['boxes']}; falling back to "
                      f"stored-box affine inverse", flush=True)
                status["xml_count_mismatch"] = len(parsed)
            else:
                boxes_src_px = parsed
                status["box_mode"] = "pascal-voc-xml"
    if not boxes_src_px:
        doc = io.load_box_json(os.path.join(trainable_root, row["bbox"]))
        stored_boxes = doc.get("boxes", [])
        boxes_src_px = io.boxes_source_px_from_stored(stored_boxes, orig,
                                                      stored)
        status["box_mode"] = "affine-inverse-of-stored"

    if len(boxes_src_px) != int(row["boxes"]):
        raise RuntimeError(
            f"object count {len(boxes_src_px)} != manifest boxes {row['boxes']}")

    boxes_norm = io.boxes_normalized(boxes_src_px, expected, orig)
    for b in boxes_norm:
        if not (-1e-4 <= b["x_center"] <= 1 + 1e-4) or \
           not (-1e-4 <= b["y_center"] <= 1 + 1e-4) or \
           b["x_width"] < 0 or b["y_width"] < 0:
            raise RuntimeError(f"degenerate repaired box: {b}")

    px_boxes = io.boxes_px_in_repaired(boxes_src_px, orig)
    heatmap = io.build_heatmap([b[:4] for b in px_boxes], tuple(expected))
    if heatmap.dtype != np.float32:
        raise RuntimeError(f"heatmap dtype {heatmap.dtype}; expected float32")
    exp_shape = (1, -(-expected[1] // io.HEATMAP_STRIDE),
                 -(-expected[0] // io.HEATMAP_STRIDE))
    if tuple(heatmap.shape) != exp_shape:
        raise RuntimeError(f"heatmap shape {heatmap.shape} != {exp_shape}")

    box_doc = io.release_box_json_template(row, expected, orig, boxes_norm)

    # ------- commit --------------------------------------------------------
    os.makedirs(os.path.dirname(img_path), exist_ok=True)
    tmp = img_path + f".repair-{os.getpid()}.tmp"
    with open(tmp, "wb") as f:
        f.write(new_bytes)
    os.replace(tmp, img_path)

    bbox_path = os.path.join(trainable_root, row["bbox"])
    os.makedirs(os.path.dirname(bbox_path), exist_ok=True)
    with open(bbox_path, "w") as f:
        json.dump(box_doc, f)

    heatmap_path = os.path.join(trainable_root, row["heatmap"])
    os.makedirs(os.path.dirname(heatmap_path), exist_ok=True)
    np.save(heatmap_path, heatmap)

    after_md5 = io.md5_file(img_path)
    return {
        "path": rel,
        "before_md5": before_md5,
        "after_md5": after_md5,
        "new_size": expected,
        "source_member": source_member,
    }, status


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--audit", required=True)
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--archive-root", required=True)
    ap.add_argument("--trainable-root", required=True)
    ap.add_argument("--out", default="staging/repair-receipt.jsonl")
    ap.add_argument("--limit", type=int, default=0,
                    help="only first N affected rows")
    ap.add_argument("--shard", type=int, default=0,
                    help="0-based shard index for parallel repair processes")
    ap.add_argument("--shards", type=int, default=1,
                    help="total repair shards; rows are assigned round-robin")
    ap.add_argument("--dry-run", action="store_true",
                    help="compute everything but write nothing")
    args = ap.parse_args()
    if not (0 <= args.shard < max(1, args.shards)):
        raise SystemExit("--shard must satisfy 0 <= shard < shards")

    with open(args.audit) as f:
        audit = json.load(f)
    images = audit.get("images", [])
    affected = [e for e in images if e.get("affected") and "error" not in e]
    if args.limit:
        affected = affected[: args.limit]
    if args.shards > 1:
        affected = [e for i, e in enumerate(affected) if i % args.shards == args.shard]
    print(f"repair: {len(affected)} affected rows "
          f"(shard {args.shard}/{args.shards}, audit total {len(images)})", flush=True)

    index = load_manifest_index(args.manifest)
    pool = io.ArchivePool(args.archive_root)
    t0 = time.time()
    repaired = 0
    problems = []
    by_ds = {}
    warnings = {"pad_mismatch": 0, "xml_count_mismatch": 0, "xml_missing": 0}

    def note(dataset, key):
        d = by_ds.setdefault(dataset, {"archive_images": 0, "fallback_images": 0,
                                       "xml_boxes": 0, "affine_boxes": 0,
                                       "failed": 0})
        d[key] += 1

    receipt_path = args.out
    os.makedirs(os.path.dirname(os.path.abspath(receipt_path)), exist_ok=True)
    if not args.dry_run:
        open(receipt_path, "w").close()  # start fresh
    receipt = open(receipt_path, "a") if not args.dry_run else None

    try:
        for i, entry in enumerate(affected):
            rel = entry["path"]
            row = index.get(rel)
            if row is None:
                problems.append(f"{rel}: manifest row not found")
                note(entry["dataset"], "failed")
                continue
            try:
                rec, status = repair_one(entry, row, pool, args.trainable_root)
            except Exception as exc:
                problems.append(f"{rel}: {exc!r}")
                note(entry["dataset"], "failed")
                print(f"repair: FAIL {rel}: {exc!r}", flush=True)
                continue
            if receipt is not None:
                receipt.write(json.dumps(rec) + "\n")
                receipt.flush()
            repaired += 1
            if status["image_mode"].startswith("archive"):
                note(entry["dataset"], "archive_images")
            else:
                note(entry["dataset"], "fallback_images")
            if status["box_mode"] == "pascal-voc-xml":
                note(entry["dataset"], "xml_boxes")
            else:
                note(entry["dataset"], "affine_boxes")
            if "pad_mismatch" in status:
                warnings["pad_mismatch"] += 1
            if "xml_count_mismatch" in status:
                warnings["xml_count_mismatch"] += 1
            if (i + 1) % 1000 == 0:
                print(f"repair: {i+1}/{len(affected)} rows "
                      f"({time.time()-t0:.1f}s)", flush=True)
    finally:
        if receipt is not None:
            receipt.close()
        pool.close()

    summary = {
        "affected": len(affected),
        "repaired": repaired,
        "problems": problems,
        "problems_count": len(problems),
        "by_dataset": by_ds,
        "warnings": warnings,
        "annotation_formats": {
            "DUT-Anti-UAV": "pascal-voc-xml",
            "other datasets": "affine-inverse-of-stored-boxes (annotation "
                              "formats not yet wired; see problems/notes)",
        },
        "notes": [
            "Unaffected rows are never touched (byte-identical).",
            "Affine inverse relies on the release transform "
            "k=round(w*min(1920/w,1216/h))/w and center letterbox; this is "
            "also the Run 9 fixed-canvas rule, verified against DUT source "
            "XMLs and pad pixels.",
            "Archive images mode requires <archive-root>/<dataset>.{tar,zip} "
            "(raw dir on the VM, e.g. /mnt/disk-12942/run9/raw).",
            "Datasets other than DUT-Anti-UAV currently regenerate boxes from "
            "the stored box JSON (exact object counts); source annotation "
            "parsers can be added per archive.",
        ],
        "elapsed_sec": round(time.time() - t0, 1),
    }
    summary_path = os.path.splitext(receipt_path)[0] + ".summary.json"
    if not args.dry_run:
        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=2)
        print(f"repair: wrote {receipt_path} "
              f"({os.path.getsize(receipt_path)} bytes)", flush=True)
        print(f"repair: wrote {summary_path}", flush=True)
    else:
        print("repair: DRY RUN -- no files written", flush=True)
    print(f"repair: repaired={repaired} problems={len(problems)} "
          f"({time.time()-t0:.1f}s)", flush=True)
    for ds, d in sorted(by_ds.items()):
        print(f"  {ds}: {d}", flush=True)
    if problems:
        print("repair: problems:", flush=True)
        for p in problems:
            print("  -", p, flush=True)
    sys.exit(1 if problems else 0)


if __name__ == "__main__":
    main()
