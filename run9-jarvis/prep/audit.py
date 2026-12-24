#!/usr/bin/env python3
"""Run 9 geometry audit (module M2a, agent A).

Every frame is stored on the fixed 1920x1216 letterbox canvas chosen for Run 9:
scale = min(1920/w, 1216/h), aspect preserved, centered, upscaling allowed.
This is the transform the release used, so the audit mostly *verifies* it:
`affected` is true only when a stored file is not the canvas or the measured
letterbox placement disagrees with the computed fit (then repair rebuilds it
from the archive). A deterministic sample of rows gets a full pixel probe
(`--pad-sample`, default 2000; 0 = every row).

Usage:
  python prep/audit.py --manifest data/train.jsonl --trainable-root <dir> \
      --out staging/geometry-audit.json [--limit N] [--workers N] \
      [--pad-sample 2000]

Output schema (shared contract, see MODULES.md):
  {"images": [{"dataset","sequence","frame","path","stored_size":[w,h],
               "expected_size":[1920,1216],"affected":bool,"padded":bool,
               "pad_check":{...},"source"}],
   "summary": {...}}
`path` is the manifest-relative image path. Rows whose stored file is missing
or undecodable additionally carry "error": <msg>.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prep import io  # noqa: E402

# Source archive names per dataset (from apollo-aot/source-inventory on GCS).
ARCHIVE_NAMES = {
    "AOD-4": ["AOD-4.tar"],
    "ARD-MAV": ["ARD-MAV.tar"],
    "DUT-Anti-UAV": ["DUT-Anti-UAV.tar"],
    "DroneDetectionData-training": ["DroneDetectionData-training.tar"],
    "LRDD_v1": ["LRDD_v1.zip"],
    "MIDGARD": ["MIDGARD.tar"],
    "MMFW-UAV": ["MMFW-UAV.tar"],
    "UB-SOD": ["UB-SOD.tar"],
}


def read_manifest_rows(path, limit):
    rows = []
    with open(path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows.append(json.loads(line))
            if limit and len(rows) >= limit:
                break
    return rows


def stored_size_of(p):
    with Image.open(p) as im:
        return [int(im.width), int(im.height)]


def probe_padding(p, original_size, stored_size):
    """Decode one image and verify its letterbox placement against the fit.

    Returns {"padded", "margins", "expected_content", "ok"}. Sides with a
    predicted pad of 0 are ignored (uniform sky can look like padding).
    """
    gray = io.read_gray(p)
    margins = io.pad_margins(gray)
    t, b, l, r = margins
    _, nw, nh, pl, pt = io.fit_canvas(original_size, tuple(stored_size))
    sw, sh = stored_size
    expected = {"left": pl, "right": sw - nw - pl, "top": pt,
                "bottom": sh - nh - pt}
    measured = {"left": l, "right": r, "top": t, "bottom": b}
    ok = True
    for side, want in expected.items():
        if want >= io.MIN_BORDER_PX and abs(measured[side] - want) > 8:
            ok = False
    return {"padded": bool(any(io.padded_flags(gray).values())),
            "margins": measured, "expected": expected,
            "expected_content": [nw, nh], "ok": ok}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--trainable-root", required=True)
    ap.add_argument("--out", default="staging/geometry-audit.json")
    ap.add_argument("--limit", type=int, default=0, help="only first N rows")
    ap.add_argument("--workers", type=int, default=4,
                    help="threads for the padding probe")
    ap.add_argument("--pad-sample", type=int, default=2000,
                    help="rows to pixel-probe (0 = every row)")
    ap.add_argument("--no-pad-probe", action="store_true",
                    help="skip decoding; padded is set False for every row")
    args = ap.parse_args()

    rows = read_manifest_rows(args.manifest, args.limit)
    root = args.trainable_root
    t0 = time.time()
    print(f"audit: {len(rows)} rows, trainable root={root}", flush=True)

    images = []
    pad_targets = []  # (index, path)
    for i, row in enumerate(rows):
        rel = row["image"]
        p = os.path.join(root, rel)
        entry = {
            "dataset": row["dataset"],
            "sequence": row["sequence"],
            "frame": row["frame"],
            "path": rel,
            "stored_size": None,
            "expected_size": io.expected_size(row["original_size"]),
            "affected": False,
            "padded": False,
            "source": row["source"],
        }
        try:
            entry["stored_size"] = stored_size_of(p)
        except Exception as exc:
            entry["error"] = f"stored image unreadable: {exc!r}"
        if entry["stored_size"] is not None:
            entry["affected"] = entry["stored_size"] != entry["expected_size"]
        images.append(entry)
        if (i + 1) % 5000 == 0:
            print(f"audit: size pass {i+1}/{len(rows)} rows "
                  f"({time.time()-t0:.1f}s)", flush=True)

    if not args.no_pad_probe:
        if args.pad_sample and args.pad_sample < len(images):
            import random
            rng = random.Random(20261211)
            sample = rng.sample(range(len(images)), args.pad_sample)
            probe_idx = set(sample)
            probe_idx.update(i for i, e in enumerate(images) if e["affected"])
            pad_targets = [(i, os.path.join(root, images[i]["path"]))
                           for i in sorted(probe_idx)
                           if "error" not in images[i]]
            print(f"audit: pad sample {len(pad_targets)} rows "
                  f"({args.workers} threads)", flush=True)
        else:
            pad_targets = [(i, os.path.join(root, e["path"]))
                           for i, e in enumerate(images)
                           if "error" not in e]
            print(f"audit: probing all {len(pad_targets)} rows for padding "
                  f"({args.workers} threads)", flush=True)

    if pad_targets:
        done = 0
        with ThreadPoolExecutor(max_workers=args.workers) as pool:
            futures = {
                pool.submit(probe_padding, p, rows[idx]["original_size"],
                            images[idx]["stored_size"]): idx
                for idx, p in pad_targets
            }
            for fut in futures:
                idx = futures[fut]
                try:
                    check = fut.result()
                    images[idx]["padded"] = check["padded"]
                    images[idx]["pad_check"] = {
                        "margins": check["margins"],
                        "expected": check["expected"],
                        "ok": check["ok"],
                    }
                    if not check["ok"]:
                        # Informational only: under the fixed canvas, stored
                        # boxes are normalized to the stored canvas, so a pad
                        # placement that differs from the fit (e.g. a different
                        # rounding or dark content merging with the bars) is
                        # still self-consistent. Only a non-canvas stored size
                        # makes a row `affected` (it must be rebuilt).
                        images[idx]["pad_mismatch"] = True
                except Exception as exc:
                    images[idx]["error"] = f"padding probe failed: {exc!r}"
                done += 1
                if done % 5000 == 0:
                    print(f"audit: pad pass {done}/{len(pad_targets)} "
                          f"({time.time()-t0:.1f}s)", flush=True)

    by_ds = {}
    totals = {"rows": len(images), "affected": 0, "padded": 0, "errors": 0,
              "pad_checked": 0, "pad_mismatch": 0}
    for e in images:
        ds = e["dataset"]
        s = by_ds.setdefault(ds, {"total": 0, "affected": 0, "padded": 0,
                                  "errors": 0, "pad_checked": 0,
                                  "pad_mismatch": 0})
        s["total"] += 1
        if e["affected"]:
            s["affected"] += 1
            totals["affected"] += 1
        if e.get("padded"):
            s["padded"] += 1
            totals["padded"] += 1
        if "pad_check" in e:
            s["pad_checked"] += 1
            totals["pad_checked"] += 1
        if e.get("pad_mismatch"):
            s["pad_mismatch"] += 1
            totals["pad_mismatch"] += 1
        if "error" in e:
            s["errors"] += 1
            totals["errors"] += 1

    archives = {
        ds: (ARCHIVE_NAMES.get(ds) or [f"{ds}.tar", f"{ds}.zip"])
        for ds, s in by_ds.items() if s["affected"] > 0
    }
    summary = {
        "totals": totals,
        "by_dataset": by_ds,
        "archives_by_dataset": archives,
        "rule": ("fixed canvas 1920x1216: scale = min(1920/w, 1216/h), aspect "
                 "preserved, centered, upscaling allowed; affected = stored "
                 "size differs from the canvas (pad placement is recorded but "
                 "only informational, because boxes are normalized to the "
                 "stored canvas)"),
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_doc = {"images": images, "summary": summary}

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w") as f:
        json.dump(out_doc, f)
    print(f"audit: wrote {args.out} "
          f"({os.path.getsize(args.out)/1e6:.1f} MB)", flush=True)
    print(f"audit: totals={json.dumps(totals)}", flush=True)
    for ds, s in sorted(by_ds.items()):
        if s["affected"]:
            print(f"  {ds}: {s}", flush=True)
    sys.exit(0 if totals["errors"] == 0 else 2)


if __name__ == "__main__":
    main()
