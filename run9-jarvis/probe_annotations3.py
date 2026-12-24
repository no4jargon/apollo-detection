#!/usr/bin/env python3
"""Probe part 3: DroneDetectionData zero-row membership with stem matching."""
import json
import os
import sys

sys.path.insert(0, "/home/ubuntu/run9-jarvis")
from prep import io as pio

ARCH = "/mnt/disk-12942/run9/apollo-aot/raw"
pool = pio.ArchivePool(ARCH)
rows = [json.loads(line) for line in open("/home/ubuntu/run9-jarvis/data/train.jsonl")]
zero = [r for r in rows if r["dataset"] == "DroneDetectionData-training" and r["boxes"] == 0]
by_seq = {}
for r in zero:
    by_seq.setdefault(r["sequence"], []).append(r["frame"])
for seq, frames in sorted(by_seq.items()):
    raw = pool.extract_member(pool.locate("DroneDetectionData-training"),
                              f"DroneDetectionData-training/{seq}/ground-truth/ground_truth.json")
    doc = json.loads(raw)
    stem_to_id = {os.path.splitext(im["file_name"])[0]: im["id"] for im in doc.get("images", [])}
    ann_by_img = {}
    for a in doc.get("annotations", []):
        ann_by_img[a["image_id"]] = ann_by_img.get(a["image_id"], 0) + 1
    # try raw and zero-stripped / zero-padded int stems
    def find(fr):
        if fr in stem_to_id:
            return fr, "exact"
        try:
            n = int(fr)
        except ValueError:
            return None, None
        for cand, kind in ((f"{n}", "int"), (f"{n:03d}", "pad3"), (f"{n:04d}", "pad4")):
            if cand in stem_to_id:
                return cand, kind
        return None, None

    out = {"exact_empty": [], "int_empty": [], "pad_empty": [], "present_ann": [],
           "missing": []}
    for fr in frames:
        cand, kind = find(fr)
        if cand is None:
            out["missing"].append(fr)
            continue
        if ann_by_img.get(stem_to_id[cand], 0) > 0:
            out["present_ann"].append((fr, cand, kind, ann_by_img[stem_to_id[cand]]))
        elif kind == "exact":
            out["exact_empty"].append(fr)
        elif kind == "int":
            out["int_empty"].append(fr)
        else:
            out["pad_empty"].append(fr)
    print(f"-- {seq}: rows={len(frames)} " +
          ", ".join(f"{k}={len(v)}" for k, v in out.items()))
    for k in ("present_ann", "pad_empty"):
        if out[k]:
            print(f"   {k} examples:", out[k][:4])
    print("   json stems:", sorted(stem_to_id)[:3], "...", sorted(stem_to_id)[-2:])

pool.close()
