#!/usr/bin/env python3
"""Probe part 2: DUT XML, MIDGARD image, DroneDetectionData COCO membership."""
import json
import sys

sys.path.insert(0, "/home/ubuntu/run9-jarvis")
from prep import io as pio

ARCH = "/mnt/disk-12942/run9/apollo-aot/raw"
pool = pio.ArchivePool(ARCH)

print("=" * 70)
data = pool.extract_member(pool.locate("DUT-Anti-UAV"), "train/xml/00579.xml")
print("DUT train/xml/00579.xml", len(data), repr(data[:500]))
data = pool.extract_member(pool.locate("DUT-Anti-UAV"), "train/xml/00001.xml")
print("DUT train/xml/00001.xml", len(data), repr(data[:300]))

print("=" * 70)
mid = pool.locate("MIDGARD")
img = pool.extract_member(mid, "MIDGARD/countryside-natural/south-narrow/images/image_00429.png")
print("MIDGARD image_00429.png bytes:", len(img))

print("=" * 70)
rows = [json.loads(line) for line in open("/home/ubuntu/run9-jarvis/data/train.jsonl")] \
    if __import__("os").path.exists("/home/ubuntu/run9-jarvis/data/train.jsonl") else []
if not rows:
    print("manifest not uploaded; using local copy contents passed inline later")

zero = [r for r in rows if r["dataset"] == "DroneDetectionData-training" and r["boxes"] == 0]
print("zero rows:", len(zero))
by_seq = {}
for r in zero:
    by_seq.setdefault(r["sequence"], []).append(r["frame"])
for seq, frames in sorted(by_seq.items()):
    try:
        raw = pool.extract_member(pool.locate("DroneDetectionData-training"),
                                  f"DroneDetectionData-training/{seq}/ground-truth/ground_truth.json")
        doc = json.loads(raw)
    except Exception as exc:  # noqa: BLE001
        print(seq, "ERROR", exc)
        continue
    imgs = {im["file_name"]: im["id"] for im in doc.get("images", [])}
    ann_by_img = {}
    for a in doc.get("annotations", []):
        ann_by_img[a["image_id"]] = ann_by_img.get(a["image_id"], 0) + 1
    cats = {c["id"]: c["name"] for c in doc.get("categories", [])}
    print(f"-- {seq}: images={len(imgs)} annotations={len(doc.get('annotations', []))} "
          f"cats={cats} zero_rows={len(frames)}")
    print("   filenames sample:", sorted(imgs)[:4], "...", sorted(imgs)[-2:])
    missing = [f for f in frames if f not in imgs]
    present_empty = [f for f in frames if f in imgs and ann_by_img.get(imgs[f], 0) == 0]
    present_ann = [f for f in frames if f in imgs and ann_by_img.get(imgs[f], 0) > 0]
    print(f"   of zero rows: filename_missing={len(missing)} present_empty={len(present_empty)} "
          f"present_with_ann={len(present_ann)}")
    if missing[:3]:
        print("   missing examples:", missing[:3])
    if present_ann[:3]:
        ex = present_ann[0]
        iid = imgs[ex]
        sample = [a for a in doc["annotations"] if a["image_id"] == iid][:2]
        print("   zero row with annotation:", ex, json.dumps(sample)[:300])

pool.close()
