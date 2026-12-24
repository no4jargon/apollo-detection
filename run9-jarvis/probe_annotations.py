#!/usr/bin/env python3
"""One-off probe of real source annotation payloads for the zero-box rows."""
import json
import sys

sys.path.insert(0, "/home/ubuntu/run9-jarvis")
from prep import io as pio

ARCH = "/mnt/disk-12942/run9/apollo-aot/raw"
pool = pio.ArchivePool(ARCH)

CASES = [
    ("AOD-4", "AOD 4/Annotations/PASCAL VOC Annotation format/test/"
              "yt-04z02TNjio0-0004_jpg.rf.ae063bd39a34bea865f4919948916d74.xml"),
    ("AOD-4", "AOD 4/Annotations/YOLOv8 format/test/labels/"
              "yt-04z02TNjio0-0004_jpg.rf.ae063bd39a34bea865f4919948916d74.txt"),
    ("ARD-MAV", "ARD-MAV/ARD-MAV/Annotations/phantom08/phantom08_0292.xml"),
    ("DUT-Anti-UAV", "train/xml/00579.xml"),
    ("MIDGARD", "MIDGARD/countryside-natural/south-narrow/annotation/annot_00429.csv"),
    ("MIDGARD", "MIDGARD/countryside-natural/north-fisheye/annotation/annot_00000.csv"),
    ("LRDD_v1", "labels/DRONE_012_225.txt"),
    ("LRDD_v1", "labels/DRONE_012_224.txt"),
]

for ds, member in CASES:
    path = pool.locate(ds)
    print("=" * 70)
    print(ds, "|", member)
    print("archive:", path)
    try:
        data = pool.extract_member(path, member)
    except Exception as exc:  # noqa: BLE001
        print("ERROR:", type(exc).__name__, exc)
        continue
    print("bytes:", len(data))
    print(repr(data[:700]))

# DroneDetectionData aggregate JSONs
for seq in ("container", "campus", "city"):
    member = f"DroneDetectionData-training/{seq}/ground-truth/ground_truth.json"
    path = pool.locate("DroneDetectionData-training")
    print("=" * 70)
    print("DroneDetectionData", seq, "archive:", path)
    try:
        data = pool.extract_member(path, member)
    except Exception as exc:  # noqa: BLE001
        print("ERROR:", type(exc).__name__, exc)
        continue
    print("bytes:", len(data))
    try:
        doc = json.loads(data)
        print("top keys:", list(doc)[:20] if isinstance(doc, dict) else type(doc).__name__)
        print(json.dumps(doc, indent=1)[:1200])
    except Exception as exc:  # noqa: BLE001
        print("not json:", exc, repr(data[:300]))

pool.close()
