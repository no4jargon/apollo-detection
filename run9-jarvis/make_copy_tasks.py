#!/usr/bin/env python3
"""Build the copy task lists from the pinned manifest.

Produces:
  tasks_triplets.jsonl  — all manifest-referenced objects (images, boxes, heatmaps)
  tasks_manifests.jsonl — manifest files themselves
  tasks_archives.jsonl  — the two repair archives (MMFW, DUT)
"""
import json
import os

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "data", "train.jsonl")
OUT = os.path.join(HERE, "data")
TRAINABLE = "apollo-aot/trainable"
RAW = "apollo-aot/raw"


def main():
    rows = []
    with open(MANIFEST) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    seen = set()
    tasks = []
    for r in rows:
        for key in ("image", "bbox", "heatmap"):
            rel = r.get(key)
            if not rel:
                continue
            src = f"{TRAINABLE}/{rel}"
            if src in seen:
                continue
            seen.add(src)
            tasks.append({"src": src, "dst": f"trainable/{rel}"})

    with open(os.path.join(OUT, "tasks_triplets.jsonl"), "w") as f:
        for t in tasks:
            f.write(json.dumps(t) + "\n")
    print(f"triplet tasks: {len(tasks)}")

    manifests = [f"{TRAINABLE}/manifests/{n}" for n in
                 ("train.jsonl", "all_datasets.json")]
    with open(os.path.join(OUT, "tasks_manifests.jsonl"), "w") as f:
        for m in manifests:
            f.write(json.dumps({"src": m, "dst": m.split("/", 2)[2]}) + "\n")
    print("manifest tasks:", len(manifests))

    archives = [
        f"{RAW}/MMFW-UAV.tar",
        f"{RAW}/DUT-Anti-UAV.tar",
    ]
    with open(os.path.join(OUT, "tasks_archives.jsonl"), "w") as f:
        for a in archives:
            f.write(json.dumps({"src": a, "dst": a.split("/", 2)[2]}) + "\n")
    print("archive tasks:", len(archives))


if __name__ == "__main__":
    main()
