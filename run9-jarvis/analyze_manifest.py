#!/usr/bin/env python3
"""Analyze the pinned train.jsonl manifest for Run 9 prep.

Grounds: pair building, singleton count, geometry audit, zero-box tracing,
split re-derivation (published splits ignored).
"""
import collections
import json
import os
from collections import Counter, defaultdict

HERE = os.path.dirname(os.path.abspath(__file__))
MANIFEST = os.path.join(HERE, "data", "train.jsonl")


def main():
    rows = []
    with open(MANIFEST) as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    print(f"total rows: {len(rows)}")

    by_dataset = defaultdict(list)
    for r in rows:
        by_dataset[r["dataset"]].append(r)

    print("\n=== per dataset ===")
    print("dataset | rows | seqs | singletons | zero-box | errors")
    for ds, rs in by_dataset.items():
        seqs = defaultdict(int)
        zerobox = 0
        err = 0
        for r in rs:
            seqs[r["sequence"]] += 1
            if not r.get("ok"):
                err += 1
            if r.get("boxes", -1) == 0:
                zerobox += 1
        singles = sum(1 for v in seqs.values() if v == 1)
        print(f"{ds:32s} | {len(rs):6d} | {len(seqs):5d} | {singles:6d} | {zerobox:5d} | {err:5d}")

    print("\n=== published split counts (ignored, informational) ===")
    split_c = Counter(r.get("split") for r in rows)
    print(dict(split_c))

    print("\n=== original_size distribution (all) ===")
    size_c = Counter(tuple(r.get("original_size") or []) for r in rows)
    for size, n in size_c.most_common(25):
        print(size, n)

    print("\n=== DUT original_size distribution ===")
    size_dut = Counter(tuple(r.get("original_size") or []) for r in by_dataset["DUT-Anti-UAV"])
    for size, n in size_dut.most_common(20):
        print(size, n)

    print("\n=== zero-box rows by dataset ===")
    zb = Counter(r["dataset"] for r in rows if r.get("boxes", -1) == 0)
    print(dict(zb))

    print("\n=== not-ok rows by dataset ===")
    nb = Counter(r["dataset"] for r in rows if not r.get("ok"))
    print(dict(nb))

    print("\n=== singleton sequences by dataset (count of 1-frame sequences) ===")
    for ds, rs in by_dataset.items():
        seqs = Counter(r["sequence"] for r in rs)
        singles = [s for s, v in seqs.items() if v == 1]
        print(f"{ds:32s} singletons={len(singles)}")
        if singles:
            print("   example:", singles[0])

    print("\n=== frames per sequence histogram (top) ===")
    seq_len = Counter()
    for ds, rs in by_dataset.items():
        for v in Counter(r["sequence"] for r in rs).values():
            seq_len[v] += 1
    for k in sorted(seq_len)[:15]:
        print(k, seq_len[k])

    print("\n=== classes field values ===")
    cc = Counter()
    for r in rows:
        for k, v in (r.get("classes") or {}).items():
            cc[k] += v
    print(dict(cc))

    print("\n=== source prefix samples ===")
    src = Counter()
    for r in rows:
        s = r.get("source", "")
        parts = s.split("/")
        src[parts[0] if parts else s] += 1
    print(dict(src))

    print("\n=== frame filename patterns per dataset ===")
    for ds, rs in by_dataset.items():
        stems = [r["frame"].rsplit(".", 1)[0] for r in rs[:5]]
        print(ds, "->", stems[:3])


if __name__ == "__main__":
    main()
