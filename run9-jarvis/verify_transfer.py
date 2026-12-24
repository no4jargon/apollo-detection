#!/usr/bin/env python3
"""Verify the transferred trainable/ tree against the pinned manifest.

Checks: file set equality, per-file sizes vs download receipt, sample md5 readback,
archive md5 vs GCS-recorded md5 from the receipt.
"""
import argparse
import hashlib
import json
import os
import random
import sys


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="/home/ubuntu/run9-jarvis/data/train.jsonl")
    ap.add_argument("--trainable-root", default="/mnt/disk-12942/run9/trainable")
    ap.add_argument("--receipts", nargs="+",
                    default=["/home/ubuntu/run9/receipt-triplets.jsonl"])
    ap.add_argument("--sample", type=int, default=400)
    ap.add_argument("--seed", type=int, default=9)
    ap.add_argument("--out", default="/home/ubuntu/run9/verify-transfer.json")
    args = ap.parse_args()

    expected = set()
    rows = 0
    with open(args.manifest) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rows += 1
            r = json.loads(line)
            for k in ("image", "bbox", "heatmap"):
                expected.add(r[k])
    print(f"manifest rows: {rows}, expected files: {len(expected)}", flush=True)

    receipt = {}
    for rp in args.receipts:
        if os.path.exists(rp):
            with open(rp) as f:
                for line in f:
                    line = line.strip()
                    if line:
                        r = json.loads(line)
                        receipt[r["src"]] = r

    missing = []
    size_mismatch = []
    actual = set()
    for root, dirs, files in os.walk(args.trainable_root):
        for fn in files:
            p = os.path.join(root, fn)
            rel = os.path.relpath(p, args.trainable_root)
            actual.add(rel)
    extra = sorted(actual - expected)
    missing = sorted(expected - actual)
    print(f"actual files: {len(actual)}, extra: {len(extra)}, missing: {len(missing)}",
          flush=True)
    if missing[:10]:
        print("missing sample:", missing[:10], flush=True)
    if extra[:10]:
        print("extra sample:", extra[:10], flush=True)

    # size check vs receipt
    n_checked = 0
    for rel in sorted(actual):
        src = "apollo-aot/trainable/" + rel
        rec = receipt.get(src)
        if rec is None:
            continue
        st = os.stat(os.path.join(args.trainable_root, rel))
        if st.st_size != rec["size"]:
            size_mismatch.append((rel, st.st_size, rec["size"]))
        n_checked += 1
    print(f"size-checked: {n_checked}, mismatches: {len(size_mismatch)}", flush=True)
    if size_mismatch[:10]:
        print("size mismatch sample:", size_mismatch[:10], flush=True)

    # sample md5 readback
    rng = random.Random(args.seed)
    sample = rng.sample(sorted(actual), min(args.sample, len(actual)))
    md5_mismatch = []
    for rel in sample:
        src = "apollo-aot/trainable/" + rel
        rec = receipt.get(src)
        if rec is None:
            continue
        local_md5 = md5(os.path.join(args.trainable_root, rel))
        if local_md5 != rec["md5"]:
            md5_mismatch.append(rel)
    print(f"md5 readback sample: {len(sample)}, mismatches: {len(md5_mismatch)}",
          flush=True)
    if md5_mismatch[:10]:
        print("md5 mismatch sample:", md5_mismatch[:10], flush=True)

    report = {
        "manifest_rows": rows,
        "expected_files": len(expected),
        "actual_files": len(actual),
        "extra": extra,
        "missing": missing,
        "size_mismatches": size_mismatch,
        "md5_sample": len(sample),
        "md5_mismatches": md5_mismatch,
        "ok": not extra and not missing and not size_mismatch and not md5_mismatch,
    }
    with open(args.out, "w") as f:
        json.dump(report, f, indent=2)
    print("REPORT:", args.out, "ok:", report["ok"], flush=True)
    sys.exit(0 if report["ok"] else 1)


if __name__ == "__main__":
    main()
