#!/usr/bin/env python3
"""Verify the eight raw archives against their download receipts (md5)."""
import hashlib
import json
import os
import sys

ARCHIVES = [
    ("/home/ubuntu/run9-raw/MMFW-UAV.tar", "/home/ubuntu/run9/receipt-archives.jsonl"),
    ("/home/ubuntu/run9-raw/DUT-Anti-UAV.tar", "/home/ubuntu/run9/receipt-archives.jsonl"),
    ("/mnt/disk-12942/run9/apollo-aot/raw/AOD-4.tar", "/home/ubuntu/run9/receipt-archives-extra.jsonl"),
    ("/mnt/disk-12942/run9/apollo-aot/raw/ARD-MAV.tar", "/home/ubuntu/run9/receipt-archives-extra.jsonl"),
    ("/mnt/disk-12942/run9/apollo-aot/raw/DroneDetectionData-training.tar", "/home/ubuntu/run9/receipt-archives-extra.jsonl"),
    ("/mnt/disk-12942/run9/apollo-aot/raw/LRDD_v1.zip", "/home/ubuntu/run9/receipt-archives-extra.jsonl"),
    ("/mnt/disk-12942/run9/apollo-aot/raw/MIDGARD.tar", "/home/ubuntu/run9/receipt-archives-extra.jsonl"),
    ("/mnt/disk-12942/run9/apollo-aot/raw/UB-SOD.tar", "/home/ubuntu/run9/receipt-archives-extra.jsonl"),
]


def md5(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    receipts = {}
    for rp in sorted({rp for _, rp in ARCHIVES}):
        with open(rp) as f:
            for line in f:
                line = line.strip()
                if line:
                    r = json.loads(line)
                    receipts[r["src"]] = r
    ok = True
    total_bytes = 0
    results = []
    for path, rp in ARCHIVES:
        src = None
        for cand in receipts:
            if path.endswith(cand.rsplit("/", 1)[-1]):
                src = cand
                break
        rec = receipts.get(src) if src else None
        m = md5(path)
        st = os.stat(path)
        total_bytes += st.st_size
        match = rec is not None and m == rec["md5"] and st.st_size == rec["size"]
        ok = ok and match
        results.append({"path": path, "md5": m, "size": st.st_size,
                        "receipt_md5": rec["md5"] if rec else None,
                        "receipt_size": rec["size"] if rec else None,
                        "generation": rec["generation"] if rec else None,
                        "ok": match})
        print(("OK  " if match else "FAIL"), path, st.st_size, flush=True)
    out = "/home/ubuntu/run9/verify-archives.json"
    with open(out, "w") as f:
        json.dump({"ok": ok, "total_bytes": total_bytes, "archives": results}, f, indent=2)
    print("total_bytes:", total_bytes, "ok:", ok, flush=True)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    main()
