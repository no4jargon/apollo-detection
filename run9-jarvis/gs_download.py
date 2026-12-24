#!/usr/bin/env python3
"""Resumable GCS -> local copy with per-file verification and live progress.

Usage:
  python3 gs_download.py --tasks tasks.jsonl --bucket apollobirdnonbirdproject \
      --dest /mnt/disk-123/run9 --threads 24 --progress /home/ubuntu/run9/progress-copy.json

tasks.jsonl: one JSON per line: {"src": "apollo-aot/trainable/images/...", "dst": "trainable/images/..."}
"""

import argparse
import base64
import hashlib
import json
import os
import queue
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from datetime import datetime, timezone

from google.cloud import storage


def md5_hex_of_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def md5_b64_to_hex(b64):
    try:
        return base64.b64decode(b64).hex()
    except Exception:
        return None


class Progress:
    def __init__(self, path, total, start_time):
        self.path = path
        self.lock = threading.Lock()
        self.total = total
        self.start = start_time
        self.completed = 0
        self.bytes_done = 0
        self.retries = 0
        self.failures = 0
        self.failed = []
        self.last = time.time()
        self.sample_completed = 0
        self.sample_bytes = 0
        self.sample_start = start_time

    def add(self, size, retries, ok, name):
        with self.lock:
            self.completed += 1
            self.bytes_done += size
            self.retries += retries
            if not ok:
                self.failures += 1
                self.failed.append(name)
            now = time.time()
            if now - self.last >= 15:
                self.last = now
                self.write(now)

    def write(self, now=None):
        now = now or time.time()
        elapsed = now - self.start
        rate_b = self.bytes_done / max(elapsed, 1e-6)
        rate_o = self.completed / max(elapsed, 1e-6)
        remaining = self.total - self.completed
        eta = (remaining / rate_o) if rate_o > 0 else None
        with open(self.path, "w") as f:
            json.dump({
                "stage": "copy",
                "completed": self.completed,
                "total": self.total,
                "bytes_done": self.bytes_done,
                "bytes_per_sec": rate_b,
                "objects_per_sec": rate_o,
                "elapsed_sec": elapsed,
                "eta_sec": eta,
                "retries": self.retries,
                "failures": self.failures,
                "updated_utc": datetime.now(timezone.utc).isoformat(),
            }, f)

    def finish(self, receipt_path):
        self.write()
        with open(receipt_path, "w") as f:
            json.dump({
                "total": self.total,
                "completed": self.completed,
                "bytes_done": self.bytes_done,
                "retries": self.retries,
                "failures": self.failures,
                "failed": self.failed,
                "elapsed_sec": time.time() - self.start,
                "finished_utc": datetime.now(timezone.utc).isoformat(),
            }, f, indent=2)


def download_one(client, bucket, task, dest_root, retries_max, stat):
    src = task["src"]
    dst_rel = task["dst"]
    dst = os.path.join(dest_root, dst_rel)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    blob = bucket.blob(src)

    attempts = 0
    while True:
        try:
            tmp = dst + f".part-{os.getpid()}-{threading.get_ident()}"
            blob.download_to_filename(tmp)
            expected_md5 = None
            try:
                blob.reload()
                expected_md5 = md5_b64_to_hex(blob.md5_hash)
                expected_size = blob.size
                expected_gen = blob.generation
            except Exception:
                expected_size = None
                expected_gen = None
            local_size = os.path.getsize(tmp)
            local_md5 = md5_hex_of_file(tmp)
            if expected_size is not None and local_size != expected_size:
                raise ValueError(f"size mismatch {local_size} != {expected_size}")
            if expected_md5 and local_md5 != expected_md5:
                raise ValueError(f"md5 mismatch {local_md5} != {expected_md5}")
            os.replace(tmp, dst)
            stat.receipts.append({
                "src": src, "dst": dst_rel, "size": local_size,
                "md5": local_md5, "generation": expected_gen,
            })
            stat.add(local_size, attempts, True, src)
            return True
        except Exception as e:
            attempts += 1
            try:
                if os.path.exists(tmp):
                    os.remove(tmp)
            except OSError:
                pass
            if attempts > retries_max:
                stat.add(0, attempts, False, src)
                print(f"FAILED after {attempts} attempts: {src}: {e}", flush=True)
                return False
            time.sleep(min(30, 2 ** attempts))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--bucket", required=True)
    ap.add_argument("--dest", required=True)
    ap.add_argument("--threads", type=int, default=24)
    ap.add_argument("--progress", required=True)
    ap.add_argument("--receipt", required=True)
    ap.add_argument("--max-retries", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0, help="process at most N tasks")
    args = ap.parse_args()

    tasks = []
    with open(args.tasks) as f:
        for line in f:
            line = line.strip()
            if line:
                tasks.append(json.loads(line))
    if args.limit:
        tasks = tasks[: args.limit]
    print(f"{len(tasks)} tasks", flush=True)

    os.makedirs(os.path.dirname(args.receipt), exist_ok=True)
    receipts_path = args.receipt + ".jsonl"
    stat = Progress(args.progress, len(tasks), time.time())
    stat.receipts = []
    stat.write()

    client = storage.Client(project="apollobird")
    bucket = client.bucket(args.bucket)

    done = 0
    with ThreadPoolExecutor(max_workers=args.threads) as pool:
        futures = {pool.submit(download_one, client, bucket, t, args.dest,
                               args.max_retries, stat): t for t in tasks}
        for fut in as_completed(futures):
            try:
                fut.result()
            except Exception as e:
                print(f"worker error: {e}", flush=True)
            done += 1
            if done % 500 == 0:
                stat.write()

    with open(receipts_path, "w") as f:
        for r in stat.receipts:
            f.write(json.dumps(r) + "\n")
    stat.finish(args.receipt)
    print(f"DONE completed={stat.completed} failures={stat.failures}", flush=True)
    sys.exit(1 if stat.failures else 0)


if __name__ == "__main__":
    main()
