#!/usr/bin/env python3
"""Precompute all non-identity CamFlow affines in parallel across GPUs.

Because CamFlow is frozen and deterministic, computing every non-identity
pair's 2x3 affine once on the 4xH200 GPUs eliminates CPU CamFlow and WarpCache
lock contention from DataLoader workers during training.

Usage:
    python -m train.precompute_warps \
        --pairs manifests/run9-pairs.jsonl \
        --trainable trainable \
        --out outputs/warp-cache.jsonl \
        --gpus 0,1,2,3 --io-workers 6
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import torch

from . import config
from .camflow_align import CamFlowAligner, WarpCache, prepare_roi_patch
from .config import load_pairs
from .datasets import FrameSource


def non_identity_pairs(pairs: list[dict]) -> list[dict]:
    seen: set[str] = set()
    unique: list[dict] = []
    for pair in pairs:
        if pair.get("identity") or pair["prev"] == pair["curr"]:
            continue
        prefix = f"{pair['dataset']}/{pair['sequence']}/{pair['prev']}->{pair['curr']}"
        if prefix not in seen:
            seen.add(prefix)
            unique.append(pair)
    return unique


def load_existing_rows(path: Path) -> dict[str, dict]:
    rows: dict[str, dict] = {}
    if not path.is_file():
        return rows
    with path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError:
                continue
            affine = np.asarray(row.get("affine", []), dtype=np.float64)
            if "key" in row and affine.shape == (2, 3) and np.isfinite(affine).all():
                rows[row["key"]] = row
    return rows


def verify_gpu_vs_cpu(pairs: list[dict], source: FrameSource, count: int = 2) -> None:
    sample = non_identity_pairs(pairs)[:count]
    if not sample:
        raise RuntimeError("No non-identity pairs found for parity check")
    cpu_aligner = CamFlowAligner(device="cpu", threads=4)
    gpu_aligner = CamFlowAligner(device="cuda:0")
    for pair in sample:
        prev = source.read_gray(pair["dataset"], pair["sequence"], pair["prev"])
        curr = source.read_gray(pair["dataset"], pair["sequence"], pair["curr"])
        res_cpu = cpu_aligner.align_pair(prev, curr, compute_qc_mae=False)
        res_gpu = gpu_aligner.align_pair(prev, curr, compute_qc_mae=False)
        diff = np.abs(res_cpu.affine - res_gpu.affine)
        linear_diff = float(diff[:, :2].max())
        trans_diff = float(diff[:, 2].max())
        print(
            f"parity {pair['dataset']}/{pair['sequence']} {pair['prev']}->{pair['curr']}: "
            f"linear_max_diff={linear_diff:.2e} trans_max_diff={trans_diff:.4f} px",
            flush=True,
        )
        if linear_diff > 1e-3 or trans_diff > 0.25:
            raise RuntimeError(
                f"GPU vs CPU CamFlow parity failed: linear={linear_diff}, trans={trans_diff}"
            )


def _prepare_pair(
    source: FrameSource, pair: dict, side_margin: float, bottom_fraction: float
) -> tuple[dict, tuple[int, int], tuple]:
    prev = source.read_gray(pair["dataset"], pair["sequence"], pair["prev"])
    curr = source.read_gray(pair["dataset"], pair["sequence"], pair["curr"])
    if prev.shape != curr.shape:
        raise ValueError(f"Pair frames differ in size: {pair}")
    prev_rect = source.content_rect(pair["dataset"], pair["sequence"], pair["prev"], prev.shape)
    prep = prepare_roi_patch(
        prev, curr, side_margin=side_margin, bottom_fraction=bottom_fraction, content_rect=prev_rect
    )
    return pair, prev.shape, prep


def run_worker(
    pairs_path: Path,
    trainable_root: Path,
    shard_out: Path,
    rank: int,
    world: int,
    io_workers: int,
    batch_size: int,
    existing_prefixes: set[str],
) -> None:
    cv2.setNumThreads(1)
    torch.set_num_threads(1)
    all_pairs = non_identity_pairs(load_pairs(pairs_path))
    todo = [
        p
        for idx, p in enumerate(all_pairs)
        if idx % world == rank
        and f"{p['dataset']}/{p['sequence']}/{p['prev']}->{p['curr']}" not in existing_prefixes
    ]
    shard_out.parent.mkdir(parents=True, exist_ok=True)
    if not todo:
        shard_out.write_text("")
        return
    source = FrameSource(trainable_root)
    aligner = CamFlowAligner(device="cuda:0")
    aligner._load()
    done = 0
    with shard_out.open("w") as stream, ThreadPoolExecutor(max_workers=io_workers) as pool:
        for start in range(0, len(todo), batch_size):
            chunk = todo[start : start + batch_size]
            items = list(
                pool.map(
                    lambda p: _prepare_pair(source, p, aligner.side_margin, aligner.bottom_fraction),
                    chunk,
                )
            )
            aligned = aligner.align_prepared_batch([it[2] for it in items])
            for (pair, shape, _), (affine, qc) in zip(items, aligned, strict=True):
                key = WarpCache.key(
                    pair["dataset"], pair["sequence"], pair["prev"], pair["curr"], *shape
                )
                stream.write(json.dumps({"key": key, "affine": affine.tolist(), "qc": qc}) + "\n")
                done += 1
            stream.flush()
    print(f"[precompute rank {rank}] finished {done} pairs", flush=True)


def count_lines(paths: list[Path]) -> int:
    total = 0
    for p in paths:
        if p.is_file():
            with p.open("rb") as f:
                total += sum(1 for _ in f)
    return total


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=Path, default=config.PAIRS_MANIFEST)
    parser.add_argument("--trainable", type=Path, default=config.TRAINABLE_ROOT)
    parser.add_argument("--out", type=Path, default=config.OUT_DIR / "warp-cache.jsonl")
    parser.add_argument("--gpus", default="0,1,2,3")
    parser.add_argument("--io-workers", type=int, default=12)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--verify-gpu-vs-cpu", action="store_true")
    parser.add_argument("--worker-rank", type=int, default=None)
    parser.add_argument("--worker-world", type=int, default=None)
    parser.add_argument("--shard-out", type=Path, default=None)
    parser.add_argument("--existing-prefixes-file", type=Path, default=None)
    args = parser.parse_args()

    if args.worker_rank is not None:
        prefixes = set(args.existing_prefixes_file.read_text().splitlines()) if args.existing_prefixes_file else set()
        run_worker(
            args.pairs,
            args.trainable,
            args.shard_out,
            args.worker_rank,
            args.worker_world,
            args.io_workers,
            args.batch_size,
            prefixes,
        )
        return

    all_non_id = non_identity_pairs(load_pairs(args.pairs))
    if args.verify_gpu_vs_cpu:
        verify_gpu_vs_cpu(all_non_id, FrameSource(args.trainable))
        return

    existing_rows = load_existing_rows(args.out)
    existing_prefixes = {k.split("@", 1)[0] for k in existing_rows}
    remaining = sum(
        1
        for p in all_non_id
        if f"{p['dataset']}/{p['sequence']}/{p['prev']}->{p['curr']}" not in existing_prefixes
    )
    print(
        f"[precompute] total non-identity pairs={len(all_non_id)}, "
        f"already_cached={len(existing_rows)}, remaining={remaining}",
        flush=True,
    )
    if remaining == 0:
        print("[precompute] all non-identity pairs already cached; skipping", flush=True)
        return

    gpu_ids = [g.strip() for g in args.gpus.split(",") if g.strip()]
    if not gpu_ids:
        raise SystemExit("No GPUs specified")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    prefixes_file = args.out.parent / ".precompute-existing-prefixes.txt"
    prefixes_file.write_text("\n".join(sorted(existing_prefixes)))

    shards = [args.out.parent / f"{args.out.name}.shard{rank}" for rank in range(len(gpu_ids))]
    procs: list[subprocess.Popen] = []
    started = time.monotonic()
    for rank, gpu_id in enumerate(gpu_ids):
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = gpu_id
        cmd = [
            sys.executable,
            "-m",
            "train.precompute_warps",
            "--pairs",
            str(args.pairs),
            "--trainable",
            str(args.trainable),
            "--out",
            str(args.out),
            "--io-workers",
            str(args.io_workers),
            "--batch-size",
            str(args.batch_size),
            "--worker-rank",
            str(rank),
            "--worker-world",
            str(len(gpu_ids)),
            "--shard-out",
            str(shards[rank]),
            "--existing-prefixes-file",
            str(prefixes_file),
        ]
        procs.append(subprocess.Popen(cmd, env=env))

    try:
        while any(proc.poll() is None for proc in procs):
            time.sleep(10)
            done = count_lines(shards)
            elapsed = max(1e-6, time.monotonic() - started)
            rate = done / elapsed
            eta = (remaining - done) / rate if rate > 0 else float("inf")
            print(
                f"[precompute] {done}/{remaining} ({100.0 * done / remaining:.1f}%) "
                f"rate={rate:.1f} pairs/s elapsed={elapsed:.0f}s eta={eta:.0f}s",
                flush=True,
            )
        codes = [proc.wait() for proc in procs]
        if any(c != 0 for c in codes):
            raise SystemExit(f"precompute worker failed: exit_codes={codes}")
    finally:
        prefixes_file.unlink(missing_ok=True)

    merged = dict(existing_rows)
    for shard in shards:
        if shard.is_file():
            with shard.open() as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    affine = np.asarray(row["affine"], dtype=np.float64)
                    if affine.shape != (2, 3) or not np.isfinite(affine).all():
                        raise ValueError(f"Nonfinite affine in {shard}: {row.get('key')}")
                    merged[row["key"]] = row

    tmp = args.out.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for key in sorted(merged):
            stream.write(json.dumps(merged[key]) + "\n")
    os.replace(tmp, args.out)
    for shard in shards:
        shard.unlink(missing_ok=True)

    if len(merged) < len(all_non_id):
        raise SystemExit(f"Expected >= {len(all_non_id)} cached warps, got {len(merged)}")
    elapsed = time.monotonic() - started
    print(
        f"[precompute] complete: {len(merged)} cached non-identity affines at {args.out} "
        f"in {elapsed:.1f}s ({remaining / max(1e-6, elapsed):.1f} pairs/s)",
        flush=True,
    )


if __name__ == "__main__":
    main()
