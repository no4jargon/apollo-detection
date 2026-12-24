#!/usr/bin/env python3
"""On-board Jetson Orin Nano Super TensorRT benchmark & power/RAM audit (slots=1)."""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import resource
import subprocess
import tempfile
import time
from pathlib import Path

import numpy as np


def read_meminfo() -> dict[str, int]:
    info: dict[str, int] = {}
    mem_path = Path("/proc/meminfo")
    if not mem_path.is_file():
        return info
    for line in mem_path.read_text().splitlines():
        parts = line.split()
        if len(parts) >= 2 and parts[0].endswith(":"):
            key = parts[0][:-1]
            info[key] = int(parts[1])  # KiB
    return info


def read_jetson_power_and_oc3() -> dict:
    """Sample INA3221 VDD_IN rail and OC3 throttle counters when present on Jetson."""
    out: dict = {"vdd_in_mv": None, "vdd_in_ma": None, "vdd_in_mw": None, "oc3_events": None}
    for hw in sorted(glob.glob("/sys/bus/i2c/drivers/ina3221*/**/hwmon/hwmon*", recursive=True)):
        hw_path = Path(hw)
        for lbl_file in hw_path.glob("in*_label"):
            if "VDD_IN" in lbl_file.read_text().strip():
                idx = lbl_file.name.split("_")[0][2:]
                in_v = hw_path / f"in{idx}_input"
                curr_a = hw_path / f"curr{idx}_input"
                if in_v.is_file():
                    out["vdd_in_mv"] = int(in_v.read_text().strip())
                if curr_a.is_file():
                    out["vdd_in_ma"] = int(curr_a.read_text().strip())
                if out["vdd_in_mv"] is not None and out["vdd_in_ma"] is not None:
                    out["vdd_in_mw"] = round(out["vdd_in_mv"] * out["vdd_in_ma"] / 1000.0, 2)
    for oc_path in glob.glob("/sys/devices/**/oc3*event*", recursive=True) + glob.glob("/sys/kernel/debug/**/oc3*", recursive=True):
        try:
            out["oc3_events"] = int(Path(oc_path).read_text().strip())
            out["oc3_path"] = oc_path
            break
        except Exception:
            pass
    return out


def find_trtexec() -> str:
    for cand in ("/usr/src/tensorrt/bin/trtexec", "trtexec"):
        if Path(cand).is_file() or subprocess.run(["which", cand], capture_output=True).returncode == 0:
            return cand
    raise FileNotFoundError("trtexec not found")


def bench_engine(trtexec: str, engine_path: Path, iterations: int = 100, warmup_ms: int = 1000) -> dict:
    with tempfile.TemporaryDirectory(prefix="trt-bench-") as tmp:
        times_json = Path(tmp) / "times.json"
        cmd = [
            trtexec,
            f"--loadEngine={engine_path}",
            f"--warmUp={warmup_ms}",
            f"--iterations={iterations}",
            "--avgRuns=1",
            "--streams=1",
            f"--exportTimes={times_json}",
        ]
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        wall_s = time.monotonic() - t0
        compute_ms: list[float] = []
        if times_json.is_file():
            rows = json.loads(times_json.read_text())
            for r in rows:
                val = r.get("computeMs")
                if val is not None:
                    compute_ms.append(float(val))
        if not compute_ms:
            for m in re.finditer(r"compute time.*median\s*=\s*([0-9.]+)\s*ms", proc.stdout, re.I):
                compute_ms.append(float(m.group(1)))
        arr = np.asarray(compute_ms, dtype=np.float64)
        return {
            "engine": engine_path.name,
            "bytes": engine_path.stat().st_size,
            "iterations": int(len(arr)),
            "wall_s": round(wall_s, 3),
            "p50_ms": float(np.percentile(arr, 50)) if len(arr) else None,
            "p95_ms": float(np.percentile(arr, 95)) if len(arr) else None,
            "p99_ms": float(np.percentile(arr, 99)) if len(arr) else None,
            "mean_ms": float(arr.mean()) if len(arr) else None,
            "est_hz": float(1000.0 / np.percentile(arr, 50)) if len(arr) else None,
        }


def run_e2e_replay(build_dir: Path, config_path: Path, sample_dir: Path | None) -> dict:
    replay_bin = build_dir / "apollo_replay"
    if not replay_bin.is_file():
        return {"skipped": True, "reason": "apollo_replay not found"}

    with tempfile.TemporaryDirectory(prefix="apollo-trt-e2e-") as tmp:
        out_jsonl = Path(tmp) / "telemetry.jsonl"
        mem_before = read_meminfo()
        pwr_before = read_jetson_power_and_oc3()
        cmd = [
            str(replay_bin),
            "--config",
            str(config_path),
            "--mode",
            "trt",
            "--commands",
            "0:START_ACQUIRE,3:LOCK,15:LAUNCH_COMMITTED",
            "--out-jsonl",
            str(out_jsonl),
        ]
        if sample_dir and any(sample_dir.glob("*.png")):
            cmd += ["--frames-dir", str(sample_dir)]
        else:
            cmd += ["--synthetic-frames", "40"]
        t0 = time.monotonic()
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
        elapsed_s = time.monotonic() - t0
        mem_after = read_meminfo()
        pwr_after = read_jetson_power_and_oc3()
        child_ru = resource.getrusage(resource.RUSAGE_CHILDREN)

        rows = [json.loads(line) for line in out_jsonl.read_text().splitlines() if line.strip()]
        pre_launch_rows = [r for r in rows if r["state"] == "PRE_LAUNCH_ACQUIRE" and r["timings_ms"]["w32"] > 0]
        flight_b1_rows = [r for r in rows if r["mode2_batch"] == 1 and r["timings_ms"]["mode2"] > 0]

        return {
            "summary": json.loads(proc.stdout),
            "elapsed_s": round(elapsed_s, 3),
            "max_rss_kb": int(child_ru.ru_maxrss),
            "mem_available_before_kb": mem_before.get("MemAvailable"),
            "mem_available_after_kb": mem_after.get("MemAvailable"),
            "power_before": pwr_before,
            "power_after": pwr_after,
            "run9_pairs_measured": len(pre_launch_rows),
            "run9_total_p50_ms": float(np.median([r["timings_ms"]["total"] for r in pre_launch_rows])) if pre_launch_rows else None,
            "mode2_b1_frames_measured": len(flight_b1_rows),
            "mode2_b1_total_p50_ms": float(np.median([r["timings_ms"]["total"] for r in flight_b1_rows])) if flight_b1_rows else None,
            "last_row": rows[-1] if rows else None,
        }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--engine-dir", type=Path, default=Path("engines"))
    parser.add_argument("--build-dir", type=Path, default=Path("build"))
    parser.add_argument("--config", type=Path, default=Path("configs/default_ahuti.json"))
    parser.add_argument("--sample-dir", type=Path, default=Path("sample"))
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--out", type=Path, default=Path("results/jetson_benchmark.json"))
    args = parser.parse_args()

    trtexec = find_trtexec()
    engines = [
        "gray-boxes-b1-small.engine",
        "gray-boxes-b3-small.engine",
        "run9-w32-pair-1920x1216.engine",
        "run9-w48-three-pairs-512.engine",
    ]
    pwr_pre = read_jetson_power_and_oc3()
    engine_results = {}
    for name in engines:
        ep = args.engine_dir / name
        if ep.is_file():
            print(f"[bench] {name} (slots=1, iters={args.iterations})", flush=True)
            engine_results[name] = bench_engine(trtexec, ep, iterations=args.iterations)
    pwr_post = read_jetson_power_and_oc3()

    e2e = run_e2e_replay(
        args.build_dir,
        args.config,
        args.sample_dir if args.sample_dir.is_dir() else None,
    )

    report = {
        "slots": 1,
        "power_pre_trtexec": pwr_pre,
        "power_post_trtexec": pwr_post,
        "engines": engine_results,
        "e2e_replay": e2e,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
