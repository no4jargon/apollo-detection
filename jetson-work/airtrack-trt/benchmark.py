#!/usr/bin/env python3
"""Check the bundled pair or compare warmed native TensorRT pipeline throughput on the Jetson."""
import argparse
import json
import math
import os
from pathlib import Path
import shlex
import subprocess
import tempfile
from datetime import datetime


ROOT = Path(__file__).resolve().parent
SAMPLE = (ROOT / "sample/frame0.png", ROOT / "sample/frame1.png")
WIDTH, HEIGHT = 1920, 1216
# AOT train3 first current-frame helicopter annotation after the native-pixel center crop.
HELICOPTER = (551.1431, 611.6, 603.4935, 651.7792)


def require(condition, message):
    if not condition:
        raise ValueError(message)


def number(value):
    return isinstance(value, (int, float)) and math.isfinite(value)


def iou(a, b):
    intersection = max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))
    union = (a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - intersection
    return intersection / union if union > 0 else 0


def corner_difference(first, second):
    return max(math.hypot(*[
        (a[0]-b[0])*x + (a[1]-b[1])*y + a[2]-b[2] for a, b in zip(first, second)
    ]) for x, y in ((0, 0), (WIDTH-1, 0), (0, HEIGHT-1), (WIDTH-1, HEIGHT-1)))


def check_observation(obs):
    proposals = obs["proposals"]
    require(len(proposals) <= 3, "More than three proposal windows")
    windows = set()
    for p in proposals:
        x, y = p["peak_xy"]
        l, t, r, b = p["crop_xyxy"]
        require(0 <= l <= x < r <= WIDTH and 0 <= t <= y < b <= HEIGHT and r-l == b-t == 512,
                f"Invalid proposal geometry: {p}")
        require(number(p["score"]) and 0 <= p["score"] <= 1, "Invalid proposal probability")
        windows.add((l, t, r, b))
    require(len(windows) == len(proposals), "Duplicate proposal windows")
    affine = obs["current_to_previous_affine"]
    require(len(affine) == 2 and all(len(row) == 3 and all(map(number, row)) for row in affine),
            "Invalid affine output")
    for obj in obs["detections"]:
        l, t, r, b = obj["bbox_xyxy"]
        require(0 <= l < r <= WIDTH and 0 <= t < b <= HEIGHT, f"Invalid detection geometry: {obj}")
        require(number(obj["score"]) and 0 <= obj["score"] <= 1 and
                1 <= obj["crop_rank"] <= len(proposals), "Invalid detection score or crop rank")


def compare_observations(serial, parallel, label):
    require(corner_difference(serial["current_to_previous_affine"], parallel["current_to_previous_affine"]) <= 3,
            f"{label}: serial and parallel affine transforms differ by over 3 px at a frame corner")
    # Compare strong signals in both directions. Weak background peaks can reorder in FP16.
    for a, b in ((serial, parallel), (parallel, serial)):
        for p in a["proposals"]:
            if p["score"] >= .40:
                require(any(math.dist(p["peak_xy"], q["peak_xy"]) <= 24 and
                            abs(p["score"]-q["score"]) <= .15 for q in b["proposals"]),
                        f"{label}: a strong proposal moved by more than three heatmap cells or changed score")
        for obj in a["detections"]:
            if obj["score"] >= .55:
                require(any(iou(obj["bbox_xyxy"], q["bbox_xyxy"]) >= .60 and
                            abs(obj["score"]-q["score"]) <= .15 for q in b["detections"]),
                        f"{label}: a strong detection changed between serial and overlapping runs")


def run_native(args, pairs, slots, warmup, repeats, stem):
    output = args.out / (stem + ".json")
    log_path = args.out / (stem + ".log")
    cmd = [str(args.runner), *map(str, pairs[0])]
    for previous, current in pairs[1:]:
        cmd.extend(("--pair", str(previous), str(current)))
    cmd.extend(("--engines", str(args.engines), "--slots", str(slots), "--warmup", str(warmup),
                "--repeat", str(repeats), "--threshold", str(args.threshold), "--out", str(output)))
    print(f"Running {stem} ...", flush=True)
    with log_path.open("x") as log:
        log.write(shlex.join(cmd) + "\n")
        log.flush()
        status = subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False)
    require(status.returncode == 0, f"{stem} exited {status.returncode}. See {log_path}")
    report = json.loads(output.read_text())
    require(report["input_wh"] == [WIDTH, HEIGHT] and report["roi_xyxy"] == [96, 486, 1824, 1216],
            f"{stem}: incorrect image or alignment region")
    require(report["slots"] == slots and report["measured_pairs"] == len(pairs) * repeats and
            report["warmup_pairs"] == warmup, f"{stem}: unexpected measurement count")
    require(len(report["pairs"]) == len(pairs), f"{stem}: missing observations")
    for pair, obs in zip(pairs, report["pairs"]):
        require([obs["previous"], obs["current"]] == list(map(str, pair)), f"{stem}: unexpected input order")
        check_observation(obs)
    return report


def run_smoke(args):
    # Each of two slot contexts handles both input orders within the measured pass.
    forward = tuple(p.resolve(strict=True) for p in SAMPLE)
    reverse = forward[::-1]
    sequence = [forward, reverse, reverse, forward]
    serial = run_native(args, sequence, 1, 4, 2, "smoke-serial")["pairs"]
    parallel = run_native(args, sequence, 2, 4, 2, "smoke-overlap")["pairs"]
    center = ((HELICOPTER[0]+HELICOPTER[2])/2, (HELICOPTER[1]+HELICOPTER[3])/2)
    for name, obs in (("serial", serial), ("overlap", parallel)):
        for i in (0, 3):
            require(len(obs[i]["proposals"]) == 3, f"{name}: expected three windows on the bundled forward pair")
            require(any(math.dist(p["peak_xy"], center) <= 64 for p in obs[i]["proposals"]),
                    f"{name}: no peak near the labeled helicopter in the forward pair")
            require(any(obj["score"] >= .50 and iou(HELICOPTER, obj["bbox_xyxy"]) >= .50
                        for obj in obs[i]["detections"]), f"{name}: missed the bundled forward-pair helicopter")
        require(corner_difference(obs[0]["current_to_previous_affine"], obs[1]["current_to_previous_affine"]) > 2,
                f"{name}: forward and reversed inputs produced indistinguishable camera motion")
        compare_observations(obs[0], obs[3], name + " repeated forward")
        compare_observations(obs[1], obs[2], name + " repeated reverse")
    for i, (one, two) in enumerate(zip(serial, parallel)):
        compare_observations(one, two, f"pair {i+1}")
    print(f"PASS: known helicopter and 1-slot/2-slot consistency on both input orders. Reports: {args.out}")


def sweep(args, pairs):
    rows, errors = [], []
    for slots in args.slots:
        try:
            r = run_native(args, pairs, slots, args.warmup, args.repeat, f"slots-{slots}")
            rate = r["completed_pairs_per_second"]
            p50, p95 = (r["timing_ms"]["host_submit_to_result"][k] for k in ("p50", "p95"))
            require(all(number(v) and v > 0 for v in (rate,p50,p95)), "Nonpositive or invalid measurements")
            rows.append(dict(slots=slots, completed_pairs_per_second=rate, host_p50_ms=p50, host_p95_ms=p95))
        except (ValueError, KeyError, TypeError, OSError) as error:
            errors.append(dict(slots=slots, message=str(error)))
            print(f"Slot count {slots} failed: {error}", flush=True)
    print("\n In-flight slots | completed pairs/s | host p50 ms | host p95 ms")
    for row in rows:
        print("{slots:16d} | {completed_pairs_per_second:17.2f} | {host_p50_ms:11.2f} | {host_p95_ms:11.2f}".format(**row))
    fastest = max(rows, key=lambda row: row["completed_pairs_per_second"]) if rows else None
    if fastest:
        print(f"Highest measured throughput: {fastest['slots']} slot(s). "
              "Host latency measures submission through result collection on predecoded images.")
    (args.out / "summary.json").write_text(json.dumps(dict(results=rows, errors=errors, fastest=fastest), indent=2)+"\n")
    print(f"Reports and native logs: {args.out}")
    return 1 if errors else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("images", nargs="*", metavar="IMAGE", type=Path, help="Previous and current 1920x1216 images")
    parser.add_argument("--pair", nargs=2, action="append", type=Path, default=[], metavar=("PREVIOUS","CURRENT"))
    parser.add_argument("--smoke", action="store_true", help="Check the bundled example and multi-slot correctness")
    parser.add_argument("--slots", nargs="+", choices=(1,2,3), type=int, default=[1,2,3])
    parser.add_argument("--warmup", default=6, type=int, help="Warm-up pairs per slot configuration")
    parser.add_argument("--repeat", default=50, type=int, help="Measured passes through the supplied pair list")
    parser.add_argument("--threshold", default=.35, type=float)
    parser.add_argument("--runner", type=Path, default=ROOT/"build/airtrack_pair")
    parser.add_argument("--engines", type=Path, default=ROOT/"engines")
    parser.add_argument("--out", type=Path, help="New results directory (default: unique directory under ./results)")
    args = parser.parse_args()
    if len(args.images) not in (0,2) or (args.smoke and (args.images or args.pair or args.threshold != .35)):
        parser.error("Provide two image paths, or run --smoke with the bundled images and default threshold")
    if args.repeat<1 or args.warmup<0 or not 0<args.threshold<=1 or len(set(args.slots)) != len(args.slots):
        parser.error("Choose unique slot counts, repeat >= 1, warmup >= 0 and threshold in (0,1]")
    try:
        args.runner = args.runner.resolve(strict=True)
        args.engines = args.engines.resolve(strict=True)
        require(args.runner.is_file() and os.access(args.runner, os.X_OK), f"Runner is not executable: {args.runner}")
        require(args.engines.is_dir(), f"Engine directory is missing: {args.engines}")
        pairs = [tuple(p.resolve(strict=True) for p in pair) for pair in ([(args.images or SAMPLE)] + args.pair)]
        if args.out is None:
            base = Path.cwd() / "results"
            base.mkdir(exist_ok=True)
            args.out = Path(tempfile.mkdtemp(dir=base, prefix=datetime.now().strftime("%Y%m%d-%H%M%S-")))
        else:
            args.out = args.out.resolve()
            args.out.mkdir(parents=True, exist_ok=False)
        if args.smoke:
            run_smoke(args)
            return 0
        return sweep(args, pairs)
    except (OSError, ValueError, TypeError, KeyError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    raise SystemExit(main())
