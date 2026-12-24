#!/usr/bin/env python3
"""Launch the two Run 9 trainers concurrently on one four-GPU node.

The plan is either ``3+1`` (three GPUs for W32, one for W48) or ``2+2``.
Each model gets its own torchrun process group with a distinct master port
and a ``CUDA_VISIBLE_DEVICES`` slice, so the two DDP groups never overlap.

Also handles the pilot's practical needs:

- ``--max-hours`` stops both groups gracefully at a wall-clock deadline and
  leaves time for the final checkpoint (the trainer saves at a step boundary).
- ``--max-steps`` runs a bounded pilot/benchmark.
- SIGINT/SIGTERM (Ctrl-C, or the coordinator pausing the GPU) is forwarded to
  both process groups so both trainers save and exit.
- ``launch-status.json`` is refreshed every few seconds for live monitoring:
  step, loss, step rate, elapsed, ETA, and the plan in force.

Usage (on the GPU container, from the ``run9-jarvis`` directory):

    python -m train.launch --plan 3+1 --out /mnt/disk-12942/run9/out \
        --epochs 30 --max-hours 8.5 --workers 12
"""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

PLAN_PORTS = {"w32": 29500, "w48": 29501}


def parse_plan(text: str) -> dict[str, int]:
    try:
        w32, w48 = (int(part) for part in text.split("+"))
    except ValueError as exc:
        raise SystemExit(f"bad plan {text!r}; expected e.g. 3+1") from exc
    if w32 < 1 or w48 < 1 or w32 + w48 != 4:
        raise SystemExit(f"bad plan {text!r}; four GPUs split between two models")
    return {"w32": w32, "w48": w48}


def latest_metrics(path: Path) -> tuple[dict, float | None]:
    if not path.is_file():
        return {}, None
    rows: list[dict] = []
    try:
        with path.open() as stream:
            lines = stream.readlines()[-50:]
    except OSError:
        return {}, None
    for line in lines:
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    if not rows:
        return {}, None
    # Keep only the latest uninterrupted run segment (elapsed_s non-decreasing)
    seg = [rows[-1]]
    for prev in reversed(rows[:-1]):
        if prev.get("elapsed_s", 0) <= seg[-1].get("elapsed_s", 0):
            seg.append(prev)
        else:
            break
    seg.reverse()
    last = seg[-1]
    rate = None
    if len(seg) >= 2:
        dt = float(seg[-1].get("elapsed_s", 0)) - float(seg[0].get("elapsed_s", 0))
        ds = int(seg[-1].get("step", 0)) - int(seg[0].get("step", 0))
        if dt > 0 and ds > 0:
            rate = ds / dt
    elif last.get("step") and last.get("elapsed_s"):
        rate = last["step"] / last["elapsed_s"]
    return last, rate


def build_command(model: str, gpus: list[int], plan: dict, args, run_root: Path) -> list[str]:
    nproc = plan[model]
    port = PLAN_PORTS[model]
    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        f"--nnodes=1", f"--nproc_per_node={nproc}",
        f"--master_addr=127.0.0.1", f"--master_port={port}",
        "-m", "train.trainers",
        "--model", model,
        "--out", str(args.out),
        "--pairs", str(args.pairs),
        "--trainable", str(args.trainable),
        "--workers", str(args.workers),
    ]
    if args.epochs is not None:
        cmd += ["--epochs", str(args.epochs)]
    if args.max_steps is not None:
        cmd += ["--max-steps", str(args.max_steps)]
    save_every = args.w32_save_every if model == "w32" else args.w48_save_every
    if save_every is None:
        save_every = args.save_every
    eval_every = args.w32_eval_every if model == "w32" else args.w48_eval_every
    if eval_every is None:
        eval_every = args.eval_every
    if save_every is not None:
        cmd += ["--save-every", str(save_every)]
    if eval_every is not None:
        cmd += ["--eval-every", str(eval_every)]
    if args.mine_every is not None and model == "w48":
        cmd += ["--mine-every", str(args.mine_every)]
    if args.warp_cache is not None:
        cmd += ["--warp-cache", str(args.warp_cache)]
    if args.batch_pairs is not None:
        cmd += ["--batch-pairs", str(args.batch_pairs)]
    if args.amp_dtype is not None:
        cmd += ["--amp-dtype", args.amp_dtype]
    if args.no_sync_bn:
        cmd.append("--no-sync-bn")
    if args.fresh:
        cmd.append("--fresh")
    return cmd


def write_status(path: Path, plan: dict, gpus: dict, started: float, procs: dict,
                 out: Path, deadline: float | None, stopped: bool) -> None:
    now = time.time()
    status = {
        "plan": plan,
        "gpus": gpus,
        "started_unix": started,
        "elapsed_s": round(now - started, 1),
        "deadline_s": round(deadline - started, 1) if deadline else None,
        "stopping": stopped,
        "models": {},
    }
    for model, proc in procs.items():
        row, rate = latest_metrics(out / f"metrics-{model}.jsonl")
        steps = row.get("step")
        status["models"][model] = {
            "pid": proc.pid,
            "alive": proc.poll() is None,
            "exit_code": proc.returncode,
            "step": steps,
            "loss": row.get("loss"),
            "lr": row.get("lr"),
            "step_rate": round(rate, 4) if rate else None,
        }
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(status, indent=2) + "\n")
    os.replace(tmp, path)


def stop_groups(procs: dict, grace: float = 900.0) -> None:
    for proc in procs.values():
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGTERM)
            except ProcessLookupError:
                pass
    end = time.time() + grace
    for proc in procs.values():
        while proc.poll() is None and time.time() < end:
            time.sleep(2)
        if proc.poll() is None:
            try:
                os.killpg(proc.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--plan", default=os.environ.get("APOLLO_DEVICE_PLAN", "3+1"),
                        choices=["3+1", "2+2"])
    parser.add_argument("--out", type=Path, default=None)
    parser.add_argument("--pairs", type=Path, default=None)
    parser.add_argument("--trainable", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--max-hours", type=float, default=None)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--w32-save-every", type=int, default=None)
    parser.add_argument("--w48-save-every", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--w32-eval-every", type=int, default=None)
    parser.add_argument("--w48-eval-every", type=int, default=None)
    parser.add_argument("--mine-every", type=int, default=None,
                        help="W48: refresh the W32 proposal pool every N steps")
    parser.add_argument("--warp-cache", type=Path, default=None)
    parser.add_argument("--batch-pairs", type=int, default=None)
    parser.add_argument("--amp-dtype", choices=["bf16", "fp16"], default=None)
    parser.add_argument("--no-sync-bn", action="store_true")
    parser.add_argument("--fresh", action="store_true")
    parser.add_argument("--status-every", type=float, default=10.0)
    args = parser.parse_args()

    plan = parse_plan(args.plan)
    run_root = Path(__file__).resolve().parents[1]
    args.out = (args.out or Path(os.environ.get(
        "APOLLO_OUT", str(run_root / "outputs")))).resolve()
    args.pairs = (args.pairs or Path(os.environ.get(
        "APOLLO_PAIRS", str(run_root / "manifests/run9-pairs.jsonl")))).resolve()
    args.trainable = (args.trainable or Path(os.environ.get(
        "APOLLO_TRAINABLE", str(run_root / "trainable")))).resolve()
    for path, label in ((args.pairs, "pairs"), (args.trainable, "trainable")):
        if not path.exists():
            raise SystemExit(f"missing {label}: {path}")
    args.out.mkdir(parents=True, exist_ok=True)

    gpus = {"w32": list(range(plan["w32"])),
            "w48": list(range(plan["w32"], plan["w32"] + plan["w48"]))}
    started = time.time()
    deadline = started + args.max_hours * 3600 if args.max_hours else None

    env = dict(os.environ)
    env["APOLLO_DEVICE_PLAN"] = args.plan
    env.setdefault("OMP_NUM_THREADS", "2")
    env.setdefault("NCCL_DEBUG", "WARN")
    env.setdefault("TOKENIZERS_PARALLELISM", "false")

    procs: dict[str, subprocess.Popen] = {}
    logs = {}
    for model in ("w32", "w48"):
        cmd = build_command(model, gpus[model], plan, args, run_root)
        log_path = args.out / f"logs/{model}-{time.strftime('%Y%m%d-%H%M%S')}.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        logs[model] = log_path
        child_env = dict(env)
        child_env["CUDA_VISIBLE_DEVICES"] = ",".join(str(g) for g in gpus[model])
        print(f"[launch] {model}: gpus={gpus[model]} log={log_path}", flush=True)
        print(f"[launch] {model}: {' '.join(cmd)}", flush=True)
        stream = log_path.open("w")
        procs[model] = subprocess.Popen(
            cmd, cwd=str(run_root), env=child_env, stdout=stream,
            stderr=subprocess.STDOUT, start_new_session=True,
        )
        procs[model]._log_stream = stream  # keep the file handle alive

    launch_record = {
        "plan": args.plan, "gpus": gpus, "commands": {
            model: " ".join(build_command(model, gpus[model], plan, args, run_root))
            for model in ("w32", "w48")},
        "logs": {model: str(path) for model, path in logs.items()},
        "epochs": args.epochs, "max_steps": args.max_steps,
        "max_hours": args.max_hours, "workers": args.workers,
        "started_unix": started,
    }
    (args.out / "launch-plan.json").write_text(json.dumps(launch_record, indent=2) + "\n")

    stopped = False

    def _forward(signum, frame):
        nonlocal stopped
        if not stopped:
            print(f"[launch] signal {signum}: stopping both groups", flush=True)
            stopped = True

    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, _forward)

    status_path = args.out / "launch-status.json"
    try:
        while True:
            if not stopped and deadline and time.time() >= deadline:
                print("[launch] time cap reached: stopping both groups", flush=True)
                stopped = True
            if stopped:
                break
            if all(proc.poll() is not None for proc in procs.values()):
                break
            if any(proc.poll() not in (None, 0) for proc in procs.values()):
                print("[launch] a trainer exited with an error: stopping the other", flush=True)
                stopped = True
                break
            try:
                write_status(status_path, plan, gpus, started, procs, args.out, deadline, stopped)
            except OSError:
                pass
            time.sleep(args.status_every)
    finally:
        stop_groups(procs)
        for proc in procs.values():
            stream = getattr(proc, "_log_stream", None)
            if stream is not None:
                stream.close()
        try:
            write_status(status_path, plan, gpus, started, procs, args.out, deadline, True)
        except OSError:
            pass

    codes = {model: proc.returncode for model, proc in procs.items()}
    summary = {"plan": args.plan, "exit_codes": codes,
               "elapsed_s": round(time.time() - started, 1),
               "stopped_by": "signal" if stopped else "natural"}
    (args.out / "launch-result.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)
    if any(code not in (0, -signal.SIGTERM, -signal.SIGINT, 130, 143)
           for code in codes.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
