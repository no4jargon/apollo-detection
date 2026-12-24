"""Measure fixed batch-one ONNX graphs on a Jetson with TensorRT trtexec."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
import csv
import math
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import tempfile


GRAPH_NAME = re.compile(r"(?P<model>[A-Za-z0-9][A-Za-z0-9._-]*)--(?P<width>[1-9]\d*)x(?P<height>[1-9]\d*)\.onnx")
INPUT_BINDING = re.compile(r"Input binding for .*? with dimensions (\([^\n)]+\)|\S+) is created\.")
NUMBER = r"(\d+(?:\.\d+)?(?:[eE][+-]?\d+)?)"
FIELDS = (
    "model", "width", "height", "input_nchw", "status", "detail",
    "throughput_fps", "gpu_p50_ms", "gpu_p95_ms",
    "graph", "engine", "build_log", "timing_log",
)


def run_logged(command, path):
    with path.open("w", encoding="utf-8") as log:
        log.write(f"$ {shlex.join(command)}\n")
        log.flush()
        try:
            return subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=False).returncode
        except OSError as error:
            log.write(f"{error}\n")
            return 127


def write_jetson_metadata(output):
    with (output / "jetson-info.log").open("w", encoding="utf-8") as log:
        for source in (Path("/proc/device-tree/model"), Path("/etc/nv_tegra_release")):
            log.write(f"{source}\n")
            try:
                log.write(source.read_bytes().decode("utf-8", errors="replace").rstrip("\0\n") + "\n")
            except OSError as error:
                log.write(f"{error}\n")
        for name, flag in (("nvpmodel", "-q"), ("jetson_clocks", "--show")):
            log.write(f"$ {name} {flag}\n")
            executable = shutil.which(name)
            if executable is None:
                log.write("Executable unavailable.\n")
                continue
            try:
                result = subprocess.run(
                    [executable, flag], stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                    text=True, errors="replace", timeout=3, check=False,
                )
                log.write(result.stdout)
                log.write(f"Exit status {result.returncode}\n")
            except (OSError, subprocess.TimeoutExpired) as error:
                log.write(f"{error}\n")


@contextmanager
def record_tegrastats(output):
    executable = shutil.which("tegrastats")
    if executable is None:
        yield
        return
    with (output / "tegrastats.log").open("w", encoding="utf-8") as log:
        try:
            process = subprocess.Popen(
                [executable, "--interval", "1000"], stdout=log, stderr=subprocess.STDOUT,
            )
        except OSError as error:
            log.write(f"{error}\n")
            yield
            return
        try:
            yield
        finally:
            if process.poll() is None:
                process.terminate()
                try:
                    process.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def performance(log):
    throughput = re.search(rf"Throughput:\s*{NUMBER}\s+qps\b", log)
    compute = re.search(r"GPU Compute Time:\s*(min\s*=[^\n]+)", log)
    if throughput is None or compute is None:
        raise ValueError("TensorRT did not report throughput and GPU compute time")
    p50 = re.search(rf"\bmedian\s*=\s*{NUMBER}\s+ms\b", compute[1])
    p95 = re.search(rf"percentile\(95(?:\.0+)?%\)\s*=\s*{NUMBER}\s+ms\b", compute[1])
    if p50 is None or p95 is None:
        raise ValueError("TensorRT did not report median and p95 GPU compute latency")
    metrics = [float(match[1]) for match in (throughput, p50, p95)]
    if any(not math.isfinite(value) or value <= 0 for value in metrics):
        raise ValueError("TensorRT reported nonpositive or nonfinite timings")
    return dict(zip(("throughput_fps", "gpu_p50_ms", "gpu_p95_ms"), metrics))


def benchmark_graph(graph, match, trtexec, output, duration, warmup_ms):
    model, width, height = match.group("model", "width", "height")
    engine = output / f"{graph.stem}.engine"
    build_log = output / f"{graph.stem}.build.log"
    timing_log = output / f"{graph.stem}.timing.log"
    result = {"model": model, "width": width, "height": height, "graph": str(graph), "build_log": build_log.name}

    status = run_logged([trtexec, f"--onnx={graph}", "--fp16", f"--saveEngine={engine}", "--skipInference"], build_log)
    if status != 0:
        return {**result, "status": "build_failed", "detail": f"trtexec exit {status}. See {build_log.name}."}
    if not engine.is_file() or not engine.stat().st_size:
        return {**result, "status": "build_failed", "detail": "TensorRT did not save a nonempty engine."}
    result["engine"] = engine.name
    result["timing_log"] = timing_log.name

    status = run_logged([
        trtexec, f"--loadEngine={engine}", "--infStreams=1", "--noDataTransfers",
        "--useCudaGraph", "--useSpinWait", f"--duration={duration}", f"--warmUp={warmup_ms}",
        "--iterations=100", "--percentile=95",
    ], timing_log)
    if status != 0:
        return {**result, "status": "inference_failed", "detail": f"trtexec exit {status}. See {timing_log.name}."}

    log = timing_log.read_text(encoding="utf-8", errors="replace")
    shapes = INPUT_BINDING.findall(log)
    if len(shapes) != 1:
        return {**result, "status": "input_shape_unknown", "detail": "Expected one reported input binding."}
    shape = "x".join(re.findall(r"-?\d+", shapes[0]))
    result["input_nchw"] = shape
    if not re.fullmatch(rf"1x[1-9]\d*x{height}x{width}", shape):
        return {**result, "status": "input_shape_mismatch", "detail": f"Expected 1xCx{height}x{width}."}
    try:
        return {**result, **performance(log), "status": "ok"}
    except ValueError as error:
        return {**result, "status": "timing_report_failed", "detail": str(error)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("graph_dir", type=Path, help="Directory of <model>--<width>x<height>.onnx files")
    parser.add_argument("--trtexec", help="trtexec path or executable name")
    parser.add_argument("--output-dir", type=Path, help="Parent directory for per-run results")
    parser.add_argument("--model", action="append", help="Run only this model label, repeatable")
    parser.add_argument("--duration", type=int, default=30, help="Minimum timing duration in seconds")
    parser.add_argument("--warmup-ms", type=int, default=2000, help="Minimum warmup in milliseconds")
    args = parser.parse_args()
    if args.duration <= 0 or args.warmup_ms < 0:
        parser.error("--duration must be positive and --warmup-ms must be nonnegative")

    graphs = []
    for graph in sorted(args.graph_dir.glob("*.onnx")):
        match = GRAPH_NAME.fullmatch(graph.name)
        if graph.is_file() and match and (not args.model or match["model"] in args.model):
            graphs.append((graph.absolute(), match))
    if not graphs:
        parser.error(f"no matching <model>--<width>x<height>.onnx graphs in {args.graph_dir.resolve()}")
    missing_models = sorted(set(args.model or ()) - {match["model"] for _, match in graphs})
    if missing_models:
        parser.error(f"no matching ONNX graphs for {', '.join(missing_models)}")

    trtexec = shutil.which(args.trtexec) if args.trtexec else (
        shutil.which("trtexec") or shutil.which("/usr/src/tensorrt/bin/trtexec")
    )
    if trtexec is None:
        parser.error("trtexec was not found. Set --trtexec to the Jetson's installed executable.")

    output_root = (args.output_dir or args.graph_dir / "benchmark-results").resolve()
    output_root.mkdir(parents=True, exist_ok=True)
    output = Path(tempfile.mkdtemp(prefix="run-", dir=output_root))
    print(f"Results directory {output}", flush=True)
    help_log = output / "trtexec-help.log"
    if run_logged([trtexec, "--help"], help_log) != 0:
        parser.error(f"could not run trtexec --help. See {help_log}")
    help_text = help_log.read_text(encoding="utf-8", errors="replace")
    if not re.search(r"(?m)^\s*--fp16(?:\s|=|$)", help_text):
        parser.error(
            "trtexec does not offer --fp16. TensorRT 11+ needs an ONNX graph with explicitly typed "
            "FP16 or mixed-precision operations. This runner uses TensorRT 8/10 FP16 build mode. "
            f"See {help_log}"
        )

    write_jetson_metadata(output)
    all_passed = True
    with record_tegrastats(output), (output / "results.csv").open("w", encoding="utf-8", newline="") as summary:
        writer = csv.DictWriter(summary, fieldnames=FIELDS)
        writer.writeheader()
        for index, (graph, match) in enumerate(graphs, 1):
            label = f"{match['model']} {match['width']}x{match['height']}"
            print(f"[{index}/{len(graphs)}] {label}", flush=True)
            row = benchmark_graph(graph, match, trtexec, output, args.duration, args.warmup_ms)
            writer.writerow(row)
            summary.flush()
            if row["status"] == "ok":
                print(
                    f"  {row['throughput_fps']:.2f} FPS, GPU p50 {row['gpu_p50_ms']:.3f} ms, "
                    f"GPU p95 {row['gpu_p95_ms']:.3f} ms", flush=True,
                )
            else:
                all_passed = False
                print(f"  {row['status']}: {row['detail']}", flush=True)

    print(f"Summary {output / 'results.csv'}", flush=True)
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
