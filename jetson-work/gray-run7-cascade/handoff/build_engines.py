#!/usr/bin/env python3
"""Build the fixed-shape runner and its board-specific TensorRT engines."""
import contextlib
import fcntl
import hashlib
import json
import os
import platform
import shlex
import shutil
import subprocess
import sys
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

from crop_mode import scenario_for_mode

ROOT = Path(__file__).resolve().parent
RESTRICTED = "+CUBLAS,+CUBLAS_LT,-CUDNN,-EDGE_MASK_CONVOLUTIONS,-JIT_CONVOLUTIONS"


def sha256(path):
    result = hashlib.sha256()
    with path.open("rb") as src:
        for chunk in iter(lambda: src.read(1024 * 1024), b""):
            result.update(chunk)
    return result.hexdigest()


def dump(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def timestamp():
    return datetime.now(timezone.utc).isoformat()


def available_tool(variable, standard, fallback):
    specified = os.getenv(variable)
    path = shutil.which(specified) if specified else (
        standard if os.access(standard, os.X_OK) else shutil.which(fallback))
    if not path:
        raise RuntimeError(f"Missing {fallback}. Set {variable} to its executable path.")
    return str(Path(path).resolve())


def output(command):
    p = subprocess.run(command, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    if p.returncode:
        raise RuntimeError("Failed to identify build environment: " + shlex.join(command) + "\n" + p.stdout)
    return p.stdout.strip()


def read_value(paths):
    for p in map(Path, paths):
        try:
            value = p.read_text().replace("\x00", "").strip()
            if value:
                return value
        except OSError:
            pass
    return ""


def build_environment(builder, nvcc, sm):
    packages = output(["dpkg-query", "-W", "-f", "${Package} ${Version} ${Architecture}\n"])
    libraries = [line for line in packages.splitlines() if line.startswith((
        "libnvinfer", "libnvonnx", "libcudnn", "libcublas", "cuda-cudart", "cuda-nvrtc",
        "nvidia-l4t", "nvidia-jetpack", "tensorrt"))]
    device = read_value(["/sys/firmware/devicetree/base/serial-number", "/proc/device-tree/serial-number",
                         "/etc/machine-id"])
    if not device:
        raise RuntimeError("Cannot establish device identity for TensorRT engine caching")
    power = shutil.which("nvpmodel")
    if power:
        query = subprocess.run([power, "-q"], stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        power_mode = query.stdout.strip() if query.returncode == 0 else "unavailable"
    else:
        power_mode = "unavailable"
    caps = {entry.name: {name: read_value([entry/name]) for name in ("min_freq", "max_freq")}
            for entry in Path("/sys/class/devfreq").glob("*gpu*")}
    return {
        "device_identity_sha256": hashlib.sha256(device.encode()).hexdigest(),
        "model": read_value(["/proc/device-tree/model","/sys/firmware/devicetree/base/model"]),
        "tegra_release": read_value(["/etc/nv_tegra_release"]),
        "machine": platform.machine(), "kernel": platform.release(), "cuda_arch": sm,
        "software_packages": libraries, "nvcc_version": output([nvcc,"--version"]),
        "trtexec_sha256": sha256(Path(builder)), "power_mode": power_mode, "gpu_clock_limits": caps,
    }


@contextlib.contextmanager
def lock(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as fd:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield


def valid(directory, stem, key):
    try:
        data = json.loads((directory/(stem+".build.json")).read_text())
        plan = directory/(stem+".engine")
        return (data["fingerprint"] == key and (directory/(stem+".build.log")).is_file()
                and data["size_bytes"] == plan.stat().st_size and plan.stat().st_size > 0
                and data["engine_sha256"] == sha256(plan))
    except (OSError, KeyError, ValueError, TypeError):
        return False


def publish(source, dest, stem, status):
    """Install all matched artifacts; publish the metadata commit marker last."""
    dest.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=".publish-", dir=dest) as tmp:
        stage = Path(tmp)
        for suffix in (".engine",".build.log",".key"):
            name = stem+suffix
            shutil.copyfile(source/name, stage/name)
            os.replace(stage/name, dest/name)
        metadata = stem+".build.json"
        data = json.loads((source/metadata).read_text())
        data["reuse"] = status
        dump(stage/metadata, data)
        os.replace(stage/metadata, dest/metadata)


def build_one(model, graph, engines, cache, environment, builder, workspace):
    stem = model["stem"]
    options = ["--fp16", "--skipInference", "--memPoolSize=workspace:"+str(workspace),
               "--builderOptimizationLevel="+str(model["optimization_level"]), "--profilingVerbosity=detailed"]
    if model["restricted_tactics"]:
        options.append("--tacticSources="+RESTRICTED)
    inputs = {"environment":environment, "graph_sha256":sha256(graph), "options":options,
              "stem":stem, "cache_schema":1}
    key = hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()
    cached = cache/key
    if valid(engines, stem, key):
        print("Reusing local engine " + stem, flush=True)
        return {"stem":stem, "status":"local reuse","fingerprint":key}
    if valid(cached, stem, key):
        print("Reusing verified same-device cached engine " + stem, flush=True)
        publish(cached,engines,stem,"shared cache")
        return {"stem":stem, "status":"shared cache","fingerprint":key}

    # Keep incomplete attempts and their diagnostics in the package engine folder.
    # Fresh directories make interrupted builds safe to retry.
    attempt = Path(tempfile.mkdtemp(prefix=".attempt-"+stem+"-",dir=engines))
    plan = attempt/(stem+".engine")
    log_path = attempt/(stem+".build.log")
    command = [builder,"--onnx="+str(graph),"--saveEngine="+str(plan),*options,"--verbose"]
    info = dict(model, fingerprint=key, graph_sha256=inputs["graph_sha256"], workspace_mib=workspace,
                options=options, precision="FP16 enabled", tactic_sources=RESTRICTED if model["restricted_tactics"] else "default",
                command=command, started=timestamp(), environment=environment)
    print("Building " + stem + " (" + model["config"] + "). Full log: " + str(log_path),flush=True)
    start = time.monotonic()
    with log_path.open("w",buffering=1) as log:
        # Expose in-progress evidence at the paths used by the recovery reporter,
        # including if power fails before trtexec can exit.
        live_log = attempt/"live.log"
        os.link(log_path,live_log)
        os.replace(live_log,engines/(stem+".build.log"))
        dump(attempt/"pending.json",dict(info,status="building"))
        os.replace(attempt/"pending.json",engines/(stem+".build.json"))
        log.write(shlex.join(command)+"\n")
        # Heartbeats show progress even when TensorRT is quiet during tactic profiling.
        with subprocess.Popen(command,stdout=log,stderr=subprocess.STDOUT) as proc:
            while True:
                try:
                    code = proc.wait(timeout=10)
                    break
                except subprocess.TimeoutExpired:
                    print(f"building {stem}: elapsed_s={time.monotonic()-start:.1f} log_bytes={log_path.stat().st_size} ETA unavailable",flush=True)
    info.update(wall_seconds=time.monotonic()-start,finished=timestamp(),returncode=code)
    if code or not plan.is_file() or plan.stat().st_size == 0:
        dump(attempt/(stem+".build.json"),dict(info,status="failed"))
        shutil.copyfile(attempt/(stem+".build.json"),engines/(stem+".build.json"))
        # Retain the failed evidence even when the previous good local plan exists.
        # A caller never runs that plan after a failed build invocation.
        shutil.copyfile(log_path,engines/(stem+".failed.log"))
        print("\n".join(log_path.read_text(errors="replace").splitlines()[-25:]),file=sys.stderr)
        raise RuntimeError(f"{stem} build failed; see {attempt}")
    info.update(status="complete",size_bytes=plan.stat().st_size,engine_sha256=sha256(plan))
    dump(attempt/(stem+".build.json"),info)
    (attempt/(stem+".key")).write_text(key+"\n")
    publish(attempt,cached,stem,"original build")
    publish(attempt,engines,stem,"new build")
    shutil.rmtree(attempt)
    return {"stem":stem,"status":"built","fingerprint":key}


def build():
    if platform.system() != "Linux" or platform.machine() not in ("aarch64","arm64"):
        raise RuntimeError("Run build.sh on the Jetson with its installed TensorRT and CUDA development tools.")
    config = scenario_for_mode(ROOT)
    builder = available_tool("TRTEXEC","/usr/src/tensorrt/bin/trtexec","trtexec")
    nvcc = available_tool("CUDACXX","/usr/local/cuda/bin/nvcc","nvcc")
    sm = os.getenv("CUDA_ARCH","87")
    workspace = int(os.getenv("WORKSPACE_MIB","1024"))
    jobs = int(os.getenv("BUILD_JOBS","2"))
    if workspace < 1 or jobs < 1:
        raise RuntimeError("WORKSPACE_MIB and BUILD_JOBS must be positive")
    env = build_environment(builder,nvcc,sm)
    engines = Path(os.getenv("ENGINE_DIR",str(ROOT/"engines"))).resolve()
    cache_base = Path(os.getenv("XDG_CACHE_HOME",str(Path.home()/".cache")))
    cache = Path(os.getenv("APOLLO_GRAY_ENGINE_CACHE",str(cache_base/"apollo-gray-run7-tensorrt"))).resolve()
    cache.mkdir(parents=True,exist_ok=True)
    engines.mkdir(parents=True,exist_ok=True)
    with lock(engines/".build.lock"):
        dump(engines/"build-environment.txt",env)
        subprocess.run(["cmake","-S",str(ROOT/"native"),"-B",str(ROOT/"build"),"-DCMAKE_BUILD_TYPE=Release",
                        "-DCMAKE_CUDA_ARCHITECTURES="+sm,"-DCMAKE_CUDA_COMPILER="+nvcc],check=True)
        subprocess.run(["cmake","--build",str(ROOT/"build"),"--parallel",str(jobs)],check=True)
        builds = []
        # Serial profiling also guards simultaneous builds of distinct scenarios on the same board.
        with lock(cache/".tactic-build.lock"):
            for model in config["models"]:
                entry = build_one(model,ROOT/"models"/(model["stem"]+".onnx"),engines,cache,env,builder,workspace)
                builds.append(entry)
                dump(engines/"build-summary.json",{"scenario":config["id"],"crop_mode":config["crop_mode"],"updated":timestamp(),"models":builds})
    print(f"Ready: {config['id']} executable and {len(builds)} TensorRT engines in {engines}", flush=True)


if __name__=="__main__":
    try:
        build()
    except (OSError,RuntimeError,ValueError,subprocess.CalledProcessError) as exc:
        sys.exit("Build failed: "+str(exc))
