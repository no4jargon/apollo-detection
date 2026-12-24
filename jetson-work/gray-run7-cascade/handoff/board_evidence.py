"""Read-only on-device evidence for the packaged grayscale Run 7 benchmark (standard library)."""
import ctypes
import json
from ctypes.util import find_library
import platform
import re
import shutil
import socket
import statistics
import subprocess
import sys
from pathlib import Path


def read_file(path):
    try:
        return Path(path).read_text(errors="replace").strip("\0\n ")
    except OSError:
        return None


def command(args, timeout=12):
    try:
        process = subprocess.run(args, capture_output=True, text=True, errors="replace", timeout=timeout)
        return {"rc": process.returncode, "stdout": process.stdout.strip(), "stderr": process.stderr.strip()}
    except (OSError, subprocess.TimeoutExpired) as error:
        return {"rc": None, "stdout": "", "stderr": str(error)}


def snapshot():
    dmesg = command(["dmesg", "--color=never"])
    if dmesg["rc"] != 0:
        dmesg = command(["journalctl", "-k", "-b", "--no-pager", "-q"])
    patterns = {
        "GPU faults": r"nvgpu.*(?:err|fault)|(?:mmu|smmu).*fault",
        "CPU watchdog": r"BCCPLEXWDT",
        "reset": r"SYS_RESET_N|watchdog.*reset",
    }
    # Lack of access to the kernel log must not be presented as a zero count.
    readable = dmesg["rc"] == 0 and bool(dmesg["stdout"]) and dmesg["stdout"] != "-- No entries --"
    lines = dmesg["stdout"].splitlines() if readable else []
    kernel = {k: [s for s in lines if re.search(v, s, re.I)] for k, v in patterns.items()}
    oc = {}
    for name in Path("/sys/class/hwmon").glob("hwmon*/oc*_event_cnt"):
        value = read_file(name)
        if value is not None:
            oc[str(name)] = value
    return {
        "boot_id": read_file("/proc/sys/kernel/random/boot_id"),
        "kernel_log_readable": readable, "kernel_log_error": dmesg["stderr"],
        "kernel_matches": kernel, "oc_counters": oc,
    }


def cuda_attributes():
    """Fixed public cudaDeviceAttr values from driver_types.h; NVIDIA Jetson uses device 0."""
    try:
        runtime = ctypes.CDLL(find_library("cudart") or "libcudart.so")
        get_value = runtime.cudaDeviceGetAttribute
        get_value.argtypes = [ctypes.POINTER(ctypes.c_int), ctypes.c_int, ctypes.c_int]
        result = {}
        for name, key in (("multiprocessors", 16), ("rated_clock_khz", 13),
                          ("compute_major", 75), ("compute_minor", 76)):
            value = ctypes.c_int()
            if get_value(ctypes.byref(value), key, 0) == 0:
                result[name] = value.value
        return result
    except (OSError, AttributeError):
        return {}


def device_info():
    cmd = {
        "nvpmodel": ["nvpmodel", "-q"],
        "clocks": ["jetson_clocks", "--show"],
        "cuda": [shutil.which("nvcc") or "/usr/local/cuda/bin/nvcc", "--version"],
        "versions": ["dpkg-query", "-W", "-f", r"${Package} ${Version}\n",
                     "libnvinfer10", "nvidia-l4t-core", "cuda-cudart-12-*"],
        "gpu_clients": ["fuser", "/dev/nvhost-gpu"],
    }
    # Probe the CUDA runtime in a short-lived process; release any context before the engine builds.
    probe = command([sys.executable, str(Path(__file__).resolve())])
    gpu = json.loads(probe["stdout"]) if probe["rc"] == 0 else {}
    return {
        "host": socket.gethostname(), "gpu": gpu, "platform": platform.platform(), "machine": platform.machine(),
        "board": read_file("/proc/device-tree/model"), "serial": read_file("/proc/device-tree/serial-number"),
        "l4t": read_file("/etc/nv_tegra_release"), "meminfo": read_file("/proc/meminfo"),
        "commands": {k: command(v) for k, v in cmd.items()},
    }


class Tegrastats:
    def __init__(self, out):
        self.out = out
        self.process = None
        self.file = None

    def start(self):
        self.file = self.out.open("w")
        exe = shutil.which("tegrastats") or "/usr/bin/tegrastats"
        try:
            self.process = subprocess.Popen([exe, "--interval", "500"], stdout=self.file,
                                            stderr=subprocess.STDOUT, start_new_session=True)
        except OSError as error:
            self.file.write(f"Unavailable: {error}\n")
            self.file.flush()

    def stop(self):
        if self.process is not None and self.process.poll() is None:
            self.process.terminate()
            try:
                self.process.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()
        if self.file:
            self.file.close()


def telemetry(path):
    values = {}
    count = 0
    for line in (read_file(path) or "").splitlines():
        if not re.search(r"\b(?:RAM|GR3D_FREQ)\s+\d", line):
            continue
        count += 1
        items = {
            "RAM used (MiB)": r"\bRAM\s+(\d+)/", "swap used (MiB)": r"\bSWAP\s+(\d+)/",
            "GPU load (%)": r"\bGR3D_FREQ\s+(\d+)%",
            "GPU clock (MHz, first GPC)": r"\bGR3D_FREQ\s+\d+%@\[?(\d+)",
            "GPU temperature (C)": r"\bGPU@([-\d.]+)C", "CPU temperature (C)": r"\bCPU@([-\d.]+)C",
            "junction temperature (C)": r"\btj@([-\d.]+)C",
        }
        for name, pattern in items.items():
            match = re.search(pattern, line, re.I)
            if match:
                values.setdefault(name, []).append(float(match[1]))
        for rail, label in (("VDD_IN", "input power (W)"), ("VDD_CPU_GPU_CV", "CPU+GPU+CV rail (W)")):
            match = re.search(r"\b" + rail + r"\s+([\d.]+)\s*(mW|W)?/", line, re.I)
            if match:
                v = float(match[1])
                if (match[2] or "mW").lower() != "w":
                    v /= 1000
                values.setdefault(label, []).append(v)
    return {"samples": count, "metrics": {
        name: [min(vals), statistics.median(vals), statistics.mean(vals), max(vals), len(vals)]
        for name, vals in values.items()
    }}


if __name__ == "__main__":
    print(json.dumps(cuda_attributes()))
