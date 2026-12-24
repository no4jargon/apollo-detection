#!/usr/bin/env python3
"""Launch the portable labeler and, if needed, set up CUDA on a desktop PC."""

import argparse
from contextlib import contextmanager
import os
from pathlib import Path
import platform
import subprocess
import sys
from time import perf_counter
import venv


ROOT = Path(__file__).resolve().parent
CHECKPOINT = ROOT / "weights" / "sam2.1_t.pt"
CUDA_PACKAGES = {
    "cu132": ("2.15.0", "0.29.2"),
    "cu128": ("2.9.1", "0.24.1"),
    "cu126": ("2.14.1", "0.29.1"),
}
ULTRALYTICS = "8.4.224"
OPENCV = "5.1.0.95"


@contextmanager
def setup_lock(folder):
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / ".setup.lock").open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt

                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(lock.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError as error:
            raise ValueError(f"Could not lock setup folder {folder}: {error}") from error
        yield


def desktop_python(cuda_build):
    system = platform.system()
    if system not in {"Windows", "Linux"} or platform.machine().lower() not in {"amd64", "x86_64"}:
        raise ValueError("Automatic CUDA setup requires a Linux or Windows x64 PC. Use --existing-env with a compatible environment on other machines.")
    if sys.version_info[:2] != (3, 12):
        raise ValueError("Run automatic setup with Python 3.12. Use --existing-env for an environment you already set up.")

    if system == "Windows":
        home_cache = Path(os.environ.get("LOCALAPPDATA", Path.home() / "AppData" / "Local"))
        python_path = Path("Scripts/python.exe")
    else:
        home_cache = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
        python_path = Path("bin/python")
    torch, vision = CUDA_PACKAGES[cuda_build]
    install = home_cache / "ApolloDroneLabeler" / f"py312-{cuda_build}-torch{torch}-sam{ULTRALYTICS}-cv{OPENCV}"
    environment = install / "venv"
    python = environment / python_path
    ready = install / ".ready"
    with setup_lock(install):
        if not ready.is_file() or not python.is_file():
            print(f"Installing the {cuda_build} environment in {environment}", flush=True)
            venv.EnvBuilder(with_pip=True).create(environment)
            pip = [str(python), "-m", "pip", "install", "--disable-pip-version-check"]
            subprocess.run([*pip, f"torch=={torch}", f"torchvision=={vision}",
                            "--index-url", f"https://download.pytorch.org/whl/{cuda_build}"], check=True)
            subprocess.run([*pip, f"ultralytics=={ULTRALYTICS}", f"opencv-python=={OPENCV}",
                            "numpy==2.5.5"], check=True)
            subprocess.run([str(python), "-m", "pip", "check"], check=True)
            ready.touch()
    return python


def check_labeler(device):
    from track_drone import BUNDLED_SOURCE, ImageSequence, load_sam, sam_boxes, sha256_file

    expected = "3c1e81ca9b037dd39d70a014ddb9a813d6c4c4e12555420db7eaff31689bd4e3"
    if sha256_file(CHECKPOINT).hexdigest() != expected:
        raise ValueError("The bundled SAM 2.1 checkpoint did not pass its integrity check")
    sequence = ImageSequence(BUNDLED_SOURCE)
    if [file.name for file in sequence.files[500:506]] != [f"frame{i}.png" for i in range(500, 506)]:
        raise ValueError("The bundled check frames are missing or out of order")
    predictor = load_sam(CHECKPOINT, device)
    track = sam_boxes(predictor, sequence, 500, (331, 88, 38, 32))
    started = perf_counter()
    try:
        for expected_frame in range(501, 506):
            prediction = next(track, None)
            if prediction is None:
                raise ValueError(f"SAM stopped before check frame {expected_frame}")
            frame, (x, y, width, height) = prediction
            if frame != expected_frame or min(width, height) <= 0:
                raise ValueError(f"SAM did not produce a box for check frame {expected_frame}")
    finally:
        track.close()
    if abs(x + width / 2 - 368) > 16 or abs(y + height / 2 - 100) > 16:
        raise ValueError("The final check box drifted away from the visible drone")
    print(f"Tracked five frames in {perf_counter() - started:.1f}s, including warm-up.")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, allow_abbrev=False,
        epilog="Pass a video or image folder and optional --start-frame, --batch, or --output to the labeler.",
    )
    parser.add_argument("--cuda-build", choices=CUDA_PACKAGES, default="cu132", help="Desktop CUDA wheel build (default: cu132)")
    parser.add_argument("--existing-env", action="store_true", help="Use the Python environment running this launcher")
    parser.add_argument("--device", choices=("cuda", "mps", "cpu", "auto"), default="cuda")
    parser.add_argument("--check", action="store_true", help="Verify the checkpoint and run a short GPU tracking test")
    options, labeler_args = parser.parse_known_args()
    try:
        if not CHECKPOINT.is_file():
            raise ValueError(f"Bundled checkpoint is missing: {CHECKPOINT}")
        if options.check and options.existing_env:
            check_labeler(options.device)
            return 0
        python = Path(sys.executable) if options.existing_env else desktop_python(options.cuda_build)
        if options.check:
            command = [str(python), str(__file__), "--existing-env", "--check", "--device", options.device]
        else:
            command = [str(python), str(ROOT / "track_drone.py"), "--device", options.device, *labeler_args]
        return subprocess.run(command).returncode
    except (OSError, RuntimeError, ValueError, ImportError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"{error}\n")


if __name__ == "__main__":
    sys.exit(main())
