"""Run artifacts and recovery state shared by Apollo entry points."""

from contextlib import contextmanager
from datetime import datetime, timezone
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import subprocess
from tempfile import NamedTemporaryFile

import numpy as np
import torch
import yaml

SPLITS = ("train", "val", "test")


def read_config(path):
    with Path(path).open(encoding="utf-8") as source:
        config = yaml.safe_load(source)
    if not isinstance(config, dict):
        raise ValueError(f"Expected a YAML mapping in {path}")
    return config


@contextmanager
def atomic_file(path, mode="w"):
    path = Path(path)
    options = {} if "b" in mode else {"encoding": "utf-8"}
    with NamedTemporaryFile(mode, dir=path.parent, prefix=f".{path.name}.", suffix=".tmp",
                            delete=False, **options) as temporary:
        temporary_path = Path(temporary.name)
        try:
            yield temporary
            temporary.flush()
            os.fsync(temporary.fileno())
            temporary.close()
            temporary_path.replace(path)
        finally:
            temporary_path.unlink(missing_ok=True)


def write_config(path, config):
    with atomic_file(path) as output:
        yaml.safe_dump(config, output, sort_keys=False)


def write_json(path, payload):
    with atomic_file(path) as output:
        json.dump(payload, output, indent=2, allow_nan=False)
        output.write("\n")


def save_checkpoint(path, state):
    with atomic_file(path, "wb") as output:
        torch.save(state, output)


def load_checkpoint(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@contextmanager
def lock_experiment(directory):
    with (directory / ".lock").open("a", encoding="utf-8") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"Another process owns experiment {directory}") from error
        yield


def utc_now():
    return datetime.now(timezone.utc).isoformat()


def code_revision():
    if revision := os.environ.get("APOLLO_CODE_REVISION"):
        return revision
    root = Path(__file__).resolve().parents[1]
    result = subprocess.run(["git", "rev-parse", "--verify", "HEAD"], cwd=root, capture_output=True, text=True)
    head = result.stdout.strip() if result.returncode == 0 else "uncommitted"
    files = [root / name for name in ("train.py", "dataloader.py", "pyproject.toml", "uv.lock")]
    for directory in ("models", "tasks", "utils"):
        files.extend((root / directory).rglob("*.py"))
    signature = hashlib.sha256()
    for file in sorted(files):
        signature.update(file.relative_to(root).as_posix().encode())
        signature.update(hashlib.sha256(file.read_bytes()).digest())
    return f"{head}+{signature.hexdigest()}"


def split_hashes(directory):
    return {split: hashlib.sha256((directory / f"{split}.txt").read_bytes()).hexdigest() for split in SPLITS}


def capture_rng(device):
    kind, values, position, has_gaussian, cached_gaussian = np.random.get_state()
    state = {
        "python": random.getstate(),
        "numpy": (kind, values.tolist(), position, has_gaussian, cached_gaussian),
        "torch": torch.get_rng_state(),
    }
    if device.type == "cuda":
        state["accelerator"] = torch.cuda.get_rng_state(device)
    elif device.type == "mps":
        state["accelerator"] = torch.mps.get_rng_state()
    return state


def restore_rng(state, device):
    random.setstate(state["python"])
    kind, values, position, has_gaussian, cached_gaussian = state["numpy"]
    np.random.set_state((kind, np.array(values, dtype=np.uint32), position, has_gaussian, cached_gaussian))
    torch.set_rng_state(state["torch"])
    if device.type == "cuda":
        torch.cuda.set_rng_state(state["accelerator"], device)
    elif device.type == "mps":
        torch.mps.set_rng_state(state["accelerator"])


def read_metrics(directory, completed_epoch):
    log = directory / "metrics.jsonl"
    if not log.exists():
        return []
    with log.open(encoding="utf-8") as source:
        rows = []
        for row in source:
            try:
                values = json.loads(row)
            except json.JSONDecodeError:
                break
            if values["epoch"] <= completed_epoch:
                rows.append(values)
        return rows


def write_metrics(directory, rows):
    with atomic_file(directory / "metrics.jsonl") as output:
        for row in rows:
            output.write(json.dumps(row, allow_nan=False) + "\n")
