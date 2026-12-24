"""Stage Apollo code and manage a training run on an existing JarvisLabs VM."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import io
import json
import os
import re
import subprocess
import sys
import tarfile
import tempfile
import uuid
from contextlib import contextmanager
from pathlib import Path, PurePosixPath

if __package__:
    from .dataset_layout import DatasetLayout
else:
    from dataset_layout import DatasetLayout


REPO = Path(__file__).resolve().parents[1]
CODE_FILES = (
    ".python-version", "pyproject.toml", "uv.lock", "dataloader.py",
    "train.py", "run.py", "README.md", "AGENTS.md", "JARVIS.md",
)
CODE_DIRS = ("configs", "models", "tasks", "utils")
CODE_SUFFIXES = {".py", ".yaml", ".yml", ".json", ".toml", ".sh"}
SNAPSHOT = ".apollo-snapshot.json"
REQUIRED_ARTIFACTS = {
    "run.json", "config.yml", "train.txt", "val.txt", "metrics.jsonl",
    "train.log", "best_checkpoint.pt", "last_checkpoint.pt",
}
CHECKPOINTS = {"best_checkpoint.pt", "last_checkpoint.pt"}


def sha256(path: Path) -> str:
    with path.open("rb") as stream:
        digest = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def jl(*args: str, json_output: bool = False):
    result = subprocess.run(
        ["jl", *args], text=True, capture_output=json_output, check=False,
    )
    if result.returncode != 0:
        detail = result.stderr or result.stdout or f"exit code {result.returncode}"
        raise RuntimeError(f"jl {args[0]} failed: {detail.strip()}")
    if json_output:
        return json.loads(result.stdout)
    return None


def remote_exec(machine: str, *command: str) -> str:
    result = jl("exec", machine, "--json", "--", *command, json_output=True)
    if result["exit_code"] != 0:
        raise RuntimeError(result["stderr"].strip() or result["stdout"].strip())
    return result["stdout"]


def code_paths() -> list[Path]:
    paths = [REPO / name for name in CODE_FILES if (REPO / name).is_file()]
    review_assets = REPO / "utils" / "label_review"
    for directory in CODE_DIRS:
        paths.extend(
            path for path in (REPO / directory).rglob("*")
            if path.is_file() and (path.suffix in CODE_SUFFIXES
                                    or path.is_relative_to(review_assets) and path.suffix in {".css", ".html", ".js"})
            and all(not part.startswith(".") for part in path.relative_to(REPO).parts)
        )
    for path in paths:
        relative = path.relative_to(REPO)
        if path.resolve() != REPO / relative:
            raise ValueError(f"Code snapshot cannot follow a symlink: {relative}")
    return sorted(paths)


def package_code(archive_path: Path) -> str:
    paths = code_paths()
    git = subprocess.run(
        ["git", "-C", str(REPO), "rev-parse", "--verify", "HEAD"],
        check=False, capture_output=True, text=True,
    )
    marker = {
        "git_revision": git.stdout.strip() if git.returncode == 0 else None,
        "files": {},
    }
    with tarfile.open(archive_path, "w") as archive:
        for path in paths:
            name = path.relative_to(REPO).as_posix()
            content = path.read_bytes()
            marker["files"][name] = hashlib.sha256(content).hexdigest()
            metadata = tarfile.TarInfo(name)
            metadata.size = len(content)
            archive.addfile(metadata, io.BytesIO(content))
        content = json.dumps(marker, sort_keys=True).encode()
        metadata = tarfile.TarInfo(SNAPSHOT)
        metadata.size = len(content)
        archive.addfile(metadata, io.BytesIO(content))
    return hashlib.sha256(content).hexdigest()


# This bootstrap runs on a fresh VM before Apollo is installed. A staging
# directory and same-filesystem rename keep the destination off-limits until
# every archive member is verified.
INSTALL_SNAPSHOT = """
import hashlib
import json
import os
import shutil
import sys
import tarfile
import tempfile
from pathlib import Path, PurePosixPath

source, destination = map(Path, sys.argv[1:])
marker_name = '.apollo-snapshot.json'
with tarfile.open(source, 'r') as archive:
    marker_bytes = archive.extractfile(marker_name).read()
    if hashlib.sha256(marker_bytes).hexdigest() != destination.name:
        raise ValueError('Uploaded code snapshot ID does not match')
    files = json.loads(marker_bytes)['files']
    with tempfile.TemporaryDirectory(prefix='.code-', dir=destination.parent) as temp:
        staging = Path(temp) / 'snapshot'
        staging.mkdir()
        for name, expected in files.items():
            relative = PurePosixPath(name)
            member = archive.getmember(name)
            if relative.is_absolute() or '..' in relative.parts or not member.isfile():
                raise ValueError(f'Unsafe code archive entry: {name}')
            content = archive.extractfile(member).read()
            if hashlib.sha256(content).hexdigest() != expected:
                raise ValueError(f'Code archive checksum mismatch: {name}')
            path = staging / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
        (staging / marker_name).write_bytes(marker_bytes)
        try:
            os.rename(staging, destination)
        except OSError:
            if not destination.is_dir() or any(
                hashlib.sha256((destination / name).read_bytes()).hexdigest() != expected
                for name, expected in files.items()
            ) or (destination / marker_name).read_bytes() != marker_bytes:
                raise
source.unlink()
"""


def sync_code(args):
    store = PurePosixPath(args.code_store)
    remote_exec(args.machine, "mkdir", "-p", "--", str(store))
    with tempfile.TemporaryDirectory(prefix="apollo-code-") as temporary:
        archive = Path(temporary) / "snapshot.tar"
        snapshot = package_code(archive)
        destination = store / snapshot
        upload = store / f".upload-{uuid.uuid4().hex}.tar"
        jl("upload", args.machine, str(archive), str(upload), "--json", json_output=True)
        remote_exec(args.machine, "python3", "-c", INSTALL_SNAPSHOT, str(upload), str(destination))
    print(destination)


def snapshot_revision(code_root: Path) -> str:
    marker_bytes = (code_root / SNAPSHOT).read_bytes()
    snapshot = hashlib.sha256(marker_bytes).hexdigest()
    if snapshot != code_root.name:
        raise ValueError("Use the versioned code directory printed by sync-code")
    marker = json.loads(marker_bytes)
    for name, expected in marker["files"].items():
        if sha256(code_root / name) != expected:
            raise ValueError(f"Code snapshot was changed after upload: {name}")
    return f"{marker['git_revision'] or 'uncommitted'}+{snapshot}"


@contextmanager
def run_lock(experiments: Path, run_id: str):
    experiments.mkdir(parents=True, exist_ok=True)
    lock_path = experiments / f".{run_id}.jarvis.lock"
    with lock_path.open("ab") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            yield None
        else:
            yield lock


def read_manifest(experiment: Path) -> dict:
    path = experiment / "run.json"
    return json.loads(path.read_text()) if path.is_file() else {}


def validate_paths(code: Path, data: Path, experiments: Path):
    for other in (data, experiments):
        if other.is_relative_to(code) or code.is_relative_to(other):
            raise ValueError("Keep datasets and experiments outside the code directory")
    if data.is_relative_to(experiments) or experiments.is_relative_to(data):
        raise ValueError("Keep datasets and experiments in separate directories")
    layout = DatasetLayout(data)
    modalities = ("train/images", "train/bounding_box_classes") if layout.partitioned else ("images", "bounding_box_class")
    for modality in modalities:
        if not (data / modality).is_dir():
            raise ValueError(f"Dataset directory is missing {modality}: {data}")


def trainer_overrides(args) -> list[str]:
    overrides = []
    for flag, value in (
        ("--metadata-root", args.metadata_root),
        ("--splits", args.splits),
        ("--stop-after-epoch", args.stop_after_epoch),
        ("--init-from", args.init_from),
        ("--pretrained", args.pretrained),
    ):
        if value is not None:
            overrides.extend([flag, str(value)])
    return overrides


def vm_launch(args) -> int:
    code = REPO
    revision = snapshot_revision(code)
    data = Path(args.data_root).resolve(strict=True)
    experiments = Path(args.experiments).resolve()
    validate_paths(code, data, experiments)
    experiment = experiments / args.run_id
    with run_lock(experiments, args.run_id) as lock:
        if lock is None:
            raise ValueError(f"Run {args.run_id} already has an active launcher")
        command = [
            "uv", "run", "--locked", "torchrun", "--standalone", "--nnodes=1",
            f"--nproc-per-node={args.gpus}", "train.py",
        ]
        if args.resume:
            manifest = read_manifest(experiment)
            if manifest.get("status") == "completed":
                raise ValueError(f"Run {args.run_id} is already completed")
            if not (experiment / "last_checkpoint.pt").is_file():
                raise ValueError(f"No last_checkpoint.pt exists for {args.run_id}")
            expected = {
                "run_id": args.run_id, "dataset_version": args.dataset_version,
                "world_size": args.gpus, "code_revision": revision,
            }
            for key, value in expected.items():
                if manifest.get(key) != value:
                    raise ValueError(f"Cannot resume with a different {key}")
            command.extend(["--resume", str(experiment)])
        else:
            if experiment.exists() or experiment.is_symlink():
                raise ValueError(f"Run directory already exists: {experiment}")
            config = (code / args.config).resolve(strict=True)
            if not config.is_relative_to(code / "configs") or not config.is_file():
                raise ValueError("Use a config inside the synced configs directory")
            command.extend([
                "--config", str(config), "--experiment", str(experiment),
                "--dataset-version", args.dataset_version,
            ])
        command.extend(["--data-root", str(data), "--device", "cuda", *trainer_overrides(args)])
        result = subprocess.run(
            command, cwd=code, env={**os.environ, "APOLLO_CODE_REVISION": revision},
            pass_fds=(lock.fileno(),), check=False,
        )
    return result.returncode if result.returncode >= 0 else 128 - result.returncode


def collect_artifacts(experiment: Path) -> dict[str, str]:
    files = {}
    for path in sorted(experiment.rglob("*")):
        name = path.relative_to(experiment).as_posix()
        if path.is_symlink():
            raise ValueError(f"Experiment artifacts cannot be symlinks: {name}")
        if path.is_file():
            files[name] = sha256(path)
    return files


def verify_completed(experiment: Path, artifacts: dict[str, str]):
    missing = REQUIRED_ARTIFACTS - artifacts.keys()
    if missing:
        raise ValueError(f"Completed run is missing artifacts: {', '.join(sorted(missing))}")
    if not any(name.startswith("tensorboard/") and "events.out.tfevents." in name for name in artifacts):
        raise ValueError("Completed run has no TensorBoard event file")
    for name in CHECKPOINTS:
        if (experiment / name).stat().st_size == 0:
            raise ValueError(f"Completed run has an empty checkpoint: {name}")


def vm_status(args):
    experiments = Path(args.experiments)
    experiment = experiments / args.run_id
    with run_lock(experiments, args.run_id) as lock:
        active = lock is None
        manifest = read_manifest(experiment)
        info = {"run_id": args.run_id, "active": active, "manifest": manifest}
        if args.artifacts:
            if active:
                raise ValueError("The launcher is active. Use status to check a running experiment.")
            if not manifest or manifest.get("run_id") != args.run_id:
                raise ValueError(f"No experiment manifest for {args.run_id}")
            if args.require_completed and manifest.get("status") != "completed":
                raise ValueError(f"Run {args.run_id} has not completed")
            info["artifacts"] = collect_artifacts(experiment)
            if manifest.get("status") == "completed":
                verify_completed(experiment, info["artifacts"])
        elif (experiment / "train.log").is_file():
            with (experiment / "train.log").open("rb") as log:
                log.seek(max(0, log.seek(0, os.SEEK_END) - 8192))
                info["log_tail"] = log.read().decode(errors="replace").splitlines()[-10:]
    print(json.dumps(info))


def vm_command(args, name: str) -> list[str]:
    script = str(PurePosixPath(args.code_dir) / "utils" / "jarvis.py")
    return [
        "python3", script, name, "--experiments", args.experiments, "--run-id", args.run_id,
    ]


def launch(args):
    command = [
        *vm_command(args, "vm-launch"), "--data-root", args.data_root,
        "--dataset-version", args.dataset_version, "--gpus", str(args.gpus),
    ]
    if args.resume:
        command.append("--resume")
    else:
        command.extend(["--config", args.config])
    command.extend(trainer_overrides(args))
    result = jl("run", "--on", args.machine, "--no-follow", "--json", "--", *command, json_output=True)
    print(json.dumps({"apollo_run": args.run_id, "jarvis": result}, indent=2))


def status(args):
    result = remote_exec(args.machine, *vm_command(args, "vm-status"))
    print(json.dumps(json.loads(result), indent=2))


def fetch(args):
    command = [*vm_command(args, "vm-status"), "--artifacts"]
    if args.command == "finish":
        command.append("--require-completed")
    info = json.loads(remote_exec(args.machine, *command))
    expected = info["artifacts"]
    source = str(PurePosixPath(args.experiments) / args.run_id)
    destination = args.output or Path("experiments") / args.run_id
    destination = destination.expanduser().absolute()
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        if collect_artifacts(destination) != expected:
            raise ValueError(f"Local experiment differs from the remote copy: {destination}")
    else:
        with tempfile.TemporaryDirectory(prefix=".apollo-fetch-", dir=destination.parent) as temporary:
            staging = Path(temporary) / args.run_id
            jl("download", args.machine, source, str(staging), "-r")
            if collect_artifacts(staging) != expected:
                raise ValueError("Downloaded artifacts did not match the remote SHA-256 manifest")
            staging.rename(destination)
    print(f"Verified {len(expected)} artifacts at {destination}", flush=True)
    if getattr(args, "pause", False):
        # Recheck after transfer before making a VM-wide lifecycle change.
        current = json.loads(remote_exec(args.machine, *command))
        if current["artifacts"] != expected:
            raise ValueError("The completed run changed during fetch. VM was left running.")
        jl("pause", args.machine, "--yes")


def absolute_path(value: str) -> str:
    path = PurePosixPath(value)
    if not path.is_absolute() or path == PurePosixPath("/") or ".." in path.parts:
        raise argparse.ArgumentTypeError("provide an absolute remote directory below /")
    return str(path)


def identifier(value: str) -> str:
    if re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,95}", value) is None:
        raise argparse.ArgumentTypeError("use letters, numbers, dots, underscores, or hyphens")
    return value


def positive(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be positive")
    return number


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    sync = commands.add_parser("sync-code", help="Upload an immutable code and config snapshot")
    sync.add_argument("--machine", type=positive, required=True)
    sync.add_argument("--code-store", type=absolute_path, required=True)
    sync.set_defaults(action=sync_code)
    actions = {
        "launch": launch, "status": status, "fetch": fetch, "finish": fetch,
        "vm-launch": vm_launch, "vm-status": vm_status,
    }
    for name, action in actions.items():
        sub = commands.add_parser(name)
        sub.set_defaults(action=action)
        sub.add_argument("--experiments", type=absolute_path, required=True)
        sub.add_argument("--run-id", type=identifier, required=True)
        if not name.startswith("vm-"):
            sub.add_argument("--machine", type=positive, required=True)
            sub.add_argument("--code-dir", type=absolute_path, required=True)
        if name in ("launch", "vm-launch"):
            mode = sub.add_mutually_exclusive_group(required=True)
            mode.add_argument("--config")
            mode.add_argument("--resume", action="store_true")
            sub.add_argument("--dataset-version", type=identifier, required=True)
            sub.add_argument("--data-root", type=absolute_path, required=True)
            sub.add_argument("--metadata-root", type=absolute_path)
            sub.add_argument("--splits", type=absolute_path, help="VM directory with the frozen train.txt and val.txt")
            sub.add_argument("--gpus", type=positive, required=True)
            sub.add_argument("--stop-after-epoch", type=positive)
            weights = sub.add_mutually_exclusive_group()
            weights.add_argument("--init-from", type=absolute_path)
            weights.add_argument("--pretrained", type=absolute_path)
        if name in ("fetch", "finish"):
            sub.add_argument("--output", type=Path)
        if name == "finish":
            sub.add_argument("--pause", action="store_true", help="Pause the VM after a verified fetch")
        if name == "vm-status":
            sub.add_argument("--artifacts", action="store_true")
            sub.add_argument("--require-completed", action="store_true")
    args = parser.parse_args()
    if getattr(args, "resume", False) and (args.metadata_root or args.splits or args.init_from or args.pretrained):
        parser.error("--resume uses the recorded metadata location, split lists, and checkpoint")
    if hasattr(args, "machine"):
        args.machine = str(args.machine)
    try:
        return args.action(args) or 0
    except (OSError, ValueError, RuntimeError) as exc:
        print(f"jarvis: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
