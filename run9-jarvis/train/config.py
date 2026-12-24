"""Run 9 configuration and shared paths (Apollo Detection Project).

Every value below is a default; the Jarvis execution can override paths with
environment variables (the Mac defaults point at the reference checkpoints).
Nothing about the GPU split is hard-coded: the coordinator launches one
torchrun process per model and records the plan in ``APOLLO_DEVICE_PLAN``.
"""

from __future__ import annotations

import hashlib
import json
import os
from dataclasses import asdict, dataclass, field
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RUN9_ROOT = PROJECT_ROOT / "run9-jarvis"
TRAIN_ROOT = Path(__file__).resolve().parent

# Reference bundle root (override via APOLLO_FRAME_ALIGN_ROOT or per-asset env vars).
FRAME_ALIGN_ROOT = Path(
    os.environ.get("APOLLO_FRAME_ALIGN_ROOT", str(RUN9_ROOT / "frame-alignment"))
)

W32_CKPT = Path(
    os.environ.get(
        "APOLLO_W32_CKPT", str(FRAME_ALIGN_ROOT / "stage2-hrnet/upstream/120_hrnet32_all_2220.pth")
    )
)
W32_SHA256 = "ae526607c067ba9f8d4d8f97a5b60ca603716a3f0f185625bf6914d26ca77243"

W48_CKPT = Path(
    os.environ.get(
        "APOLLO_W48_CKPT", str(Path.home() / ".cache/apollo-airtrack/130_hrnet48_all_2220.pth")
    )
)
W48_SHA256 = "afa06563c18eb457355139406e5fdd6e1f6e7ea8979773915c002ad28fa736e0"

CAMFLOW_REPO = Path(os.environ.get("CAMFLOW_REPO", str(FRAME_ALIGN_ROOT / "camflow-source")))
CAMFLOW_CKPT = Path(os.environ.get("CAMFLOW_CKPT", str(FRAME_ALIGN_ROOT / "camflow-weights/ckpt.pth")))
CAMFLOW_BASIS = Path(os.environ.get("CAMFLOW_BASIS", str(FRAME_ALIGN_ROOT / "camflow-weights/basis_24.pt")))

TRAINABLE_ROOT = Path(os.environ.get("APOLLO_TRAINABLE", str(RUN9_ROOT / "trainable")))
PAIRS_MANIFEST = Path(os.environ.get("APOLLO_PAIRS", str(RUN9_ROOT / "manifests/run9-pairs.jsonl")))
SPLIT_MANIFEST = Path(os.environ.get("APOLLO_SPLIT", str(RUN9_ROOT / "manifests/run9-split.json")))
GEOMETRY_AUDIT = Path(os.environ.get("APOLLO_AUDIT", str(RUN9_ROOT / "staging/geometry-audit.json")))
DATA_MANIFEST = Path(os.environ.get("APOLLO_MANIFEST", str(RUN9_ROOT / "data" / "train.jsonl")))
OUT_DIR = Path(os.environ.get("APOLLO_OUT", str(RUN9_ROOT / "outputs")))

# Model geometry (Run 9 spec, MODULES.md M3)
STRIDE = 8  # W32 heatmap and W48 head output stride
CROP = 512  # W48 paired-crop window size
W32_MAP_AT_HD = (152, 240)  # stride-8 map of a 1216x1920 frame (rows, cols)
PROPOSAL_COUNT = 3  # top-3 W32 peaks per frame
PROPOSAL_SEPARATION = 128  # px between accepted peaks
CLASS_NAMES = ("bird", "non-bird")
CLASS_INDEX = {name: i for i, name in enumerate(CLASS_NAMES)}

DEVICE_PLAN = os.environ.get("APOLLO_DEVICE_PLAN", "3+1")  # "3+1" or "2+2" (w32_gpus+w48_gpus)


@dataclass
class RunConfig:
    """Training hyperparameters; the exact snapshot is stored in every checkpoint."""

    model: str = "w32"  # "w32" | "w48"
    seed: int = 20261211
    lr: float = 0.012
    momentum: float = 0.9
    weight_decay: float = 1e-4
    grad_clip: float = 10.0
    warmup_steps: int = 1000
    epochs: int = 30

    # W32: full-frame aligned pair proposals
    epoch_pairs: int = 100_000  # samples per epoch (config value, recorded)
    batch_pairs: int = 4  # pairs per rank per optimizer step (pool across DDP with sync_bn)
    accum_pairs: int = 1
    sync_bn: bool = True
    amp_dtype: str = "bf16"  # "bf16" | "fp16"

    # W48: 512x512 paired crops; 8 per microbatch, 2 accumulation steps
    epoch_crops: int = 100_000  # crops per epoch (config value, recorded)
    batch_crops: int = 8  # crops per microbatch
    accum_crops: int = 2  # microbatches per optimizer step
    crop: int = CROP
    object_jitter: int = 128  # px, object-centered crop jitter
    mix_object: float = 0.5  # crop mixture (MODULES.md M3)
    mix_proposal: float = 0.25
    mix_random: float = 0.25

    # Loss weights
    w_focal: float = 1.0
    w_offset: float = 1.0
    w_size: float = 0.1
    w_class: float = 1.0
    diameter_scale: float = 3.0  # gaussian target diameter (tasks/heatmaps.py convention)

    # CamFlow ROI: bottom 60%, central 90% of the frame (brief)
    camflow_side_margin: float = 0.05
    camflow_bottom_fraction: float = 0.60

    # Data eligibility (from M2c statuses)
    require_known_status: bool = True  # skip pairs with prev/curr_status == "unknown"

    # Checkpointing / evaluation cadence
    save_every_steps: int = 250
    eval_every_steps: int = 500
    val_limit: int = 256  # validation pairs per evaluation tick
    mine_every_steps: int = 0  # W48: refresh W32 proposal pool (0 = off)
    mine_pairs: int = 1024  # train pairs sampled per mining tick

    # I/O
    workers: int = 0
    amp: bool = True  # FP16 on CUDA only
    log_every_steps: int = 20

    # Paths (defaults from the module constants above)
    project_root: str = field(default=str(PROJECT_ROOT))
    trainable_root: str = field(default=str(TRAINABLE_ROOT))
    pairs_manifest: str = field(default=str(PAIRS_MANIFEST))
    out_dir: str = field(default=str(OUT_DIR))
    device_plan: str = field(default=DEVICE_PLAN)

    def snapshot(self) -> dict:
        """The hashable run identity recorded in checkpoints and metrics."""
        return {k: v for k, v in asdict(self).items()}

    def resume_key(self) -> dict:
        """Training-invariant fields that must match across checkpoint resumes."""
        keys = (
            "model", "seed", "lr", "momentum", "weight_decay", "grad_clip",
            "warmup_steps", "epochs", "epoch_pairs", "batch_pairs", "accum_pairs",
            "sync_bn", "amp_dtype",
            "epoch_crops", "batch_crops", "accum_crops", "crop", "object_jitter",
            "mix_object", "mix_proposal", "mix_random", "w_focal", "w_offset",
            "w_size", "w_class", "diameter_scale", "require_known_status",
        )
        snap = asdict(self)
        return {k: snap[k] for k in keys}

    def validate(self) -> None:
        if self.model not in ("w32", "w48"):
            raise ValueError("model must be w32 or w48")
        if self.lr <= 0 or self.epochs < 1 or self.seed < 0:
            raise ValueError("Invalid lr/epochs/seed")
        if self.mix_object + self.mix_proposal + self.mix_random <= 0:
            raise ValueError("Crop mixture fractions must sum to a positive value")
        if self.crop % 32:
            raise ValueError("crop must be a multiple of 32 for the HRNet branches")
        if self.model == "w32" and self.batch_pairs < 1:
            raise ValueError("batch_pairs must be positive")
        if self.amp_dtype not in ("bf16", "fp16"):
            raise ValueError("amp_dtype must be bf16 or fp16")
        if self.model == "w48" and (self.batch_crops < 1 or self.accum_crops < 1):
            raise ValueError("batch_crops and accum_crops must be positive")

    def steps_per_epoch(self, world: int) -> int:
        """Optimizer updates per epoch for the given DDP world size.

        The epoch size is a recorded config value (100,000 samples); when it
        is not divisible by (batch x accum x world) the final step of each
        epoch wraps into the epoch deterministically instead of dropping or
        repeating data silently."""
        samples = self.batch_pairs * self.accum_pairs * world \
            if self.model == "w32" else self.batch_crops * self.accum_crops * world
        return -(-self.epoch_size() // samples)  # ceil division

    def epoch_size(self) -> int:
        return self.epoch_pairs if self.model == "w32" else self.epoch_crops

    def checkpoint_dir(self) -> Path:
        return Path(self.out_dir) / "checkpoints" / self.model

    def metrics_path(self) -> Path:
        return Path(self.out_dir) / f"metrics-{self.model}.jsonl"

    def logs_dir(self) -> Path:
        return Path(self.out_dir) / "logs"


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def verify_checkpoint_sha256(path: Path, expected: str) -> None:
    actual = sha256_file(path)
    if actual != expected:
        raise ValueError(f"Checkpoint digest mismatch for {path}: {actual} != {expected}")


def load_pairs(path: Path, split: str | None = None) -> list[dict]:
    """Load run9-pairs.jsonl rows, optionally filtered by split."""
    pairs = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    for row in pairs:
        for key in ("dataset", "sequence", "prev", "curr", "identity", "split", "synthetic"):
            if key not in row:
                raise ValueError(f"pair row missing key {key!r}: {row}")
    if split is not None:
        pairs = [row for row in pairs if row.get("split") == split]
    return pairs
