"""Run 9 resumable trainer (Apollo Detection Project).

DDP via torchrun (the coordinator launches one process group per model with
the configured device split — 3 GPUs W32 + 1 GPU W48, or 2+2), FP16 AMP,
SGD momentum 0.9 / weight decay 1e-4 / lr 0.012 with a cosine schedule and a
linear warmup.  Checkpoints save model + optimizer + scheduler + scaler +
global step and resume reproduces the uninterrupted run exactly: batches are
pure functions of (seed, step) via ``MicrobatchSampler`` and per-item seeded
RNGs, so no data-loader RNG state is ever carried.

Checkpoint selection: W32 by whole-box coverage of the top-three windows on
validation recordings; W48 by its validation AP50 (recall fallback).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import signal
import time
from pathlib import Path

import numpy as np
import torch
from torch import distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader

from . import config
from .camflow_align import CamFlowAligner, WarpCache
from .config import RunConfig, load_pairs
from .datasets import (
    FrameSource,
    MicrobatchSampler,
    W32PairDataset,
    W48CropDataset,
    load_box_counts,
    load_proposal_pool_file,
    loader_for,
    w32_collate,
    w48_collate,
)
from .eval import evaluate_proposals_split, evaluate_split, mine_proposal_pool
from .targets import detection_loss, focal_heatmap_loss
from .w32_model import load_w32
from .w48_model import load_w48


def dataset_hash(pairs: list[dict]) -> str:
    payload = json.dumps(pairs, sort_keys=True).encode()
    return hashlib.sha256(payload).hexdigest()


def atomic_save(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    torch.save(payload, temp)
    os.replace(temp, path)


def _write_pool_atomic(out_dir: Path, step: int, pool: dict[str, list[dict]]) -> Path:
    """Atomically write ``proposals-<step>.jsonl`` and update ``proposals-latest.txt``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"proposals-{step}.jsonl"
    tmp = path.with_suffix(".tmp")
    with tmp.open("w") as stream:
        for key, proposals in pool.items():
            stream.write(json.dumps({"key": key, "proposals": proposals}) + "\n")
    os.replace(tmp, path)
    ptr = out_dir / "proposals-latest.txt"
    ptr_tmp = ptr.with_suffix(".tmp")
    ptr_tmp.write_text(f"{path.name}\n")
    os.replace(ptr_tmp, ptr)
    return path


class Run9Trainer:
    """One model (w32 or w48) with deterministic, resumable step accounting."""

    def __init__(self, cfg: RunConfig, *, device: str | torch.device = "cpu",
                 world: int = 1, rank: int = 0, quiet: bool = False):
        cfg.validate()
        self.cfg = cfg
        self.device = torch.device(device)
        self.world = world
        self.rank = rank
        self.quiet = quiet
        torch.manual_seed(cfg.seed)
        np.random.seed(cfg.seed)
        random.seed(cfg.seed)
        if cfg.model == "w32":
            self.model, self.transfer = load_w32(device=self.device)
        else:
            self.model, self.transfer = load_w48(device=self.device)
        if world > 1 and cfg.sync_bn:
            self.model = torch.nn.SyncBatchNorm.convert_sync_batchnorm(self.model)
        if self.device.type == "cuda":
            self.model = self.model.to(memory_format=torch.channels_last)
        self.optimizer = torch.optim.SGD(
            self.model.parameters(), lr=cfg.lr, momentum=cfg.momentum,
            weight_decay=cfg.weight_decay,
        )
        if world > 1:
            # DDP averages gradients across the group, so the effective batch is
            # batch_pairs/accum x world (config.steps_per_epoch accounts for it).
            # Frozen upstream heads have requires_grad=False and stay out of the
            # reducer, so find_unused_parameters is unnecessary.
            params = [p for p in self.model.parameters() if p.requires_grad]
            if not params:
                raise ValueError("Model has no trainable parameters")
            self.model = DDP(
                self.model,
                device_ids=[self.device.index] if self.device.type == "cuda" else None,
                output_device=self.device.index if self.device.type == "cuda" else None,
            )
        self.steps_per_epoch = cfg.steps_per_epoch(world)
        self.total_steps = cfg.epochs * self.steps_per_epoch
        self.scheduler = torch.optim.lr_scheduler.LambdaLR(
            self.optimizer, lambda t: self._lr_fraction(t)
        )
        if self.device.type == "cuda" and cfg.amp:
            want_bf16 = cfg.amp_dtype == "bf16" and torch.cuda.is_bf16_supported()
            self.amp_dtype = torch.bfloat16 if want_bf16 else torch.float16
        else:
            self.amp_dtype = torch.float32
        use_scaler = (
            self.device.type == "cuda"
            and cfg.amp
            and self.amp_dtype == torch.float16
        )
        self.scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)
        self.step = 0
        self.best_metric: float | None = None
        self.best_step = 0
        self._dataset_hash: str | None = None
        self._stop = False

    def request_stop(self) -> None:
        """Ask the training loop to checkpoint and exit at the next step
        boundary (SIGTERM/SIGINT, or the launcher's time cap)."""
        self._stop = True

    # ---------------------------------------------------------------- schedule

    def _lr_fraction(self, t: int) -> float:
        if t < self.cfg.warmup_steps:
            return (t + 1) / max(1, self.cfg.warmup_steps)
        progress = (t - self.cfg.warmup_steps) / max(1, self.total_steps - self.cfg.warmup_steps)
        return max(0.5 * (1.0 + math.cos(math.pi * progress)), 1e-4)

    # ---------------------------------------------------------------- checkpoints

    def _wrapped_model(self) -> torch.nn.Module:
        return self.model.module if isinstance(self.model, DDP) else self.model

    def save(self, path: Path, extra: dict | None = None) -> None:
        payload = {
            "model": self._wrapped_model().state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "scheduler": self.scheduler.state_dict(),
            "scaler": self.scaler.state_dict(),
            "step": self.step,
            "config": self.cfg.snapshot(),
            "dataset_sha256": self._dataset_hash,
            "model_name": self.cfg.model,
            "world": self.world,
        }
        if extra:
            payload.update(extra)
        atomic_save(payload, path)

    def load(self, path: Path) -> int:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        saved_cfg = payload.get("config") or {}
        expected_key = self.cfg.resume_key()
        saved_key = {k: saved_cfg.get(k) for k in expected_key}
        if saved_key != expected_key:
            raise ValueError(f"Checkpoint {path} was produced with a different run config")
        if self._dataset_hash is not None and payload.get("dataset_sha256") != self._dataset_hash:
            raise ValueError(f"Checkpoint {path} belongs to a different pair index")
        self._wrapped_model().load_state_dict(payload["model"])
        self.optimizer.load_state_dict(payload["optimizer"])
        self.scheduler.load_state_dict(payload["scheduler"])
        self.scaler.load_state_dict(payload["scaler"])
        self.best_metric = payload.get("best_metric")
        self.best_step = payload.get("best_step", 0)
        return int(payload["step"])

    # ---------------------------------------------------------------- losses

    def _compute_loss(self, batch: dict):
        model = self.model
        if self.cfg.model == "w32":
            images = batch["images"].to(self.device, non_blocking=True).float().div_(255)
            target = batch["target"].to(self.device, non_blocking=True)
            mask = batch["mask"].to(self.device, non_blocking=True)
            output = model(images)
            loss = focal_heatmap_loss(output["heatmap"], target, mask)
            return loss, {"focal": loss.detach()}
        images = batch["images"].to(self.device, non_blocking=True).float().div_(255)
        targets = {k: v.to(self.device, non_blocking=True) for k, v in batch["targets"].items()}
        targets["class_idx"] = targets["class_idx"].long()
        output = model(images)
        loss, parts = detection_loss(output, targets)
        return loss, parts

    def _microbatch(self, batch: dict, loss_scale: float = 1.0) -> dict:
        if self.device.type == "cuda" and self.cfg.amp:
            with torch.autocast(device_type="cuda", dtype=self.amp_dtype):
                loss, parts = self._compute_loss(batch)
        else:
            loss, parts = self._compute_loss(batch)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"{self.cfg.model} nonfinite loss at step {self.step + 1}")
        scaled = loss * loss_scale
        self.scaler.scale(scaled).backward()
        return {key: float(value) * loss_scale for key, value in parts.items()}

    # ---------------------------------------------------------------- training

    def train(
        self,
        pairs: list[dict],
        source: FrameSource,
        aligner: CamFlowAligner | None = None,
        warp_cache: WarpCache | None = None,
        val_pairs: list[dict] | None = None,
        box_counts: dict | None = None,
        proposal_pool: dict | None = None,
        resume: bool = True,
        max_steps: int | None = None,
    ) -> dict:
        cfg = self.cfg
        end = self.total_steps if max_steps is None else min(self.total_steps, max_steps)
        self._dataset_hash = dataset_hash(pairs)
        if cfg.model == "w48":
            proposal_pool = self._load_pool_upto(0) or proposal_pool
        dataset = self._build_dataset(pairs, source, aligner, warp_cache,
                                      proposal_pool, box_counts)
        batch_size = cfg.batch_pairs if cfg.model == "w32" else cfg.batch_crops
        accum = cfg.accum_pairs if cfg.model == "w32" else cfg.accum_crops
        collate = w32_collate if cfg.model == "w32" else w48_collate
        checkpoint_dir = cfg.checkpoint_dir()
        latest = checkpoint_dir / "latest.pt"
        start = 0
        if resume and latest.is_file():
            start = self.load(latest)
            self.step = start
            if self.rank == 0:
                self._log(f"Resumed {cfg.model} from step {start}")
        if cfg.model == "w48":
            pool = self._load_pool_upto(start) or proposal_pool
            dataset.set_proposal_pool(pool)
        sampler = MicrobatchSampler(self.total_steps, self.world, self.rank, accum,
                                    batch_size, start=start)
        loader = loader_for(dataset, batch_size, sampler, cfg.workers, collate)
        examples = iter(loader)
        pool = dataset.proposal_pool if cfg.model == "w48" else proposal_pool
        began = time.monotonic()
        run_metrics = {}
        if self.rank == 0:
            self._log(
                f"config: batch={batch_size} accum={accum} world={self.world} "
                f"sync_bn={cfg.sync_bn and self.world > 1} amp={cfg.amp} "
                f"amp_dtype={self.amp_dtype} scaler={self.scaler.is_enabled()}"
            )
        self.model.train()
        for step in range(start, end):
            if self._stop:
                break
            self.step = step
            self.optimizer.zero_grad(set_to_none=True)
            parts = {}
            loss_scale = 1.0 / accum
            for _ in range(accum):
                batch = next(examples)
                for key, value in self._microbatch(batch, loss_scale=loss_scale).items():
                    parts[key] = parts.get(key, 0.0) + value
            self.scaler.unscale_(self.optimizer)
            torch.nn.utils.clip_grad_norm_(self._wrapped_model().parameters(), cfg.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
            self.scheduler.step()
            self.step = step + 1
            loss = sum(parts.values())
            run_metrics = {"step": self.step, "loss": loss, "lr": self.optimizer.param_groups[0]["lr"],
                           "parts": parts, "elapsed_s": round(time.monotonic() - began, 2)}
            if self.rank == 0:
                self._append_metrics(run_metrics)
                if self.step % cfg.log_every_steps == 0 or self.step == self.total_steps:
                    self._log(f"step {self.step}/{self.total_steps} loss={loss:.6g} "
                              f"lr={run_metrics['lr']:.4g} parts={parts}")

            if cfg.mine_every_steps and self.step % cfg.mine_every_steps == 0 \
                    and cfg.model == "w48":
                if self.rank == 0:
                    pool = self._refresh_pool(pool, pairs, source, aligner, warp_cache)
                if self.world > 1:
                    dist.barrier()
                    pool = self._load_pool_upto(self.step)
                dataset.set_proposal_pool(pool)
            if cfg.eval_every_steps and self.step % cfg.eval_every_steps == 0 \
                    and val_pairs:
                if self.rank == 0:
                    eval32 = self._load_w32_if_needed(None)
                    result = self._evaluate(eval32, val_pairs, source, aligner, warp_cache)
                    if cfg.model == "w48":
                        del eval32
                    run_metrics["eval"] = result
                    self._log(f"eval at step {self.step}: {json.dumps(result)}")
                    self._maybe_best(result)
                if self.world > 1:
                    dist.barrier()
            if self.rank == 0 and (self.step % cfg.save_every_steps == 0
                                   or self.step == end):
                self.save(latest, extra={"best_metric": self.best_metric,
                                         "best_step": self.best_step})
                self._log(f"saved checkpoint at step {self.step}")
        if self.rank == 0:
            self.save(latest, extra={"best_metric": self.best_metric, "best_step": self.best_step})
            if self._stop:
                self._log(f"stopped at step {self.step} (checkpoint saved)")
        return {"steps": self.step, "best_metric": self.best_metric, "best_step": self.best_step}

    # ---------------------------------------------------------------- helpers

    def _build_dataset(self, pairs, source, aligner, warp_cache, proposal_pool, box_counts):
        cfg = self.cfg
        common = dict(
            pairs=pairs, source=source, aligner=aligner, warp_cache=warp_cache,
            seed=cfg.seed, require_known_status=cfg.require_known_status,
            diameter_scale=cfg.diameter_scale,
        )
        if cfg.model == "w32":
            return W32PairDataset(epoch_pairs=cfg.epoch_pairs, **common)
        return W48CropDataset(
            proposal_pool=proposal_pool, box_counts=box_counts,
            epoch_crops=cfg.epoch_crops, crop=cfg.crop, jitter=cfg.object_jitter,
            pool_pointer=Path(cfg.out_dir) / "proposals-latest.txt", **common,
        )

    def _load_w32_if_needed(self, current):
        """W48 trainer loads the W32 checkpoint for proposal mining and
        end-to-end evaluation (present once the W32 process writes one)."""
        if self.cfg.model == "w32" or current is not None:
            return current or self._wrapped_model()
        w32_dir = Path(self.cfg.out_dir) / "checkpoints" / "w32"
        best = w32_dir / "best.pt"
        latest = w32_dir / "latest.pt"
        path = best if best.is_file() else latest if latest.is_file() else None
        if path is None:
            return None
        model, _ = load_w32(device=self.device)
        payload = torch.load(path, map_location="cpu", weights_only=True)
        model.load_state_dict(payload["model"])
        return model.eval()

    def _evaluate(self, model32, val_pairs, source, aligner, warp_cache):
        eval_model = self._wrapped_model()
        eval_model.eval()
        try:
            if self.cfg.model == "w32":
                return evaluate_proposals_split(self.cfg, eval_model, val_pairs, source,
                                                aligner, warp_cache, split="val",
                                                limit=self.cfg.val_limit, device=self.device)
            if model32 is None:
                return None
            return evaluate_split(self.cfg, model32, eval_model, val_pairs, source,
                                  aligner, warp_cache, split="val",
                                  limit=self.cfg.val_limit, device=self.device)
        finally:
            eval_model.train()

    def _load_pool_upto(self, step: int) -> dict[str, list[dict]]:
        """Replay the W32 proposal pool as of ``step`` (deterministic resume)."""
        candidates: list[tuple[int, Path]] = []
        for path in Path(self.cfg.out_dir).glob("proposals-*.jsonl"):
            try:
                mined_at = int(path.stem.rsplit("-", 1)[1])
            except ValueError:
                continue
            if mined_at <= step:
                candidates.append((mined_at, path))
        pool: dict[str, list[dict]] = {}
        for _, path in sorted(candidates):
            pool.update(load_proposal_pool_file(path))
        return pool

    def _maybe_best(self, result: dict | None) -> None:
        if not result:
            return
        if self.cfg.model == "w32":
            metric = result.get("proposal_top3_center_coverage")
            if metric is None:
                metric = result.get("proposal_top3_whole_box_coverage")
            metric_name = "proposal_top3_center_coverage"
        else:
            metric = result.get("ap50")
            if metric is None:
                metric = result.get("recall")
            metric_name = "ap50"
        if metric is None:
            return
        if self.best_metric is None or metric > self.best_metric:
            self.best_metric = float(metric)
            self.best_step = self.step
            self.save(
                self.cfg.checkpoint_dir() / "best.pt",
                extra={
                    "best_metric": self.best_metric,
                    "best_step": self.best_step,
                    "best_metric_name": metric_name,
                },
            )
            self._log(f"new best {self.cfg.model} ({metric_name}) {metric:.4f} at step {self.step}")

    def _refresh_pool(self, pool, pairs, source, aligner, warp_cache):
        model32 = self._load_w32_if_needed(None)
        if model32 is None:
            model32, _ = load_w32(device=self.device)
            model32.eval()
        pool = mine_proposal_pool(self.cfg, model32, pairs, source, aligner, warp_cache,
                                  limit=self.cfg.mine_pairs, device=self.device, step=self.step)
        path = _write_pool_atomic(Path(self.cfg.out_dir), self.step, pool)
        self._log(f"mined {sum(map(len, pool.values()))} W32 proposals at step {self.step} -> {path.name}")
        return pool

    def _append_metrics(self, run_metrics: dict) -> None:
        path = self.cfg.metrics_path()
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("a") as stream:
            stream.write(json.dumps(run_metrics, allow_nan=False) + "\n")

    def _log(self, message: str) -> None:
        if self.quiet:
            return
        print(f"[{self.cfg.model} rank{self.rank}] {message}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True, choices=["w32", "w48"])
    parser.add_argument("--out", type=Path, default=config.OUT_DIR)
    parser.add_argument("--pairs", type=Path, default=config.PAIRS_MANIFEST)
    parser.add_argument("--trainable", type=Path, default=config.TRAINABLE_ROOT)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--lr", type=float, default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--workers", type=int, default=None)
    parser.add_argument("--eval-limit", type=int, default=None)
    parser.add_argument("--mine-every", type=int, default=None)
    parser.add_argument("--max-steps", type=int, default=None,
                        help="Stop after this global step (pilot/benchmark caps)")
    parser.add_argument("--save-every", type=int, default=None)
    parser.add_argument("--eval-every", type=int, default=None)
    parser.add_argument("--warp-cache", type=Path, default=None)
    parser.add_argument("--batch-pairs", type=int, default=None)
    parser.add_argument("--amp-dtype", choices=["bf16", "fp16"], default=None)
    parser.add_argument("--no-sync-bn", action="store_true")
    parser.add_argument("--prime-pool-only", action="store_true",
                        help="Mine initial proposals-0.jsonl for W48 and exit")
    parser.add_argument("--fresh", action="store_true", help="Ignore an existing latest checkpoint")
    args = parser.parse_args()

    rank, world = 0, 1
    if "LOCAL_RANK" in os.environ:
        rank = int(os.environ["LOCAL_RANK"])
        world = int(os.environ["WORLD_SIZE"])
        if args.device == "cuda" and torch.cuda.is_available():
            torch.cuda.set_device(rank)
            dist.init_process_group(
                backend="nccl",
                init_method="env://",
                device_id=torch.device(f"cuda:{rank}"),
            )
        else:
            dist.init_process_group(
                backend="nccl" if torch.cuda.is_available() else "gloo",
                init_method="env://",
            )
    if args.device == "cuda" and not torch.cuda.is_available():
        device = torch.device("cpu")
    elif args.device == "cuda":
        device = torch.device(f"cuda:{rank}")
    else:
        device = torch.device(args.device)

    cfg = RunConfig(model=args.model, out_dir=str(args.out))
    if args.epochs is not None:
        cfg.epochs = args.epochs
    if args.lr is not None:
        cfg.lr = args.lr
    if args.seed is not None:
        cfg.seed = args.seed
    if args.workers is not None:
        cfg.workers = args.workers
    if args.eval_limit is not None:
        cfg.val_limit = args.eval_limit
    if args.mine_every is not None:
        cfg.mine_every_steps = args.mine_every
    if args.save_every is not None:
        cfg.save_every_steps = args.save_every
    if args.eval_every is not None:
        cfg.eval_every_steps = args.eval_every
    if args.batch_pairs is not None:
        cfg.batch_pairs = args.batch_pairs
    if args.amp_dtype is not None:
        cfg.amp_dtype = args.amp_dtype
    if args.no_sync_bn:
        cfg.sync_bn = False
    cfg.validate()

    pairs = load_pairs(args.pairs, split="train")
    val_pairs: list[dict] = []
    if args.pairs.is_file():
        try:
            val_pairs = load_pairs(args.pairs, split="val")
        except Exception:
            val_pairs = []
    source = FrameSource(args.trainable)
    warp_cache_path = args.warp_cache or (args.out / "warp-cache.jsonl")
    cache_ready = warp_cache_path.is_file() and warp_cache_path.stat().st_size > 0
    warp_cache = WarpCache(warp_cache_path, read_only=cache_ready)
    # When the precomputed cache holds all non-identity warps, keep aligner=None
    # in dataset workers so forked workers never load CamFlow or trigger OpenMP deadlocks.
    aligner = None if len(warp_cache.memory) >= 60_000 else CamFlowAligner(device="cpu", threads=1)

    if args.prime_pool_only:
        if args.model != "w48":
            raise SystemExit("--prime-pool-only is only valid for --model w48")
        w32_dir = Path(cfg.out_dir) / "checkpoints" / "w32"
        ckpt = w32_dir / "best.pt" if (w32_dir / "best.pt").is_file() else w32_dir / "latest.pt"
        model32, _ = load_w32(device=device)
        if ckpt.is_file():
            payload = torch.load(ckpt, map_location="cpu", weights_only=True)
            model32.load_state_dict(payload["model"])
        model32.eval()
        eval_aligner = None if len(warp_cache.memory) >= 60_000 else CamFlowAligner(device=device)
        pool = mine_proposal_pool(
            cfg, model32, pairs, source, eval_aligner, warp_cache,
            limit=cfg.mine_pairs, device=device, step=0,
        )
        out_pool = _write_pool_atomic(Path(cfg.out_dir), 0, pool)
        print(f"primed {sum(map(len, pool.values()))} W32 proposals across {len(pool)} pairs -> {out_pool}")
        return

    box_counts = None
    if args.model == "w48" and config.DATA_MANIFEST.is_file():
        box_counts = load_box_counts(config.DATA_MANIFEST)

    trainer = Run9Trainer(cfg, device=device, world=world, rank=rank)
    if world > 1:
        dist.barrier()

    def _request_stop(signum, frame):  # SIGTERM from the launcher / Ctrl-C
        trainer.request_stop()

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _request_stop)
        except ValueError:  # not the main thread
            pass

    if rank == 0:
        args.out.mkdir(parents=True, exist_ok=True)
        (args.out / f"run-config-{cfg.model}.json").write_text(
            json.dumps({"model": cfg.model, **cfg.snapshot(),
                        "device_plan": config.DEVICE_PLAN}, indent=2) + "\n")
    summary = trainer.train(pairs, source, aligner, warp_cache, val_pairs=val_pairs,
                            box_counts=box_counts, resume=not args.fresh,
                            max_steps=args.max_steps)
    if rank == 0:
        print(json.dumps(summary, indent=2))
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    main()
