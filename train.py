"""Train Apollo models with Schedule-Free AdamW on one device or with torchrun."""

import argparse
from contextlib import nullcontext
from datetime import timedelta
from itertools import islice
import logging
import math
import os
from pathlib import Path
import random
import sys

import numpy as np
import torch
import torch.distributed as dist
from schedulefree import AdamWScheduleFree
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from dataloader import build_loader, set_loader_epoch
from models import build_model
from tasks import build_tasks
from utils.experiment import (
    atomic_file, capture_rng, code_revision, load_checkpoint, lock_experiment, read_config,
    read_metrics, restore_rng, save_checkpoint, split_hashes, utc_now, write_config,
    write_json, write_metrics,
)
from utils.make_splits import make_splits, validate_splits

LOGGER = logging.getLogger("apollo")
BEST_KEYS = (
    "model", "config", "epoch", "global_step", "selection_metric", "best_score", "best_epoch", "run_id",
)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--config", type=Path, help="YAML recipe for a new run")
    mode.add_argument("--resume", type=Path, help="Existing experiment directory")
    parser.add_argument("--experiment", type=Path, help="New experiment directory")
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--metadata-root", type=Path)
    parser.add_argument("--datasets", nargs="+", help="Override the recipe's dataset subset")
    parser.add_argument("--dataset-version", help="Identifier of the persistent dataset copy")
    parser.add_argument("--splits", type=Path, help="Use an existing directory containing the three lists")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--init-from", type=Path, help="Warm-start with an Apollo checkpoint")
    weights.add_argument("--pretrained", type=Path, help="Transfer weights from a trusted stock YOLO checkpoint")
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--stop-after-epoch", type=int, help="Pause cleanly at this completed epoch")
    args = parser.parse_args()
    if args.config and not args.experiment:
        parser.error("--config requires --experiment")
    if args.resume and any((args.experiment, args.datasets, args.dataset_version, args.splits,
                            args.init_from, args.pretrained, args.metadata_root)):
        parser.error("--resume uses the recorded configuration and split lists")
    if args.stop_after_epoch is not None and args.stop_after_epoch < 1:
        parser.error("--stop-after-epoch must be positive")
    return args


def setup_device(requested):
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    if requested == "auto":
        if torch.cuda.is_available():
            requested = "cuda"
        elif world_size == 1 and torch.backends.mps.is_available():
            requested = "mps"
        else:
            requested = "cpu"
    if requested == "cuda":
        if local_rank >= torch.cuda.device_count():
            raise ValueError(f"CUDA rank {local_rank} is not among the visible devices")
        torch.cuda.set_device(local_rank)
        device = torch.device("cuda", local_rank)
    else:
        device = torch.device(requested)
        if requested == "cpu":
            torch.set_num_threads(min(4, torch.get_num_threads()))
        if requested == "mps" and (world_size != 1 or not torch.backends.mps.is_available()):
            raise ValueError("MPS requires one process on a Mac with MPS support")
    if world_size > 1:
        backend = "nccl" if device.type == "cuda" else "gloo"
        dist.init_process_group(backend, timeout=timedelta(hours=1))
    return device, rank, world_size


def resolve_config(args, directory):
    config = read_config(directory / "config.yml" if args.resume else args.config)
    data, training = config["data"], config["training"]
    root = (args.data_root or Path(data["root"])).resolve(strict=True)
    if args.resume:
        return config, root
    data["root"] = str(root)
    if args.metadata_root:
        metadata = args.metadata_root
    elif args.data_root:
        metadata = root.parent / "data031226_metadata"
    else:
        metadata = Path(data["metadata_root"])
    data["metadata_root"] = str(metadata.resolve())
    data["datasets"] = args.datasets or data["datasets"]
    data["dataset_version"] = args.dataset_version or data["dataset_version"]
    training["init_from"] = str(args.init_from.resolve(strict=True)) if args.init_from else None
    training["pretrained"] = str(args.pretrained.resolve(strict=True)) if args.pretrained else None
    return config, root


def validate_config(training, device):
    for key in ("epochs", "batch_size"):
        if not isinstance(training[key], int) or training[key] < 1:
            raise ValueError(f"training.{key} must be a positive integer")
    for key in ("seed", "workers", "warmup_steps", "bn_calibration_batches"):
        if not isinstance(training[key], int) or training[key] < 0:
            raise ValueError(f"training.{key} must be a nonnegative integer")
    if training["precision"] not in ("fp32", "bf16", "fp16"):
        raise ValueError("training.precision must be fp32, bf16, or fp16")
    if training["precision"] != "fp32" and device.type != "cuda":
        raise ValueError("Mixed precision is supported on CUDA. Use fp32 on CPU or MPS")
    if training["precision"] == "bf16" and not torch.cuda.is_bf16_supported():
        raise ValueError("The visible CUDA device does not support bfloat16")
    if training["selection_mode"] not in ("min", "max"):
        raise ValueError("training.selection_mode must be min or max")
    if not math.isfinite(training["lr"]) or training["lr"] <= 0:
        raise ValueError("training.lr must be finite and positive")
    if not math.isfinite(training["weight_decay"]) or training["weight_decay"] < 0:
        raise ValueError("training.weight_decay must be finite and nonnegative")


def initialize_artifacts(args, directory, config, root):
    data = config["data"]
    metadata = Path(data["metadata_root"])
    if args.splits:
        lists = validate_splits(
            root, args.splits, metadata_root=metadata,
            exclude_tiny_box_sequences=config["split"].get("exclude_tiny_box_sequences", False),
        )
        selected = set(data["datasets"])
        used = {path.split("/", 2)[1] for paths in lists.values() for path in paths}
        if used - selected:
            raise ValueError(f"Split lists include datasets absent from the recipe: {sorted(used - selected)}")
        for split, paths in lists.items():
            with atomic_file(directory / f"{split}.txt") as output:
                output.write("\n".join(paths) + "\n")
    else:
        make_splits(root, directory, metadata_root=metadata, datasets=data["datasets"], **config["split"])
    write_config(directory / "config.yml", config)


def make_loader(config, directory, root, split, *, rank=0, world_size=1, training=False):
    recipe = config["training"]
    return build_loader(
        root, directory / f"{split}.txt", config["model"]["class_names"], config["model"]["image_size"],
        batch_size=recipe["batch_size"], workers=recipe["workers"], shuffle=training,
        seed=recipe["seed"], class_map=config["data"]["class_map"],
        augmentation=recipe.get("augmentation") if training else None,
        rank=rank if world_size > 1 else None, world_size=world_size,
    )


def setup_logging(directory, rank):
    if rank != 0:
        return
    LOGGER.setLevel(logging.INFO)
    formatter = logging.Formatter("%(asctime)s %(levelname)s %(message)s")
    for handler in (logging.StreamHandler(), logging.FileHandler(directory / "train.log", encoding="utf-8")):
        handler.setFormatter(formatter)
        LOGGER.addHandler(handler)


def seed_process(seed):
    random.seed(seed)
    np.random.seed(seed % (2**32))
    torch.manual_seed(seed)


def train_epoch(network, tasks, optimizer, scaler, loader, device, precision, world_size, epoch):
    network.train()
    optimizer.train()
    sums = {}
    images_seen = 0
    for step, batch in enumerate(loader, start=1):
        batch["images"] = batch["images"].to(device, non_blocking=device.type == "cuda")
        count = len(batch["images"])
        optimizer.zero_grad(set_to_none=True)
        amp = nullcontext()
        if precision != "fp32":
            dtype = torch.bfloat16 if precision == "bf16" else torch.float16
            amp = torch.autocast(device_type="cuda", dtype=dtype)
        with amp:
            total, components = tasks.loss(network(batch["images"], mode="train"), batch)
        invalid = (~torch.isfinite(total.detach())).to(torch.int32)
        if world_size > 1:
            dist.all_reduce(invalid, op=dist.ReduceOp.MAX)
        if invalid.item():
            raise FloatingPointError(f"Nonfinite loss at epoch {epoch}, batch {step}")
        scaler.scale(total).backward()
        scaler.step(optimizer)
        scaler.update()
        images_seen += count
        for key, value in {"total": total.detach(), **components}.items():
            value = torch.as_tensor(value, device=device).detach().float() * count
            sums[key] = sums[key] + value if key in sums else value
        if step == 1 or step % 25 == 0:
            LOGGER.info("Epoch %s batch %s/%s loss=%.5f", epoch, step, len(loader), total.item())
    if not images_seen:
        raise ValueError("Training loader contains no batches")
    names = sorted(sums)
    values = torch.stack([*map(sums.__getitem__, names), torch.tensor(images_seen, device=device)])
    if world_size > 1:
        dist.all_reduce(values)
    averages = (values[:-1] / values[-1]).tolist()
    return dict(zip(names, averages, strict=True))


@torch.no_grad()
def evaluate(model, tasks, loader, device):
    model.eval()
    metrics = tasks.metrics()
    for batch in loader:
        batch["images"] = batch["images"].to(device, non_blocking=device.type == "cuda")
        outputs = model(batch["images"], mode="predict")
        metrics.update(outputs, batch)
    return metrics.compute()


def batchnorm_buffers(model):
    result = {}
    for name, module in model.named_modules():
        if isinstance(module, _BatchNorm) and module.track_running_stats:
            result[name] = {field: getattr(module, field).detach().clone()
                            for field in ("running_mean", "running_var", "num_batches_tracked")}
    return result


@torch.no_grad()
def restore_batchnorm(model, buffers):
    modules = dict(model.named_modules())
    for name, entries in buffers.items():
        for field, value in entries.items():
            getattr(modules[name], field).copy_(value)


@torch.no_grad()
def calibrate_batchnorm(model, loader, buffers, device, batches):
    if not buffers or not batches:
        return
    model.eval()
    modules = dict(model.named_modules())
    calibrating = [modules[name] for name in buffers]
    momentum = [module.momentum for module in calibrating]
    try:
        for module in calibrating:
            module.reset_running_stats()
            module.momentum = None
            module.train()
        for batch in islice(loader, batches):
            model(batch["images"].to(device), mode="predict")
    finally:
        for module, value in zip(calibrating, momentum, strict=True):
            module.momentum = value
        model.eval()


def gather_rng(device, rank, world_size):
    state = capture_rng(device)
    if world_size == 1:
        return [state]
    states = [None] * world_size if rank == 0 else None
    dist.gather_object(state, states, dst=0)
    return states


def describe_accelerators(device, world_size):
    if device.type == "cuda":
        return [torch.cuda.get_device_name(index) for index in range(world_size)]
    return [device.type] * world_size


def validate_restart(checkpoint, manifest, root, config, directory):
    for field in ("world_size", "device_type", "dataset_version", "run_id"):
        if checkpoint[field] != manifest[field]:
            raise ValueError(f"Cannot resume with a different {field}")
    if checkpoint["config"] != config or checkpoint["split_hashes"] != split_hashes(directory):
        raise ValueError("Experiment config or split lists were edited. Start a new run with --init-from")
    if checkpoint["code_revision"] and manifest["code_revision"] != checkpoint["code_revision"]:
        raise ValueError("Resume requires the recorded code revision")
    if not root.is_dir():
        raise ValueError(f"Missing dataset root: {root}")


def write_epoch_scalars(writer, row):
    for prefix in ("train", "val"):
        for name, value in row[prefix].items():
            if isinstance(value, (int, float)) and math.isfinite(value):
                writer.add_scalar(f"{prefix}/{name}", value, row["global_step"])
    writer.add_scalar("train/lr", row["lr"], row["global_step"])
    writer.flush()


def run_training(args, directory, config, root, device, rank, world_size, manifest, saved):
    recipe = config["training"]
    validate_config(recipe, device)
    seed_process(recipe["seed"] + rank)
    model = build_model(config).to(device)
    if not args.resume and args.pretrained:
        model.load_pretrained(args.pretrained)
    if not args.resume and args.init_from:
        model.load_state_dict(load_checkpoint(args.init_from)["model"], strict=True)
    tasks = build_tasks(config, model)
    optimizer = AdamWScheduleFree(
        model.parameters(), lr=recipe["lr"], weight_decay=recipe["weight_decay"],
        warmup_steps=recipe["warmup_steps"], foreach=device.type == "cuda",
    )
    scaler = torch.amp.GradScaler("cuda", enabled=recipe["precision"] == "fp16")
    checkpoint_path = directory / "last_checkpoint.pt"
    best_path = directory / "best_checkpoint.pt"
    if saved:
        model.load_state_dict(saved["model"])
        restore_batchnorm(model, saved["training_bn"])
        optimizer.load_state_dict(saved["optimizer"])
        tasks.load_state_dict(saved["tasks"])
        scaler.load_state_dict(saved["scaler"])
    network = model
    if world_size > 1:
        network = DistributedDataParallel(model, device_ids=[device.index] if device.type == "cuda" else None)
    if saved:
        restore_rng(saved["rng"][rank], device)
    hashes = split_hashes(directory)
    rows = read_metrics(directory, manifest["epoch"]) if rank == 0 else []
    if rank == 0 and saved and saved.get("metrics") and (not rows or rows[-1]["epoch"] < saved["epoch"]):
        rows.append(saved["metrics"])
    if rank == 0 and saved and saved["epoch"] == saved["best_epoch"]:
        if not best_path.exists() or load_checkpoint(best_path)["epoch"] != saved["best_epoch"]:
            save_checkpoint(best_path, {key: saved[key] for key in BEST_KEYS})
    if rank == 0:
        write_metrics(directory, rows)
    writer = (
        SummaryWriter(directory / "tensorboard", purge_step=manifest["global_step"] if saved else None)
        if rank == 0 else nullcontext()
    )
    with writer as summary:
        if rank == 0 and rows and saved:
            # The checkpoint is authoritative if a process stopped before flushing the scalar events.
            write_epoch_scalars(summary, rows[-1])
        start_epoch, global_step = manifest["epoch"], manifest["global_step"]
        latest = min(recipe["epochs"], args.stop_after_epoch or recipe["epochs"])
        train_loader = make_loader(config, directory, root, "train", rank=rank, world_size=world_size,
                                   training=True)
        val_loader = make_loader(config, directory, root, "val") if rank == 0 else None
        calibration_loader = make_loader(config, directory, root, "train") if rank == 0 else None
        if saved is None:
            rng = gather_rng(device, rank, world_size)
            if rank == 0:
                optimizer.eval()
                state = checkpoint_state(model, optimizer, tasks, scaler, manifest, config, hashes, rng,
                                         batchnorm_buffers(model), None)
                save_checkpoint(checkpoint_path, state)
                write_json(directory / "run.json", manifest)
                del state
            if world_size > 1:
                dist.barrier()
        for epoch in range(start_epoch + 1, latest + 1):
            set_loader_epoch(train_loader, recipe["seed"] + epoch)
            train_stats = train_epoch(network, tasks, optimizer, scaler, train_loader, device,
                                      recipe["precision"], world_size, epoch)
            global_step += len(train_loader)
            tasks.advance_epoch()
            optimizer.eval()
            if rank == 0:
                train_bn = batchnorm_buffers(model)
                calibrate_batchnorm(model, calibration_loader, train_bn, device, recipe["bn_calibration_batches"])
                validation = evaluate(model, tasks, val_loader, device)
            rng = gather_rng(device, rank, world_size)
            manifest.update(epoch=epoch, global_step=global_step, updated_at=utc_now())
            if rank == 0:
                metric = validation.get(recipe["selection_metric"])
                if metric is None or not math.isfinite(metric):
                    raise ValueError(f"Validation did not produce a finite {recipe['selection_metric']}")
                previous = manifest["best_score"]
                better = previous is None or (metric > previous if recipe["selection_mode"] == "max"
                                               else metric < previous)
                if better:
                    manifest.update(best_score=metric, best_epoch=epoch)
                group = optimizer.param_groups[0]
                row = {"epoch": epoch, "global_step": global_step, "train": train_stats, "val": validation,
                       "lr": float(group.get("scheduled_lr", group["lr"]))}
                state = checkpoint_state(model, optimizer, tasks, scaler, manifest, config, hashes, rng, train_bn, row)
                save_checkpoint(checkpoint_path, state)
                if better:
                    save_checkpoint(best_path, {key: state[key] for key in BEST_KEYS})
                del state
                restore_batchnorm(model, train_bn)
                rows.append(row)
                write_metrics(directory, rows)
                write_epoch_scalars(summary, row)
                write_json(directory / "run.json", manifest)
                LOGGER.info("Epoch %s complete. %s=%.5f, best epoch=%s", epoch, recipe["selection_metric"],
                            metric, manifest["best_epoch"])
            if world_size > 1:
                dist.barrier()
    return "completed" if manifest["epoch"] == recipe["epochs"] else "interrupted"


def checkpoint_state(model, optimizer, tasks, scaler, manifest, config, hashes, rng, train_bn, row):
    identity = ("epoch", "global_step", "best_score", "best_epoch", "run_id", "dataset_version", "code_revision",
                "world_size", "device_type")
    return {
        **{field: manifest[field] for field in identity},
        "model": model.state_dict(), "config": config, "selection_metric": config["training"]["selection_metric"],
        "optimizer": optimizer.state_dict(), "tasks": tasks.state_dict(), "scaler": scaler.state_dict(),
        "training_bn": train_bn, "rng": rng, "split_hashes": hashes, "metrics": row,
    }


def main():
    args = parse_args()
    device, rank, world_size = setup_device(args.device)
    directory = (args.resume or args.experiment).resolve()
    try:
        if rank == 0:
            if args.resume and not directory.is_dir():
                raise ValueError(f"Experiment directory does not exist: {directory}")
            directory.mkdir(parents=True, exist_ok=True)
        lock = lock_experiment(directory) if rank == 0 else nullcontext()
        with lock:
            config, root = resolve_config(args, directory)
            if not args.resume and (directory / "config.yml").exists():
                raise ValueError(f"Experiment already exists: {directory}. Use --resume or a new run ID")
            saved = load_checkpoint(directory / "last_checkpoint.pt") if args.resume else None
            manifest = {
                "status": "running", "run_id": directory.name, "code_revision": code_revision(),
                "dataset_version": config["data"]["dataset_version"], "dataset_root": str(root),
                "datasets": config["data"]["datasets"], "device_type": device.type,
                "accelerators": describe_accelerators(device, world_size), "world_size": world_size,
                "batch_size_per_process": config["training"]["batch_size"], "updated_at": utc_now(),
            }
            if saved:
                validate_restart(saved, manifest, root, config, directory)
            current = saved or {}
            manifest.update(epoch=current.get("epoch", 0), global_step=current.get("global_step", 0),
                            best_epoch=current.get("best_epoch"), best_score=current.get("best_score"))
            if rank == 0:
                setup_logging(directory, rank)
                LOGGER.info("Run %s on %s with %s process(es)", directory.name, device, world_size)
                write_json(directory / "run.json", manifest)
            try:
                if rank == 0 and not args.resume:
                    initialize_artifacts(args, directory, config, root)
                if world_size > 1:
                    dist.barrier()
                manifest["status"] = run_training(args, directory, config, root, device, rank, world_size,
                                                  manifest, saved)
            except BaseException as error:
                manifest["status"] = "interrupted" if isinstance(error, KeyboardInterrupt) else "failed"
                manifest["error"] = str(error)
                raise
            finally:
                if rank == 0:
                    manifest["updated_at"] = utc_now()
                    write_json(directory / "run.json", manifest)
                    LOGGER.info("Run %s: %s", directory.name, manifest["status"])
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    try:
        main()
    except (FileNotFoundError, ValueError) as error:
        sys.exit(str(error))
