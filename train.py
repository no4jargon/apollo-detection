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
from time import perf_counter

import numpy as np
import torch
import torch.distributed as dist
from schedulefree import AdamWScheduleFree
from torch.nn.modules.batchnorm import _BatchNorm
from torch.nn.parallel import DistributedDataParallel
from torch.utils.tensorboard import SummaryWriter

from dataloader import audit_native_crop_split, build_loader, read_split, set_loader_epoch
from models import build_model
from tasks import build_tasks
from utils.experiment import (
    atomic_file, capture_rng, code_revision, load_checkpoint, lock_experiment, read_config,
    read_metrics, restore_rng, save_checkpoint, split_hashes, utc_now, write_config,
    write_json, write_metrics,
)
from utils.make_splits import make_splits, validate_splits
from utils.temporal_feedback import (
    GRAY3_HEATMAP, HEATMAP_WEIGHTS, ground_truth_batch_inputs, heatmap_history_weights, input_mode,
    temporal_batch_inputs,
)

LOGGER = logging.getLogger("apollo")
BEST_METRIC = "bbox/AP50"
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
    parser.add_argument("--splits", type=Path, help="Use an existing directory containing train.txt and val.txt")
    parser.add_argument("--input-channels", type=int, choices=(1, 3, 4),
                        help="Override model.input_channels for a new run (1 for grayscale, 4 for RGB with motion)")
    weights = parser.add_mutually_exclusive_group()
    weights.add_argument("--init-from", type=Path, help="Warm-start with an Apollo checkpoint")
    weights.add_argument(
        "--pretrained", type=Path,
        help="Initialize from a local stock YOLO checkpoint or the configured encoder's safetensors file",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "mps", "cuda"), default="auto")
    parser.add_argument("--stop-after-epoch", type=int, help="Pause cleanly at this completed epoch")
    args = parser.parse_args()
    if args.config and not args.experiment:
        parser.error("--config requires --experiment")
    if args.resume and any((args.experiment, args.datasets, args.dataset_version, args.splits,
                            args.input_channels, args.init_from, args.pretrained, args.metadata_root)):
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
    if args.input_channels is not None:
        config["model"]["input_channels"] = args.input_channels
    data["root"] = str(root)
    data["datasets"] = args.datasets or data["datasets"]
    # Old recipes can still be reused for a new experiment.
    metadata_root = args.metadata_root or data.get("metadata_root")
    if metadata_root:
        data["metadata_root"] = str(Path(metadata_root).resolve(strict=True))
    else:
        data.pop("metadata_root", None)
    data.pop("dataset_version", None)
    for key in ("test_seed", "test_fraction", "test_list"):
        config["split"].pop(key, None)
    for key in ("selection_metric", "selection_mode", "augmentation"):
        training.pop(key, None)
    training.setdefault(
        "singleton_moving_crops",
        input_mode(config["model"]) == "rgb" and not training.get("native_random_crop", False),
    )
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
    if not math.isfinite(training["lr"]) or training["lr"] <= 0:
        raise ValueError("training.lr must be finite and positive")
    if not math.isfinite(training["weight_decay"]) or training["weight_decay"] < 0:
        raise ValueError("training.weight_decay must be finite and nonnegative")


def initialize_artifacts(args, directory, config, root, world_size):
    data = config["data"]
    native_random_crop = config["training"].get("native_random_crop", False)
    if type(native_random_crop) is not bool:
        raise ValueError("training.native_random_crop must be true or false")
    if args.splits:
        lists = validate_splits(
            root, args.splits, metadata_root=data.get("metadata_root"),
            exclude_tiny_box_sequences=config["split"].get("exclude_tiny_box_sequences", 0),
            include_avid_holdout=config["split"].get("include_avid_holdout", False),
        )
        selected = set(data["datasets"])
        used = {Path(path).parts[-3] for paths in lists.values() for path in paths}
        if used - selected:
            raise ValueError(f"Split lists include datasets absent from the recipe: {sorted(used - selected)}")
        for split, paths in lists.items():
            with atomic_file(directory / f"{split}.txt") as output:
                output.write("\n".join(paths) + "\n")
    elif native_random_crop:
        generated = make_splits(root, directory, metadata_root=data.get("metadata_root"), datasets=data["datasets"],
                                **config["split"])
        lists = {split: read_split(root, path, metadata_root=data.get("metadata_root"))
                 for split, path in generated.items()}
    if native_random_crop:
        model = config["model"]
        source_hashes = split_hashes(args.splits or directory)
        training_paths, audit = audit_native_crop_split(
            root, lists["train"], model["class_names"], model["image_size"], data["class_map"],
        )
        with atomic_file(directory / "train.txt") as output:
            output.write("\n".join(training_paths) + "\n")
        audit["validation_retained"] = len(lists["val"])
        audit["source_split_hashes"] = source_hashes
        audit["split_hashes"] = split_hashes(directory)
        write_json(directory / "native_crop_audit.json", audit)
    train_loader = make_loader(
        config, directory, root, "train", world_size=world_size, training=True,
        generate_splits=args.splits is None and not native_random_crop,
    )
    write_config(directory / "config.yml", config)
    return train_loader


def make_loader(config, directory, root, split, *, rank=0, world_size=1, training=False, generate_splits=False):
    recipe = config["training"]
    model = config["model"]
    mode = input_mode(model)
    split_options = None
    if generate_splits:
        split_options = {
            **config["split"], "datasets": config["data"]["datasets"],
        }
    return build_loader(
        root, directory / f"{split}.txt", model["class_names"], model["image_size"],
        batch_size=recipe["batch_size"], workers=recipe["workers"], shuffle=training,
        seed=recipe["seed"], class_map=config["data"]["class_map"],
        rank=rank if world_size > 1 else None, world_size=world_size,
        generate_splits=generate_splits, split_options=split_options, split=split,
        metadata_root=config["data"].get("metadata_root"), input_channels=model.get("input_channels", 3),
        input_mode=mode, ground_truth_history=training and mode == GRAY3_HEATMAP,
        temporal_history_count=len(heatmap_history_weights(model)),
        singleton_moving_crops=training and recipe.get("singleton_moving_crops", False),
        native_random_crop=training and recipe.get("native_random_crop", False),
        native_random_crop_probability=recipe.get("native_random_crop_probability", 1.0),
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


def _batch_inputs(model, batch, device, *, weights=HEATMAP_WEIGHTS):
    if model.input_mode == GRAY3_HEATMAP:
        inputs = temporal_batch_inputs(model, batch, weights=weights)
        batch["images"] = inputs[:, :3]
        return inputs
    batch["images"] = batch["images"].to(device, non_blocking=device.type == "cuda")
    return batch["images"]


def _training_batch_inputs(model, tasks, batch, device, *, weights=HEATMAP_WEIGHTS):
    if model.input_mode != GRAY3_HEATMAP:
        return _batch_inputs(model, batch, device)
    batch["images"] = batch["images"].to(device, non_blocking=device.type == "cuda")
    return ground_truth_batch_inputs(
        batch, heatmap_stride=model.heatmap_stride, diameter_scale=tasks.heatmap_loss.diameter_scale, weights=weights,
    )


def train_epoch(network, tasks, optimizer, scaler, loader, device, precision, world_size, epoch, *, weights=HEATMAP_WEIGHTS):
    network.train()
    optimizer.train()
    model = network.module if isinstance(network, DistributedDataParallel) else network
    sums = {}
    images_seen = 0
    for step, batch in enumerate(loader, start=1):
        optimizer.zero_grad(set_to_none=True)
        inputs = _training_batch_inputs(model, tasks, batch, device, weights=weights)
        count = len(inputs)
        amp = nullcontext()
        if precision != "fp32":
            dtype = torch.bfloat16 if precision == "bf16" else torch.float16
            amp = torch.autocast(device_type="cuda", dtype=dtype)
        with amp:
            total, components = tasks.loss(network(inputs, mode="train"), batch)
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
def evaluate(model, tasks, loader, device, *, weights=HEATMAP_WEIGHTS):
    model.eval()
    metrics = tasks.metrics()
    for batch in loader:
        outputs = model(_batch_inputs(model, batch, device, weights=weights), mode="predict")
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
def calibrate_batchnorm(model, loader, buffers, device, batches, *, weights=HEATMAP_WEIGHTS):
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
            model(_batch_inputs(model, batch, device, weights=weights), mode="predict")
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
    for field in ("world_size", "device_type", "run_id"):
        if checkpoint[field] != manifest[field]:
            raise ValueError(f"Cannot resume with a different {field}")
    if checkpoint["code_revision"] and manifest["code_revision"] != checkpoint["code_revision"]:
        raise ValueError("Resume requires the recorded code revision")
    if checkpoint["config"] != config or checkpoint["split_hashes"] != split_hashes(directory):
        raise ValueError("Experiment config or split lists were edited. Start a new run with --init-from")
    if not root.is_dir():
        raise ValueError(f"Missing dataset root: {root}")


def write_epoch_scalars(writer, row):
    for prefix in ("train", "val"):
        for name, value in row[prefix].items():
            if isinstance(value, (int, float)) and math.isfinite(value):
                writer.add_scalar(f"{prefix}/{name}", value, row["global_step"])
    writer.add_scalar("train/lr", row["lr"], row["global_step"])
    writer.flush()


def run_training(args, directory, config, root, device, rank, world_size, manifest, saved, train_loader):
    recipe = config["training"]
    weights = heatmap_history_weights(config["model"])
    validate_config(recipe, device)
    seed_process(recipe["seed"] + rank)
    model = build_model(config).to(device)
    if not args.resume and args.pretrained:
        model.load_pretrained(args.pretrained)
    if not args.resume and args.init_from:
        warm_start = load_checkpoint(args.init_from)
        model.load_apollo_weights(warm_start["model"], source_settings=warm_start.get("config", {}).get("model"))
        del warm_start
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
            epoch_started = perf_counter()
            set_loader_epoch(train_loader, recipe["seed"] + epoch)
            train_stats = train_epoch(network, tasks, optimizer, scaler, train_loader, device,
                                      recipe["precision"], world_size, epoch, weights=weights)
            train_finished = perf_counter()
            global_step += len(train_loader)
            tasks.advance_epoch()
            optimizer.eval()
            if rank == 0:
                train_bn = batchnorm_buffers(model)
                calibrate_batchnorm(
                    model, calibration_loader, train_bn, device, recipe["bn_calibration_batches"], weights=weights,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                calibration_finished = perf_counter()
                validation = evaluate(model, tasks, val_loader, device, weights=weights)
                validation_finished = perf_counter()
            rng = gather_rng(device, rank, world_size)
            manifest.update(epoch=epoch, global_step=global_step, updated_at=utc_now())
            if rank == 0:
                metric = validation.get(BEST_METRIC)
                if metric is None or not math.isfinite(metric):
                    raise ValueError(f"Validation did not produce a finite {BEST_METRIC}")
                previous = manifest["best_score"]
                better = previous is None or metric > previous
                if better:
                    manifest.update(best_score=metric, best_epoch=epoch)
                group = optimizer.param_groups[0]
                timing = {"train_s": train_finished - epoch_started,
                          "calibration_s": calibration_finished - train_finished,
                          "validation_s": validation_finished - calibration_finished}
                row = {"epoch": epoch, "global_step": global_step, "train": train_stats, "val": validation,
                       "lr": float(group.get("scheduled_lr", group["lr"])), "timing": timing}
                state = checkpoint_state(model, optimizer, tasks, scaler, manifest, config, hashes, rng, train_bn, row)
                checkpoint_started = perf_counter()
                save_checkpoint(checkpoint_path, state)
                if better:
                    save_checkpoint(best_path, {key: state[key] for key in BEST_KEYS})
                del state
                timing["checkpoint_s"] = perf_counter() - checkpoint_started
                timing["total_s"] = perf_counter() - epoch_started
                restore_batchnorm(model, train_bn)
                rows.append(row)
                write_metrics(directory, rows)
                write_epoch_scalars(summary, row)
                write_json(directory / "run.json", manifest)
                LOGGER.info("Epoch %s complete. %s=%.5f, best epoch=%s", epoch, BEST_METRIC,
                            metric, manifest["best_epoch"])
            if world_size > 1:
                dist.barrier()
    return "completed" if manifest["epoch"] == recipe["epochs"] else "interrupted"


def checkpoint_state(model, optimizer, tasks, scaler, manifest, config, hashes, rng, train_bn, row):
    identity = ("epoch", "global_step", "best_score", "best_epoch", "run_id", "dataset_version", "code_revision",
                "world_size", "device_type")
    return {
        **{field: manifest[field] for field in identity},
        "model": model.state_dict(), "config": config, "selection_metric": BEST_METRIC,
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
            if rank == 0 and not args.resume and (directory / "config.yml").exists():
                raise ValueError(f"Experiment already exists: {directory}. Use --resume or a new run ID")
            saved = load_checkpoint(directory / "last_checkpoint.pt") if args.resume else None
            dataset_version = saved["dataset_version"] if saved else args.dataset_version or root.name
            manifest = {
                "status": "running", "run_id": directory.name, "code_revision": code_revision(),
                "dataset_version": dataset_version, "dataset_root": str(root),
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
                train_loader = None
                if rank == 0 and not args.resume:
                    train_loader = initialize_artifacts(args, directory, config, root, world_size)
                if world_size > 1:
                    dist.barrier()
                if train_loader is None:
                    train_loader = make_loader(config, directory, root, "train", rank=rank, world_size=world_size,
                                               training=True)
                manifest["status"] = run_training(args, directory, config, root, device, rank, world_size,
                                                  manifest, saved, train_loader)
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
