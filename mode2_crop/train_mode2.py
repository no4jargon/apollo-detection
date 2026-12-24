"""Resumable Mode-2 336x336 grayscale ConvNeXt-Tiny + YOLOX trainer."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import shutil
import signal
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.nn.modules.batchnorm import _BatchNorm
from torch.utils.data import DataLoader

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mode2_crop.dataset import (
    CANVAS_H,
    CANVAS_W,
    CONTENT,
    PAD,
    SIDE,
    Mode2CropTrainDataset,
    Mode2CropValDataset,
    collate_mode2_batch,
    load_frame_records,
    load_w32_proposal_entries,
)
from mode2_crop.export_mode2_onnx import export_from_checkpoint
from mode2_crop.loss import Mode2YOLOXLoss
from models import build_model
from models.convnext_yolox import postprocess_candidates

DINO_URL = "https://huggingface.co/timm/convnext_tiny.dinov3_lvd1689m/resolve/main/model.safetensors"
DINO_SHA256 = "a7637753a2e85d709d1a5474e13382d39e7bc581a35868b477585c970f36847f"

MODEL_CONFIG = {
    "model": {
        "architecture": "convnext_yolox",
        "encoder": "convnext_tiny.dinov3_lvd1689m",
        "feature_strides": [4, 8, 16],
        "image_size": [SIDE, SIDE],
        "input_channels": 1,
        "input_mode": "grayscale",
        "class_names": ["bird", "nonbird"],
    }
}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def ensure_dinov3_weights(path: Path) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    if path.is_file() and sha256_file(path) == DINO_SHA256:
        return path
    tmp = path.with_suffix(".tmp")
    print(f"[weights] downloading DINOv3 ConvNeXt-Tiny safetensors -> {path}", flush=True)
    urllib.request.urlretrieve(DINO_URL, tmp)
    digest = sha256_file(tmp)
    if digest != DINO_SHA256:
        tmp.unlink(missing_ok=True)
        raise ValueError(f"DINOv3 SHA-256 mismatch: {digest} != {DINO_SHA256}")
    os.replace(tmp, path)
    return path


def atomic_save_torch(payload: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def mirror_to_backup(src_files: list[Path], backup_dir: Path | None) -> None:
    if backup_dir is None:
        return
    backup_dir.mkdir(parents=True, exist_ok=True)
    for src in src_files:
        if not src.is_file():
            continue
        dst = backup_dir / src.name
        tmp = dst.with_suffix(dst.suffix + ".tmp")
        shutil.copy2(src, tmp)
        os.replace(tmp, dst)


def box_iou_np(a: np.ndarray, b: np.ndarray) -> float:
    x0 = max(float(a[0]), float(b[0]))
    y0 = max(float(a[1]), float(b[1]))
    x1 = min(float(a[2]), float(b[2]))
    y1 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x1 - x0) * max(0.0, y1 - y0)
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(1e-8, area_a + area_b - inter)


def compute_ap50_101(records: list[tuple[float, bool]], total_gt: int) -> float | None:
    if total_gt <= 0:
        return None
    if not records:
        return 0.0
    ordered = sorted(records, key=lambda item: -item[0])
    tp = np.asarray([item[1] for item in ordered], dtype=bool)
    cum_tp = np.cumsum(tp)
    cum_fp = np.cumsum(~tp)
    prec = cum_tp / np.maximum(cum_tp + cum_fp, 1)
    rec = cum_tp / float(total_gt)
    ap = 0.0
    for r in np.linspace(0.0, 1.0, 101):
        hits = np.where(rec >= r)[0]
        ap += (float(prec[hits].max()) if len(hits) else 0.0) / 101.0
    return float(ap)


def calibrate_bn(model, loader: DataLoader, device: torch.device, batches: int = 32) -> None:
    if batches <= 0:
        return
    bns = [m for m in model.modules() if isinstance(m, _BatchNorm)]
    if not bns:
        return
    prev_modes = [m.training for m in bns]
    model.eval()
    for m in bns:
        m.train()
    with torch.no_grad():
        for i, batch in enumerate(loader):
            if i >= batches:
                break
            images = batch["images"].to(device, non_blocking=True)
            model.raw_outputs(images)
    for m, was_training in zip(bns, prev_modes):
        m.train(was_training)


@torch.inference_mode()
def evaluate_mode2_val(
    model,
    val_loader: DataLoader,
    device: torch.device,
    *,
    amp: bool = True,
) -> dict:
    model.eval()
    all_dets: list[tuple[float, bool]] = []
    subset_dets: dict[str, list[tuple[float, bool]]] = {
        "native_324": [],
        "looming_multiscale": [],
        "sky": [],
        "busy": [],
        "tiny_lt_16px": [],
    }
    subset_gt: dict[str, int] = {k: 0 for k in subset_dets}
    total_gt = 0
    tp_50 = fp_50 = 0
    tp_20 = fp_20 = 0
    empty_crops = 0
    empty_fp_50 = 0
    empty_fp_20 = 0
    swaps_20 = 0
    err_x_pct: list[float] = []
    err_y_pct: list[float] = []

    for batch in val_loader:
        images = batch["images"].to(device, non_blocking=True)
        packed = batch["packed"]
        counts = batch["counts"]
        meta = batch["meta"]
        if device.type == "cuda" and amp:
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                cands, _ = model.export_candidates(images)
        else:
            cands, _ = model.export_candidates(images)
        preds = postprocess_candidates(cands.float(), score_floor=0.05).cpu().numpy()

        gt_bboxes = packed["bboxes"].numpy() * SIDE
        gt_cls = packed["cls"].flatten().numpy()
        offset = 0
        for i, count in enumerate(counts):
            m = meta[i]
            kind = m["kind"]
            seq_bg = m["seq_bg"]
            src_scale = float(m["source_scale"])
            scale_to_src = (1.0 / src_scale) if src_scale > 0 else 1.0

            gts = []
            for j in range(offset, offset + count):
                cx, cy, w, h = gt_bboxes[j]
                gts.append(
                    {
                        "xyxy": np.array([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dtype=np.float32),
                        "cls": int(gt_cls[j]),
                        "src_dim": max(w, h) * scale_to_src,
                    }
                )
            offset += count

            total_gt += len(gts)
            if kind in ("native_324", "looming_multiscale"):
                subset_gt[kind] += len(gts)
            if seq_bg in ("sky", "busy"):
                subset_gt[seq_bg] += len(gts)
            for g in gts:
                if g["src_dim"] < 16.0:
                    subset_gt["tiny_lt_16px"] += 1

            raw_rows = [r for r in preds[i] if r[4] >= 0.05 and r[2] > r[0] and r[3] > r[1]]
            raw_rows.sort(key=lambda r: -float(r[4]))

            if len(gts) == 0:
                empty_crops += 1
                if any(r[4] >= 0.50 for r in raw_rows):
                    empty_fp_50 += 1
                if any(r[4] >= 0.20 for r in raw_rows):
                    empty_fp_20 += 1

            # Class-aware matching for AP50 + @0.50 + @0.20
            used_gt = set()
            for r in raw_rows:
                score = float(r[4])
                cls_id = int(round(float(r[5])))
                pbox = np.array(r[:4], dtype=np.float32)
                best_idx = None
                best_iou = 0.0
                for gi, g in enumerate(gts):
                    if gi in used_gt or g["cls"] != cls_id:
                        continue
                    v = box_iou_np(pbox, g["xyxy"])
                    if v >= 0.50 and v > best_iou:
                        best_iou = v
                        best_idx = gi
                matched = best_idx is not None
                if matched:
                    used_gt.add(best_idx)
                    if score >= 0.50:
                        tp_50 += 1
                    if score >= 0.20:
                        tp_20 += 1
                        g = gts[best_idx]
                        pcx = 0.5 * (pbox[0] + pbox[2])
                        pcy = 0.5 * (pbox[1] + pbox[3])
                        gcx = 0.5 * (g["xyxy"][0] + g["xyxy"][2])
                        gcy = 0.5 * (g["xyxy"][1] + g["xyxy"][3])
                        err_x_pct.append(abs(pcx - gcx) * scale_to_src / CANVAS_W * 100.0)
                        err_y_pct.append(abs(pcy - gcy) * scale_to_src / CANVAS_H * 100.0)
                else:
                    if score >= 0.50:
                        fp_50 += 1
                    if score >= 0.20:
                        fp_20 += 1
                        # Check class swap at >= 0.20
                        for gi, g in enumerate(gts):
                            if g["cls"] != cls_id and box_iou_np(pbox, g["xyxy"]) >= 0.50:
                                swaps_20 += 1
                                break

                all_dets.append((score, matched))
                if kind in ("native_324", "looming_multiscale"):
                    subset_dets[kind].append((score, matched))
                if seq_bg in ("sky", "busy"):
                    subset_dets[seq_bg].append((score, matched))
                if matched and gts[best_idx]["src_dim"] < 16.0:
                    subset_dets["tiny_lt_16px"].append((score, True))
                elif not matched and max(pbox[2] - pbox[0], pbox[3] - pbox[1]) * scale_to_src < 16.0:
                    subset_dets["tiny_lt_16px"].append((score, False))

    return {
        "bbox/AP50": compute_ap50_101(all_dets, total_gt),
        "ap50_native_324": compute_ap50_101(subset_dets["native_324"], subset_gt["native_324"]),
        "ap50_looming": compute_ap50_101(subset_dets["looming_multiscale"], subset_gt["looming_multiscale"]),
        "ap50_sky": compute_ap50_101(subset_dets["sky"], subset_gt["sky"]),
        "ap50_busy": compute_ap50_101(subset_dets["busy"], subset_gt["busy"]),
        "ap50_tiny_lt_0.83pct_16px": compute_ap50_101(subset_dets["tiny_lt_16px"], subset_gt["tiny_lt_16px"]),
        "recall_at_0.50": (tp_50 / total_gt) if total_gt else None,
        "recall_at_0.20": (tp_20 / total_gt) if total_gt else None,
        "precision_at_0.50": (tp_50 / (tp_50 + fp_50)) if (tp_50 + fp_50) else None,
        "precision_at_0.20": (tp_20 / (tp_20 + fp_20)) if (tp_20 + fp_20) else None,
        "empty_crop_fp_rate_at_0.50": (empty_fp_50 / empty_crops) if empty_crops else None,
        "empty_crop_fp_rate_at_0.20": (empty_fp_20 / empty_crops) if empty_crops else None,
        "bird_nonbird_swaps_at_0.20": swaps_20,
        "median_center_err_x_pct_horizW": float(np.median(err_x_pct)) if err_x_pct else None,
        "median_center_err_y_pct_vertH": float(np.median(err_y_pct)) if err_y_pct else None,
        "total_gt": total_gt,
        "empty_crops": empty_crops,
    }


def make_scheduler(optimizer, total_steps: int, warmup_steps: int, min_lr_ratio: float = 0.01):
    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(1, warmup_steps))
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        cosine = 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, progress))))
        return min_lr_ratio + (1.0 - min_lr_ratio) * cosine

    return torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)


def train_run(args) -> dict:
    device = torch.device(args.device if args.device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
    amp = bool(device.type == "cuda" and not args.no_amp)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    random.seed(args.seed)

    exp_dir: Path = args.out
    exp_dir.mkdir(parents=True, exist_ok=True)
    backup_dir: Path | None = args.backup_dir

    train_records = load_frame_records(
        args.trainable,
        args.pairs,
        split="train",
        backgrounds_manifest=args.backgrounds,
        frames_manifest=args.manifest,
    )
    val_records = load_frame_records(
        args.trainable,
        args.pairs,
        split="val",
        backgrounds_manifest=args.backgrounds,
        frames_manifest=args.manifest,
    )
    train_keys = {(r["dataset"], r["sequence"], r["frame"]) for r in train_records}
    proposals = load_w32_proposal_entries(args.proposals, train_keys)
    print(
        f"[data] train_frames={len(train_records)} val_frames={len(val_records)} "
        f"w32_proposals={len(proposals)}",
        flush=True,
    )

    train_ds = Mode2CropTrainDataset(
        train_records, proposals=proposals, epoch_samples=args.epoch_samples, seed=args.seed
    )
    val_ds = Mode2CropValDataset(
        val_records, n_native=args.val_native, n_looming=args.val_looming, n_bg=args.val_bg, seed=args.seed
    )
    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.workers,
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_mode2_batch,
        drop_last=False,
        persistent_workers=(args.workers > 0),
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=min(args.workers, 8),
        pin_memory=(device.type == "cuda"),
        collate_fn=collate_mode2_batch,
        drop_last=False,
    )

    model = build_model(MODEL_CONFIG).to(device)
    for p in model.heatmap_head.parameters():
        p.requires_grad_(False)
    if not args.skip_pretrained and not (exp_dir / "latest.pt").is_file():
        weights = ensure_dinov3_weights(args.pretrained_path)
        model.load_pretrained(weights)

    trainable_params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trainable_params, lr=args.lr, weight_decay=args.weight_decay)
    steps_per_epoch = len(train_loader)
    total_steps = args.epochs * steps_per_epoch
    scheduler = make_scheduler(optimizer, total_steps, args.warmup_steps)
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    criterion = Mode2YOLOXLoss(model, nwd_constant=12.0)

    start_epoch = 1
    global_step = 0
    best_score = -1.0
    best_epoch = 0
    run_id = args.run_id

    latest_path = exp_dir / "latest.pt"
    if not args.fresh and latest_path.is_file():
        ckpt = torch.load(latest_path, map_location="cpu", weights_only=True)
        model.load_state_dict(ckpt["model"], strict=True)
        optimizer.load_state_dict(ckpt["optimizer"])
        scheduler.load_state_dict(ckpt["scheduler"])
        if "scaler" in ckpt and amp:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"]) + 1
        global_step = int(ckpt["global_step"])
        best_score = float(ckpt.get("best_score", -1.0))
        best_epoch = int(ckpt.get("best_epoch", 0))
        run_id = str(ckpt.get("run_id", run_id))
        print(f"[resume] restored epoch {start_epoch - 1} global_step={global_step} best={best_score:.4f}", flush=True)

    stop_requested = False

    def _handle_signal(signum, _frame):
        nonlocal stop_requested
        stop_requested = True
        print(f"[signal] received {signum}, saving at next boundary", flush=True)

    for sig in (signal.SIGTERM, signal.SIGINT):
        try:
            signal.signal(sig, _handle_signal)
        except ValueError:
            pass

    metrics_path = exp_dir / "metrics.jsonl"
    last_val: dict = {}

    for epoch in range(start_epoch, args.epochs + 1):
        if stop_requested:
            break
        train_ds.set_epoch(epoch)
        model.train()
        for p in model.heatmap_head.parameters():
            p.requires_grad_(False)
        t0 = time.monotonic()
        loss_sum = 0.0
        parts_sum = {"box": 0.0, "objectness": 0.0, "cls": 0.0}
        steps_in_ep = 0

        for step_idx, batch in enumerate(train_loader, start=1):
            if stop_requested:
                break
            images = batch["images"].to(device, non_blocking=True)
            packed = {k: v.to(device, non_blocking=True) for k, v in batch["packed"].items()}
            ann_mask = torch.ones((images.shape[0],), dtype=torch.float32, device=device)

            optimizer.zero_grad(set_to_none=True)
            if amp:
                with torch.autocast(device_type="cuda", dtype=torch.float16):
                    out = model(images)
                    loss, parts = criterion(out["bounding_box_class"], packed, ann_mask, batch["counts"])
            else:
                out = model(images)
                loss, parts = criterion(out["bounding_box_class"], packed, ann_mask, batch["counts"])

            if not torch.isfinite(loss):
                raise FloatingPointError(f"Nonfinite loss at epoch {epoch} step {global_step}")

            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(trainable_params, 10.0)
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()

            global_step += 1
            steps_in_ep += 1
            loss_sum += float(loss.detach())
            for k in parts_sum:
                parts_sum[k] += float(parts[k])

            if step_idx % args.log_every == 0 or step_idx == steps_per_epoch:
                dt = max(1e-3, time.monotonic() - t0)
                print(
                    f"[ep {epoch}/{args.epochs} step {step_idx}/{steps_per_epoch}] "
                    f"loss={loss_sum/steps_in_ep:.4f} lr={optimizer.param_groups[0]['lr']:.2e} "
                    f"rate={steps_in_ep * args.batch_size / dt:.1f} crops/s",
                    flush=True,
                )
            if args.max_steps and global_step >= args.max_steps:
                break

        if stop_requested:
            atomic_save_torch(
                {
                    "model": model.state_dict(),
                    "optimizer": optimizer.state_dict(),
                    "scheduler": scheduler.state_dict(),
                    "scaler": scaler.state_dict(),
                    "epoch": epoch - 1,
                    "global_step": global_step,
                    "config": MODEL_CONFIG,
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "run_id": run_id,
                },
                latest_path,
            )
            mirror_to_backup([latest_path, metrics_path], backup_dir)
            break

        calibrate_bn(model, train_loader, device, batches=args.bn_batches)
        val_metrics = evaluate_mode2_val(model, val_loader, device, amp=amp)
        last_val = val_metrics
        ap50 = float(val_metrics["bbox/AP50"] or 0.0)

        if ap50 > best_score:
            best_score = ap50
            best_epoch = epoch
            atomic_save_torch(
                {
                    "model": model.state_dict(),
                    "config": MODEL_CONFIG,
                    "epoch": epoch,
                    "global_step": global_step,
                    "selection_metric": "bbox/AP50",
                    "best_score": best_score,
                    "best_epoch": best_epoch,
                    "run_id": run_id,
                },
                exp_dir / "best_checkpoint.pt",
            )

        atomic_save_torch(
            {
                "model": model.state_dict(),
                "config": MODEL_CONFIG,
                "epoch": epoch,
                "global_step": global_step,
                "selection_metric": "bbox/AP50",
                "best_score": best_score,
                "best_epoch": best_epoch,
                "run_id": run_id,
            },
            exp_dir / "last_checkpoint.pt",
        )
        atomic_save_torch(
            {
                "model": model.state_dict(),
                "optimizer": optimizer.state_dict(),
                "scheduler": scheduler.state_dict(),
                "scaler": scaler.state_dict(),
                "epoch": epoch,
                "global_step": global_step,
                "config": MODEL_CONFIG,
                "best_score": best_score,
                "best_epoch": best_epoch,
                "run_id": run_id,
            },
            latest_path,
        )

        row = {
            "epoch": epoch,
            "global_step": global_step,
            "train_loss": loss_sum / max(1, steps_in_ep),
            "train_parts": {k: v / max(1, steps_in_ep) for k, v in parts_sum.items()},
            "lr": optimizer.param_groups[0]["lr"],
            "elapsed_s": round(time.monotonic() - t0, 2),
            "val": val_metrics,
        }
        with metrics_path.open("a") as stream:
            stream.write(json.dumps(row, allow_nan=False) + "\n")
        (exp_dir / "val-report.json").write_text(json.dumps(val_metrics, indent=2) + "\n")
        mirror_to_backup(
            [
                exp_dir / "best_checkpoint.pt",
                exp_dir / "last_checkpoint.pt",
                latest_path,
                metrics_path,
                exp_dir / "val-report.json",
            ],
            backup_dir,
        )
        print(
            f"[val ep {epoch}] AP50={ap50:.4f} (best={best_score:.4f} @ ep {best_epoch}) "
            f"sky={val_metrics['ap50_sky']} busy={val_metrics['ap50_busy']} "
            f"rec@0.5={val_metrics['recall_at_0.50']} rec@0.2={val_metrics['recall_at_0.20']}",
            flush=True,
        )
        if args.max_steps and global_step >= args.max_steps:
            break

    return {"best_score": best_score, "best_epoch": best_epoch, "global_step": global_step, "last_val": last_val}


def run_smoke_test() -> None:
    print("[smoke] running Mode-2 train -> save -> resume -> eval -> ONNX parity smoke test", flush=True)
    with tempfile.TemporaryDirectory(prefix="mode2-smoke-") as tmp:
        root = Path(tmp)
        trainable = root / "trainable"
        pairs_path = root / "pairs.jsonl"
        props_path = root / "proposals.jsonl"
        exp_dir = root / "exp"
        onnx_dir = root / "onnx"

        pair_lines = []
        prop_lines = []
        for split in ("train", "val"):
            for i in range(4):
                seq = f"{split}_seq_{i}"
                img_dir = trainable / "images" / "TESTDS" / seq
                box_dir = trainable / "bounding_box_classes" / "TESTDS" / seq
                img_dir.mkdir(parents=True, exist_ok=True)
                box_dir.mkdir(parents=True, exist_ok=True)
                img = np.full((CANVAS_H, CANVAS_W), 160 if i % 2 == 0 else 90, dtype=np.uint8)
                cv2.rectangle(img, (900, 580), (930, 610), 30, -1)
                cv2.imwrite(str(img_dir / "f0.png"), img)
                boxes = (
                    [{"x_center": 915 / CANVAS_W, "y_center": 595 / CANVAS_H, "x_width": 30 / CANVAS_W, "y_width": 30 / CANVAS_H, "class": "non-bird"}]
                    if i < 3
                    else []
                )
                (box_dir / "f0.json").write_text(
                    json.dumps(
                        {
                            "dataset": "TESTDS",
                            "sequence": seq,
                            "frame": "f0",
                            "image_width": CANVAS_W,
                            "image_height": CANVAS_H,
                            "original_width": CANVAS_W,
                            "original_height": CANVAS_H,
                            "boxes": boxes,
                        }
                    )
                )
                status = "annotated" if i < 3 else "confirmed_empty"
                p = {"dataset": "TESTDS", "sequence": seq, "prev": "f0", "curr": "f0", "identity": True, "split": split, "curr_status": status}
                pair_lines.append(json.dumps(p))
                if split == "train":
                    prop_lines.append(json.dumps({"key": f"TESTDS/{seq}/f0->f0", "proposals": [{"peak": [915, 595], "score": 0.9, "pair": p}]}))
        pairs_path.write_text("\n".join(pair_lines) + "\n")
        props_path.write_text("\n".join(prop_lines) + "\n")

        base_args = dict(
            trainable=trainable,
            pairs=pairs_path,
            manifest=None,
            proposals=props_path,
            backgrounds=None,
            out=exp_dir,
            backup_dir=None,
            pretrained_path=root / "unused.safetensors",
            skip_pretrained=True,
            device="cpu",
            no_amp=True,
            batch_size=4,
            workers=0,
            epoch_samples=8,
            val_native=4,
            val_looming=2,
            val_bg=2,
            bn_batches=1,
            lr=3e-4,
            weight_decay=5e-4,
            warmup_steps=2,
            log_every=1,
            seed=42,
            run_id="smoke-mode2",
            max_steps=0,
        )
        # Epoch 1
        train_run(argparse.Namespace(**base_args, epochs=1, fresh=True))
        assert (exp_dir / "latest.pt").is_file()
        assert (exp_dir / "best_checkpoint.pt").is_file()
        # Resume Epoch 2
        res = train_run(argparse.Namespace(**base_args, epochs=2, fresh=False))
        assert res["global_step"] == 4, res
        # Export ONNX b1 & b3
        sample = torch.rand(3, 1, SIDE, SIDE, dtype=torch.float32)
        rep = export_from_checkpoint(exp_dir / "best_checkpoint.pt", onnx_dir, sample_tensor=sample)
        assert len(rep["graphs"]) == 2
        print("[smoke] PASSED:", json.dumps(rep["graphs"][0]["parity"]), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-test", action="store_true")
    parser.add_argument("--trainable", type=Path, default=Path("/mnt/disk-12942/run9/trainable"))
    parser.add_argument("--pairs", type=Path, default=Path("/mnt/disk-12942/run9/manifests/run9-pairs.jsonl"))
    parser.add_argument("--manifest", type=Path, default=None, help="Optional train.jsonl frame index for fast startup")
    parser.add_argument("--proposals", type=Path, default=None)
    parser.add_argument("--backgrounds", type=Path, default=None)
    parser.add_argument("--out", type=Path, default=Path("experiments/gray1-crop336-convnext-tiny-yolox-mode2"))
    parser.add_argument("--backup-dir", type=Path, default=None)
    parser.add_argument("--pretrained-path", type=Path, default=Path("/home/ubuntu/.cache/dinov3-convnext-tiny.safetensors"))
    parser.add_argument("--skip-pretrained", action="store_true")
    parser.add_argument("--device", default="auto")
    parser.add_argument("--no-amp", action="store_true")
    parser.add_argument("--epochs", type=int, default=35)
    parser.add_argument("--batch-size", type=int, default=128)
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--epoch-samples", type=int, default=80_000)
    parser.add_argument("--val-native", type=int, default=1536)
    parser.add_argument("--val-looming", type=int, default=1024)
    parser.add_argument("--val-bg", type=int, default=1536)
    parser.add_argument("--bn-batches", type=int, default=32)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=5e-4)
    parser.add_argument("--warmup-steps", type=int, default=500)
    parser.add_argument("--log-every", type=int, default=50)
    parser.add_argument("--max-steps", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-id", default="gray1-crop336-convnext-tiny-yolox-mode2")
    parser.add_argument("--fresh", action="store_true")
    args = parser.parse_args()

    if args.smoke_test:
        run_smoke_test()
        return
    summary = train_run(args)
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
