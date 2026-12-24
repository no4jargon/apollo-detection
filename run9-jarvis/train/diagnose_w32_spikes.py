#!/usr/bin/env python3
"""Forensic GPU diagnosis of W32 heatmap focal-loss spikes (Run 9).

Replays the exact deterministic Rank-0/1/2 training samples from ``metrics-w32.jsonl``
and ``run9-pairs.jsonl``, and decomposes each spike across:
  - Per-channel positive/negative focal loss (bird vs. non-bird) & raw unnormalized sum
  - Spatial attribution of negative loss (same-class halo, opposite-class confusion,
    dark corner rotation wedges inside content_rect, elsewhere in valid content)
  - BatchNorm B=1 instability: train(B=1) vs. eval(EMA BN) vs. train(B=4 with controls)
  - Precision / GradScaler overflow: FP16 AMP vs. FP32 & unclipped L2 grad_norm
  - CamFlow alignment: (aligned, curr) vs. identity (curr, curr)
  - AOD-4 confirmed_empty scan across all 478 train confirmed_empty frames

Outputs ``w32_spike_forensics.json`` plus two high-res visual contact sheets:
  - ``w32_spike_forensics_top8.png``
  - ``w32_spike_forensics_confirmed_empty_top6.png``
"""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from collections import defaultdict
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import Tensor

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_PARENT = SCRIPT_DIR.parent
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from train import config  # noqa: E402
from train.camflow_align import WarpCache, warp_previous  # noqa: E402
from train.datasets import FrameSource, pair_key  # noqa: E402
from train.hrnet_base import HRNetCheckpointGraph  # noqa: E402
from train.targets import (  # noqa: E402
    combined_content_mask,
    two_class_heatmap_targets,
)
from train.w32_model import W32Proposal  # noqa: E402

MIX = 0x9E3779B9


def _find_first(candidates: list[Path], desc: str) -> Path:
    for p in candidates:
        if p.is_file():
            return p
    raise FileNotFoundError(f"Could not locate {desc} in: {[str(p) for p in candidates]}")


def load_w32_pairs(pairs_path: Path) -> list[dict]:
    rows = [json.loads(line) for line in pairs_path.read_text().splitlines() if line.strip()]
    return [
        p
        for p in rows
        if p.get("split") == "train"
        and p.get("prev_status", "annotated") != "unknown"
        and p.get("curr_status", "annotated") != "unknown"
    ]


def load_dedup_metrics(metrics_path: Path) -> dict[int, float]:
    by_step: dict[int, float] = {}
    with metrics_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            by_step[int(r["step"])] = float(r["loss"])
    return by_step


class DeterministicSchedule:
    """Reproduces W32PairDataset._order_for_cycle + MicrobatchSampler(world=3, accum=1, B=1)."""

    def __init__(self, pairs: list[dict], seed: int = 20261211):
        self.pairs = pairs
        self.n = len(pairs)
        self.seed = seed
        self._cycles: dict[int, list[int]] = {}

    def pair_at_index(self, idx: int) -> dict:
        cycle = idx // self.n
        offset = idx % self.n
        order = self._cycles.get(cycle)
        if order is None:
            order = list(range(self.n))
            random.Random(self.seed + cycle * MIX).shuffle(order)
            self._cycles[cycle] = order
        return self.pairs[order[offset]]

    def step_pairs(self, step_1based: int, world: int = 3) -> list[dict]:
        base = (step_1based - 1) * world
        return [self.pair_at_index(base + r) for r in range(world)]


def build_pair_tensors(
    pair: dict,
    source: FrameSource,
    warp_cache: WarpCache,
    *,
    identity_override: bool = False,
) -> dict:
    prev = source.read_gray(pair["dataset"], pair["sequence"], pair["prev"])
    curr = source.read_gray(pair["dataset"], pair["sequence"], pair["curr"])
    prev_rect = source.content_rect(pair["dataset"], pair["sequence"], pair["prev"], prev.shape)
    curr_rect = source.content_rect(pair["dataset"], pair["sequence"], pair["curr"], curr.shape)
    affine = None
    if identity_override or pair.get("identity") or pair["prev"] == pair["curr"]:
        aligned, valid = (curr, np.ones(curr.shape, dtype=bool)) if identity_override else (
            prev,
            np.ones(prev.shape, dtype=bool),
        )
        is_ident = True
    else:
        key = WarpCache.key(pair["dataset"], pair["sequence"], pair["prev"], pair["curr"], *prev.shape)
        affine = warp_cache.get(key)
        if affine is None:
            aligned, valid = prev, np.ones(prev.shape, dtype=bool)
        else:
            aligned, valid = warp_previous(prev, affine, content_rect=prev_rect)
        is_ident = False
    boxes = source.read_boxes(pair["dataset"], pair["sequence"], pair["curr"])
    target = two_class_heatmap_targets([boxes], curr.shape, stride=config.STRIDE, diameter_scale=3.0)
    mask = combined_content_mask(
        aligned, curr, valid, stride=config.STRIDE, content_rect=curr_rect
    ).unsqueeze(0)  # [1, 1, H8, W8]
    if pair.get("curr_status") == "limited_negative":
        mask_2ch = torch.cat([torch.zeros_like(mask), mask], dim=1)
    else:
        mask_2ch = torch.cat([mask, mask], dim=1)

    unmasked_target = target[0]
    unmasked_pos = int((unmasked_target >= 0.999).sum().item())
    masked_pos = int(((unmasked_target >= 0.999) & (mask_2ch[0] > 0.5)).sum().item())

    return {
        "pair": pair,
        "prev": prev,
        "curr": curr,
        "aligned": aligned,
        "valid": valid,
        "affine": affine,
        "is_ident": is_ident,
        "prev_rect": prev_rect,
        "curr_rect": curr_rect,
        "boxes": boxes,
        "images": torch.from_numpy(np.stack([aligned, curr]).astype(np.uint8)).unsqueeze(0),  # [1,2,H,W]
        "target": target,  # [1,2,H8,W8]
        "mask": mask_2ch,  # [1,2,H8,W8]
        "unmasked_pos": unmasked_pos,
        "masked_pos": masked_pos,
    }


def detect_dark_corner_wedges(curr: np.ndarray, curr_rect: tuple[int, int, int, int] | None, stride: int = 8) -> tuple[float, np.ndarray]:
    """Find very dark (<=10) connected regions touching content_rect boundary (Roboflow wedges)."""
    h, w = curr.shape
    x0, y0, x1, y1 = curr_rect if curr_rect is not None else (0, 0, w, h)
    content_u8 = curr[y0:y1, x0:x1]
    dark = (content_u8 <= 10).astype(np.uint8)
    n_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    wedge_local = np.zeros_like(dark, dtype=bool)
    ch, cw = content_u8.shape
    # Any dark component >= 200 px that touches top/bottom/left/right edge of content_rect
    for lab in range(1, n_labels):
        area = int(stats[lab, cv2.CC_STAT_AREA])
        if area < 200:
            continue
        bx = int(stats[lab, cv2.CC_STAT_LEFT])
        by = int(stats[lab, cv2.CC_STAT_TOP])
        bw = int(stats[lab, cv2.CC_STAT_WIDTH])
        bh = int(stats[lab, cv2.CC_STAT_HEIGHT])
        touches_edge = (bx == 0 or by == 0 or (bx + bw) >= cw or (by + bh) >= ch)
        if touches_edge:
            wedge_local |= (labels == lab)
    wedge_full = np.zeros((h, w), dtype=np.uint8)
    wedge_full[y0:y1, x0:x1] = wedge_local.astype(np.uint8)
    frac_in_content = float(wedge_local.mean()) if wedge_local.size else 0.0
    # Downsample by max onto stride-8 grid and dilate by 2 cells (16 px)
    h8, w8 = (h + stride - 1) // stride, (w + stride - 1) // stride
    wedge_grid = cv2.resize(wedge_full, (w8, h8), interpolation=cv2.INTER_AREA) > 0.05
    wedge_grid = cv2.dilate(wedge_grid.astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
    return frac_in_content, wedge_grid


def decompose_focal_map(
    logits: Tensor,
    target: Tensor,
    mask: Tensor,
    boxes: list[dict],
    curr_shape: tuple[int, int],
    wedge_grid: np.ndarray,
    *,
    alpha: float = 2.0,
    beta: float = 4.0,
    stride: int = 8,
) -> dict:
    """Exact focal_heatmap_loss decomposition returning scalars & per-cell maps."""
    logits = logits.detach().float().cpu()
    probs = logits.sigmoid().clamp(1e-5, 1.0 - 1e-5)
    t = target.detach().float().cpu()
    m = mask.detach().float().cpu()
    pos_mask = (t >= 0.999).float() * m
    neg_mask = (1.0 - (t >= 0.999).float()) * m

    pos_map = -pos_mask * (1.0 - probs).pow(alpha) * probs.log()
    neg_map = -neg_mask * (1.0 - t).pow(beta) * probs.pow(alpha) * (1.0 - probs).log()

    n_pos_local = float(pos_mask.sum().item())
    pos_bird = float(pos_map[0, 0].sum().item())
    pos_nonbird = float(pos_map[0, 1].sum().item())
    neg_bird = float(neg_map[0, 0].sum().item())
    neg_nonbird = float(neg_map[0, 1].sum().item())
    raw_sum = pos_bird + pos_nonbird + neg_bird + neg_nonbird
    loss_local_norm = raw_sum / max(1.0, n_pos_local)

    # Spatial decomposition of negative loss
    h, w = curr_shape
    h8, w8 = pos_map.shape[-2:]
    box_grid = np.zeros((2, h8, w8), dtype=bool)
    margin = 2  # +/- 16 px halo around box
    for box in boxes:
        c = config.CLASS_INDEX[box["class"]]
        cx, cy, bw, bh = box["bbox"]
        x0 = max(0, int(math.floor((cx - bw * 0.5) * w / stride)) - margin)
        x1 = min(w8, int(math.ceil((cx + bw * 0.5) * w / stride)) + margin + 1)
        y0 = max(0, int(math.floor((cy - bh * 0.5) * h / stride)) - margin)
        y1 = min(h8, int(math.ceil((cy + bh * 0.5) * h / stride)) + margin + 1)
        box_grid[c, y0:y1, x0:x1] = True

    neg_np = neg_map[0].detach().cpu().numpy()  # [2, H8, W8]
    same_cls_mask = box_grid
    other_cls_mask = np.stack([box_grid[1], box_grid[0]], axis=0) & (~same_cls_mask)
    wedge_2ch = np.stack([wedge_grid, wedge_grid], axis=0) & (~same_cls_mask) & (~other_cls_mask)
    bg_mask = ~(same_cls_mask | other_cls_mask | wedge_2ch)

    neg_same_cls = float(neg_np[same_cls_mask].sum())
    neg_other_cls = float(neg_np[other_cls_mask].sum())
    neg_wedge = float(neg_np[wedge_2ch].sum())
    neg_bg = float(neg_np[bg_mask].sum())

    # High-confidence false positive counts on negative cells
    neg_probs = probs[0].detach().cpu().numpy()
    neg_bool = (neg_mask[0].detach().cpu().numpy() > 0.5)
    probs_on_neg = neg_probs[neg_bool]
    logits_np = logits[0].detach().cpu().numpy()

    return {
        "loss_local_norm": loss_local_norm,
        "raw_sum": raw_sum,
        "n_pos_local": int(n_pos_local),
        "pos_bird": pos_bird,
        "pos_nonbird": pos_nonbird,
        "neg_bird": neg_bird,
        "neg_nonbird": neg_nonbird,
        "neg_same_cls": neg_same_cls,
        "neg_other_cls": neg_other_cls,
        "neg_wedge": neg_wedge,
        "neg_bg": neg_bg,
        "max_logit": float(logits_np.max()),
        "min_logit": float(logits_np.min()),
        "max_prob_bird": float(neg_probs[0].max()),
        "max_prob_nonbird": float(neg_probs[1].max()),
        "max_neg_prob": float(probs_on_neg.max()) if probs_on_neg.size else 0.0,
        "neg_cells_gt_0.5": int((probs_on_neg > 0.5).sum()),
        "neg_cells_gt_0.9": int((probs_on_neg > 0.9).sum()),
        "neg_cells_gt_0.99": int((probs_on_neg > 0.99).sum()),
        "neg_cells_clamped_0.9999": int((probs_on_neg >= 0.9999).sum()),
        "_loss_map_2d": (pos_map[0] + neg_map[0]).sum(dim=0).detach().cpu().numpy(),
        "_prob_max_2d": neg_probs.max(axis=0),
    }


def reset_buffers(model: torch.nn.Module, init_buffers: dict[str, Tensor]) -> None:
    with torch.no_grad():
        for name, buf in model.named_buffers():
            buf.copy_(init_buffers[name])


def forward_one(
    model: torch.nn.Module,
    init_buffers: dict[str, Tensor],
    images_u8: Tensor,
    *,
    train_mode: bool,
    amp: bool,
    device: torch.device,
) -> Tensor:
    reset_buffers(model, init_buffers)
    model.train(train_mode)
    x = images_u8.to(device).float().div_(255.0)
    with torch.no_grad():
        if amp and device.type == "cuda":
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                out = model(x)["heatmap"]
        else:
            out = model(x)["heatmap"]
    return out[:1].detach().cpu()  # always return sample 0 on CPU


def probe_gradients(
    model: torch.nn.Module,
    init_buffers: dict[str, Tensor],
    sample: dict,
    device: torch.device,
) -> dict:
    """Measure unclipped FP32 grad_norm and check FP16 GradScaler overflow at key scales."""
    reset_buffers(model, init_buffers)
    model.train(True)
    x = sample["images"].to(device).float().div_(255.0)
    t = sample["target"].to(device).float()
    m = sample["mask"].to(device).float()

    # Exact FP32 grad norm
    model.zero_grad(set_to_none=True)
    logits = model(x)["heatmap"]
    probs = logits.float().sigmoid().clamp(1e-5, 1.0 - 1e-5)
    pos_mask = (t >= 0.999).float() * m
    neg_mask = (1.0 - (t >= 0.999).float()) * m
    n_pos = pos_mask.sum().clamp_min(1.0)
    loss_fp32 = (
        pos_mask * (1.0 - probs).pow(2.0) * probs.log()
        + neg_mask * (1.0 - t).pow(4.0) * probs.pow(2.0) * (1.0 - probs).log()
    ).sum().neg() / n_pos
    loss_fp32.backward()
    sq = 0.0
    max_param_grad = 0.0
    for p in model.parameters():
        if p.grad is not None:
            g = p.grad.detach().float()
            sq += float(g.pow(2).sum().item())
            max_param_grad = max(max_param_grad, float(g.abs().max().item()))
    fp32_grad_norm = math.sqrt(sq)

    # Check FP16 GradScaler overflow across scales
    overflows = {}
    for scale in (65536.0, 1024.0, 128.0, 32.0):
        reset_buffers(model, init_buffers)
        model.zero_grad(set_to_none=True)
        with torch.autocast(device_type="cuda", dtype=torch.float16):
            logits_h = model(x)["heatmap"]
            probs_h = logits_h.float().sigmoid().clamp(1e-5, 1.0 - 1e-5)
            pos_h = (t >= 0.999).float() * m
            neg_h = (1.0 - (t >= 0.999).float()) * m
            loss_h = (
                pos_h * (1.0 - probs_h).pow(2.0) * probs_h.log()
                + neg_h * (1.0 - t).pow(4.0) * probs_h.pow(2.0) * (1.0 - probs_h).log()
            ).sum().neg() / pos_h.sum().clamp_min(1.0)
        (loss_h * scale).backward()
        has_inf = False
        for p in model.parameters():
            if p.grad is not None and not torch.isfinite(p.grad).all():
                has_inf = True
                break
        overflows[str(int(scale))] = has_inf
    model.zero_grad(set_to_none=True)
    return {
        "fp32_grad_norm": fp32_grad_norm,
        "fp32_max_param_grad": max_param_grad,
        "fp16_overflow_at_scale": overflows,
    }


def _heatmap_overlay_rgb(gray_u8: np.ndarray, heat_2d: np.ndarray, *, vmax: float | None = None, log_scale: bool = False) -> np.ndarray:
    base = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2BGR)
    h, w = gray_u8.shape
    arr = heat_2d.astype(np.float32)
    if log_scale:
        arr = np.log1p(np.maximum(arr, 0.0))
        top = float(np.log1p(vmax)) if vmax is not None else max(1e-3, float(arr.max()))
    else:
        top = vmax if vmax is not None else max(1e-3, float(arr.max()))
    norm = np.clip(arr / max(1e-6, top), 0.0, 1.0)
    up = cv2.resize((norm * 255.0).astype(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST)
    cm = cv2.applyColorMap(up, cv2.COLORMAP_INFERNO)
    alpha = cv2.resize(norm, (w, h), interpolation=cv2.INTER_NEAREST)[..., None] * 0.72 + 0.12
    blended = (base.astype(np.float32) * (1.0 - alpha) + cm.astype(np.float32) * alpha).clip(0, 255).astype(np.uint8)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)


def _draw_gt_and_rect(gray_u8: np.ndarray, boxes: list[dict], rect: tuple[int, int, int, int] | None) -> np.ndarray:
    rgb = cv2.cvtColor(gray_u8, cv2.COLOR_GRAY2RGB)
    h, w = gray_u8.shape
    if rect is not None:
        cv2.rectangle(rgb, (rect[0], rect[1]), (rect[2] - 1, rect[3] - 1), (90, 180, 255), 3)
    for b in boxes:
        cx, cy, bw, bh = b["bbox"]
        x0 = max(0, int(round((cx - bw * 0.5) * w)))
        y0 = max(0, int(round((cy - bh * 0.5) * h)))
        x1 = min(w - 1, int(round((cx + bw * 0.5) * w)))
        y1 = min(h - 1, int(round((cy + bh * 0.5) * h)))
        col = (0, 255, 255) if b["class"] == "bird" else (50, 255, 110)
        cv2.rectangle(rgb, (x0, y0), (x1, y1), col, 4)
        cv2.putText(rgb, b["class"], (x0, max(24, y0 - 8)), cv2.FONT_HERSHEY_SIMPLEX, 0.9, col, 2, cv2.LINE_AA)
    return rgb


def render_top8_sheet(entries: list[dict], out_path: Path) -> None:
    n = len(entries)
    fig, axes = plt.subplots(n, 4, figsize=(22, 3.3 * n), dpi=140)
    if n == 1:
        axes = np.expand_dims(axes, 0)
    for i, e in enumerate(entries):
        s = e["sample"]
        curr = s["curr"]
        diff = cv2.absdiff(s["aligned"], curr)
        rgb_gt = _draw_gt_and_rect(curr, s["boxes"], s["curr_rect"])
        rgb_train = _heatmap_overlay_rgb(curr, e["loss_map_train"], log_scale=True)
        rgb_eval = _heatmap_overlay_rgb(curr, e["loss_map_eval"], log_scale=True)
        # Overlay peak markers where train/eval probability > 0.5 on non-GT cells
        d_tr = e["mode_a"]
        d_ev = e["mode_c"]

        axes[i, 0].imshow(rgb_gt)
        axes[i, 0].set_title(
            f"#{i+1} step {e['step']:,} (logged {e['logged_loss']:.1f})\n"
            f"{s['pair']['dataset']}/{s['pair']['sequence'][:26]} ({s['pair'].get('curr_status')}, b={len(s['boxes'])}, os={e['orig_size']})",
            fontsize=8.5, fontweight="bold",
        )
        axes[i, 1].imshow(diff, cmap="magma", vmin=0, vmax=60)
        axes[i, 1].set_title(
            f"CamFlow |aligned-curr| (MAE={e['warp_mae']:.1f})\n"
            f"valid={e['valid_frac']*100:.1f}% blackWedge={e['wedge_frac']*100:.1f}%",
            fontsize=8.5,
        )
        axes[i, 2].imshow(rgb_train)
        axes[i, 2].set_title(
            f"train(B=1,FP16) log(1+loss) -> {d_tr['loss_local_norm']:.1f} (raw={d_tr['raw_sum']:.1f})\n"
            f"B=4 loss={e['mode_d']['loss_local_norm']:.1f} | p_max={d_tr['max_neg_prob']:.3f} (>0.9:{d_tr['neg_cells_gt_0.9']})",
            fontsize=8.5, color="#b30000" if d_tr["loss_local_norm"] > 20 else "#111111",
        )
        axes[i, 3].imshow(rgb_eval)
        axes[i, 3].set_title(
            f"eval(EMA BN,FP32) log(1+loss) -> {d_ev['loss_local_norm']:.1f} (raw={d_ev['raw_sum']:.1f})\n"
            f"neg_otherCls={d_tr['neg_other_cls']:.1f} | neg_wedge={d_tr['neg_wedge']:.1f} | neg_bg={d_tr['neg_bg']:.1f}",
            fontsize=8.5, color="#005a32" if d_ev["loss_local_norm"] < 0.3 * max(1.0, d_tr["loss_local_norm"]) else "#111111",
        )
        for j in range(4):
            axes[i, j].axis("off")

    fig.suptitle(
        "W32 Heatmap Loss Spike Forensics — Top 8 Spiking Frames: GT / CamFlow Diff / train(B=1) Loss Map / eval(EMA BN) Loss Map",
        fontsize=12, fontweight="bold", y=0.997,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.988])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def render_confirmed_empty_sheet(entries: list[dict], out_path: Path) -> None:
    n = len(entries)
    fig, axes = plt.subplots(n, 3, figsize=(17, 3.5 * n), dpi=140)
    if n == 1:
        axes = np.expand_dims(axes, 0)
    for i, e in enumerate(entries):
        s = e["sample"]
        curr = s["curr"]
        rgb_gt = _draw_gt_and_rect(curr, [], s["curr_rect"])
        rgb_tr = _heatmap_overlay_rgb(curr, e["prob_train"], vmax=1.0, log_scale=False)
        rgb_ev = _heatmap_overlay_rgb(curr, e["prob_eval"], vmax=1.0, log_scale=False)
        axes[i, 0].imshow(rgb_gt)
        axes[i, 0].set_title(
            f"#{i+1} {s['pair']['sequence']} / {s['pair']['curr'][:28]}\n"
            f"AOD-4 confirmed_empty (GT=0), os={e['orig_size']}",
            fontsize=8.5, fontweight="bold",
        )
        axes[i, 1].imshow(rgb_tr)
        axes[i, 1].set_title(
            f"train(B=1) max-class prob (peak={e['tr']['max_neg_prob']:.4f})\n"
            f"B=1 raw_loss={e['tr']['raw_sum']:.1f} | B=4 loss={e['b4_loss']:.1f}",
            fontsize=8.5,
        )
        axes[i, 2].imshow(rgb_ev)
        axes[i, 2].set_title(
            f"eval(EMA BN) max-class prob (peak={e['ev']['max_neg_prob']:.4f})\n"
            f"EMA BN loss={e['ev']['raw_sum']:.1f} | wedge={e['tr']['neg_wedge']:.1f} bg={e['tr']['neg_bg']:.1f}",
            fontsize=8.5,
        )
        for j in range(3):
            axes[i, j].axis("off")

    fig.suptitle(
        "W32 Forensics — Worst 6 AOD-4 confirmed_empty Frames (Do They Have Unlabeled Targets, Wedges, or BN Collapse?)",
        fontsize=12, fontweight="bold", y=0.996,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.985])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=Path, default=Path("/home/run9-jarvis"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    t0 = time.monotonic()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    root = args.root
    out_dir = args.out_dir or (root / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)

    pairs_path = _find_first([root / "manifests/run9-pairs.jsonl", root / "outputs/run9-pairs.jsonl"], "run9-pairs.jsonl")
    metrics_path = _find_first([root / "outputs/metrics-w32.jsonl", root / "w32-diag/metrics-w32.jsonl"], "metrics-w32.jsonl")
    warp_path = _find_first([root / "outputs/warp-cache.jsonl"], "warp-cache.jsonl")
    train_jsonl = _find_first([root / "trainable/manifests/train.jsonl", root / "data/train.jsonl"], "train.jsonl")
    ckpt_best_path = _find_first([root / "outputs/checkpoints/w32/best.pt"], "w32/best.pt")
    ckpt_last_path = _find_first([root / "outputs/checkpoints/w32/latest.pt"], "w32/latest.pt")

    print(f"Device: {device} ({torch.cuda.get_device_name(0) if device.type == 'cuda' else 'CPU'})")
    w32_pairs = load_w32_pairs(pairs_path)
    sched = DeterministicSchedule(w32_pairs, seed=20261211)
    step_loss = load_dedup_metrics(metrics_path)
    warp_cache = WarpCache(warp_path, read_only=True)
    source = FrameSource(root / "trainable", manifest_jsonl=train_jsonl)

    # Load model directly via HRNetCheckpointGraph + saved weights (no internet or upstream file needed)
    model = W32Proposal(HRNetCheckpointGraph("hrnet_w32")).to(device)
    ck_best = torch.load(ckpt_best_path, map_location="cpu", weights_only=True)
    model.load_state_dict(ck_best["model"])
    if device.type == "cuda":
        model = model.to(memory_format=torch.channels_last)
    init_buffers = {k: v.detach().clone() for k, v in model.named_buffers()}

    # Build fixed 3 normal control frames for Mode D (BatchNorm B=4 test)
    ctrl_steps = [s for s in range(5000, max(step_loss)) if s in step_loss and step_loss[s] < 0.01][:12]
    ctrl_rng = random.Random(123)
    ctrl_samples = []
    for s in ctrl_rng.sample(ctrl_steps, 3):
        p = sched.step_pairs(s)[0]
        ctrl_samples.append(build_pair_tensors(p, source, warp_cache))
    ctrl_batch3 = torch.cat([c["images"] for c in ctrl_samples], dim=0)  # [3, 2, H, W]

    # Select top 30 distinct spiking Rank-0 pairs (step >= 5000)
    spike_candidates = sorted(((l, s) for s, l in step_loss.items() if s >= 5000), reverse=True)
    top30 = []
    seen_pairs = set()
    for l, s in spike_candidates:
        ps = sched.step_pairs(s)
        pk = pair_key(ps[0])
        if pk in seen_pairs:
            continue
        seen_pairs.add(pk)
        top30.append((s, l, ps))
        if len(top30) >= 30:
            break

    # Select 100 random normal control Rank-0 pairs (step >= 5000, loss < 0.5)
    norm_pool = [s for s, l in step_loss.items() if s >= 5000 and l < 0.5]
    norm_rng = random.Random(42)
    ctrl100 = [(s, step_loss[s], sched.step_pairs(s)) for s in norm_rng.sample(norm_pool, 100)]

    def analyze_group(items: list[tuple[int, float, list[dict]]], name: str, *, run_grads: int = 0) -> tuple[list[dict], list[dict]]:
        records = []
        render_cache = []
        for idx_item, (step, logged_loss, ps) in enumerate(items):
            p0 = ps[0]
            samp = build_pair_tensors(p0, source, warp_cache)
            # Also count r1, r2 GT positives to compute exact global n_pos of the DDP step
            r1_boxes = source.read_boxes(ps[1]["dataset"], ps[1]["sequence"], ps[1]["curr"])
            r2_boxes = source.read_boxes(ps[2]["dataset"], ps[2]["sequence"], ps[2]["curr"])
            glob_pos_est = samp["masked_pos"] + len(r1_boxes) + len(r2_boxes)

            wedge_frac, wedge_grid = detect_dark_corner_wedges(samp["curr"], samp["curr_rect"])
            affine = samp["affine"]
            warp_det = float(np.linalg.det(affine[:, :2])) if affine is not None else 1.0
            warp_tx = float(affine[0, 2]) if affine is not None else 0.0
            warp_ty = float(affine[1, 2]) if affine is not None else 0.0
            valid_mask = samp["valid"]
            warp_mae = float(cv2.absdiff(samp["aligned"], samp["curr"])[valid_mask].mean()) if valid_mask.any() else 0.0
            x0, y0, x1, y1 = samp["curr_rect"] or (0, 0, samp["curr"].shape[1], samp["curr"].shape[0])
            content_roi = samp["curr"][y0:y1, x0:x1]

            # Modes A..D
            out_a = forward_one(model, init_buffers, samp["images"], train_mode=True, amp=True, device=device)
            out_b = forward_one(model, init_buffers, samp["images"], train_mode=True, amp=False, device=device)
            out_c = forward_one(model, init_buffers, samp["images"], train_mode=False, amp=False, device=device)
            batch4 = torch.cat([samp["images"], ctrl_batch3], dim=0)
            out_d = forward_one(model, init_buffers, batch4, train_mode=True, amp=False, device=device)

            da = decompose_focal_map(out_a, samp["target"], samp["mask"], samp["boxes"], samp["curr"].shape, wedge_grid)
            db = decompose_focal_map(out_b, samp["target"], samp["mask"], samp["boxes"], samp["curr"].shape, wedge_grid)
            dc = decompose_focal_map(out_c, samp["target"], samp["mask"], samp["boxes"], samp["curr"].shape, wedge_grid)
            dd = decompose_focal_map(out_d, samp["target"], samp["mask"], samp["boxes"], samp["curr"].shape, wedge_grid)

            # Mode E: identity (curr, curr)
            if not samp["is_ident"]:
                samp_id = build_pair_tensors(p0, source, warp_cache, identity_override=True)
                out_e = forward_one(model, init_buffers, samp_id["images"], train_mode=True, amp=False, device=device)
                de = decompose_focal_map(out_e, samp_id["target"], samp_id["mask"], samp_id["boxes"], samp_id["curr"].shape, wedge_grid)
            else:
                de = db

            grad_info = probe_gradients(model, init_buffers, samp, device) if idx_item < run_grads else None

            def strip(d):
                return {k: v for k, v in d.items() if not k.startswith("_")}

            osize = source._original_sizes.get((p0["dataset"], p0["sequence"], p0["curr"]))
            box_pcts = [
                {
                    "cls": b["class"],
                    "w_pct_horizW": round(b["bbox"][2] * 100.0, 3),
                    "h_pct_vertH": round(b["bbox"][3] * 100.0, 3),
                }
                for b in samp["boxes"]
            ]
            rec = {
                "step": step,
                "logged_loss_at_step": logged_loss,
                "ddp_step_equiv_best_ckpt": da["raw_sum"] * (3.0 / max(1, glob_pos_est)),
                "dataset": p0["dataset"],
                "sequence": p0["sequence"],
                "curr": p0["curr"],
                "curr_status": p0.get("curr_status", "annotated"),
                "identity": bool(p0.get("identity")),
                "orig_size": list(osize) if osize else None,
                "unmasked_pos": samp["unmasked_pos"],
                "masked_pos": samp["masked_pos"],
                "glob_pos_est": glob_pos_est,
                "boxes": box_pcts,
                "content_mean": float(content_roi.mean()),
                "content_std": float(content_roi.std()),
                "content_black_frac": float((content_roi <= 5).mean()),
                "wedge_frac": wedge_frac,
                "valid_frac": float(valid_mask.mean()),
                "warp_det": warp_det,
                "warp_trans_px": [warp_tx, warp_ty],
                "warp_mae": warp_mae,
                "mode_a_train_b1_fp16": strip(da),
                "mode_b_train_b1_fp32": strip(db),
                "mode_c_eval_ema_fp32": strip(dc),
                "mode_d_train_b4_fp32": strip(dd),
                "mode_e_ident_b1_fp32": strip(de),
                "grad_probe": grad_info,
            }
            records.append(rec)
            if name == "top30":
                render_cache.append({
                    "step": step,
                    "logged_loss": logged_loss,
                    "sample": samp,
                    "orig_size": osize,
                    "warp_mae": warp_mae,
                    "valid_frac": float(valid_mask.mean()),
                    "wedge_frac": wedge_frac,
                    "mode_a": strip(da),
                    "mode_c": strip(dc),
                    "mode_d": strip(dd),
                    "loss_map_train": da["_loss_map_2d"],
                    "loss_map_eval": dc["_loss_map_2d"],
                })
        print(f"Analyzed {name}: {len(records)} pairs in {time.monotonic() - t0:.1f}s")
        return records, render_cache

    top30_recs, top30_render = analyze_group(top30, "top30", run_grads=15)
    ctrl100_recs, _ = analyze_group(ctrl100, "ctrl100", run_grads=10)

    # Also test latest.pt (step 166,670) on Top 10 spikes!
    if device.type == "cuda":
        torch.cuda.empty_cache()
    ck_last = torch.load(ckpt_last_path, map_location="cpu", weights_only=True)
    model_last = W32Proposal(HRNetCheckpointGraph("hrnet_w32")).to(device)
    model_last.load_state_dict(ck_last["model"])
    if device.type == "cuda":
        model_last = model_last.to(memory_format=torch.channels_last)
    buf_last = {k: v.detach().clone() for k, v in model_last.named_buffers()}
    latest_top10 = []
    for step, logged_loss, ps in top30[:10]:
        samp = build_pair_tensors(ps[0], source, warp_cache)
        _, wg = detect_dark_corner_wedges(samp["curr"], samp["curr_rect"])
        out_tr = forward_one(model_last, buf_last, samp["images"], train_mode=True, amp=True, device=device)
        out_ev = forward_one(model_last, buf_last, samp["images"], train_mode=False, amp=False, device=device)
        dtr = decompose_focal_map(out_tr, samp["target"], samp["mask"], samp["boxes"], samp["curr"].shape, wg)
        dev = decompose_focal_map(out_ev, samp["target"], samp["mask"], samp["boxes"], samp["curr"].shape, wg)
        latest_top10.append({
            "step": step,
            "pair": pair_key(ps[0]),
            "logged_loss": logged_loss,
            "latest_train_b1_fp16": dtr["loss_local_norm"],
            "latest_eval_ema_fp32": dev["loss_local_norm"],
        })

    # Scan ALL AOD-4 confirmed_empty pairs in train split
    aod_ce_pairs = [
        p for p in w32_pairs
        if p["dataset"] == "AOD-4" and p.get("curr_status") == "confirmed_empty"
    ]
    print(f"Scanning {len(aod_ce_pairs)} AOD-4 confirmed_empty train pairs...")
    ce_records = []
    for p in aod_ce_pairs:
        samp = build_pair_tensors(p, source, warp_cache)
        wedge_frac, wg = detect_dark_corner_wedges(samp["curr"], samp["curr_rect"])
        out_tr = forward_one(model, init_buffers, samp["images"], train_mode=True, amp=True, device=device)
        out_ev = forward_one(model, init_buffers, samp["images"], train_mode=False, amp=False, device=device)
        out_b4 = forward_one(model, init_buffers, torch.cat([samp["images"], ctrl_batch3], dim=0), train_mode=True, amp=True, device=device)
        dtr = decompose_focal_map(out_tr, samp["target"], samp["mask"], [], samp["curr"].shape, wg)
        dev = decompose_focal_map(out_ev, samp["target"], samp["mask"], [], samp["curr"].shape, wg)
        db4 = decompose_focal_map(out_b4, samp["target"], samp["mask"], [], samp["curr"].shape, wg)
        ce_records.append({
            "pair": p,
            "raw_train": dtr["raw_sum"],
            "raw_eval": dev["raw_sum"],
            "raw_b4": db4["raw_sum"],
            "max_prob_train": dtr["max_neg_prob"],
            "max_prob_eval": dev["max_neg_prob"],
            "neg_wedge_train": dtr["neg_wedge"],
            "neg_bg_train": dtr["neg_bg"],
            "wedge_frac": wedge_frac,
            "tr": {k: v for k, v in dtr.items() if not k.startswith("_")},
            "ev": {k: v for k, v in dev.items() if not k.startswith("_")},
            "prob_train": dtr["_prob_max_2d"] if dtr["raw_sum"] > 50 else None,
            "prob_eval": dev["_prob_max_2d"] if dtr["raw_sum"] > 50 else None,
        })

    ce_sorted = sorted(ce_records, key=lambda r: r["raw_train"], reverse=True)
    # Build top 6 visual cache with full arrays
    ce_top6_render = []
    for r in ce_sorted[:6]:
        p = r["pair"]
        samp = build_pair_tensors(p, source, warp_cache)
        _, wg = detect_dark_corner_wedges(samp["curr"], samp["curr_rect"])
        out_tr = forward_one(model, init_buffers, samp["images"], train_mode=True, amp=True, device=device)
        out_ev = forward_one(model, init_buffers, samp["images"], train_mode=False, amp=False, device=device)
        dtr = decompose_focal_map(out_tr, samp["target"], samp["mask"], [], samp["curr"].shape, wg)
        dev = decompose_focal_map(out_ev, samp["target"], samp["mask"], [], samp["curr"].shape, wg)
        ce_top6_render.append({
            "sample": samp,
            "orig_size": source._original_sizes.get((p["dataset"], p["sequence"], p["curr"])),
            "tr": {k: v for k, v in dtr.items() if not k.startswith("_")},
            "ev": {k: v for k, v in dev.items() if not k.startswith("_")},
            "b4_loss": r["raw_b4"],
            "prob_train": dtr["_prob_max_2d"],
            "prob_eval": dev["_prob_max_2d"],
        })

    # Choose 8 diverse rows for top8 visual sheet (guaranteed coverage of dataset/type diversity)
    picked = []
    used_idx = set()
    # Pick top 4 overall + first seen of each non-AOD-4 dataset or annotated bird
    for i, r in enumerate(top30_recs):
        if len(picked) < 4:
            picked.append(top30_render[i])
            used_idx.add(i)
    for want in [
        lambda r: r["dataset"] == "AOD-4" and any(b["cls"] == "bird" for b in r["boxes"]),
        lambda r: r["dataset"] == "DUT-Anti-UAV",
        lambda r: r["dataset"] == "LRDD_v1",
        lambda r: r["dataset"] == "MIDGARD",
    ]:
        for i, r in enumerate(top30_recs):
            if i not in used_idx and want(r):
                picked.append(top30_render[i])
                used_idx.add(i)
                break
    for i in range(len(top30_render)):
        if len(picked) >= 8:
            break
        if i not in used_idx:
            picked.append(top30_render[i])
            used_idx.add(i)

    sheet1 = out_dir / "w32_spike_forensics_top8.png"
    sheet2 = out_dir / "w32_spike_forensics_confirmed_empty_top6.png"
    render_top8_sheet(picked[:8], sheet1)
    render_confirmed_empty_sheet(ce_top6_render, sheet2)

    def agg_mode(recs: list[dict], key: str) -> dict:
        arr = np.array([r[key]["loss_local_norm"] for r in recs], dtype=np.float64)
        raw = np.array([r[key]["raw_sum"] for r in recs], dtype=np.float64)
        return {
            "mean_norm": float(arr.mean()),
            "median_norm": float(np.median(arr)),
            "p90_norm": float(np.percentile(arr, 90)),
            "max_norm": float(arr.max()),
            "mean_raw": float(raw.mean()),
            "median_raw": float(np.median(raw)),
        }

    ce_tr_arr = np.array([r["raw_train"] for r in ce_records])
    ce_ev_arr = np.array([r["raw_eval"] for r in ce_records])
    ce_b4_arr = np.array([r["raw_b4"] for r in ce_records])
    ce_tr_prob = np.array([r["max_prob_train"] for r in ce_records])
    ce_ev_prob = np.array([r["max_prob_eval"] for r in ce_records])

    report = {
        "meta": {
            "device": str(device),
            "elapsed_s": round(time.monotonic() - t0, 2),
            "checkpoint_best": str(ckpt_best_path),
            "best_step": int(ck_best.get("step", 0)),
            "scaler_best": ck_best.get("scaler"),
            "scaler_latest": ck_last.get("scaler"),
        },
        "top30_summary": {
            "mode_a_train_b1_fp16": agg_mode(top30_recs, "mode_a_train_b1_fp16"),
            "mode_b_train_b1_fp32": agg_mode(top30_recs, "mode_b_train_b1_fp32"),
            "mode_c_eval_ema_fp32": agg_mode(top30_recs, "mode_c_eval_ema_fp32"),
            "mode_d_train_b4_fp32": agg_mode(top30_recs, "mode_d_train_b4_fp32"),
            "mode_e_ident_b1_fp32": agg_mode(top30_recs, "mode_e_ident_b1_fp32"),
            "gt_masked_out_count": sum(1 for r in top30_recs if r["masked_pos"] < r["unmasked_pos"]),
            "mean_fp32_grad_norm_top15": float(np.mean([r["grad_probe"]["fp32_grad_norm"] for r in top30_recs if r["grad_probe"]])),
            "max_fp32_grad_norm_top15": float(np.max([r["grad_probe"]["fp32_grad_norm"] for r in top30_recs if r["grad_probe"]])),
        },
        "ctrl100_summary": {
            "mode_a_train_b1_fp16": agg_mode(ctrl100_recs, "mode_a_train_b1_fp16"),
            "mode_b_train_b1_fp32": agg_mode(ctrl100_recs, "mode_b_train_b1_fp32"),
            "mode_c_eval_ema_fp32": agg_mode(ctrl100_recs, "mode_c_eval_ema_fp32"),
            "mode_d_train_b4_fp32": agg_mode(ctrl100_recs, "mode_d_train_b4_fp32"),
            "mode_e_ident_b1_fp32": agg_mode(ctrl100_recs, "mode_e_ident_b1_fp32"),
            "mean_fp32_grad_norm_10": float(np.mean([r["grad_probe"]["fp32_grad_norm"] for r in ctrl100_recs if r["grad_probe"]])),
        },
        "aod4_confirmed_empty_scan": {
            "count": len(ce_records),
            "train_b1_fp16": {
                "mean": float(ce_tr_arr.mean()),
                "median": float(np.median(ce_tr_arr)),
                "p90": float(np.percentile(ce_tr_arr, 90)),
                "p95": float(np.percentile(ce_tr_arr, 95)),
                "p99": float(np.percentile(ce_tr_arr, 99)),
                "max": float(ce_tr_arr.max()),
                "n_gt_10": int((ce_tr_arr > 10).sum()),
                "n_gt_50": int((ce_tr_arr > 50).sum()),
                "n_prob_gt_0.5": int((ce_tr_prob > 0.5).sum()),
                "n_prob_gt_0.9": int((ce_tr_prob > 0.9).sum()),
            },
            "eval_ema_fp32": {
                "mean": float(ce_ev_arr.mean()),
                "median": float(np.median(ce_ev_arr)),
                "p90": float(np.percentile(ce_ev_arr, 90)),
                "p95": float(np.percentile(ce_ev_arr, 95)),
                "p99": float(np.percentile(ce_ev_arr, 99)),
                "max": float(ce_ev_arr.max()),
                "n_gt_10": int((ce_ev_arr > 10).sum()),
                "n_gt_50": int((ce_ev_arr > 50).sum()),
                "n_prob_gt_0.5": int((ce_ev_prob > 0.5).sum()),
                "n_prob_gt_0.9": int((ce_ev_prob > 0.9).sum()),
            },
            "train_b4_fp32": {
                "mean": float(ce_b4_arr.mean()),
                "median": float(np.median(ce_b4_arr)),
                "p95": float(np.percentile(ce_b4_arr, 95)),
                "max": float(ce_b4_arr.max()),
                "n_gt_10": int((ce_b4_arr > 10).sum()),
                "n_gt_50": int((ce_b4_arr > 50).sum()),
            },
            "top15": [
                {
                    "sequence": r["pair"]["sequence"],
                    "curr": r["pair"]["curr"],
                    "raw_train": r["raw_train"],
                    "raw_eval": r["raw_eval"],
                    "raw_b4": r["raw_b4"],
                    "max_prob_train": r["max_prob_train"],
                    "max_prob_eval": r["max_prob_eval"],
                    "neg_wedge_train": r["neg_wedge_train"],
                    "neg_bg_train": r["neg_bg_train"],
                    "wedge_frac": r["wedge_frac"],
                }
                for r in ce_sorted[:15]
            ],
        },
        "latest_ckpt_top10": latest_top10,
        "top30_details": top30_recs,
    }
    out_json = out_dir / "w32_spike_forensics.json"
    out_json.write_text(json.dumps(report, indent=2) + "\n")
    print(f"Done in {report['meta']['elapsed_s']}s -> {out_json}, {sheet1}, {sheet2}")


if __name__ == "__main__":
    main()
