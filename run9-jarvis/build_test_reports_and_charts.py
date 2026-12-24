#!/usr/bin/env python3
"""Generate Run 9 and Mode-2 Run 7 publication charts and full Markdown reports."""

from __future__ import annotations

import json
import math
import os
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
_BRAIN_ENV = os.environ.get("APOLLO_ARTIFACT_DIR")
BRAIN_DIR = Path(_BRAIN_ENV) if _BRAIN_ENV else None

RUN9_DIR = PROJECT_ROOT / "experiments/run9-checkpoints"
RUN9_RPT = RUN9_DIR / "report"
MODE2_DIR = PROJECT_ROOT / "experiments/gray1-crop336-convnext-tiny-yolox-mode2"
MODE2_RPT = MODE2_DIR / "report"

C_SKY = "#1f77b4"
C_BUSY = "#d95f02"
C_ALL = "#2ca02c"
C_REF = "#6a3d9a"
C_WARN = "#d62728"
C_GRAY = "#6c757d"


def _style_ax(ax) -> None:
    ax.grid(True, linestyle="--", alpha=0.35, linewidth=0.7)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)


def rolling_mean(arr: np.ndarray, w: int) -> np.ndarray:
    if len(arr) < w:
        return arr
    cs = np.cumsum(np.insert(arr, 0, 0.0))
    res = (cs[w:] - cs[:-w]) / float(w)
    pad = np.full(w - 1, res[0])
    return np.concatenate([pad, res])


def load_dedup_jsonl(path: Path, max_step: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    by_step = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            d = json.loads(line)
            st = int(d["step"])
            if 1 <= st <= max_step:
                by_step[st] = d
    steps = np.array(sorted(by_step), dtype=np.int64)
    loss = np.array([float(by_step[s]["loss"]) for s in steps], dtype=np.float64)
    lr = np.array([float(by_step[s]["lr"]) for s in steps], dtype=np.float64)
    parts: dict[str, np.ndarray] = {}
    sample_parts = by_step[int(steps[0])].get("parts", {})
    for k in sample_parts:
        parts[k] = np.array([float(by_step[s]["parts"][k]) for s in steps], dtype=np.float64)
    return steps, {"loss": loss, "lr": lr, **parts}


def parse_brain_val_series(tag: str) -> list[dict]:
    if BRAIN_DIR is None or not BRAIN_DIR.is_dir():
        return []
    found = {}
    for p in sorted((BRAIN_DIR / ".system_generated").rglob("*")):
        if not p.is_file() or p.stat().st_size > 100_000_000:
            continue
        txt = p.read_text(errors="ignore")
        for m in re.finditer(rf"\[{tag} rank0\] eval at step (\d+):\s*(\{{[^\n]+\}})", txt):
            try:
                d = json.loads(m.group(2))
                found[int(m.group(1))] = d
            except Exception:
                pass
    return [{"step": k, **found[k]} for k in sorted(found)]


# ------------------------------------------------------------------------- Run 9 Charts


def build_run9_charts(run9_val: dict, run9_test: dict, w32_val: dict, w32_test: dict) -> None:
    RUN9_RPT.mkdir(parents=True, exist_ok=True)

    # Fig 1: Training losses & LR
    w32_steps, w32_d = load_dedup_jsonl(RUN9_DIR / "w32/metrics-w32.jsonl", max_step=166670)
    w48_steps, w48_d = load_dedup_jsonl(RUN9_DIR / "w48/metrics-w48.jsonl", max_step=156250)

    fig, axes = plt.subplots(2, 2, figsize=(15, 9.5), dpi=200)
    # W32 loss
    ax = axes[0, 0]
    _style_ax(ax)
    stride_ds = max(1, len(w32_steps) // 3000)
    ax.plot(w32_steps[::stride_ds] / 1000.0, rolling_mean(w32_d["loss"], 500)[::stride_ds], color=C_SKY, lw=2.0, label="W32 Focal Loss (500-step MA)")
    ax.plot(w32_steps[::stride_ds] / 1000.0, rolling_mean(w32_d["loss"], 2500)[::stride_ds], color="#0d3b66", lw=2.2, label="W32 Focal Loss (2500-step MA)")
    ax.axvline(160.0, color=C_WARN, ls="--", lw=1.4, label="Selected w32/best.pt (step 160k)")
    ax.set_yscale("log")
    ax.set_title("Run 9 W32 Full-Frame Heatmap Focal Loss (Epoch 0 → 5, 166.7k steps)", fontweight="bold")
    ax.set_xlabel("Optimizer Step (thousands, 3 GPUs DDP)")
    ax.set_ylabel("Focal Loss (log scale)")
    ax.legend(fontsize=9, loc="upper right")

    # W32 LR
    ax = axes[0, 1]
    _style_ax(ax)
    ax.plot(w32_steps[::stride_ds] / 1000.0, w32_d["lr"][::stride_ds], color=C_ALL, lw=2.0, label="W32 Cosine LR (25-ep schedule)")
    ax.plot(w48_steps[::max(1, len(w48_steps)//3000)] / 1000.0, w48_d["lr"][::max(1, len(w48_steps)//3000)], color=C_BUSY, lw=2.0, label="W48 Cosine LR (25-ep full run)")
    ax.axvline(160.0, color=C_SKY, ls=":", lw=1.2)
    ax.axvline(146.875, color=C_BUSY, ls=":", lw=1.2, label="Selected w48/best.pt (step 146.9k)")
    ax.set_title("Run 9 Learning Rate Schedules (SGD lr0=0.012, 1k warmup)", fontweight="bold")
    ax.set_xlabel("Optimizer Step (thousands)")
    ax.set_ylabel("Learning Rate")
    ax.legend(fontsize=9)

    # W48 Total loss
    ax = axes[1, 0]
    _style_ax(ax)
    st48_ds = max(1, len(w48_steps) // 3000)
    ax.plot(w48_steps[::st48_ds] / 1000.0, rolling_mean(w48_d["loss"], 500)[::st48_ds], color=C_BUSY, lw=1.8, alpha=0.85, label="W48 Total Loss (500-step MA)")
    ax.plot(w48_steps[::st48_ds] / 1000.0, rolling_mean(w48_d["loss"], 2500)[::st48_ds], color="#7f2704", lw=2.2, label="W48 Total Loss (2500-step MA)")
    ax.axvline(146.875, color=C_WARN, ls="--", lw=1.4, label="Selected w48/best.pt (step 146.9k)")
    ax.set_title("Run 9 W48 Crop Detector Total Loss (Epoch 0 → 25, 156.25k steps)", fontweight="bold")
    ax.set_xlabel("Optimizer Step (thousands, 16 crops/step)")
    ax.set_ylabel("Total Multi-Task Loss")
    ax.legend(fontsize=9)

    # W48 component losses
    ax = axes[1, 1]
    _style_ax(ax)
    for key, col, lbl in [("focal", C_SKY, "Objectness Focal"), ("size", C_BUSY, "0.1×Log2 Size"), ("offset", C_ALL, "Center Offset"), ("class", C_REF, "Bird/Non-Bird CE")]:
        if key in w48_d:
            ax.plot(w48_steps[::st48_ds] / 1000.0, rolling_mean(w48_d[key], 2000)[::st48_ds], color=col, lw=1.9, label=lbl)
    ax.axvline(146.875, color=C_WARN, ls="--", lw=1.2)
    ax.set_title("Run 9 W48 Loss Decomposition (2000-step MA)", fontweight="bold")
    ax.set_xlabel("Optimizer Step (thousands)")
    ax.set_ylabel("Component Loss")
    ax.legend(fontsize=9)

    fig.suptitle("Apollo Run 9 (apollo-aot-paired-v1) — Training Loss & LR Curves", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(RUN9_RPT / "fig1_run9_losses_and_lr.png")
    plt.close(fig)

    # Fig 2: Val trajectory + Full Val (9,590) vs Held-Out Test (11,384)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=200)
    w48_hist = parse_brain_val_series("w48")
    # Also prepend documented anchor checkpoints from MODEL_TRAINING.md for completeness
    anchors = {28125: 0.4945, 50000: 0.5019}
    pts = {d["step"]: d.get("ap50") for d in w48_hist if d.get("ap50") is not None}
    for k, v in anchors.items():
        pts.setdefault(k, v)
    xs = sorted(pts)
    ys = [pts[k] * 100.0 for k in xs]

    ax = axes[0]
    _style_ax(ax)
    ax.plot(np.array(xs) / 1000.0, ys, "o-", color=C_BUSY, lw=2.0, ms=4.5, label="W48 AP50 (256-pair stratified val)")
    rec_xs = [d["step"] / 1000.0 for d in w48_hist if d.get("recall") is not None]
    rec_ys = [d["recall"] * 100.0 for d in w48_hist if d.get("recall") is not None]
    if rec_xs:
        ax.plot(rec_xs, rec_ys, "s--", color=C_SKY, lw=1.7, ms=4.0, label="W48 Recall @0.35 (256-pair val)")
    ax.axvline(146.875, color=C_WARN, ls="--", lw=1.4, label="Selected w48/best.pt (146.9k: 66.66% AP50)")
    ax.set_title("W48 Validation Progression Across Training Steps", fontweight="bold")
    ax.set_xlabel("W48 Step (thousands)")
    ax.set_ylabel("Percent (%)")
    ax.set_ylim(40, 82)
    ax.legend(fontsize=8.5, loc="lower right")

    ax = axes[1]
    _style_ax(ax)
    metrics_keys = [
        ("Top-3 Center\nCov @512", run9_val["proposal_top3_center_coverage"] * 100, run9_test["proposal_top3_center_coverage"] * 100),
        ("End-to-End\nAP50", run9_val["ap50"] * 100, run9_test["ap50"] * 100),
        ("Recall\n(>=0.35)", run9_val["recall"] * 100, run9_test["recall"] * 100),
        ("Precision\n(>=0.35)", run9_val["precision"] * 100, run9_test["precision"] * 100),
        ("Sky Frame\nAP50", run9_val["by_background"]["sky"]["ap50"] * 100, run9_test["by_background"]["sky"]["ap50"] * 100),
        ("Busy Frame\nAP50", run9_val["by_background"]["busy"]["ap50"] * 100, run9_test["by_background"]["busy"]["ap50"] * 100),
    ]
    labels = [m[0] for m in metrics_keys]
    v_vals = [m[1] for m in metrics_keys]
    t_vals = [m[2] for m in metrics_keys]
    x = np.arange(len(labels))
    w = 0.36
    b1 = ax.bar(x - w / 2, v_vals, w, color=C_SKY, label="Full Val (9,590 pairs)")
    b2 = ax.bar(x + w / 2, t_vals, w, color=C_BUSY, label="Held-Out Test (11,384 pairs)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_ylim(0, 102)
    ax.set_ylabel("Percent (%)")
    ax.set_title("Run 9 Generalization: Full Val vs. Held-Out Test (best.pt)", fontweight="bold")
    ax.legend(fontsize=9)

    fig.tight_layout()
    fig.savefig(RUN9_RPT / "fig2_run9_val_vs_test_overview.png")
    plt.close(fig)

    # Fig 3: Held-out Test Sky vs. Busy breakdown
    fig, axes = plt.subplots(1, 3, figsize=(16.5, 5.8), dpi=200)
    w32t_sky = w32_test["scopes"]["full"]["w32_best"]["by_box_background"]["sky"]
    w32t_busy = w32_test["scopes"]["full"]["w32_best"]["by_box_background"]["busy"]

    # Panel 1: W32 coverage by angular size (% of 1920 horizW)
    ax = axes[0]
    _style_ax(ax)
    bnames = ["tiny_lt_0.83pct_16px", "small_0.83_to_1.67pct_16_32px", "medium_1.67_to_3.33pct_32_64px", "large_ge_3.33pct_64px"]
    blbls = ["<0.83%W\n(<16px)", "0.83-1.67%W\n(16-32px)", "1.67-3.33%W\n(32-64px)", ">=3.33%W\n(>=64px)"]
    sky_s = [w32t_sky["by_size"][k]["coverage"]["top3_center_512"] * 100 if w32t_sky["by_size"][k].get("gt") else 0.0 for k in bnames]
    busy_s = [w32t_busy["by_size"][k]["coverage"]["top3_center_512"] * 100 if w32t_busy["by_size"][k].get("gt") else 0.0 for k in bnames]
    bx = np.arange(len(blbls))
    ax.bar(bx - 0.18, sky_s, 0.36, color=C_SKY, label="Sky boxes (test)")
    ax.bar(bx + 0.18, busy_s, 0.36, color=C_BUSY, label="Busy boxes (test)")
    for idx_b in range(len(blbls)):
        ax.text(bx[idx_b] - 0.18, sky_s[idx_b] + 1.2, f"{sky_s[idx_b]:.1f}", ha="center", fontsize=8.5, fontweight="bold")
        ax.text(bx[idx_b] + 0.18, busy_s[idx_b] + 1.2, f"{busy_s[idx_b]:.1f}", ha="center", fontsize=8.5, fontweight="bold")
    ax.set_xticks(bx)
    ax.set_xticklabels(blbls, fontsize=8.5)
    ax.set_ylim(0, 108)
    ax.set_ylabel("W32 Top-3 Center Coverage @512 (%)")
    ax.set_title("W32 Proposal Coverage by Size (% of 1920 horizW)", fontweight="bold")
    ax.legend(fontsize=8.5)

    # Panel 2: Per-dataset test AP50 (Sky vs Busy frame buckets)
    ax = axes[1]
    _style_ax(ax)
    dss = sorted(run9_test["by_dataset"].keys())
    short_ds = [d.replace("DroneDetectionData-training", "DDD-train").replace("DUT-Anti-UAV", "DUT") for d in dss]
    ds_sky = [(run9_test["by_dataset"][d]["by_frame_background"].get("sky", {}).get("ap50") or 0.0) * 100 for d in dss]
    ds_busy = [(run9_test["by_dataset"][d]["by_frame_background"].get("busy", {}).get("ap50") or 0.0) * 100 for d in dss]
    dx = np.arange(len(dss))
    ax.barh(dx - 0.18, ds_sky, 0.35, color=C_SKY, label="Sky frames AP50")
    ax.barh(dx + 0.18, ds_busy, 0.35, color=C_BUSY, label="Busy frames AP50")
    ax.set_yticks(dx)
    ax.set_yticklabels(short_ds, fontsize=8.5)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Held-Out Test AP50 (%)")
    ax.set_title("W48 Test AP50 by Dataset (Sky vs. Busy)", fontweight="bold")
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel 3: Top multi-frame test sequences scatter (Recall vs AP50, Sky vs Busy)
    ax = axes[2]
    _style_ax(ax)
    mseqs = [s for s in run9_test["multi_frame_sequences"] if s["gt"] > 0 and s["ap50"] is not None]
    for cat, col, lbl in [("sky", C_SKY, "Sky test sequences"), ("busy", C_BUSY, "Busy test sequences")]:
        sub = [s for s in mseqs if s["broad_category"] == cat]
        if sub:
            ax.scatter(
                [s["recall"] * 100 for s in sub],
                [s["ap50"] * 100 for s in sub],
                s=[min(360, max(35, s["frames"] / 4.0)) for s in sub],
                c=col, alpha=0.78, edgecolors="white", lw=0.8, label=f"{lbl} (n={len(sub)})",
            )
    # Annotate key distinct flagship sequences cleanly without overlap
    label_offsets = {
        ("MIDGARD", "countryside-natural__south-fisheye"): ("MIDGARD", (4, 6)),
        ("LRDD_v1", "DRONE_020_-_Trim__000000-001371"): ("LRDD-020", (5, -10)),
        ("DroneDetectionData-training", "campus"): ("DDD campus", (-58, 8)),
        ("ARD-MAV", "phantom66"): ("phantom66", (-60, 6)),
        ("ARD-MAV", "phantom77"): ("phantom77", (-60, 5)),
        ("LRDD_v1", "DRONE_25__000969-001513"): ("DRONE_25", (-62, -12)),
        ("MMFW-UAV", "Fixed-wing-UAV-B__Bottom_Up__Wide_Imgs"): ("MMFW-B + phantom16/60", (-125, -4)),
    }
    for s in mseqs:
        key = (s["dataset"], s["sequence"])
        if key in label_offsets:
            tag, (dx_o, dy_o) = label_offsets[key]
            ax.annotate(
                tag,
                (s["recall"] * 100, s["ap50"] * 100),
                xytext=(dx_o, dy_o),
                textcoords="offset points",
                fontsize=7.8,
                fontweight="bold" if key[0] in ("MIDGARD", "MMFW-UAV", "DroneDetectionData-training") else "normal",
                alpha=0.9,
                arrowprops={"arrowstyle": "-", "color": "#666666", "lw": 0.6},
            )
    ax.set_xlim(-3, 105)
    ax.set_ylim(-3, 105)
    ax.set_xlabel("Sequence Recall (%)")
    ax.set_ylabel("Sequence AP50 (%)")
    ax.set_title("40 Multi-Frame Test Sequences (size = length)", fontweight="bold")
    ax.legend(fontsize=8.5, loc="lower right")

    fig.suptitle("Apollo Run 9 — Held-Out Test Split (11,384 pairs) Sky vs. Busy Performance", fontsize=14, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.94])
    fig.savefig(RUN9_RPT / "fig3_run9_test_sky_vs_busy.png")
    plt.close(fig)


# ------------------------------------------------------------------------- Mode-2 Charts


def build_mode2_charts(m2_test: dict) -> None:
    MODE2_RPT.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(l) for l in (MODE2_DIR / "metrics.jsonl").open() if l.strip()]
    eps = np.array([r["epoch"] for r in rows], dtype=np.int64)

    # Fig 1: Losses & 35-Epoch Val AP50 Curves
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), dpi=200)
    ax = axes[0]
    _style_ax(ax)
    ax.plot(eps, [r["train_loss"] for r in rows], "o-", color="#111111", lw=2.2, ms=3.5, label="Total Train Loss")
    ax.plot(eps, [r["train_parts"]["box"] for r in rows], "--", color=C_SKY, lw=1.8, label="Box (NWD + IoU²)")
    ax.plot(eps, [r["train_parts"]["objectness"] for r in rows], "-.", color=C_BUSY, lw=1.8, label="Objectness BCE")
    ax.plot(eps, [r["train_parts"]["cls"] for r in rows], ":", color=C_REF, lw=1.8, label="Class BCE")
    ax.axvline(13, color=C_WARN, ls="--", lw=1.3, label="Selected Epoch 13 (step 8,125)")
    ax.set_yscale("log")
    ax.set_title("Mode-2 Run 7 Training Losses (35 Epochs × 80k Crops, AdamW)", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Loss (log scale)")
    ax.legend(fontsize=9)

    ax = axes[1]
    _style_ax(ax)
    for k, col, lbl in [
        ("bbox/AP50", "#111111", "Overall AP50 (4,096 val crops)"),
        ("ap50_sky", C_SKY, "Sky Crops AP50"),
        ("ap50_native_324", C_ALL, "Native 324×324 Crops AP50"),
        ("ap50_looming", C_REF, "Looming Multi-Scale AP50"),
        ("ap50_busy", C_BUSY, "Busy Clutter Crops AP50"),
        ("ap50_tiny_lt_0.83pct_16px", C_GRAY, "Tiny (<0.83% horizW / 16px)"),
    ]:
        ax.plot(eps, [r["val"][k] * 100.0 for r in rows], lw=1.9 if k != "bbox/AP50" else 2.5, color=col, label=lbl)
    ax.axvline(13, color=C_WARN, ls="--", lw=1.3, label="Selected Ep 13 (63.29% AP50)")
    ax.set_title("Mode-2 Run 7 Validation AP50 Across Regimes", fontweight="bold")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("AP50 (%)")
    ax.set_ylim(5, 85)
    ax.legend(fontsize=8.5, loc="lower right")

    fig.tight_layout()
    fig.savefig(MODE2_RPT / "fig1_mode2_losses_and_val_curves.png")
    plt.close(fig)

    # Fig 2: Held-out Test Multi-Frame Causal Tracking (Sky vs Busy, Image-Plane vs Ego-Compensated)
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.8), dpi=200)
    ip = m2_test["multi_frame_tracking"]["image_plane_kalman"]
    ego = m2_test["multi_frame_tracking"]["ego_compensated_kalman"]

    ax = axes[0]
    _style_ax(ax)
    cats = [
        ("Sky Surv.", ip["by_background"]["sky"]["mean_survival_pct"] * 100, ego["by_background"]["sky"]["mean_survival_pct"] * 100),
        ("Busy Surv.", ip["by_background"]["busy"]["mean_survival_pct"] * 100, ego["by_background"]["busy"]["mean_survival_pct"] * 100),
        ("Sky Recall", ip["by_background"]["sky"]["target_recall"] * 100, ego["by_background"]["sky"]["target_recall"] * 100),
        ("Busy Recall", ip["by_background"]["busy"]["target_recall"] * 100, ego["by_background"]["busy"]["target_recall"] * 100),
        ("Sky Prec.", ip["by_background"]["sky"]["in_track_precision"] * 100, ego["by_background"]["sky"]["in_track_precision"] * 100),
        ("Busy Prec.", ip["by_background"]["busy"]["in_track_precision"] * 100, ego["by_background"]["busy"]["in_track_precision"] * 100),
    ]
    x = np.arange(len(cats))
    b1 = ax.bar(x - 0.18, [c[1] for c in cats], 0.36, color=C_SKY, label="Image-Plane Kalman (0 ms align)")
    b2 = ax.bar(x + 0.18, [c[2] for c in cats], 0.36, color=C_ALL, label="Ego-Compensated Kalman (IMU proxy)")
    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 1.0, f"{h:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels([c[0] for c in cats], fontsize=9)
    ax.set_ylim(0, 110)
    ax.set_ylabel("Percent (%)")
    ax.set_title("40 Multi-Frame Test Flights (9,342 fr): Causal Mode-2 Tracking", fontweight="bold")
    ax.legend(fontsize=8.5, loc="lower right")

    # Panel 2: Stacked State Budget (LOCKED / COASTING / LOST)
    ax = axes[1]
    _style_ax(ax)
    groups = [
        ("IP\nAll", ip["overall"]),
        ("IP\nSky", ip["by_background"]["sky"]),
        ("IP\nBusy", ip["by_background"]["busy"]),
        ("Ego\nAll", ego["overall"]),
        ("Ego\nSky", ego["by_background"]["sky"]),
        ("Ego\nBusy", ego["by_background"]["busy"]),
    ]
    gx = np.arange(len(groups))
    lck = [g[1]["frame_weighted_locked_pct"] * 100 for g in groups]
    cst = [g[1]["frame_weighted_coasting_pct"] * 100 for g in groups]
    lst = [g[1]["frame_weighted_lost_pct"] * 100 for g in groups]
    ax.bar(gx, lck, 0.52, color=C_ALL, label="LOCKED")
    ax.bar(gx, cst, 0.52, bottom=lck, color=C_BUSY, label="COASTING (<=1s dropout)")
    ax.bar(gx, lst, 0.52, bottom=np.array(lck) + np.array(cst), color=C_WARN, label="LOST (>1s dropout)")
    for i_g in range(len(groups)):
        ax.text(gx[i_g], lck[i_g] * 0.5, f"{lck[i_g]:.1f}%", ha="center", va="center", color="white", fontsize=8.5, fontweight="bold")
    ax.set_xticks(gx)
    ax.set_xticklabels([g[0] for g in groups], fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Share of Tracked Frames (%)")
    ax.set_title("Hysteresis State Breakdown Across Held-Out Flights", fontweight="bold")
    ax.legend(fontsize=8.5, loc="upper right")

    fig.tight_layout()
    fig.savefig(MODE2_RPT / "fig2_mode2_test_sky_vs_busy_tracking.png")
    plt.close(fig)

    # Fig 3: Bearing Error & Jitter (% FOV / 1D frame size) + Singletons
    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6), dpi=200)
    ax = axes[0]
    _style_ax(ax)
    items_j = [
        ("Sky Err p50\n(% horizW)", ip["by_background"]["sky"]["raw_err_x_p50_pct_horizW"], ip["by_background"]["sky"]["kal_err_x_p50_pct_horizW"], ego["by_background"]["sky"]["kal_err_x_p50_pct_horizW"]),
        ("Busy Err p50\n(% horizW)", ip["by_background"]["busy"]["raw_err_x_p50_pct_horizW"], ip["by_background"]["busy"]["kal_err_x_p50_pct_horizW"], ego["by_background"]["busy"]["kal_err_x_p50_pct_horizW"]),
        ("Sky Jitter RMS\n(%W/fr, incl. coast)", ip["by_background"]["sky"]["raw_jitter_rms_x_pct_horizW"], ip["by_background"]["sky"]["kal_jitter_rms_x_pct_horizW"], ego["by_background"]["sky"]["kal_jitter_rms_x_pct_horizW"]),
        ("Busy Jitter RMS\n(%W/fr, incl. coast)", ip["by_background"]["busy"]["raw_jitter_rms_x_pct_horizW"], ip["by_background"]["busy"]["kal_jitter_rms_x_pct_horizW"], ego["by_background"]["busy"]["kal_jitter_rms_x_pct_horizW"]),
    ]
    jx = np.arange(len(items_j))
    w = 0.25
    ax.bar(jx - w, [it[1] for it in items_j], w, color=C_BUSY, label="Raw b1 Hits (hit->hit)")
    ax.bar(jx, [it[2] for it in items_j], w, color=C_SKY, label="Image-Plane Kalman (all active)")
    ax.bar(jx + w, [it[3] for it in items_j], w, color=C_ALL, label="Ego-Comp. Kalman (all active)")
    for idx_j, it in enumerate(items_j):
        ax.text(jx[idx_j] - w, it[1] + 0.02, f"{it[1]:.2f}", ha="center", fontsize=7.5)
        ax.text(jx[idx_j], it[2] + 0.02, f"{it[2]:.2f}", ha="center", fontsize=7.5)
        ax.text(jx[idx_j] + w, it[3] + 0.02, f"{it[3]:.2f}", ha="center", fontsize=7.5)
    ax.set_xticks(jx)
    ax.set_xticklabels([it[0] for it in items_j], fontsize=9)
    ax.set_ylabel("% of 1920 Horizontal Frame Width")
    ax.set_title("Bearing Error & Frame-to-Frame Jitter (% horizW)", fontweight="bold")
    ax.legend(fontsize=8.5)

    # Panel 2: Singletons (+/-5% horizW handoff jitter)
    ax = axes[1]
    _style_ax(ax)
    sng = m2_test["singletons_perturbed_handoff"]
    sbucks = [k for k in ("overall", "sky", "busy") if k in sng]
    sx = np.arange(len(sbucks))
    ax.bar(sx - 0.24, [(sng[k]["ap50_ext"] or 0) * 100 for k in sbucks], 0.24, color=C_REF, label="AP50 (ext IoU)")
    ax.bar(sx, [(sng[k]["recall_at_0.25"] or 0) * 100 for k in sbucks], 0.24, color=C_ALL, label="Recall @0.25")
    ax.bar(sx + 0.24, [(sng[k]["precision_at_0.25"] or 0) * 100 for k in sbucks], 0.24, color=C_SKY, label="Precision @0.25")
    for idx_s, k in enumerate(sbucks):
        for off, field in [(-0.24, "ap50_ext"), (0.0, "recall_at_0.25"), (0.24, "precision_at_0.25")]:
            v = (sng[k][field] or 0) * 100
            ax.text(sx[idx_s] + off, v + 1.0, f"{v:.1f}%", ha="center", fontsize=8, fontweight="bold")
    ax.set_xticks(sx)
    ax.set_xticklabels([f"{k.upper()}\n(n={sng[k]['crops']})" for k in sbucks], fontsize=9)
    ax.set_ylim(0, 105)
    ax.set_ylabel("Percent (%)")
    ax.set_title("2,033 Held-Out Singletons (±5% horizW Lock Jitter Check)", fontweight="bold")
    ax.legend(fontsize=8.5)

    fig.tight_layout()
    fig.savefig(MODE2_RPT / "fig3_mode2_bearing_error_jitter_and_singletons.png")
    plt.close(fig)


# ------------------------------------------------------------------------- Markdown Report Builders


def _pct_str(v: float | None) -> str:
    return f"{v * 100:.2f}%" if v is not None else "—"


def _num_str(v: float | None, fmt: str = ".3f") -> str:
    return f"{v:{fmt}}" if v is not None else "—"


def write_run9_markdown(run9_val: dict, run9_test: dict, w32_val: dict, w32_test: dict) -> str:
    t = run9_test
    v = run9_val
    wt_sky = w32_test["scopes"]["full"]["w32_best"]["by_box_background"]["sky"]
    wt_busy = w32_test["scopes"]["full"]["w32_best"]["by_box_background"]["busy"]
    wt_emp = w32_test["scopes"]["full"]["w32_best"]["confirmed_empty"]

    md = f"""# Apollo Run 9 — Training Losses, Val vs. Held-Out Test Metrics, Sky vs. Busy Efficacy & Video Showcase

**Model:** `apollo-aot-paired-v1` (Frozen CamFlow bottom-center alignment -> `W32` HRNet-W32 full-frame `1920×1216` proposal heatmap @ `step 160,000` [`best.pt`, Epoch 5 paused at `166,670`] -> Top-3 `512×512` windows [`26.67%` of `1920` horizontal width × `42.11%` of `1216` vertical height] -> `W48` HRNet-W48 paired-crop detector @ `step 146,875` [`best.pt`, 25-epoch run ending at `156,250`]).
**Evaluation protocol:** Whole-recording split (`seed=20261211`, zero sequence leakage); `score >= 0.35`, `NMS IoU 0.50`, extended match `IoU >= 0.50` (`min_match_area=100`).

---

## 1. Training Loss Schedules & Validation Progression

![Run 9 Losses and Learning Rate](fig1_run9_losses_and_lr.png)

- **W32 Full-Frame Heatmap (`1..166,670` steps across 3 DDP H200s, `focal_heatmap_loss`):** Converged cleanly after replacing dual-denominator normalization (`w32/best.pt` selected at `step 160,000`, `84.25%` 256-pair center coverage). Epoch 5 final steps (`166,670`) over-sharpened `sky` confidence at the cost of `busy` tiny targets, making `step 160,000` the superior operating checkpoint.
- **W48 Paired Crop Detector (`1..156,250` steps, 16 crops/step, SGD cosine lr `0.012 → 1.2e-6`):** Total loss dropped smoothly from `6.58` (`step 1`) to `~0.67` (`step 156,250`), with classification CE converging below `0.01`. Peak stratified 256-pair `val` AP50 was **`66.66%`** at `step 146,875` (`w48/best.pt`).

![Run 9 Val vs Test Generalization](fig2_run9_val_vs_test_overview.png)

---

## 2. Full `val` (`9,590` pairs) vs. Held-Out `test` (`{t['pairs_evaluated']:,}` pairs)

| Metric (`W32@160k + W48@146.9k`, `1920×1216`, `score >= 0.35`) | Full `val` (`9,590` pairs, `12,981` GT) | Held-Out `test` (`{t['pairs_evaluated']:,}` pairs, `{t['totals']['gt']:,}` GT) |
| --- | ---: | ---: |
| **W32 Top-3 Center Coverage `@512` (`26.67%W × 42.11%H`)** | {_pct_str(v['proposal_top3_center_coverage'])} | **{_pct_str(t['proposal_top3_center_coverage'])}** |
| **W32 Top-3 Whole-Box Coverage `@512`** | {_pct_str(v['proposal_top3_whole_box_coverage'])} | **{_pct_str(t['proposal_top3_whole_box_coverage'])}** |
| **End-to-End AP50 (`IoU >= 0.50`)** | {_pct_str(v['ap50'])} | **{_pct_str(t['ap50'])}** |
| **Recall (`score >= 0.35`)** | {_pct_str(v['recall'])} | **{_pct_str(t['recall'])}** (`{t['totals']['tp']:,}` TP / `{t['totals']['fn']:,}` FN) |
| **Precision (`score >= 0.35`)** | {_pct_str(v['precision'])} | **{_pct_str(t['precision'])}** (`{t['totals']['fp']:,}` FP) |
| **False Positives / Frame** | {v['false_positives_per_scoreable_frame']:.3f} | **{t['false_positives_per_scoreable_frame']:.3f}** |
| **Class Swaps (`bird` ↔ `non-bird`)** | {v['totals'].get('bird_as_non-bird',0)} + {v['totals'].get('non-bird_as_bird',0)} = 38 | **{t['totals'].get('bird_as_non-bird',0)} + {t['totals'].get('non-bird_as_bird',0)}** |

---

## 3. Sky vs. Busy Background Efficacy on Held-Out `test`

![Run 9 Sky vs Busy Test Breakdown](fig3_run9_test_sky_vs_busy.png)

### A. W32 Heatmap Proposal Coverage (`test` Per-Box Annular Sky vs. Busy)

| Box BG | GT Boxes | Top-1 `@512` | Top-3 `@512` | Top-5 `@512` | Top-10 `@512` | Top-3 `@324` (`16.88%W`) | `p_target` p50 | `p_max_bg` p50 | Uncontested Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`sky`** | {wt_sky['gt']:,} | {_pct_str(wt_sky['coverage']['top1_center_512'])} | **{_pct_str(wt_sky['coverage']['top3_center_512'])}** | {_pct_str(wt_sky['coverage']['top5_center_512'])} | {_pct_str(wt_sky['coverage']['top10_center_512'])} | {_pct_str(wt_sky['coverage']['top3_center_324'])} | {wt_sky['p_target_p50']:.3f} | {wt_sky['p_max_bg_p50']:.3f} | {_pct_str(wt_sky['uncontested_top1_rate'])} |
| **`busy`** | {wt_busy['gt']:,} | {_pct_str(wt_busy['coverage']['top1_center_512'])} | **{_pct_str(wt_busy['coverage']['top3_center_512'])}** | {_pct_str(wt_busy['coverage']['top5_center_512'])} | {_pct_str(wt_busy['coverage']['top10_center_512'])} | {_pct_str(wt_busy['coverage']['top3_center_324'])} | {wt_busy['p_target_p50']:.3f} | {wt_busy['p_max_bg_p50']:.3f} | {_pct_str(wt_busy['uncontested_top1_rate'])} |

- **Confirmed-empty `test` frames ({wt_emp['frames']}):** max peak `p50 = {_num_str(wt_emp.get('max_peak_p50'))}`, `>= 0.35`: `{_pct_str(wt_emp.get('frac_ge_0.35'))}`.

### B. End-to-End W48 Detection on Held-Out `test` (`by_background` & `by_box_background`)

| Granularity & Slice | Frames / GT | AP50 | Recall | Precision | FP / Frame | Top-3 Center Cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Frame `sky`** | {t['by_background']['sky']['frames']:,} fr / {t['by_background']['sky']['gt']:,} GT | **{_pct_str(t['by_background']['sky']['ap50'])}** | {_pct_str(t['by_background']['sky']['recall'])} | {_pct_str(t['by_background']['sky']['precision'])} | {t['by_background']['sky']['false_positives_per_scoreable_frame']:.3f} | {_pct_str(t['by_background']['sky']['proposal_top3_center_coverage'])} |
| **Frame `busy`** | {t['by_background']['busy']['frames']:,} fr / {t['by_background']['busy']['gt']:,} GT | **{_pct_str(t['by_background']['busy']['ap50'])}** | {_pct_str(t['by_background']['busy']['recall'])} | {_pct_str(t['by_background']['busy']['precision'])} | {t['by_background']['busy']['false_positives_per_scoreable_frame']:.3f} | {_pct_str(t['by_background']['busy']['proposal_top3_center_coverage'])} |
| **Frame `no_boxes`** | {t['by_background']['no_boxes']['frames']:,} fr / 0 GT | — | — | — | {t['by_background']['no_boxes']['false_positives_per_scoreable_frame']:.3f} | — |
| **Box `sky` (annular)** | {t['by_box_background']['sky']['gt']:,} GT | **{_pct_str(t['by_box_background']['sky']['ap50'])}** | {_pct_str(t['by_box_background']['sky']['recall'])} | {_pct_str(t['by_box_background']['sky']['precision'])} | — | {_pct_str(t['by_box_background']['sky']['proposal_top3_center_coverage'])} |
| **Box `busy` (annular)** | {t['by_box_background']['busy']['gt']:,} GT | **{_pct_str(t['by_box_background']['busy']['ap50'])}** | {_pct_str(t['by_box_background']['busy']['recall'])} | {_pct_str(t['by_box_background']['busy']['precision'])} | — | {_pct_str(t['by_box_background']['busy']['proposal_top3_center_coverage'])} |

### C. Major Multi-Frame Held-Out `test` Sequences (`>= 120` frames)

| Sequence | BG | Frames | GT | Top-3 Center Cov | AP50 | Recall | Precision | FP/Frame |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    for s in t["multi_frame_sequences"]:
        if s["frames"] >= 120:
            md += (
                f"| `{s['dataset']}/{s['sequence']}` | {s['broad_category']} | {s['frames']} | {s['gt']} | "
                f"{_pct_str(s['top3_center_coverage'])} | **{_pct_str(s['ap50'])}** | {_pct_str(s['recall'])} | "
                f"{_pct_str(s['precision'])} | {s['fp_per_frame']:.3f} |\n"
            )

    md += """
---

## 4. Video Visualization of Heatmap & Bounding-Box Inference (`test` Set)

- **MP4 Video:** `run9-test-heatmap-bbox-sky-vs-busy-7panel.mp4` (`1080p`, `12 fps`, H.264 `yuv420p`, `6` chaptered `90`-frame held-out `test` clips: `3 SKY` + `3 BUSY`)
- Each frame shows: (1) CamFlow aligned overlay, (2) W32 stride-8 objectness heatmap + top-3 `512×512` windows (`26.67% horizW × 42.11% vertH`), (3) full-frame W48 detections vs GT, (4–6) all three W48 `512×512` proposal crops (`#1`, `#2`, `#3`, color-matched to Panel 2), and (7) square zoomed target detail.

![Run 9 Test Set 6-Clip Contact Sheet](contact_sheet_run9_test.png)
"""
    (RUN9_RPT / "RUN_9_REPORT.md").write_text(md)
    return md


def write_mode2_markdown(m2_test: dict) -> str:
    rows = [json.loads(l) for l in (MODE2_DIR / "metrics.jsonl").open() if l.strip()]
    ep13 = rows[12]
    ep35 = rows[-1]
    ip = m2_test["multi_frame_tracking"]["image_plane_kalman"]
    ego = m2_test["multi_frame_tracking"]["ego_compensated_kalman"]
    sng = m2_test["singletons_perturbed_handoff"]

    md = (
        f"""# Mode-2 Run 7 (`336×336` Crop Detector) — Losses, Causal Target-Locked Test Tracking, Sky vs. Busy & Video Showcase

**Model:** `gray1-crop336-convnext-tiny-yolox-mode2` (`best_checkpoint.pt` / `gray-boxes-b1-small.onnx`, selected **Epoch 13 of 35**, `step 8,125`).
**Input / Crop Geometry:** `1 × 336 × 336` single-frame grayscale (`324 × 324` content = `16.88%` of `1920` horizontal width × `26.64%` of `1216` vertical height + `6 px` `114`-padded border), scaling dynamically up to `1216 × 1216` on looming close targets.
**ONNX Parity Verified (`b1` vs PyTorch CUDA FP32):** startup 16 crops `max_score_delta = {m2_test['parity']['max_score_delta']:.3e}`, `max_box_delta_px = {m2_test['parity']['max_box_delta_px']:.3e}`; live test-crop audit ({m2_test['parity'].get('real_crop_audit_count')} crops) `max_score_delta = {_num_str(m2_test['parity'].get('real_crop_max_score_delta'), '.3e')}`.

---

## 1. Training Losses & 35-Epoch Validation Curves

![Mode-2 Losses and Validation AP50](fig1_mode2_losses_and_val_curves.png)

| Validation Metric (`4,096`-crop `val` suite: `1,536` native + `1,024` looming + `1,536` empty) | Selected Epoch 13 (`step 8,125`) | Final Epoch 35 (`step 21,875`) |
| --- | ---: | ---: |
| **Overall `bbox/AP50`** | **{_pct_str(ep13['val']['bbox/AP50'])}** | {_pct_str(ep35['val']['bbox/AP50'])} |
| **Native `324×324` AP50 (`16.88%W × 26.64%H`)** | **{_pct_str(ep13['val']['ap50_native_324'])}** | {_pct_str(ep35['val']['ap50_native_324'])} |
| **Looming Multi-Scale AP50 (`S in [360, 1216]`)** | **{_pct_str(ep13['val']['ap50_looming'])}** | {_pct_str(ep35['val']['ap50_looming'])} |
| **`sky` Crop AP50** | **{_pct_str(ep13['val']['ap50_sky'])}** | {_pct_str(ep35['val']['ap50_sky'])} |
| **`busy` Crop AP50** | **{_pct_str(ep13['val']['ap50_busy'])}** | {_pct_str(ep35['val']['ap50_busy'])} |
| **Tiny (`< 0.83%` of `1920` horizW / `16 px`) AP50** | {_pct_str(ep13['val']['ap50_tiny_lt_0.83pct_16px'])} | {_pct_str(ep35['val']['ap50_tiny_lt_0.83pct_16px'])} |
| **Recall / Precision (`score >= 0.50`)** | **64.55% / 78.47%** | 65.19% / 77.61% |
| **Recall / Precision (`score >= 0.20`)** | **67.21% / 71.41%** | 66.29% / 75.04% |
| **Empty-Crop FP Rate (`@0.50` / `@0.20`)** | 5.40% / 10.61% | 5.76% / 7.73% |
| **Median Center Err (`% horizW` / `% vertH`)** | **0.0894% / 0.0999%** | 0.0883% / 0.1009% |

---

## 2. Held-Out `test` Causal Target-Locked Tracking (`40` Multi-Frame Sequences, `9,342` Frames)

**Causal Protocol (Zero Future/GT Leakage):** Only the primary target box on launch frame $t_0$ initializes $(x_0, y_0, w_0, h_0)$ with $v_0 = 0$; GT is strictly hidden from $t > t_0$ onward. Hysteresis thresholds: `score >= 0.25` inside dynamic $3\\sigma$ Kalman gate -> `LOCKED`; up to `15` frames (`1.0 s`) coasting with `0.85` velocity damping -> `COASTING`; `> 15` consecutive misses -> `LOST`.

![Mode-2 Sky vs Busy Causal Tracking](fig2_mode2_test_sky_vs_busy_tracking.png)

| Tracking Mode & Sequence Background | Unbroken Lock Survival (`1.0s` / `15f`) | Coast Sensitivity (`5f` / `30f`) | `LOCKED` Frame Share | In-Track Recall | In-Track Precision | In-Crop AP50 | Dropout Bridged (`<=1% horizW`) | Hijacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Image-Plane Kalman · Overall ({ip['overall']['sequences']} seqs)** | **{_pct_str(ip['overall']['mean_survival_pct'])}** | {_pct_str(ip['overall']['mean_survival_pct_5f'])} / {_pct_str(ip['overall']['mean_survival_pct_30f'])} | {_pct_str(ip['overall']['frame_weighted_locked_pct'])} | {_pct_str(ip['overall']['target_recall'])} | {_pct_str(ip['overall']['in_track_precision'])} | {_pct_str(ip['overall']['in_crop_ap50_ext'])} | {_pct_str(ip['overall']['coast_bridged_within_1pct_horizW'])} | {ip['overall']['hijacks']} |
| **Image-Plane Kalman · `sky` ({ip['by_background']['sky']['sequences']} seqs)** | **{_pct_str(ip['by_background']['sky']['mean_survival_pct'])}** | {_pct_str(ip['by_background']['sky']['mean_survival_pct_5f'])} / {_pct_str(ip['by_background']['sky']['mean_survival_pct_30f'])} | {_pct_str(ip['by_background']['sky']['frame_weighted_locked_pct'])} | {_pct_str(ip['by_background']['sky']['target_recall'])} | {_pct_str(ip['by_background']['sky']['in_track_precision'])} | {_pct_str(ip['by_background']['sky']['in_crop_ap50_ext'])} | {_pct_str(ip['by_background']['sky']['coast_bridged_within_1pct_horizW'])} | {ip['by_background']['sky']['hijacks']} |
| **Image-Plane Kalman · `busy` ({ip['by_background']['busy']['sequences']} seqs)** | **{_pct_str(ip['by_background']['busy']['mean_survival_pct'])}** | {_pct_str(ip['by_background']['busy']['mean_survival_pct_5f'])} / {_pct_str(ip['by_background']['busy']['mean_survival_pct_30f'])} | {_pct_str(ip['by_background']['busy']['frame_weighted_locked_pct'])} | {_pct_str(ip['by_background']['busy']['target_recall'])} | {_pct_str(ip['by_background']['busy']['in_track_precision'])} | {_pct_str(ip['by_background']['busy']['in_crop_ap50_ext'])} | {_pct_str(ip['by_background']['busy']['coast_bridged_within_1pct_horizW'])} | {ip['by_background']['busy']['hijacks']} |
| **Ego-Compensated (IMU Proxy) · Overall** | **{_pct_str(ego['overall']['mean_survival_pct'])}** | {_pct_str(ego['overall']['mean_survival_pct_5f'])} / {_pct_str(ego['overall']['mean_survival_pct_30f'])} | {_pct_str(ego['overall']['frame_weighted_locked_pct'])} | {_pct_str(ego['overall']['target_recall'])} | {_pct_str(ego['overall']['in_track_precision'])} | {_pct_str(ego['overall']['in_crop_ap50_ext'])} | {_pct_str(ego['overall']['coast_bridged_within_1pct_horizW'])} | {ego['overall']['hijacks']} |
| **Ego-Compensated (IMU Proxy) · `sky`** | **{_pct_str(ego['by_background']['sky']['mean_survival_pct'])}** | {_pct_str(ego['by_background']['sky']['mean_survival_pct_5f'])} / {_pct_str(ego['by_background']['sky']['mean_survival_pct_30f'])} | {_pct_str(ego['by_background']['sky']['frame_weighted_locked_pct'])} | {_pct_str(ego['by_background']['sky']['target_recall'])} | {_pct_str(ego['by_background']['sky']['in_track_precision'])} | {_pct_str(ego['by_background']['sky']['in_crop_ap50_ext'])} | {_pct_str(ego['by_background']['sky']['coast_bridged_within_1pct_horizW'])} | {ego['by_background']['sky']['hijacks']} |
| **Ego-Compensated (IMU Proxy) · `busy`** | **{_pct_str(ego['by_background']['busy']['mean_survival_pct'])}** | {_pct_str(ego['by_background']['busy']['mean_survival_pct_5f'])} / {_pct_str(ego['by_background']['busy']['mean_survival_pct_30f'])} | {_pct_str(ego['by_background']['busy']['frame_weighted_locked_pct'])} | {_pct_str(ego['by_background']['busy']['target_recall'])} | {_pct_str(ego['by_background']['busy']['in_track_precision'])} | {_pct_str(ego['by_background']['busy']['in_crop_ap50_ext'])} | {_pct_str(ego['by_background']['busy']['coast_bridged_within_1pct_horizW'])} | {ego['by_background']['busy']['hijacks']} |

---

## 3. Bearing Accuracy, Coasting Snap-Back Jitter & Perturbed Singleton Check

![Mode-2 Bearing Jitter and Singletons](fig3_mode2_bearing_error_jitter_and_singletons.png)

- **Bearing Error (`% of 1920 horizW` / `% of 1216 vertH`):** Across active `Image-Plane Kalman` frames, median bearing error is **`{_num_str(ip['by_background']['sky']['kal_err_x_p50_pct_horizW'], '.3f')}%` horizW / `{_num_str(ip['by_background']['sky']['kal_err_y_p50_pct_vertH'], '.3f')}%` vertH** on `sky` (`p90 = {_num_str(ip['by_background']['sky']['kal_err_x_p90_pct_horizW'], '.2f')}%` horizW) and **`{_num_str(ip['by_background']['busy']['kal_err_x_p50_pct_horizW'], '.3f')}%` horizW / `{_num_str(ip['by_background']['busy']['kal_err_y_p50_pct_vertH'], '.3f')}%` vertH** on `busy` (`p90 = {_num_str(ip['by_background']['busy']['kal_err_x_p90_pct_horizW'], '.2f')}%` horizW skewed high by `533` multi-drone distractor switches on `campus`).
- **Why Active-Frame Kalman Jitter (`1.651%`) Exceeds Consecutive Hit-Only Jitter (`0.862%`):** Consecutive raw-hit RMS only measures frames where `b1` fired back-to-back (`0.378% horizW` on continuous `busy` locks; `1.084% horizW` on `sky`), whereas active-frame Kalman RMS includes prediction drift during `COASTING` dropouts and re-acquisition snap jumps when `b1` locks back on (`kal_jitter_rms_x`: `0.422%` on `busy`, `2.092%` on `sky`). On continuous flights without `COASTING` drops (`phantom13/16/36/60/66`, `DRONE_25`), median Kalman bearing accuracy stays at `0.020%–0.111% horizW` (`0.4–2.1 px`).
- **Why Pure Image-Plane Outperformed CamFlow Ego-Compensation Here:** Visual affine alignment in bottom-60% ROIs drifted on uniform sky (`AOD-4/yt_9XNkOEdAvbo`: `29.6% -> 3.3%` survival) and foreground rotor clutter (`MIDGARD`, `phantom13`), making pure image-plane Kalman stronger (`79.9%` `sky` / `65.6%` `busy` vs `76.6%` / `55.1%`). On the real aircraft, hardware gyro IMU rates avoid visual-flow failures.
- **Held-Out Singleton Perturbed Handoff Check (`{sng['overall']['crops']:,}` stills with ±`5.0% horizW` / ±`96 px` initial lock jitter):** Overall AP50 **`{_pct_str(sng['overall']['ap50_ext'])}`**, `recall@0.25 = {_pct_str(sng['overall']['recall_at_0.25'])}`, `precision@0.25 = {_pct_str(sng['overall']['precision_at_0.25'])}` (`sky`: `{_pct_str(sng.get('sky', {}).get('ap50_ext'))}` AP50 / `{_pct_str(sng.get('sky', {}).get('recall_at_0.25'))}` recall; `busy`: `{_pct_str(sng.get('busy', {}).get('ap50_ext'))}` AP50 / `{_pct_str(sng.get('busy', {}).get('recall_at_0.25'))}` recall; `11` confirmed-empty `no_boxes` crops had `{_pct_str(sng['overall']['empty_fp_rate_at_0.50'])}` FP `@0.50`).

### Major Multi-Frame Held-Out `test` Sequences (`>= 120` frames, Image-Plane Kalman)

| Sequence | BG | Frames | Connected GT (`>t0`) | Survival (`1.0s`) | `LOCKED` % | Target Recall | Hijacks | Median Err X (`% horizW`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
"""
    + "".join(
        f"| `{s['dataset']}/{s['sequence']}` | {s['broad_category']} | {s['frames']} | {s['gt_after_t0']} | "
        f"**{_pct_str(s['survival_pct'])}** | {_pct_str(s['locked_pct'])} | {_pct_str(s['target_recall'])} | "
        f"{s['hijacks']} | {_num_str(s['kal_err_x_p50_pct_horizW'], '.3f')}% |\n"
        for s in ip["per_sequence"]
        if s["frames"] >= 120
    )
    + f"""

---

## 4. Video Visualization of Causal Crop Inference, YOLOX Heatmap & Smoothed Bearing

- **MP4 Video:** `mode2-run7-test-locked-tracker-sky-vs-busy.mp4` (`1080p`, `12 fps`, H.264 `yuv420p`, `6` chaptered `90`-frame held-out `test` clips: `3 SKY` + `3 BUSY`)
- Each frame displays: (left) full `1920×1216` view with causal moving `324×324` (`16.88% horizW × 26.64% vertH`) or looming search window colored by `LOCKED`/`COASTING`/`LOST`, $3\\sigma$ gate circle, raw `b1` boxes, and smoothed bearing crosshair; (top-right) exact `336×336` `b1` input + multi-scale YOLOX spatial confidence heatmap; (bottom) live bearing `% horizW` trajectory with shaded `COASTING` dropout intervals.

![Mode-2 Run 7 Test Set 6-Clip Contact Sheet](contact_sheet_mode2_test.png)
"""
    )
    (MODE2_RPT / "MODE2_RUN7_REPORT.md").write_text(md)
    return md


def main() -> None:
    run9_val = json.loads((RUN9_DIR / "w48/w48-val-full-eval.json").read_text())
    w32_val = json.loads((RUN9_DIR / "w32/w32-sky-busy-efficacy.json").read_text())
    run9_test = json.loads((RUN9_RPT / "run9-test-full-eval.json").read_text())
    w32_test = json.loads((RUN9_RPT / "w32-test-sky-busy-efficacy.json").read_text())
    m2_test = json.loads((MODE2_RPT / "mode2-test-tracking-eval.json").read_text())

    build_run9_charts(run9_val, run9_test, w32_val, w32_test)
    build_mode2_charts(m2_test)
    write_run9_markdown(run9_val, run9_test, w32_val, w32_test)
    write_mode2_markdown(m2_test)
    print("Generated all charts & reports successfully.")


if __name__ == "__main__":
    main()
