#!/usr/bin/env python3
"""Verify showcase MP4 and generate summary charts for W32 v2 random test evaluation."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPORT_DIR = Path(
    os.environ.get(
        "APOLLO_W32_V2_REPORT_DIR",
        str(PROJECT_ROOT / "experiments/run9-checkpoints/w32-v2/random-test-report"),
    )
)
_ARTIFACT_ENV = os.environ.get("APOLLO_ARTIFACT_DIR")
ARTIFACT_DIR = Path(_ARTIFACT_ENV) if _ARTIFACT_ENV else None
EVAL_JSON = REPORT_DIR / "random-test-eval.json"
MP4_PATH = REPORT_DIR / "w32_v2_random_sequences_showcase.mp4"

COLORS = {
    "v2_best": "#2563EB",
    "v2_latest": "#059669",
    "v1_best": "#D97706",
}
LABELS = {
    "v2_best": "W32 v2 best (@63k)",
    "v2_latest": "W32 v2 latest (@166.7k)",
    "v1_best": "W32 v1 best (@160k)",
}
ORDER = ("v2_best", "v2_latest", "v1_best")


def check_mp4() -> dict:
    cap = cv2.VideoCapture(str(MP4_PATH))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open MP4: {MP4_PATH}")
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fourcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
    fourcc = "".join(chr((fourcc_int >> (8 * i)) & 0xFF) for i in range(4))
    ok, first_frame = cap.read()
    cap.release()
    info = {
        "width": width,
        "height": height,
        "fps": round(fps, 3),
        "frame_count": frames,
        "duration_s": round(frames / fps, 2) if fps > 0 else None,
        "fourcc": fourcc,
        "first_frame_ok": bool(ok and first_frame is not None and first_frame.size > 0),
        "size_bytes": MP4_PATH.stat().st_size,
    }
    print("MP4_VERIFIED:", json.dumps(info))
    assert info["first_frame_ok"] and width == 1920 and height == 1080 and frames > 0, info
    return info


def weighted_sub_cov(sub_dict: dict, metric: str = "top3_center_512") -> tuple[float, int]:
    tot_gt = 0
    weighted = 0.0
    for v in sub_dict.values():
        if isinstance(v, dict) and "coverage" in v and v.get("gt", 0) > 0:
            gt = int(v["gt"])
            tot_gt += gt
            weighted += gt * float(v["coverage"][metric])
    return (weighted / tot_gt if tot_gt else 0.0), tot_gt


def make_fig1(data: dict, out_path: Path) -> None:
    sa = data["slice_a_random_1000"]
    models = sa["models"]
    plt.rcParams.update({
        "font.family": "DejaVu Sans",
        "axes.edgecolor": "#CBD5E1",
        "axes.linewidth": 0.9,
        "grid.color": "#E2E8F0",
        "grid.linestyle": "--",
        "grid.linewidth": 0.7,
    })

    fig, axes = plt.subplots(2, 2, figsize=(19, 12.2), dpi=180, facecolor="white")
    fig.subplots_adjust(left=0.07, right=0.97, top=0.89, bottom=0.07, wspace=0.22, hspace=0.30)

    # Panel A: Coverage Ladder & Sky/Busy Top-3 @512
    ax = axes[0, 0]
    cats = ["Top-1\n@512", "Top-3\n@512", "Top-3\nWhole", "Top-3\n@324", "Top-5\n@512", "Sky Top-3\n@512", "Busy Top-3\n@512"]
    x = np.arange(len(cats))
    w = 0.25
    for idx, m in enumerate(ORDER):
        o = models[m]["overall"]
        c = o["coverage"]
        sky_t3 = models[m]["by_box_background"]["sky"]["coverage"]["top3_center_512"]
        busy_t3 = models[m]["by_box_background"]["busy"]["coverage"]["top3_center_512"]
        vals = [
            100 * c["top1_center_512"],
            100 * c["top3_center_512"],
            100 * c["top3_whole_512"],
            100 * c["top3_center_324"],
            100 * c["top5_center_512"],
            100 * sky_t3,
            100 * busy_t3,
        ]
        bars = ax.bar(x + (idx - 1) * w, vals, width=w, color=COLORS[m], label=LABELS[m], edgecolor="white", linewidth=0.6, zorder=3)
        for b, val in zip(bars, vals):
            ax.text(
                b.get_x() + b.get_width() / 2,
                val + 0.8,
                f"{val:.1f}",
                ha="center",
                va="bottom",
                fontsize=7.3,
                rotation=90,
                color="#1E293B",
                fontweight="bold" if idx == 0 else "normal",
            )
    ax.set_xticks(x)
    ax.set_xticklabels(cats, fontsize=9.2)
    ax.set_ylim(45, 111)
    ax.set_ylabel("Coverage (%)", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_title("A. Slice A Coverage Summary & Sky vs. Busy Split (n = 1,321 GT)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.8)

    # Panel B: Angular Size Buckets (% of 1920 H width), Sky vs. Busy
    ax = axes[0, 1]
    sb_keys = [
        ("tiny_lt_0.83pct_16px", "<0.83%\n(n=89/122)"),
        ("small_0.83_to_1.67pct_16_32px", "0.83-1.67%\n(n=147/87)"),
        ("medium_1.67_to_3.33pct_32_64px", "1.67-3.33%\n(n=156/86)"),
        ("large_ge_3.33pct_64px", ">=3.33%\n(n=402/232)"),
    ]
    bx = np.arange(len(sb_keys))
    for m in ORDER:
        sky_vals = [100 * models[m]["by_box_background"]["sky"]["by_size"][k]["coverage"]["top3_center_512"] for k, _ in sb_keys]
        busy_vals = [100 * models[m]["by_box_background"]["busy"]["by_size"][k]["coverage"]["top3_center_512"] for k, _ in sb_keys]
        ax.plot(bx, sky_vals, marker="o", linewidth=2.3, markersize=6.5, color=COLORS[m], linestyle="-", label=f"{LABELS[m]} Sky")
        ax.plot(bx, busy_vals, marker="s", linewidth=2.0, markersize=5.8, color=COLORS[m], linestyle="--", alpha=0.88, markerfacecolor="white", markeredgewidth=1.8, label=f"{LABELS[m]} Busy")

    # Direct clean callout on tiny bucket
    v2b_tiny_sky = 100 * models["v2_best"]["by_box_background"]["sky"]["by_size"][sb_keys[0][0]]["coverage"]["top3_center_512"]
    v1_tiny_sky = 100 * models["v1_best"]["by_box_background"]["sky"]["by_size"][sb_keys[0][0]]["coverage"]["top3_center_512"]
    v2l_tiny_busy = 100 * models["v2_latest"]["by_box_background"]["busy"]["by_size"][sb_keys[0][0]]["coverage"]["top3_center_512"]
    v1_tiny_busy = 100 * models["v1_best"]["by_box_background"]["busy"]["by_size"][sb_keys[0][0]]["coverage"]["top3_center_512"]
    ax.annotate(
        f"Tiny (<0.83% H width):\nSky +{v2b_tiny_sky - v1_tiny_sky:.1f} pts (v2: {v1_tiny_sky:.1f}%->{v2b_tiny_sky:.1f}%)\nBusy +{v2l_tiny_busy - v1_tiny_busy:.1f} pts (v2_latest: {v1_tiny_busy:.1f}%->{v2l_tiny_busy:.1f}%)",
        xy=(0.04, 62.5),
        xytext=(0.28, 66.2),
        fontsize=8.3,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.9),
        arrowprops=dict(arrowstyle="->", color="#475569", lw=1.0),
    )
    ax.set_xticks(bx)
    ax.set_xticklabels([lbl for _, lbl in sb_keys], fontsize=9.0)
    ax.set_xlabel("Max Box Extent (% of 1920 H Width; n = Sky / Busy)", fontsize=9.5, fontweight="bold", color="#0F172A")
    ax.set_ylabel("Top-3 @512 Center Coverage (%)", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_ylim(54, 103)
    ax.set_title("B. Top-3 @512 Coverage by Angular Size Bucket (Sky vs. Busy)", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.grid(True, zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="lower right", ncol=2, frameon=True, facecolor="white", edgecolor="#CBD5E1", fontsize=8.0)

    # Panel C: Per-Dataset + Class Top-3 @512 Center Coverage
    ax = axes[1, 0]
    ds_names = sorted(models["v2_best"]["by_dataset"].keys(), key=lambda dname: weighted_sub_cov(models["v2_best"]["by_dataset"][dname])[0])
    row_labels = []
    row_vals = {m: [] for m in ORDER}
    for ds in ds_names:
        _, n_gt = weighted_sub_cov(models["v2_best"]["by_dataset"][ds])
        short = "DDD-train" if ds == "DroneDetectionData-training" else ds
        row_labels.append(f"{short} (n={n_gt})")
        for m in ORDER:
            cov, _ = weighted_sub_cov(models[m]["by_dataset"][ds])
            row_vals[m].append(100 * cov)

    # Add Bird vs Non-Bird overall
    for cls_name in ("bird", "non-bird"):
        covs = {}
        tot_gt = 0
        for m in ORDER:
            b_sky = models[m]["by_box_background"]["sky"]["by_class"][cls_name]
            b_busy = models[m]["by_box_background"]["busy"]["by_class"][cls_name]
            gt = b_sky["gt"] + b_busy["gt"]
            tot_gt = gt
            cov = (b_sky["gt"] * b_sky["coverage"]["top3_center_512"] + b_busy["gt"] * b_busy["coverage"]["top3_center_512"]) / gt
            covs[m] = 100 * cov
        row_labels.insert(0, f"Class: {cls_name} (n={tot_gt})")
        for m in ORDER:
            row_vals[m].insert(0, covs[m])

    y = np.arange(len(row_labels))
    h = 0.25
    for idx, m in enumerate(ORDER):
        bars = ax.barh(y + (1 - idx) * h, row_vals[m], height=h, color=COLORS[m], label=LABELS[m], edgecolor="white", linewidth=0.5, zorder=3)
        for b, val in zip(bars, row_vals[m]):
            ax.text(val + 0.7, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=7.5, color="#1E293B", fontweight="bold" if idx == 0 else "normal")

    ax.axhline(1.5, color="#64748B", linestyle=":", linewidth=1.3)
    ax.set_yticks(y)
    ax.set_yticklabels(row_labels, fontsize=8.8)
    ax.set_xlim(45, 111)
    ax.set_xlabel("Top-3 @512 Center Coverage (%)", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_title("C. Class (Bird vs. Non-Bird) & Per-Dataset Top-3 @512 Coverage", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.grid(axis="x", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel D: Calibration, Signal-to-Clutter & Misses
    ax = axes[1, 1]
    cal_cats = [
        "p_target\nmedian (x100)",
        "p_max_bg\nmedian (x100)",
        "Uncontested\nTop-1 (%)",
        "Peak <=3.33%W\n(64 px) (%)",
        "Top-3 Prec.\n@512 (%)",
        "Lim-Neg\np_max p50 (x100)",
    ]
    cx = np.arange(len(cal_cats))
    for idx, m in enumerate(ORDER):
        o = models[m]["overall"]
        ln = models[m]["limited_negative"]
        vals = [
            100 * o["p_target_p50"],
            100 * o["p_max_bg_p50"],
            100 * o["uncontested_top1_rate"],
            100 * o["top3_peak_within_64px_3.33pct_horizW"],
            100 * o["top3_proposal_precision_512"],
            100 * ln["max_peak_p50"],
        ]
        bars = ax.bar(cx + (idx - 1) * w, vals, width=w, color=COLORS[m], label=LABELS[m], edgecolor="white", linewidth=0.6, zorder=3)
        for b, val in zip(bars, vals):
            lbl = f"{val/100:.2f}" if cx[list(bars).index(b)] in (0, 1, 5) else f"{val:.1f}%"
            ax.text(b.get_x() + b.get_width() / 2, val + 1.1, lbl, ha="center", va="bottom", fontsize=7.5, rotation=90, color="#1E293B", fontweight="bold" if idx == 0 else "normal")

    mc = sa["misses_count_by_model"]
    ax.text(
        0.98,
        0.96,
        f"Annotated Frames w/ Missed GT (of 977):\nv1 best: {mc['v1_best']} ({100*mc['v1_best']/977:.1f}%)  |  v2 best: {mc['v2_best']} ({100*mc['v2_best']/977:.1f}%)  |  v2 latest: {mc['v2_latest']} ({100*mc['v2_latest']/977:.1f}%)\nLimited-Neg >=0.50 (n=23): 0.0% / 0.0% / 4.3% (v1 / v2_best / v2_latest)",
        transform=ax.transAxes,
        ha="right",
        va="top",
        fontsize=8.2,
        color="#0F172A",
        bbox=dict(boxstyle="round,pad=0.38", facecolor="#F8FAFC", edgecolor="#94A3B8", lw=0.9),
    )
    ax.set_xticks(cx)
    ax.set_xticklabels(cal_cats, fontsize=8.8)
    ax.set_ylim(0, 126)
    ax.set_ylabel("Score x 100 or Percentage (%)", fontsize=10, fontweight="bold", color="#0F172A")
    ax.set_title("D. Heatmap Confidence Calibration, Clutter Separation & Miss Reduction", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.grid(axis="y", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    fig.suptitle(
        "Run 9 W32 v2 vs. W32 v1 — Seeded Random Held-Out Test Sample (Slice A: 1,000 Pairs, Seed = 20261217)",
        fontsize=14.5,
        fontweight="bold",
        color="#0F172A",
        y=0.965,
    )
    fig.text(
        0.5,
        0.930,
        "Exact IEEE FP32 (allow_tf32=False) @ 1920x1216 | 977 Annotated Frames (1,321 GT: 794 Sky, 527 Busy) + 23 Limited-Negative Frames | Stratified Sample (Not Full 11,337-Pair Test)",
        ha="center",
        fontsize=10.2,
        color="#475569",
    )
    fig.savefig(out_path, dpi=180, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print("WROTE:", out_path)


def make_fig2(data: dict, out_path: Path) -> None:
    sc = data["slice_c_random_sequences_8"]
    seqs = sc["sequences"]
    fig, axes = plt.subplots(1, 3, figsize=(21, 9.1), dpi=180, facecolor="white", gridspec_kw={"width_ratios": [1.15, 0.9, 1.05]})
    fig.subplots_adjust(left=0.21, right=0.98, top=0.80, bottom=0.09, wspace=0.16)

    labels_y = []
    for i, s in enumerate(seqs, 1):
        ds = s["dataset"]
        sq = s["sequence"]
        if len(sq) > 26:
            sq = sq[:23] + "..."
        labels_y.append(f"#{i} {ds}/{sq}\n[{s['bg']} | {s['window_frames']}f | dim={s['median_box_pct_horizW']:.2f}%W]")
    y = np.arange(len(seqs))[::-1]
    h = 0.25

    # Panel 1: Top-3 @512 (%) & Top-1 marker
    ax = axes[0]
    for idx, m in enumerate(ORDER):
        t3 = [100 * s["models"][m]["coverage"]["top3_center_512"] for s in seqs]
        t1 = [100 * s["models"][m]["coverage"]["top1_center_512"] for s in seqs]
        bars = ax.barh(y + (1 - idx) * h, t3, height=h, color=COLORS[m], label=f"{LABELS[m]} Top-3", edgecolor="white", linewidth=0.5, zorder=3)
        ax.scatter(t1, y + (1 - idx) * h, marker="D", s=24, facecolor="white", edgecolor="#0F172A", linewidth=1.0, zorder=5, label="Top-1 @512" if idx == 0 else None)
        for b, val in zip(bars, t3):
            ax.text(val + 0.8, b.get_y() + b.get_height() / 2, f"{val:.1f}%", va="center", ha="left", fontsize=7.6, color="#1E293B", fontweight="bold" if idx == 0 else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels(labels_y, fontsize=8.4)
    ax.set_xlim(45, 114)
    ax.set_xlabel("Coverage (%)  [Bars = Top-3 @512, Diamonds = Top-1 @512]", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax.set_title("A. Per-Sequence Coverage", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.grid(axis="x", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles_a, labels_a = ax.get_legend_handles_labels()

    # Panel 2: Longest Consecutive Miss Streak (frames)
    ax = axes[1]
    for idx, m in enumerate(ORDER):
        streaks = [int(s["models"][m]["max_miss_streak"]) for s in seqs]
        bars = ax.barh(y + (1 - idx) * h, streaks, height=h, color=COLORS[m], label=LABELS[m], edgecolor="white", linewidth=0.5, zorder=3)
        for b, st in zip(bars, streaks):
            ax.text(st + 0.35, b.get_y() + b.get_height() / 2, f"{st}f", va="center", ha="left", fontsize=7.8, color="#1E293B", fontweight="bold" if st >= 3 else "normal")
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlim(0, 30.5)
    ax.set_xlabel("Max Consecutive Miss Streak (frames; lower is better)", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax.set_title("B. Temporal Dropout Streaks", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.grid(axis="x", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    # Panel 3: Median Signal (p_target) vs Clutter (p_max_bg)
    ax = axes[2]
    for idx, m in enumerate(ORDER):
        pt = [float(s["models"][m]["p_target_p50"]) for s in seqs]
        bg = [float(s["models"][m]["p_max_bg_p50"]) for s in seqs]
        bars = ax.barh(y + (1 - idx) * h, pt, height=h, color=COLORS[m], label=f"{LABELS[m]} p_target p50", edgecolor="white", linewidth=0.5, zorder=3)
        ax.scatter(bg, y + (1 - idx) * h, marker="x", s=34, color="#DC2626", linewidth=1.6, zorder=5, label="p_max_bg p50" if idx == 0 else None)
        for b, ptv in zip(bars, pt):
            ax.text(ptv + 0.02, b.get_y() + b.get_height() / 2, f"{ptv:.2f}", va="center", ha="left", fontsize=7.5, color="#1E293B")
    ax.set_yticks(y)
    ax.set_yticklabels([])
    ax.set_xlim(0, 1.18)
    ax.set_xlabel("Median Score  [Bars = p_target p50, Red X = p_max_bg p50]", fontsize=9.2, fontweight="bold", color="#0F172A")
    ax.set_title("C. Signal vs. Background Peak Calibration", fontsize=11.5, fontweight="bold", color="#0F172A", pad=10)
    ax.grid(axis="x", zorder=0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    handles_c, _ = ax.get_legend_handles_labels()
    # Combine shared legend cleanly above the three panels
    bg_handle = [hnd for hnd, lbl in zip(handles_c, ax.get_legend_handles_labels()[1]) if lbl == "p_max_bg p50"]
    top1_handle = [hnd for hnd, lbl in zip(handles_a, labels_a) if lbl == "Top-1 @512"]
    bar_handles = [hnd for hnd, lbl in zip(handles_a, labels_a) if lbl != "Top-1 @512"]
    bar_labels = [f"{LABELS[m]}" for m in ORDER]
    fig.legend(
        bar_handles + top1_handle + bg_handle,
        bar_labels + ["Top-1 @512 (Panel A)", "p_max_bg p50 (Panel C)"],
        loc="upper center",
        bbox_to_anchor=(0.59, 0.895),
        ncol=5,
        frameon=True,
        facecolor="#F8FAFC",
        edgecolor="#CBD5E1",
        fontsize=9.2,
    )

    fig.suptitle(
        "Run 9 W32 v2 vs. W32 v1 — Slice C: 8 Randomly Sampled Held-Out Test Sequences (Seed = 20261217, <=60 Frames Each)",
        fontsize=14,
        fontweight="bold",
        color="#0F172A",
        y=0.968,
    )
    pooled_line = " | ".join(
        f"{LABELS[m]} pooled Top-3={100*sc['pooled_models'][m]['overall']['coverage']['top3_center_512']:.2f}% (Top-1={100*sc['pooled_models'][m]['overall']['coverage']['top1_center_512']:.2f}%)"
        for m in ORDER
    )
    fig.text(0.5, 0.922, pooled_line, ha="center", fontsize=9.8, color="#475569")
    fig.savefig(out_path, dpi=180, bbox_inches="tight", pad_inches=0.22)
    plt.close(fig)
    print("WROTE:", out_path)


def copy_to_artifacts() -> None:
    if ARTIFACT_DIR is None:
        return
    names = [
        "w32_v2_random_stills_grid_12.png",
        "w32_v2_random_v2_vs_v1_plate.png",
        "w32_v2_random_failure_gallery.png",
        "w32_v2_random_sequences_contact_sheet.png",
        "fig1_w32_v2_vs_v1_random_test.png",
        "fig2_w32_v2_random_sequences.png",
    ]
    for name in names:
        src = REPORT_DIR / name
        dst = ARTIFACT_DIR / name
        shutil.copy2(src, dst)
        print("COPIED:", dst, f"({dst.stat().st_size}B)")


def main() -> None:
    check_mp4()
    data = json.loads(EVAL_JSON.read_text())
    sa = data["slice_a_random_1000"]["models"]
    for m in ORDER:
        print(f"LIM_NEG {m}:", json.dumps(sa[m]["limited_negative"]))
    make_fig1(data, REPORT_DIR / "fig1_w32_v2_vs_v1_random_test.png")
    make_fig2(data, REPORT_DIR / "fig2_w32_v2_random_sequences.png")
    copy_to_artifacts()


if __name__ == "__main__":
    main()
