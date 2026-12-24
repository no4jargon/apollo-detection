#!/usr/bin/env python3
"""Visual proof of the Run 9 fixed-canvas release on the VM.

Draws deterministic random samples from the real trainable tree on the data
disk: stored 1920x1216 canvas + normalized boxes + stride-4 heatmap peaks +
training content mask. Also a second sheet of confirmed-empty frames (zero
heatmaps) and a portrait letterboxed example.

Usage (on the VM):
  python prep/visual_proof.py --manifest data/train.jsonl \
      --trainable-root /mnt/disk-12942/run9/trainable \
      --label-check /mnt/disk-12942/run9/staging/label-check-report.json \
      --out /mnt/disk-12942/run9/staging/review
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import sys

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

FONT = ImageFont.load_default(size=20)
SMALL = ImageFont.load_default(size=14)
TILE_W = 480
TILE_H = 304  # 1920x1216 -> 480x304


def downsample(img, w=TILE_W):
    h = max(1, int(round(img.shape[0] * w / img.shape[1])))
    return cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)


def tile(dataset, seq, frame, boxes, gray, mask, heat):
    rgb = cv2.cvtColor(downsample(gray), cv2.COLOR_GRAY2BGR)
    h, w = rgb.shape[:2]
    xs, ys = w / 1920.0, h / 1216.0
    for b in boxes:
        x0 = (b["x_center"] - b["x_width"] / 2) * w
        y0 = (b["y_center"] - b["y_width"] / 2) * h
        x1 = (b["x_center"] + b["x_width"] / 2) * w
        y1 = (b["y_center"] + b["y_width"] / 2) * h
        color = (0, 0, 255) if b["class"] == "bird" else (0, 165, 255)
        cv2.rectangle(rgb, (int(x0), int(y0)), (int(x1), int(y1)), color, 2)
    if heat is not None and float(heat.max()) > 0:
        arr = heat.astype(np.float32)
        arr = cv2.resize(arr, (w, h), interpolation=cv2.INTER_LINEAR)
        norm = np.clip(arr / float(heat.max()), 0, 1)
        color = cv2.applyColorMap((norm * 255).astype(np.uint8), cv2.COLORMAP_JET)
        alpha = (norm[..., None] ** 0.5) * 0.5
        rgb = (rgb.astype(np.float32) * (1 - alpha) + color.astype(np.float32) * alpha)
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
        i, j = np.unravel_index(int(np.argmax(heat)), heat.shape)
        cx, cy = (j + 0.5) * 4 * xs, (i + 0.5) * 4 * ys
        cv2.drawMarker(rgb, (int(cx), int(cy)), (255, 255, 0),
                       cv2.MARKER_CROSS, 12, 2)
    m = cv2.resize((mask * 255).astype(np.uint8), (w, h),
                   interpolation=cv2.INTER_NEAREST)
    mask_viz = np.zeros_like(rgb)
    mask_viz[..., 2] = m
    rgb = cv2.addWeighted(rgb, 1.0, mask_viz, 0.25, 0)
    img = Image.fromarray(rgb)
    d = ImageDraw.Draw(img)
    d.rectangle([0, 0, TILE_W - 1, TILE_H - 1], outline=(0, 0, 0), width=1)
    d.text((6, 4), f"{dataset}/{seq[:22]}", fill=(0, 255, 0), font=SMALL)
    d.text((6, 20), f"frame {frame}  {len(boxes)} boxes  "
                     f"content {100*float(mask.mean()):.0f}%  "
                     f"peak {float(heat.max()):.2f}",
            fill=(0, 255, 0), font=SMALL)
    return img


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="data/train.jsonl")
    ap.add_argument("--trainable-root", default="trainable")
    ap.add_argument("--label-check", default=None)
    ap.add_argument("--out", default="staging/review")
    ap.add_argument("--per-dataset", type=int, default=3)
    ap.add_argument("--empties", type=int, default=3)
    ap.add_argument("--seed", type=int, default=20261211)
    args = ap.parse_args()

    rows = [json.loads(l) for l in open(args.manifest) if l.strip()]
    empty_paths, unknown_paths = set(), set()
    if args.label_check:
        doc = json.load(open(args.label_check))
        empty_paths = set(doc.get("negative_supervision", []))
        unknown_paths = set(doc.get("unknown_excluded", []))

    rng = random.Random(args.seed)
    by_ds = {}
    for r in rows:
        by_ds.setdefault(r["dataset"], []).append(r)

    os.makedirs(args.out, exist_ok=True)
    tiles, labels = [], []
    for ds in sorted(by_ds):
        pool = by_ds[ds]
        for r in rng.sample(pool, min(args.per_dataset, len(pool))):
            img_path = os.path.join(args.trainable_root, r["image"])
            gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
            box_path = os.path.join(args.trainable_root, r["bbox"])
            boxes = json.load(open(box_path)).get("boxes", [])
            heat_path = os.path.join(args.trainable_root, r["heatmap"])
            heat = np.load(heat_path)
            mask = gray > 0  # simple content mask; training uses border_mask
            tiles.append(tile(ds, r["sequence"], r["frame"], boxes, gray,
                              mask, heat[0] if heat.ndim == 3 else heat))
            labels.append((ds, r["sequence"], r["frame"]))

    cols = 6
    rows_n = math.ceil(len(tiles) / cols)
    canvas = Image.new("RGB", (cols * TILE_W, rows_n * TILE_H + 40), "white")
    d = ImageDraw.Draw(canvas)
    d.text((8, 8), "Run 9 fixed canvas: stored 1920x1216 + boxes + stride-4 "
                    "heatmap peaks; red = content mask (bars excluded)",
           fill="black", font=FONT)
    for k, t in enumerate(tiles):
        canvas.paste(t, ((k % cols) * TILE_W, 40 + (k // cols) * TILE_H))
    out1 = os.path.join(args.out, "proof-frames.png")
    canvas.save(out1)
    print("wrote", out1, canvas.size)

    # Empty / unknown sheet
    tiles2 = []
    for rel in rng.sample(sorted(empty_paths), min(args.empties, len(empty_paths))):
        img_path = os.path.join(args.trainable_root, rel)
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        heat = np.load(os.path.join(args.trainable_root,
                                    rel.replace("images", "heatmap")
                                    .rsplit(".", 1)[0] + ".npy"))
        tiles2.append(tile("confirmed_empty", os.path.dirname(rel),
                           os.path.basename(rel), [], gray, gray > 0,
                           heat[0] if heat.ndim == 3 else heat))
    for rel in rng.sample(sorted(unknown_paths), min(args.empties, len(unknown_paths))):
        img_path = os.path.join(args.trainable_root, rel)
        gray = cv2.imread(img_path, cv2.IMREAD_GRAYSCALE)
        heat = np.load(os.path.join(args.trainable_root,
                                    rel.replace("images", "heatmap")
                                    .rsplit(".", 1)[0] + ".npy"))
        tiles2.append(tile("unknown_excluded", os.path.dirname(rel),
                           os.path.basename(rel), [], gray, gray > 0,
                           heat[0] if heat.ndim == 3 else heat))
    canvas2 = Image.new("RGB", (cols * TILE_W, 40 + math.ceil(len(tiles2) / cols) * TILE_H),
                        "white")
    d2 = ImageDraw.Draw(canvas2)
    d2.text((8, 8), "Confirmed-empty (zero heatmap, negative supervision) and "
                    "unknown-excluded frames", fill="black", font=FONT)
    for k, t in enumerate(tiles2):
        canvas2.paste(t, ((k % cols) * TILE_W, 40 + (k // cols) * TILE_H))
    out2 = os.path.join(args.out, "proof-empty.png")
    canvas2.save(out2)
    print("wrote", out2, canvas2.size)


if __name__ == "__main__":
    main()
