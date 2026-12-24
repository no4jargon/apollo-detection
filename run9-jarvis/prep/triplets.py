#!/usr/bin/env python3
"""Run 9 synthetic triplets for singleton sequences (module M2b, agent B).

For every singleton sequence in the manifest (a sequence with exactly one
frame), write THREE deterministic synthetic frames next to the original:

  images/<ds>/<seq>/<frame>_syn1.<ext>   (and _syn2, _syn3, same extension)
  bounding_box_classes/<ds>/<seq>/<frame>_synN.json   (release schema)
  heatmap/<ds>/<seq>/<frame>_synN.npy                  (stride-4, float32)

The original frame is left untouched (its exclusion from the training sequence
is handled by M2d). One receipt row per singleton goes to the --out jsonl.

Motion model (cv2, fully deterministic; RNG seeded from sha256(dataset,
sequence)):
  * syn1 = pan the background by ~0.5-1.5% of the content width in a
    deterministic direction + move each object patch independently by <= 2% of
    the content width; a patch move is skipped when its destination would
    overlap another object's destination (greedy, box order); patch edges are
    feathered with alpha blending; vacated pixels are inpainted
    (cv2.inpaint, Telea, radius 3).
  * syn2 = transform(syn1) with fresh deterministic motion; syn3 =
    transform(syn2).
  * Boxes translate by the pan + the patch motion, are clipped to the frame,
    and are normalized to the STORED canvas size.
  * Heatmaps are regenerated stride-4 gaussians (prep.io.build_heatmap).
  * Singletons with boxes == 0 pan the background only.
  * Padded (letterboxed) frames: motion composites inside the content rect
    only and the stored canvas size is preserved. The content rect is derived
    from the pixels (constant-color margins consistent with the release
    letterbox affine; see content_rect), so it works both for the letterboxed
    release images and for Agent A's rebuilt natural-size images on the VM.

Outputs:
  * synthetic files inside the trainable tree,
  * --out triplet-receipt.jsonl, one JSON per singleton:
      {"dataset","sequence","original_frame","syn_frames","boxes_ok",
       "heatmaps_ok","preview"}   (MODULES.md M2b contract)
    where original_frame/syn_frames are paths relative to the modality root
    (images/), e.g. "DUT-Anti-UAV/single_488ce52f0c58/00001_syn1.jpg", and
    preview is the montage path as written under --previews ("" if none).
  * preview montages (original + 3 synthetic frames with box rects drawn) for
    a handful of sequences under --previews.

Usage:
  python prep/triplets.py --manifest data/train.jsonl --trainable-root <dir> \
      [--audit staging/geometry-audit.json] \
      [--out staging/triplet-receipt.jsonl] \
      [--previews staging/triplet-previews] [--preview-count 5] \
      [--limit N] [--workers N] [--count-only]

Requires cv2 (opencv-python-headless) and numpy. The manifest `split` column is
ignored. `--audit` (M2a output) is advisory only: it is consumed for logging,
but the padding decision always comes from the actual pixels.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import sys
import time
import traceback

import cv2
import numpy as np

if __package__ is None or __package__ == "":
    sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from prep import io as prep_io  # noqa: E402

SYN_SUFFIXES = ("_syn1", "_syn2", "_syn3")
PAN_MIN_FRAC = 0.005          # ~0.5% of the content width
PAN_MAX_FRAC = 0.015          # ~1.5% of the content width
PATCH_MAX_FRAC = 0.02         # per-object patch motion <= 2% of the width
PATCH_FEATHER = 4             # px of alpha falloff around a pasted patch
PATCH_EXPAND_FRAC = 0.10     # extra rect fraction (of the box side) moved with it
PATCH_EXPAND_MIN = 3         # px
PATCH_EXPAND_MAX = 20        # px
INPAINT_RADIUS = 3            # cv2.inpaint Telea radius for vacated pixels
INPAINT_MARGIN = 16           # context margin around the inpaint ROI
JPEG_QUALITY = 95             # match the release export quality
PEAK_TOL_CELLS = 1.5          # heatmap peak within ~1 stride-4 cell of center
PREVIEW_MAX_WIDTH = 3200


# ------------------------------------------------------------------- motion --

def seed_for(dataset, sequence):
    """Deterministic RNG seed for a singleton sequence."""
    h = hashlib.sha256(f"{dataset}\x00{sequence}".encode("utf-8")).hexdigest()
    return int(h, 16)


def draw_pan(rng, ref):
    """Background pan: deterministic direction, magnitude 0.5-1.5% of ref."""
    ang = rng.uniform(0.0, 2.0 * math.pi)
    mag = rng.uniform(PAN_MIN_FRAC, PAN_MAX_FRAC) * ref
    dx = int(round(mag * math.cos(ang)))
    dy = int(round(mag * math.sin(ang)))
    if dx == 0 and dy == 0:
        dx = 1
    return dx, dy


def rects_overlap(cx1, cy1, w1, h1, cx2, cy2, w2, h2):
    return abs(cx1 - cx2) * 2.0 < (w1 + w2) and abs(cy1 - cy2) * 2.0 < (h1 + h2)


def plan_moves(rng, boxes_px, pan, ref):
    """Per-object patch translations (each axis <= PATCH_MAX_FRAC of ref).

    A move is skipped (set to (0, 0)) when the destination rect would overlap
    an earlier object's destination rect (greedy, box order, deterministic).
    """
    pan_dx, pan_dy = pan
    moves = []
    dests = []
    for (cx, cy, w, h) in boxes_px:
        mdx = int(round(rng.uniform(-1.0, 1.0) * PATCH_MAX_FRAC * ref))
        mdy = int(round(rng.uniform(-1.0, 1.0) * PATCH_MAX_FRAC * ref))
        dx_c, dy_c = cx + pan_dx + mdx, cy + pan_dy + mdy
        if any(rects_overlap(dx_c, dy_c, w, h, *d) for d in dests):
            mdx = mdy = 0
        moves.append((mdx, mdy))
        dests.append((cx + pan_dx + mdx, cy + pan_dy + mdy, w, h))
    return moves


def draw_step(rng, boxes_px, ref):
    """Draw one full motion step: (pan, moves). Replay-safe for self-tests."""
    pan = draw_pan(rng, ref)
    return pan, plan_moves(rng, boxes_px, pan, ref)


def clip_box(cx, cy, w, h, W, H):
    """Clamp a box center so its full rect stays inside the W x H frame."""
    hw, hh = w / 2.0, h / 2.0
    cx = min(max(cx, hw), max(float(W) - hw, hw))
    cy = min(max(cy, hh), max(float(H) - hh, hh))
    return cx, cy


def translate(img, dx, dy):
    """Translate a BGR image by (dx, dy); revealed borders are reflected."""
    if dx == 0 and dy == 0:
        return img.copy()
    m = np.float32([[1, 0, dx], [0, 1, dy]])
    h, w = img.shape[:2]
    return cv2.warpAffine(img, m, (w, h), flags=cv2.INTER_LINEAR,
                          borderMode=cv2.BORDER_REFLECT_101)


def cut_rect(img, cx, cy, w, h):
    """Patch of the object's rect at (cx, cy), clipped to the image.

    Returns (patch, off_x, off_y) where (off_x, off_y) is the offset of the
    clipped patch's top-left relative to the nominal rect top-left, or
    (None, 0, 0) when nothing is visible.
    """
    h_img, w_img = img.shape[:2]
    pw, ph = max(int(round(w)), 1), max(int(round(h)), 1)
    x0, y0 = int(round(cx - w / 2.0)), int(round(cy - h / 2.0))
    sx0, sy0 = max(x0, 0), max(y0, 0)
    sx1, sy1 = min(x0 + pw, w_img), min(y0 + ph, h_img)
    if sx0 >= sx1 or sy0 >= sy1:
        return None, 0, 0
    return img[sy0:sy1, sx0:sx1].copy(), (x0 - sx0), (y0 - sy0)


def inpaint_holes(img, holes, radius=INPAINT_RADIUS, margin=INPAINT_MARGIN):
    """Fill the vacated object rects `holes` [(cx, cy, w, h)] in place.

    Telea inpainting is run on the union bbox of the holes (plus a small
    context margin) rather than the whole canvas, which is much faster on
    1920x1216 frames and still fully deterministic.
    """
    h_img, w_img = img.shape[:2]
    x0 = min(int(round(h[0] - h[2] / 2.0)) for h in holes)
    y0 = min(int(round(h[1] - h[3] / 2.0)) for h in holes)
    x1 = max(int(round(h[0] + h[2] / 2.0)) for h in holes)
    y1 = max(int(round(h[1] + h[3] / 2.0)) for h in holes)
    sx0, sy0 = max(x0 - margin, 0), max(y0 - margin, 0)
    sx1, sy1 = min(x1 + margin, w_img), min(y1 + margin, h_img)
    if sx0 >= sx1 or sy0 >= sy1:
        return
    mask = np.zeros((h_img, w_img), np.uint8)
    for (cx, cy, w, h) in holes:
        hx0, hy0 = max(int(round(cx - w / 2.0)), 0), max(int(round(cy - h / 2.0)), 0)
        hx1, hy1 = min(int(round(cx + w / 2.0)), w_img), min(int(round(cy + h / 2.0)), h_img)
        if hx0 < hx1 and hy0 < hy1:
            mask[hy0:hy1, hx0:hx1] = 255
    mroi = mask[sy0:sy1, sx0:sx1]
    if not mroi.any():
        return
    img[sy0:sy1, sx0:sx1] = cv2.inpaint(img[sy0:sy1, sx0:sx1], mroi,
                                        radius, cv2.INPAINT_TELEA)


def paste_feathered(img, patch, cx, cy, feather=PATCH_FEATHER):
    """Alpha-blend `patch` centered at (cx, cy) with blurred-rect edges."""
    h_img, w_img = img.shape[:2]
    ph, pw = patch.shape[:2]
    x0, y0 = int(round(cx - pw / 2.0)), int(round(cy - ph / 2.0))
    sx0, sy0 = max(x0 - feather, 0), max(y0 - feather, 0)
    sx1, sy1 = min(x0 + pw + feather, w_img), min(y0 + ph + feather, h_img)
    if sx0 >= sx1 or sy0 >= sy1:
        return
    ew, eh = sx1 - sx0, sy1 - sy0
    alpha = np.zeros((eh, ew), np.float32)
    ax0, ay0 = x0 - sx0, y0 - sy0
    ax1, ay1 = min(ax0 + pw, ew), min(ay0 + ph, eh)
    ax0, ay0 = max(ax0, 0), max(ay0, 0)
    if ax0 < ax1 and ay0 < ay1:
        alpha[ay0:ay1, ax0:ax1] = 1.0
    k = 2 * feather + 1
    alpha = cv2.GaussianBlur(alpha, (k, k), 1.0)
    roi = img[sy0:sy1, sx0:sx1].astype(np.float32)
    p = np.zeros((eh, ew, 3), np.float32)
    p[ay0:ay0 + ph, ax0:ax0 + pw] = patch.astype(np.float32)
    out = roi * (1.0 - alpha[..., None]) + p * alpha[..., None]
    img[sy0:sy1, sx0:sx1] = np.clip(out, 0.0, 255.0).astype(np.uint8)


def synth_step(img, boxes_px, rng, ref):
    """One deterministic motion step.

    img: BGR uint8 content image (H, W, 3). boxes_px: [(cx, cy, w, h)] in
    content px. Returns (out_img, new_boxes_px) with new boxes clipped to the
    frame. Background pans, object patches move independently (with the
    non-overlap skip), vacated pixels are inpainted, patch edges feathered.
    """
    h_img, w_img = img.shape[:2]
    pan, moves = draw_step(rng, boxes_px, ref)
    panned = translate(img, pan[0], pan[1])

    holes = []    # vacated rects (in panned coords) to inpaint
    pastes = []   # (patch, dest_cx, dest_cy)
    new_boxes = []
    for (cx, cy, w, h), (mdx, mdy) in zip(boxes_px, moves):
        old_cx, old_cy = cx + pan[0], cy + pan[1]
        nc = clip_box(old_cx + mdx, old_cy + mdy, w, h, w_img, h_img)
        new_boxes.append((nc[0], nc[1], w, h))
        if (round(nc[0]), round(nc[1])) == (round(old_cx), round(old_cy)):
            continue  # no visible motion; nothing to cut or fill
        # Cut/inpaint/keep a slightly larger rect than the label so rotors,
        # landing legs and motion blur outside the tight box travel with the
        # object instead of being smeared back in by the inpainter.
        mx = int(round(min(max(PATCH_EXPAND_FRAC * w, PATCH_EXPAND_MIN),
                           PATCH_EXPAND_MAX)))
        my = int(round(min(max(PATCH_EXPAND_FRAC * h, PATCH_EXPAND_MIN),
                           PATCH_EXPAND_MAX)))
        w2, h2 = w + 2 * mx, h + 2 * my
        # Cut from the panned canvas (not the un-panned source) so the patch's
        # background already matches its surroundings at the destination; the
        # only mismatch left is the tiny gradient across the motion distance.
        patch, off_x, off_y = cut_rect(panned, old_cx, old_cy, w2, h2)
        if patch is not None:
            pastes.append((patch, nc[0] - off_x, nc[1] - off_y))
            holes.append((old_cx, old_cy, w2, h2))
    if holes:
        inpaint_holes(panned, holes)
    for patch, dcx, dcy in pastes:
        paste_feathered(panned, patch, dcx, dcy, PATCH_FEATHER)
    return panned, new_boxes


# ---------------------------------------------------------------- padding ----

def content_rect(img, stored_size, original_size=None):
    """(x0, y0, w, h) of the real content inside a possibly letterboxed canvas.

    Preferred path: invert the release letterbox affine
    (prep.io.release_old_transform) when `original_size` is known and the
    stored canvas is larger than the content that affine produces, and accept
    it only when the pixel-detected constant margins agree on every padded
    side (tolerance 8 px; JPEG edge ringing eats a few px of the pad run).
    On repaired natural-size images the affine predicts no padding and the
    full frame is returned. Without original dims, fall back to symmetric
    pixel-detected margins. Never crops content based on a stale assumption.
    """
    h_img, w_img = int(stored_size[1]), int(stored_size[0])
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    t, b, l, r = prep_io.pad_margins(gray)

    if original_size is not None and len(original_size) == 2:
        _, pl, pt, nw, nh = prep_io.release_old_transform(
            original_size, (w_img, h_img))
        if nw < w_img or nh < h_img:  # the release affine predicts padding
            ok = True
            if nw < w_img:
                ok = ok and abs(l - pl) <= 8 and abs(r - pl) <= 8
            if nh < h_img:
                ok = ok and abs(t - pt) <= 8 and abs(b - pt) <= 8
            if ok:
                return int(pl), int(pt), int(nw), int(nh)
        return 0, 0, w_img, h_img  # natural-size (repaired) image

    min_b = prep_io.MIN_BORDER_PX
    if (l >= min_b or r >= min_b or t >= min_b or b >= min_b) \
            and abs(l - r) <= 2 and abs(t - b) <= 2:
        cw, ch = w_img - l - r, h_img - t - b
        if min(cw, ch) >= 64:
            return l, t, cw, ch
    return 0, 0, w_img, h_img


# ------------------------------------------------------------- verification --

def peak_within_cell(arr, doc, tol_cells=PEAK_TOL_CELLS):
    """Every box's gaussian peak lies within `tol_cells` stride-4 cells.

    arr: heatmap (1, rows, cols). doc: box JSON with image_width/height and
    boxes normalized to it. The peak is taken over a +/-2 cell window around
    each center (so merged gaussians are handled per box).
    """
    m = arr[0].astype(np.float64)
    rows, cols = m.shape
    w_img = float(doc["image_width"])
    h_img = float(doc["image_height"])
    ok = True
    for b in doc.get("boxes", []):
        gx = b["x_center"] * cols - 0.5   # continuous cell coords of centers
        gy = b["y_center"] * rows - 0.5
        ic, jc = int(round(gx)), int(round(gy))
        j0, j1 = max(ic - 2, 0), min(ic + 3, cols)
        i0, i1 = max(jc - 2, 0), min(jc + 3, rows)
        if i0 >= i1 or j0 >= j1:
            ok = False
            continue
        win = m[i0:i1, j0:j1]
        if float(win.max()) <= 0.0:
            ok = False
            continue
        ii, jj = np.unravel_index(int(np.argmax(win)), win.shape)
        ok = ok and max(abs(ii + i0 - gy), abs(jj + j0 - gx)) <= tol_cells
    return ok


def verify_syn_outputs(trainable_root, ds, seq, stem, stored_size):
    """Re-read the three synthetic box JSONs + heatmaps and check them.

    Checks: release schema fields match (dataset/sequence/frame, stored
    image size), boxes normalized in [0,1] with the full rect inside the
    frame, heatmap shape (1, ceil(H/4), ceil(W/4)) float, zero maps for
    empty boxes, and peaks within one stride-4 cell of the box centers.
    """
    w_img, h_img = stored_size
    boxes_ok, maps_ok = True, True
    for suf in SYN_SUFFIXES:
        frame_stem = f"{stem}{suf}"
        bpath = os.path.join(trainable_root, "bounding_box_classes", ds,
                             seq, frame_stem + ".json")
        doc = prep_io.load_box_json(bpath)
        if (doc.get("image_width") != w_img or doc.get("image_height") != h_img
                or doc.get("dataset") != ds or doc.get("sequence") != seq
                or doc.get("frame") != frame_stem):
            boxes_ok = False
        for b in doc.get("boxes", []):
            try:
                cx, cy, bw, bh = (float(b["x_center"]), float(b["y_center"]),
                                  float(b["x_width"]), float(b["y_width"]))
            except (KeyError, TypeError, ValueError):
                boxes_ok = False
                continue
            if (bw <= 0 or bh <= 0 or cx - bw / 2 < -1e-6 or cx + bw / 2 > 1 + 1e-6
                    or cy - bh / 2 < -1e-6 or cy + bh / 2 > 1 + 1e-6):
                boxes_ok = False
            if b.get("class") not in ("bird", "non-bird"):
                boxes_ok = False

        hpath = os.path.join(trainable_root, "heatmap", ds, seq,
                             frame_stem + ".npy")
        arr = np.load(hpath)
        rows = int(math.ceil(h_img / prep_io.HEATMAP_STRIDE))
        cols = int(math.ceil(w_img / prep_io.HEATMAP_STRIDE))
        if arr.shape != (1, rows, cols) or not np.issubdtype(arr.dtype, np.floating):
            maps_ok = False
            continue
        if not doc.get("boxes"):
            if float(np.max(arr)) > 1e-6:
                maps_ok = False
        elif not peak_within_cell(arr, doc, PEAK_TOL_CELLS):
            maps_ok = False
    return boxes_ok, maps_ok


# ------------------------------------------------------------------ outputs --

def encode(im, ext):
    """Deterministic bytes of the canvas in the original file's format."""
    e = ext.lower()
    if e in (".jpg", ".jpeg"):
        ok, buf = cv2.imencode(".jpg", im, [cv2.IMWRITE_JPEG_QUALITY, JPEG_QUALITY])
    else:
        ok, buf = cv2.imencode(".png", im)
    if not ok:
        raise RuntimeError(f"encode failed for {ext}")
    return buf.tobytes()


def write_bytes(path, data):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    tmp = path + ".part"
    with open(tmp, "wb") as f:
        f.write(data)
    os.replace(tmp, path)


def make_preview(orig_path, syn_specs, orig_boxes_norm, content_rect_xywh,
                 out_path, stored_size):
    """Horizontal montage: original + syn1..syn3, box rects and labels drawn."""
    w_img, h_img = stored_size
    x0, y0, cw, ch = content_rect_xywh
    padded = (cw != w_img) or (ch != h_img)

    def panel(path, label, boxes_cv):
        im = cv2.imread(path, cv2.IMREAD_COLOR)
        if im is None:
            raise FileNotFoundError(f"cannot decode {path}")
        if padded:
            cv2.rectangle(im, (int(x0), int(y0)),
                          (int(x0 + cw - 1), int(y0 + ch - 1)), (0, 200, 0), 2)
        for (cx, cy, w, h, cls) in boxes_cv:
            color = (0, 0, 255) if cls == "bird" else (0, 165, 255)
            cv2.rectangle(im, (int(round(cx - w / 2)), int(round(cy - h / 2))),
                          (int(round(cx + w / 2)), int(round(cy + h / 2))),
                          color, 2)
        cv2.putText(im, label, (10, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8,
                    (255, 255, 255), 2, cv2.LINE_AA)
        return im

    orig_boxes_cv = [
        (float(b["x_center"]) * w_img, float(b["y_center"]) * h_img,
         float(b["x_width"]) * w_img, float(b["y_width"]) * h_img,
         b.get("class", "non-bird")) for b in orig_boxes_norm]
    panels = [panel(orig_path, os.path.basename(orig_path), orig_boxes_cv)]
    for (path, label, boxes_cv) in syn_specs:
        panels.append(panel(path, label, boxes_cv))
    strip = np.concatenate(panels, axis=1)
    if strip.shape[1] > PREVIEW_MAX_WIDTH:
        s = PREVIEW_MAX_WIDTH / float(strip.shape[1])
        strip = cv2.resize(strip, (PREVIEW_MAX_WIDTH, int(round(strip.shape[0] * s))),
                           interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".png", strip)
    if not ok:
        raise RuntimeError(f"preview encode failed: {out_path}")
    write_bytes(out_path, buf.tobytes())


# ------------------------------------------------------------ per-singleton --

def _process_singleton(row, trainable_root, audit_entry, make_preview_flag,
                       preview_dir, rec, created):
    ds, seq = row["dataset"], row["sequence"]
    img_rel, bbox_rel = row["image"], row["bbox"]
    img_path = os.path.join(trainable_root, img_rel)
    img = cv2.imread(img_path, cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"cannot decode {img_rel}")
    h_img, w_img = img.shape[:2]
    stored_size = (w_img, h_img)

    original_size = list(row.get("original_size") or [])
    box_doc = prep_io.load_box_json(os.path.join(trainable_root, bbox_rel))
    if len(original_size) != 2 and "original_width" in box_doc:
        original_size = [box_doc["original_width"], box_doc["original_height"]]

    x0, y0, cw, ch = content_rect(img, stored_size, original_size)
    padded = (cw != w_img) or (ch != h_img)
    if audit_entry is not None and bool(audit_entry.get("padded")) != padded:
        print(f"note {ds}/{seq}: audit padded={audit_entry.get('padded')} "
              f"pixels padded={padded}", file=sys.stderr, flush=True)

    ref = float(cw)
    boxes_c = []
    for b in box_doc.get("boxes", []):
        cxp = float(b["x_center"]) * w_img - x0
        cyp = float(b["y_center"]) * h_img - y0
        wp = float(b["x_width"]) * w_img
        hp = float(b["y_width"]) * h_img
        cx, cy = clip_box(cxp, cyp, wp, hp, cw, ch)
        boxes_c.append((cx, cy, wp, hp, b.get("class", "non-bird")))

    rng = random.Random(seed_for(ds, seq))
    stem, ext = os.path.splitext(os.path.basename(img_rel))
    classes = [b[4] for b in boxes_c]
    cur = img[y0:y0 + ch, x0:x0 + cw]
    cur_boxes = [(b[0], b[1], b[2], b[3]) for b in boxes_c]

    syn_specs = []
    for suf in SYN_SUFFIXES:
        nxt, cur_boxes = synth_step(cur, cur_boxes, rng, ref)
        frame_stem = f"{stem}{suf}"
        canvas = img.copy()
        canvas[y0:y0 + ch, x0:x0 + cw] = nxt
        out_rel = os.path.join(os.path.dirname(img_rel), frame_stem + ext)
        out_path = os.path.join(trainable_root, out_rel)
        write_bytes(out_path, encode(canvas, ext))
        created.append(out_path)

        syn_boxes = [
            {"x_center": (cx + x0) / w_img, "y_center": (cy + y0) / h_img,
             "x_width": w / w_img, "y_width": h / h_img, "class": cls}
            for (cx, cy, w, h), cls in zip(cur_boxes, classes)
        ]
        box_out = os.path.join(trainable_root, "bounding_box_classes", ds,
                               seq, frame_stem + ".json")
        prep_io.write_box_json(box_out, {"dataset": ds, "sequence": seq,
                                         "frame": frame_stem}, stored_size,
                               original_size if len(original_size) == 2
                               else list(stored_size), syn_boxes)
        created.append(box_out)

        boxes_canvas = [(cx + x0, cy + y0, w, h, cls)
                        for (cx, cy, w, h), cls in zip(cur_boxes, classes)]
        hmap = prep_io.build_heatmap(
            [(cx, cy, w, h) for (cx, cy, w, h, _) in boxes_canvas], stored_size,
            stride=prep_io.HEATMAP_STRIDE, dtype=np.float32)
        heat_out = os.path.join(trainable_root, "heatmap", ds, seq,
                                frame_stem + ".npy")
        np.save(heat_out, hmap)
        created.append(heat_out)

        syn_specs.append((os.path.join(trainable_root, "images", ds, seq,
                                       frame_stem + ext), frame_stem,
                          boxes_canvas))
        rec["syn_frames"].append(os.path.join(ds, seq, frame_stem + ext))
        cur = nxt

    rec["boxes_ok"], rec["heatmaps_ok"] = verify_syn_outputs(
        trainable_root, ds, seq, stem, stored_size)

    if make_preview_flag and preview_dir:
        os.makedirs(preview_dir, exist_ok=True)
        fname = f"{ds}__{seq}.png".replace("/", "_")
        pv = os.path.join(preview_dir, fname)
        make_preview(img_path, syn_specs, box_doc.get("boxes", []),
                     (x0, y0, cw, ch), pv, stored_size)
        rec["preview"] = pv


def process_singleton(row, trainable_root, audit_entry=None,
                      make_preview=False, preview_dir=None):
    """Generate the three synthetic frames for one singleton; receipt row.

    On failure the partially written files are removed and the receipt row is
    returned with boxes_ok/heatmaps_ok False and empty syn_frames.
    """
    ds, seq = row["dataset"], row["sequence"]
    rec = {
        "dataset": ds, "sequence": seq,
        "original_frame": os.path.join(ds, seq, os.path.basename(row["image"])),
        "syn_frames": [], "boxes_ok": False, "heatmaps_ok": False,
        "preview": "",
    }
    created = []
    try:
        _process_singleton(row, trainable_root, audit_entry, make_preview,
                           preview_dir, rec, created)
    except Exception as e:  # noqa: BLE001 - keep the batch alive, log loudly
        for p in created:
            try:
                os.remove(p)
            except OSError:
                pass
        print(f"ERROR {ds}/{seq}: {e}", file=sys.stderr, flush=True)
        traceback.print_exc(limit=2, file=sys.stderr)
    return rec


# ------------------------------------------------------------------ manifest --

def collect_singletons(manifest_path):
    """Manifest rows whose (dataset, sequence) key has exactly one frame."""
    seqs = {}
    order = []
    with open(manifest_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            row = json.loads(line)
            key = (row["dataset"], row["sequence"])
            if key not in seqs:
                seqs[key] = []
                order.append(key)
            seqs[key].append(row)
    return [seqs[k][0] for k in order if len(seqs[k]) == 1]


def load_audit(path):
    with open(path) as f:
        doc = json.load(f)
    return {(e["dataset"], e["sequence"], e["frame"]): e
            for e in doc.get("images", [])}


def preview_selection(rows, count):
    """First singleton per dataset, then fill up to `count` in order."""
    selected, seen = [], set()
    for r in rows:
        if len(selected) >= count:
            break
        if r["dataset"] not in seen:
            seen.add(r["dataset"])
            selected.append(r)
    if len(selected) < count:
        for r in rows:
            if len(selected) >= count:
                break
            if r not in selected:
                selected.append(r)
    return selected


def _job(pack):
    (row, audit_entry, want_preview, preview_dir, trainable_root) = pack
    return process_singleton(row, trainable_root, audit_entry=audit_entry,
                             make_preview=want_preview, preview_dir=preview_dir)


def main(argv=None):
    ap = argparse.ArgumentParser(description="Run 9 synthetic triplets (M2b)")
    ap.add_argument("--manifest", required=True)
    ap.add_argument("--trainable-root", required=True)
    ap.add_argument("--audit", default=None,
                    help="optional staging/geometry-audit.json (advisory)")
    ap.add_argument("--out", default="staging/triplet-receipt.jsonl")
    ap.add_argument("--previews", default="staging/triplet-previews")
    ap.add_argument("--preview-count", type=int, default=5)
    ap.add_argument("--limit", type=int, default=0,
                    help="process at most N singletons (0 = all)")
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--count-only", action="store_true",
                    help="print singleton counts per dataset and exit")
    args = ap.parse_args(argv)

    t0 = time.time()
    singletons = collect_singletons(args.manifest)
    counts = {}
    for r in singletons:
        counts[r["dataset"]] = counts.get(r["dataset"], 0) + 1
    print(f"singletons: {len(singletons)} across {len(counts)} datasets: "
          f"{dict(sorted(counts.items()))}", flush=True)
    if args.count_only:
        return 0

    audit = load_audit(args.audit) if args.audit else {}
    todo = singletons[:args.limit] if args.limit > 0 else singletons
    selected = preview_selection(todo, args.preview_count)
    selected_keys = {(r["dataset"], r["sequence"]) for r in selected}
    packs = [(r, audit.get((r["dataset"], r["sequence"], r["frame"])),
              (r["dataset"], r["sequence"]) in selected_keys, args.previews,
              args.trainable_root) for r in todo]

    if args.workers > 1:
        from concurrent.futures import ProcessPoolExecutor
        with ProcessPoolExecutor(max_workers=args.workers) as ex:
            results = list(ex.map(_job, packs))
    else:
        results = [_job(p) for p in packs]

    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    with open(args.out, "w") as f:
        for rec in results:
            f.write(json.dumps(rec, sort_keys=True) + "\n")
    ok = sum(1 for r in results if r["boxes_ok"] and r["heatmaps_ok"])
    print(f"receipt rows={len(results)} ok={ok} "
          f"({len(results) - ok} with issues) in {time.time() - t0:.1f}s",
          flush=True)
    return 0 if ok == len(results) else 2


if __name__ == "__main__":
    sys.exit(main())
