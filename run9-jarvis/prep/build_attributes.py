#!/usr/bin/env python3
"""Build parallel attributes/<dataset>/<sequence>/<frame>.json across trainable/.

Adheres strictly to the parallel trainable/ layout:
    images/<dataset>/<sequence>/<frame>.<ext>
    bounding_box_classes/<dataset>/<sequence>/<frame>.json
    heatmap/<dataset>/<sequence>/<frame>.npy
    attributes/<dataset>/<sequence>/<frame>.json

Also updates trainable/manifests/train.jsonl, per-dataset <dataset>.jsonl/.json,
and all_datasets.json (keeping pre-attributes backups) so every manifest row points
to its parallel attributes JSON and carries verified sky/busy counts.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
import json
import os
from pathlib import Path
import shutil
import time

import cv2
import numpy as np

SKY_BUSY_THRESHOLD = 0.48


def content_rect_480(orig_w: float, orig_h: float) -> tuple[int, int, int, int]:
    """Return (x1, y1, x2, y2) of real image content on the 480x304 reduced canvas."""
    cw, ch = 1920.0, 1216.0
    s = min(cw / orig_w, ch / orig_h)
    nw = min(int(round(orig_w * s)), 1920)
    nh = min(int(round(orig_h * s)), 1216)
    pl = (1920 - nw) // 2
    pt = (1216 - nh) // 2
    x1 = max(0, min(480, int(round(pl / 4.0))))
    y1 = max(0, min(304, int(round(pt / 4.0))))
    x2 = max(x1 + 1, min(480, int(round((pl + nw) / 4.0))))
    y2 = max(y1 + 1, min(304, int(round((pt + nh) / 4.0))))
    return x1, y1, x2, y2


def score_boxes_on_reduced(
    im480: np.ndarray,
    boxes: list[dict],
    orig_w: float,
    orig_h: float,
) -> list[float]:
    """Return annular background busy_score in [0, 2] per box (< 0.48 => sky)."""
    if not boxes:
        return []
    fh, fw = im480.shape[:2]
    cx1, cy1, cx2, cy2 = content_rect_480(orig_w, orig_h)
    sub = im480[cy1:cy2, cx1:cx2]
    nh, nw = sub.shape[:2]
    if nh < 16 or nw < 16:
        return [1.0] * len(boxes)

    b_ch = sub[:, :, 0].astype(np.float32)
    g_ch = sub[:, :, 1].astype(np.float32)
    r_ch = sub[:, :, 2].astype(np.float32)
    gray = 0.114 * b_ch + 0.587 * g_ch + 0.299 * r_ch

    dark_wedge = (r_ch < 10) & (g_ch < 10) & (b_ch < 10)
    valid_bg = np.ones((nh, nw), dtype=bool)
    if (
        np.any(dark_wedge[0, :])
        or np.any(dark_wedge[-1, :])
        or np.any(dark_wedge[:, 0])
        or np.any(dark_wedge[:, -1])
    ):
        _, lbl = cv2.connectedComponents(dark_wedge.astype(np.uint8))
        border_labels = set(lbl[0, :]) | set(lbl[-1, :]) | set(lbl[:, 0]) | set(lbl[:, -1])
        border_labels.discard(0)
        for bl in border_labels:
            valid_bg[lbl == bl] = False

    gx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, ksize=3) / 8.0
    gy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, ksize=3) / 8.0
    grad = np.hypot(gx, gy)
    rel_grad = grad / np.maximum(gray, 35.0) * 140.0

    blur3 = cv2.GaussianBlur(gray, (3, 3), 0.85)
    fine_hp = np.abs(gray - blur3)

    all_boxes_mask = np.zeros((nh, nw), dtype=bool)
    px_boxes = []
    for b in boxes:
        bx_c = b["x_center"] * fw - cx1
        by_c = b["y_center"] * fh - cy1
        bwp = b["x_width"] * fw
        bhp = b["y_width"] * fh
        x1 = bx_c - bwp * 0.5
        y1 = by_c - bhp * 0.5
        x2 = bx_c + bwp * 0.5
        y2 = by_c + bhp * 0.5
        px_boxes.append((x1, y1, x2, y2, bwp, bhp, bx_c / nw, by_c / nh))
        pad_in = max(3.0, 0.18 * max(bwp, bhp))
        ix1, iy1 = max(0, int(np.floor(x1 - pad_in))), max(0, int(np.floor(y1 - pad_in)))
        ix2, iy2 = min(nw, int(np.ceil(x2 + pad_in))), min(nh, int(np.ceil(y2 + pad_in)))
        all_boxes_mask[iy1:iy2, ix1:ix2] = True

    usable = valid_bg & (~all_boxes_mask)

    top_h = max(8, nh // 4)
    top_m = usable[:top_h, :]
    top_luma = float(np.percentile(gray[:top_h, :][top_m], 65)) if np.any(top_m) else 128.0
    top_edge_frac = float(np.mean(grad[:top_h, :][top_m] > 6.5)) if np.any(top_m) else 0.5
    top_b_r = (
        float(np.mean((b_ch[:top_h, :] - r_ch[:top_h, :])[top_m])) if np.any(top_m) else 0.0
    )
    bot_m = usable[nh - top_h :, :]
    bot_luma = float(np.mean(gray[nh - top_h :, :][bot_m])) if np.any(bot_m) else 128.0

    scores: list[float] = []
    for x1, y1, x2, y2, bwp, bhp, cx, cy in px_boxes:
        bdim = max(bwp, bhp)
        pad_in = max(3.0, 0.18 * bdim)
        pad_out = min(38.0, max(14.0, pad_in + max(11.0, 0.55 * bdim)))
        ox1, oy1 = max(0, int(np.floor(x1 - pad_out))), max(0, int(np.floor(y1 - pad_out)))
        ox2, oy2 = min(nw, int(np.ceil(x2 + pad_out))), min(nh, int(np.ceil(y2 + pad_out)))
        ring_m = usable[oy1:oy2, ox1:ox2]
        if np.sum(ring_m) < 20:
            ring_m = valid_bg[oy1:oy2, ox1:ox2]
        if np.sum(ring_m) < 8:
            scores.append(1.0)
            continue

        rg = grad[oy1:oy2, ox1:ox2][ring_m]
        rrg = rel_grad[oy1:oy2, ox1:ox2][ring_m]
        rfh = fine_hp[oy1:oy2, ox1:ox2][ring_m]
        rl = gray[oy1:oy2, ox1:ox2][ring_m]
        rr = r_ch[oy1:oy2, ox1:ox2][ring_m]
        rgr = g_ch[oy1:oy2, ox1:ox2][ring_m]
        rb = b_ch[oy1:oy2, ox1:ox2][ring_m]

        eff_grad = np.maximum(rg, 0.75 * rrg)
        grad_p50 = float(np.percentile(eff_grad, 50))
        grad_p80 = float(np.percentile(eff_grad, 80))
        edge_frac = float(np.mean(eff_grad > 6.5))
        fine_p80 = float(np.percentile(rfh, 80))

        luma_mean = float(np.mean(rl))
        blue_minus_red = float(np.mean(rb - rr))
        green_frac = float(
            np.mean((rgr - rb > 10.0) & (rgr - rr > 4.0) & ((rb - rr) < 12.0))
        )

        col_x1 = max(0, int(cx * nw - 45))
        col_x2 = min(nw, int(cx * nw + 45))
        by_px = int(np.clip(cy * nh, 0, nh - 1))
        below_horizon = 0.0
        if by_px > int(0.38 * nh) and top_luma > 135.0 and top_edge_frac < 0.16:
            y_lo = int(0.15 * nh)
            y_hi = max(y_lo + 1, by_px - 6)
            strip_m = usable[y_lo:y_hi, col_x1:col_x2]
            if strip_m.shape[0] >= 12 and np.sum(strip_m) > 120:
                strip_grad = grad[y_lo:y_hi, col_x1:col_x2]
                row_ef_local = np.mean((strip_grad > 6.5) & strip_m, axis=1)
                k10 = np.ones(10, dtype=np.float32) / 10.0
                thick_ef = float(np.max(np.convolve(row_ef_local, k10, mode="valid")))
                ring_differs_from_sky = (
                    (blue_minus_red < -8.0)
                    or ((top_b_r - blue_minus_red) > 10.0)
                    or (luma_mean < top_luma - 28.0)
                    or (green_frac > 0.03)
                )
                if thick_ef > 0.25 and ring_differs_from_sky:
                    below_horizon = 0.55

        clutter = (
            0.30 * np.clip((grad_p50 - 1.8) / 4.2, 0, 1.5)
            + 0.25 * np.clip((grad_p80 - 4.2) / 8.5, 0, 1.5)
            + 0.25 * np.clip((fine_p80 - 1.6) / 3.2, 0, 1.5)
            + 0.20 * np.clip((edge_frac - 0.08) / 0.22, 0, 1.5)
        )
        if luma_mean > 148.0 and blue_minus_red > 5.0 and green_frac < 0.03 and fine_p80 < 2.6:
            clutter *= 0.42

        veg_pen = np.clip(green_frac / 0.18, 0, 1.3)

        non_sky_tone = 0.0
        if top_luma > 140.0 and luma_mean < top_luma - 38.0 and luma_mean < 126.0:
            non_sky_tone += np.clip((top_luma - 30.0 - luma_mean) / 55.0, 0.35, 1.0)
        if luma_mean < 95.0 and not (blue_minus_red > 22.0 and fine_p80 < 1.3):
            non_sky_tone += np.clip((95.0 - luma_mean) / 45.0, 0.25, 1.1)
        is_smooth_overcast_above_ground = (
            (fine_p80 < 1.25)
            and (grad_p50 < 1.25)
            and (luma_mean > 112.0)
            and (luma_mean > bot_luma + 18.0)
            and (blue_minus_red >= -3.0)
            and (top_edge_frac < 0.12)
        )
        if blue_minus_red < 6.0 and luma_mean < 150.0 and not is_smooth_overcast_above_ground:
            non_sky_tone += np.clip((150.0 - luma_mean) / 52.0, 0.0, 0.85)
        if blue_minus_red < -12.0:
            is_smooth_sunset = (
                (fine_p80 < 1.8)
                and (edge_frac < 0.12)
                and (top_edge_frac < 0.14)
                and (below_horizon == 0.0)
                and (luma_mean > 120.0)
            )
            if not is_smooth_sunset:
                non_sky_tone += np.clip((-blue_minus_red - 10.0) / 30.0, 0.25, 0.95)
        if top_edge_frac > 0.20 and blue_minus_red < 10.0 and luma_mean < 165.0:
            non_sky_tone += 0.35

        sky_bonus = (
            0.20
            if (blue_minus_red > 15.0 and luma_mean > 120.0 and green_frac < 0.03 and fine_p80 < 2.2)
            else 0.0
        )

        busy_score = float(
            np.clip(
                clutter + 0.90 * veg_pen + 0.80 * non_sky_tone + below_horizon - sky_bonus,
                0.0,
                2.0,
            )
        )
        scores.append(busy_score)
    return scores


_WORKER_CTX: dict = {}


def _init_worker(
    trainable_root: str,
    seq_meta: dict[tuple[str, str], dict],
    status_map: dict[tuple[str, str, str], str],
    split_map: dict[tuple[str, str, str], str],
) -> None:
    global _WORKER_CTX
    _WORKER_CTX = {
        "root": trainable_root,
        "seq_meta": seq_meta,
        "status_map": status_map,
        "split_map": split_map,
    }
    cv2.setNumThreads(1)


def _process_chunk(chunk: list[tuple[int, dict]]) -> list[tuple[int, str, int, int, str, str]]:
    """Write attributes/<dataset>/<sequence>/<frame>.json for each row in chunk.

    Returns list of (row_idx, attr_rel, n_sky, n_busy, frame_bg, sup_status).
    """
    root = _WORKER_CTX["root"]
    seq_meta_map = _WORKER_CTX["seq_meta"]
    status_map = _WORKER_CTX["status_map"]
    split_map = _WORKER_CTX["split_map"]

    out_results: list[tuple[int, str, int, int, str, str]] = []
    made_dirs: set[str] = set()

    for row_idx, row in chunk:
        ds = row["dataset"]
        sq = row["sequence"]
        fr = row["frame"]
        img_rel = row["image"]
        bbox_rel = row["bbox"]
        attr_rel = f"attributes/{ds}/{sq}/{fr}.json"
        attr_abs = os.path.join(root, attr_rel)
        parent = os.path.dirname(attr_abs)
        if parent not in made_dirs:
            os.makedirs(parent, exist_ok=True)
            made_dirs.add(parent)

        bbox_abs = os.path.join(root, bbox_rel)
        with open(bbox_abs, "rb") as bf:
            bpayload = json.loads(bf.read())

        img_w = int(bpayload.get("image_width", 1920))
        img_h = int(bpayload.get("image_height", 1216))
        orig_w = int(bpayload.get("original_width", row.get("original_size", [1920, 1216])[0]))
        orig_h = int(bpayload.get("original_height", row.get("original_size", [1920, 1216])[1]))
        boxes = bpayload.get("boxes") or []

        if boxes:
            img_abs = os.path.join(root, img_rel)
            im480 = cv2.imread(img_abs, cv2.IMREAD_REDUCED_COLOR_4)
            if im480 is None:
                raise RuntimeError(f"Could not decode image {img_abs}")
            if im480.shape[1] != 480 or im480.shape[0] != 304:
                im480 = cv2.resize(im480, (480, 304), interpolation=cv2.INTER_AREA)
            b_scores = score_boxes_on_reduced(im480, boxes, float(orig_w), float(orig_h))
        else:
            b_scores = []

        box_attrs = []
        n_sky = 0
        n_busy = 0
        for bi, (box, sc) in enumerate(zip(boxes, b_scores)):
            bg_lbl = "sky" if sc < SKY_BUSY_THRESHOLD else "busy"
            if bg_lbl == "sky":
                n_sky += 1
            else:
                n_busy += 1
            box_attrs.append(
                {
                    "box_index": bi,
                    "x_center": box["x_center"],
                    "y_center": box["y_center"],
                    "x_width": box["x_width"],
                    "y_width": box["y_width"],
                    "class": box["class"],
                    "background": bg_lbl,
                    "busy_score": round(float(sc), 4),
                }
            )

        if not box_attrs:
            frame_bg = "no_boxes"
        elif n_sky >= n_busy:
            frame_bg = "sky"
        else:
            frame_bg = "busy"

        smeta = seq_meta_map.get((ds, sq), {})
        sup_status = status_map.get((ds, sq, fr), "annotated")
        r9_split = split_map.get((ds, sq, fr), "train")

        attr_payload = {
            "dataset": ds,
            "sequence": sq,
            "frame": fr,
            "image_width": img_w,
            "image_height": img_h,
            "original_width": orig_w,
            "original_height": orig_h,
            "supervision_status": sup_status,
            "run9_split": r9_split,
            "sequence_background": smeta.get("broad_category", frame_bg),
            "sequence_subtype": smeta.get("subtype", "no_boxes" if not box_attrs else "mixed_sky_and_busy"),
            "sequence_sky_box_fraction": smeta.get("sky_box_fraction"),
            "frame_background": frame_bg,
            "sky_boxes": n_sky,
            "busy_boxes": n_busy,
            "boxes": box_attrs,
        }

        tmp_abs = f"{attr_abs}.tmp-{os.getpid()}"
        with open(tmp_abs, "w") as af:
            json.dump(attr_payload, af, separators=(",", ":"))
        os.replace(tmp_abs, attr_abs)

        out_results.append((row_idx, attr_rel, n_sky, n_busy, frame_bg, sup_status))
    return out_results


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--trainable", type=Path, required=True)
    ap.add_argument("--manifest", type=Path, required=True)
    ap.add_argument("--seq-backgrounds", type=Path, required=True)
    ap.add_argument("--label-report", type=Path, required=True)
    ap.add_argument("--run9-split", type=Path, required=True)
    ap.add_argument("--workers", type=int, default=16)
    args = ap.parse_args()

    t0 = time.time()
    seq_bg_doc = json.loads(args.seq_backgrounds.read_text())
    seq_meta: dict[tuple[str, str], dict] = {
        (s["dataset"], s["sequence"]): s for s in seq_bg_doc["sequences"]
    }

    lcr = json.loads(args.label_report.read_text())
    status_map: dict[tuple[str, str, str], str] = {}
    for z in lcr.get("zero_box_rows", []):
        status_map[(z["dataset"], z["sequence"], z["frame"])] = z["classification"]

    sp = json.loads(args.run9_split.read_text())
    split_map: dict[tuple[str, str, str], str] = {}
    for fr_row in sp.get("frames", []):
        split_map[(fr_row["dataset"], fr_row["sequence"], fr_row["frame"])] = fr_row["split"]

    rows: list[dict] = []
    with args.manifest.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    print(f"Loaded {len(rows)} manifest rows; starting {args.workers} workers...", flush=True)
    indexed = list(enumerate(rows))
    chunk_size = 400
    chunks = [indexed[i : i + chunk_size] for i in range(0, len(indexed), chunk_size)]

    row_updates: list[tuple[str, int, int, str, str] | None] = [None] * len(rows)
    done = 0
    tot_sky = 0
    tot_busy = 0

    with ProcessPoolExecutor(
        max_workers=args.workers,
        initializer=_init_worker,
        initargs=(str(args.trainable), seq_meta, status_map, split_map),
    ) as pool:
        for part in pool.map(_process_chunk, chunks):
            for row_idx, attr_rel, n_sky, n_busy, frame_bg, sup_status in part:
                row_updates[row_idx] = (attr_rel, n_sky, n_busy, frame_bg, sup_status)
                tot_sky += n_sky
                tot_busy += n_busy
            done += len(part)
            if done % 20000 < chunk_size or done == len(rows):
                el = time.time() - t0
                rate = done / max(el, 1e-3)
                eta = (len(rows) - done) / max(rate, 1e-3)
                print(
                    f"[progress] {done}/{len(rows)} files written "
                    f"({rate:.0f} files/s, elapsed {el:.1f}s, ETA {eta:.1f}s)",
                    flush=True,
                )

    assert all(u is not None for u in row_updates), "Missing processed rows!"
    assert tot_sky + tot_busy == 129078, f"Expected 129078 boxes, got {tot_sky + tot_busy}"

    # Update trainable/manifests/ files cleanly (with .pre-attributes backups)
    t_manifests = args.trainable / "manifests"
    t_manifests.mkdir(parents=True, exist_ok=True)
    backup_train = t_manifests / "train.pre-attributes.jsonl"
    target_train = t_manifests / "train.jsonl"
    if target_train.is_file() and not backup_train.is_file():
        shutil.copy2(target_train, backup_train)

    by_ds_rows: dict[str, list[dict]] = defaultdict(list)
    enriched_lines: list[str] = []
    for row, upd in zip(rows, row_updates):
        assert upd is not None
        attr_rel, n_sky, n_busy, frame_bg, sup_status = upd
        r9_split = split_map.get((row["dataset"], row["sequence"], row["frame"]), "train")
        new_row = dict(row)
        new_row["attributes"] = attr_rel
        new_row["supervision_status"] = sup_status
        new_row["run9_split"] = r9_split
        new_row["frame_background"] = frame_bg
        new_row["sky_boxes"] = n_sky
        new_row["busy_boxes"] = n_busy
        by_ds_rows[row["dataset"]].append(new_row)
        enriched_lines.append(json.dumps(new_row, separators=(",", ":")))

    tmp_train = target_train.with_suffix(".jsonl.tmp")
    tmp_train.write_text("\n".join(enriched_lines) + "\n")
    os.replace(tmp_train, target_train)

    # Also update per-dataset <dataset>.jsonl and <dataset>.json + all_datasets.json
    for ds, ds_rows in sorted(by_ds_rows.items()):
        ds_jsonl = t_manifests / f"{ds}.jsonl"
        ds_bak = t_manifests / f"{ds}.pre-attributes.jsonl"
        if ds_jsonl.is_file() and not ds_bak.is_file():
            shutil.copy2(ds_jsonl, ds_bak)
        tmp_ds = ds_jsonl.with_suffix(".jsonl.tmp")
        tmp_ds.write_text(
            "\n".join(json.dumps(r, separators=(",", ":")) for r in ds_rows) + "\n"
        )
        os.replace(tmp_ds, ds_jsonl)

        ds_json = t_manifests / f"{ds}.json"
        if ds_json.is_file():
            summary = json.loads(ds_json.read_text())
        else:
            summary = {"dataset": ds}
        summary["attributes_added_utc"] = datetime.now(timezone.utc).isoformat()
        summary["modalities"] = ["images", "bounding_box_classes", "heatmap", "attributes"]
        summary["sky_boxes"] = sum(r["sky_boxes"] for r in ds_rows)
        summary["busy_boxes"] = sum(r["busy_boxes"] for r in ds_rows)
        summary["frame_background_counts"] = dict(
            Counter(r["frame_background"] for r in ds_rows)
        )
        summary["supervision_status_counts"] = dict(
            Counter(r["supervision_status"] for r in ds_rows)
        )
        ds_json.write_text(json.dumps(summary, indent=2) + "\n")

    all_ds_path = t_manifests / "all_datasets.json"
    if all_ds_path.is_file():
        all_ds = json.loads(all_ds_path.read_text())
    else:
        all_ds = {"datasets": {}, "totals": {}}
    all_ds["attributes_updated_utc"] = datetime.now(timezone.utc).isoformat()
    all_ds["modalities"] = ["images", "bounding_box_classes", "heatmap", "attributes"]
    for ds, ds_rows in sorted(by_ds_rows.items()):
        if ds in all_ds.get("datasets", {}):
            all_ds["datasets"][ds]["sky_boxes"] = sum(r["sky_boxes"] for r in ds_rows)
            all_ds["datasets"][ds]["busy_boxes"] = sum(r["busy_boxes"] for r in ds_rows)
    all_ds.setdefault("totals", {})["sky_boxes"] = tot_sky
    all_ds["totals"]["busy_boxes"] = tot_busy
    all_ds["totals"]["attributes_files"] = len(rows)
    all_ds_path.write_text(json.dumps(all_ds, indent=2) + "\n")

    el = time.time() - t0
    print(
        f"[DONE] Wrote {len(rows)} attributes JSONs (sky_boxes={tot_sky}, busy_boxes={tot_busy}, "
        f"total={tot_sky + tot_busy}) and updated manifests in {el:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
