#!/usr/bin/env python3
"""Ingest 20,000 verified airborne-object-free background images from COCO 2017.

Three-stage purity filter ensuring zero birds, planes, drones, or flying objects:
  1. COCO 2017 human instance labels: exclude images with bird, airplane, kite,
     frisbee, or sports ball, plus tiny images (min side < 256 px).
  2. COCO 2017 human captions: exclude images whose captions mention birds,
     aircraft, helicopters, drones, balloons, kites, or flying objects.
  3. Apollo W32 + W48 ensemble check (BF16 on GPUs): reject any candidate where
     w32/best.pt max peak >= 0.45 OR w48/best.pt max objectness >= 0.30.

Accepted images are written strictly to the ``train`` split under
``trainable/{images,bounding_box_classes,heatmap,attributes}/backgrounds/bg_<id>/frame0.*``
matching exact Run 9 1920x1216 letterbox geometry and schemas.

Usage (on JarvisLabs container inside /home/run9-jarvis):
    PYTHONPATH=/home/run9-jarvis python3 prep/ingest_backgrounds.py \
        --root /home/run9-jarvis --target-count 20000
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import os
from pathlib import Path
import random
import re
import shutil
import subprocess
import sys
import time
import zipfile

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

SCRIPT_DIR = Path(__file__).resolve().parent
PKG_PARENT = SCRIPT_DIR.parent
if str(PKG_PARENT) not in sys.path:
    sys.path.insert(0, str(PKG_PARENT))

from train import config  # noqa: E402
from train.datasets import crop_pair  # noqa: E402
from train.eval import _greedy_decode, _iou, frame_windows, select_proposals  # noqa: E402
from train.hrnet_base import HRNetCheckpointGraph  # noqa: E402
from train.targets import exact_content_rect, stride_mask  # noqa: E402
from train.w32_model import W32Proposal  # noqa: E402
from train.w48_model import W48CropDetector  # noqa: E402

COCO_ANN_URL = "http://images.cocodataset.org/annotations/annotations_trainval2017.zip"
COCO_IMG_URL = "http://images.cocodataset.org/zips/train2017.zip"

EXCLUDED_COCO_CATS = {"bird", "airplane", "kite", "frisbee", "sports ball"}
FLYING_CAPTION_RE = re.compile(
    r"\b("
    r"birds?|seagulls?|pigeons?|eagles?|hawks?|falcons?|owls?|crows?|ravens?|"
    r"ducks?|geese|goose|swans?|pelicans?|herons?|flamingos?|parrots?|sparrows?|gulls?|doves?|storks?|"
    r"airplanes?|aeroplanes?|aircrafts?|planes?|jets?|airliners?|biplanes?|seaplanes?|"
    r"helicopters?|choppers?|drones?|uavs?|quadcopters?|blimps?|dirigibles?|"
    r"balloons?|parachutes?|paragliders?|hang\s*gliders?|gliders?|kites?|frisbees?|"
    r"airborne|flying|soaring|hovering|propellers?"
    r")\b",
    re.IGNORECASE,
)


def _write_json_atomic(path: Path, doc: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    os.replace(tmp, path)


def _write_jsonl_atomic(path: Path, rows: list[dict], *, compact: bool = True) -> None:
    tmp = path.with_suffix(".tmp")
    sep = (",", ":") if compact else None
    with tmp.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write((json.dumps(row, separators=sep) if sep else json.dumps(row)) + "\n")
    os.replace(tmp, path)


def pick_download_dir(explicit: Path | None) -> Path:
    if explicit is not None:
        explicit.mkdir(parents=True, exist_ok=True)
        return explicit
    candidates = [Path("/tmp/coco2017_dl"), Path("/home/coco2017_dl")]
    best = max(
        candidates,
        key=lambda p: shutil.disk_usage(p.parent if p.parent.exists() else Path("/")).free,
    )
    free_gb = shutil.disk_usage(best.parent).free / (1024**3)
    if free_gb < 28.0:
        raise RuntimeError(
            f"Need >= 28 GB free for COCO train2017.zip + 20k JPEGs; {best.parent} has {free_gb:.1f} GB"
        )
    best.mkdir(parents=True, exist_ok=True)
    print(f"Download workspace: {best} ({free_gb:.1f} GB free)", flush=True)
    return best


def download_file(url: str, dest: Path) -> None:
    if dest.is_file() and dest.stat().st_size > 100_000_000:
        # Verify zip central directory quickly
        try:
            with zipfile.ZipFile(dest) as zf:
                if len(zf.namelist()) > 10:
                    print(f"Reusing verified existing archive: {dest}", flush=True)
                    return
        except zipfile.BadZipFile:
            print(f"Resuming incomplete archive: {dest}", flush=True)
    cmd = [
        "curl", "-L", "-C", "-", "--retry", "5", "--retry-delay", "5",
        "--fail", "-sS", "-o", str(dest), url,
    ]
    print(f"Downloading {url} -> {dest} ...", flush=True)
    t0 = time.monotonic()
    subprocess.run(cmd, check=True)
    print(f"Downloaded {dest.name} ({dest.stat().st_size / (1024**3):.2f} GiB) in {time.monotonic() - t0:.1f}s", flush=True)


def filter_coco_metadata(ann_zip: Path, *, min_side: int = 256, seed: int = 20261213) -> tuple[list[dict], dict]:
    with zipfile.ZipFile(ann_zip) as zf:
        inst = json.loads(zf.read("annotations/instances_train2017.json"))
        caps = json.loads(zf.read("annotations/captions_train2017.json"))

    cat_name = {c["id"]: c["name"] for c in inst["categories"]}
    bad_ids_label: set[int] = set()
    for ann in inst["annotations"]:
        if cat_name.get(ann["category_id"]) in EXCLUDED_COCO_CATS:
            bad_ids_label.add(int(ann["image_id"]))

    bad_ids_caption: set[int] = set()
    for cap in caps["annotations"]:
        if FLYING_CAPTION_RE.search(cap.get("caption", "")):
            bad_ids_caption.add(int(cap["image_id"]))

    too_small = 0
    clean_imgs: list[dict] = []
    for img in inst["images"]:
        iid = int(img["id"])
        w, h = int(img["width"]), int(img["height"])
        if min(w, h) < min_side:
            too_small += 1
            continue
        if iid in bad_ids_label or iid in bad_ids_caption:
            continue
        clean_imgs.append({"id": iid, "file_name": img["file_name"], "width": w, "height": h})

    rng = random.Random(seed)
    rng.shuffle(clean_imgs)
    stats = {
        "coco_total_train2017": len(inst["images"]),
        "excluded_by_coco_boxes": len(bad_ids_label),
        "excluded_by_coco_captions": len(bad_ids_caption),
        "excluded_min_side_lt_256": too_small,
        "stage1_clean_candidates": len(clean_imgs),
    }
    print(f"Stage-1 COCO filter stats: {json.dumps(stats)}", flush=True)
    return clean_imgs, stats


def letterbox_1920x1216(bgr: np.ndarray) -> tuple[np.ndarray, np.ndarray, tuple[int, int, int, int]]:
    oh, ow = bgr.shape[:2]
    scale = min(1920.0 / ow, 1216.0 / oh)
    nw = min(int(round(ow * scale)), 1920)
    nh = min(int(round(oh * scale)), 1216)
    pl = (1920 - nw) // 2
    pt = (1216 - nh) // 2
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    resized = cv2.resize(bgr, (nw, nh), interpolation=interp)
    canvas = np.zeros((1216, 1920, 3), dtype=np.uint8)
    canvas[pt : pt + nh, pl : pl + nw] = resized
    gray = cv2.cvtColor(canvas, cv2.COLOR_BGR2GRAY)
    return canvas, gray, (pl, pt, pl + nw, pt + nh)


def decode_and_letterbox_batch(zf_path: Path, metas: list[dict], pool: ThreadPoolExecutor) -> list[dict]:
    with zipfile.ZipFile(zf_path) as zf:
        raws = [(m, zf.read(f"train2017/{m['file_name']}")) for m in metas]

    def _prep(item: tuple[dict, bytes]) -> dict | None:
        m, raw = item
        arr = np.frombuffer(raw, dtype=np.uint8)
        bgr = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if bgr is None:
            return None
        oh, ow = bgr.shape[:2]
        canvas, gray, rect = letterbox_1920x1216(bgr)
        return {
            "id": m["id"],
            "file_name": m["file_name"],
            "orig_size": [ow, oh],
            "canvas": canvas,
            "gray": gray,
            "rect": rect,
        }

    out = [r for r in pool.map(_prep, raws) if r is not None]
    return out


class PurityWorker:
    """Runs W32 -> Top-3 W48 crop filtering on one GPU in BF16."""

    def __init__(self, root: Path, device: torch.device):
        self.device = device
        self.m32 = W32Proposal(HRNetCheckpointGraph("hrnet_w32")).to(device)
        self.m32.load_state_dict(
            torch.load(root / "outputs/checkpoints/w32/best.pt", map_location="cpu", weights_only=True)["model"]
        )
        self.m32.eval()
        self.m48 = W48CropDetector(HRNetCheckpointGraph("hrnet_w48")).to(device)
        self.m48.load_state_dict(
            torch.load(root / "outputs/checkpoints/w48/best.pt", map_location="cpu", weights_only=True)["model"]
        )
        self.m48.eval()
        if device.type == "cuda":
            self.m32 = self.m32.to(memory_format=torch.channels_last)
            self.m48 = self.m48.to(memory_format=torch.channels_last)

    @torch.inference_mode()
    def check_batch(
        self,
        items: list[dict],
        *,
        w32_peak_thresh: float = 0.45,
        w48_obj_thresh: float = 0.30,
    ) -> list[dict]:
        if not items:
            return []
        grays = np.stack([np.stack([it["gray"], it["gray"]], axis=0) for it in items], axis=0)  # [B,2,1216,1920]
        x = torch.from_numpy(grays).to(self.device, non_blocking=True).float().div_(255.0)
        amp_on = self.device.type == "cuda"
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
            hm_probs = self.m32(x)["heatmap"].sigmoid()  # [B, 2, 152, 240]
        hm_np = hm_probs.float().cpu().numpy()

        crop_tensors = []
        crop_meta = []  # (item_idx, (x0, y0, x1, y1))
        w32_peaks = []
        for idx, it in enumerate(items):
            p_max = hm_np[idx].max(axis=0)  # [152, 240]
            p_cls = hm_np[idx].argmax(axis=0)
            x0, y0, x1, y1 = it["rect"]
            # Fast content mask at stride-8
            r8_x0, r8_y0 = (x0 + 7) // 8, (y0 + 7) // 8
            r8_x1, r8_y1 = x1 // 8, y1 // 8
            valid8 = np.zeros_like(p_max, dtype=bool)
            valid8[r8_y0:r8_y1, r8_x0:r8_x1] = True
            peak_val = float(p_max[valid8].max()) if valid8.any() else float(p_max.max())
            w32_peaks.append(peak_val)

            # Top-3 3x3 peaks on stride-8 grid (separation >= 16 stride-8 cells = 128 px)
            masked = np.where(valid8, p_max, -1.0)
            maxima = valid8 & (masked == cv2.dilate(masked, np.ones((3, 3), np.uint8)))
            avail = maxima.astype(np.uint8)
            windows = []
            for _ in range(3):
                if not avail.any():
                    break
                _, _, _, (px8, py8) = cv2.minMaxLoc(masked, mask=avail)
                cx = px8 * 8 + 4
                cy = py8 * 8 + 4
                left = max(0, min(cx - 256, 1920 - 512))
                top = max(0, min(cy - 256, 1216 - 512))
                win = (left, top, left + 512, top + 512)
                if win not in windows:
                    windows.append(win)
                    patches, _ = crop_pair(it["gray"], it["gray"], left, top, 512)
                    crop_tensors.append(patches)
                    crop_meta.append((idx, win))
                cv2.circle(avail, (px8, py8), 16, 0, thickness=-1)

        w48_max_by_item = [0.0] * len(items)
        boxes_by_item: list[list[dict]] = [[] for _ in items]
        if crop_tensors:
            cbatch = torch.from_numpy(np.stack(crop_tensors, axis=0)).to(self.device, non_blocking=True).float().div_(255.0)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16, enabled=amp_on):
                out48 = self.m48(cbatch)
            objs = out48["objectness"].sigmoid()[:, 0].float().cpu().numpy()
            offs = out48["offset"].float().cpu().numpy()
            sizes = out48["size"].float().cpu().numpy()
            clsl = out48["class_logits"].float().cpu().numpy()
            for ci, (item_idx, (wx0, wy0, _, _)) in enumerate(crop_meta):
                om = float(objs[ci].max())
                if om > w48_max_by_item[item_idx]:
                    w48_max_by_item[item_idx] = om
                if om >= w48_obj_thresh:
                    dets = _greedy_decode(objs[ci], offs[ci], sizes[ci], clsl[ci], w48_obj_thresh, x_offset=wx0, y_offset=wy0)
                    for d in dets:
                        boxes_by_item[item_idx].append({
                            "label": config.CLASS_NAMES[d["class"]],
                            "conf": float(d["confidence"]),
                            "bbox_xyxy": [
                                d["cx"] - d["w"] / 2,
                                d["cy"] - d["h"] / 2,
                                d["cx"] + d["w"] / 2,
                                d["cy"] + d["h"] / 2,
                            ],
                        })

        results = []
        for idx, it in enumerate(items):
            p32 = w32_peaks[idx]
            p48 = w48_max_by_item[idx]
            rejected = (p32 >= w32_peak_thresh) or (p48 >= w48_obj_thresh)
            results.append({
                **it,
                "w32_peak": round(p32, 4),
                "w48_obj_max": round(p48, 4),
                "rejected": rejected,
                "boxes": boxes_by_item[idx],
            })
        return results


def write_background_sample(
    trainable_root: Path,
    item: dict,
    *,
    has_attr: bool,
    zero_hm_bytes: bytes | None = None,
) -> dict:
    seq = f"bg_{item['id']:012d}"
    stem = "frame0"
    ow, oh = item["orig_size"]

    img_dir = trainable_root / "images/backgrounds" / seq
    box_dir = trainable_root / "bounding_box_classes/backgrounds" / seq
    hm_dir = trainable_root / "heatmap/backgrounds" / seq
    img_dir.mkdir(parents=True, exist_ok=True)
    box_dir.mkdir(parents=True, exist_ok=True)
    hm_dir.mkdir(parents=True, exist_ok=True)

    img_path = img_dir / f"{stem}.jpg"
    ok, buf = cv2.imencode(".jpg", item["canvas"], [cv2.IMWRITE_JPEG_QUALITY, 92])
    assert ok, f"Failed JPEG encode for {seq}"
    img_path.write_bytes(buf.tobytes())

    box_doc = {
        "dataset": "backgrounds",
        "sequence": seq,
        "frame": stem,
        "image_width": 1920,
        "image_height": 1216,
        "original_width": ow,
        "original_height": oh,
        "boxes": [],
    }
    (box_dir / f"{stem}.json").write_text(json.dumps(box_doc) + "\n")

    hm_path = hm_dir / f"{stem}.npy"
    if zero_hm_bytes is not None:
        hm_path.write_bytes(zero_hm_bytes)
    else:
        np.save(hm_path, np.zeros((1, 304, 480), dtype=np.float16))

    attr_rel = None
    if has_attr:
        attr_dir = trainable_root / "attributes/backgrounds" / seq
        attr_dir.mkdir(parents=True, exist_ok=True)
        attr_doc = {
            "dataset": "backgrounds",
            "sequence": seq,
            "frame": stem,
            "supervision_status": "confirmed_empty",
            "run9_split": "train",
            "sequence_background": "no_boxes",
            "sequence_subtype": "no_boxes",
            "sequence_sky_box_fraction": None,
            "frame_background": "no_boxes",
            "sky_boxes": 0,
            "busy_boxes": 0,
            "boxes": [],
        }
        (attr_dir / f"{stem}.json").write_text(json.dumps(attr_doc) + "\n")
        attr_rel = f"attributes/backgrounds/{seq}/{stem}.json"

    row = {
        "ok": True,
        "dataset": "backgrounds",
        "sequence": seq,
        "frame": stem,
        "image": f"images/backgrounds/{seq}/{stem}.jpg",
        "bbox": f"bounding_box_classes/backgrounds/{seq}/{stem}.json",
        "heatmap": f"heatmap/backgrounds/{seq}/{stem}.npy",
        "source": f"coco2017/{item['file_name']}",
        "split": "train",
        "original_size": [ow, oh],
        "boxes": 0,
        "classes": {"bird": 0, "non-bird": 0},
        "supervision_status": "confirmed_empty",
        "run9_split": "train",
        "frame_background": "no_boxes",
        "sky_boxes": 0,
        "busy_boxes": 0,
    }
    if attr_rel is not None:
        row["attributes"] = attr_rel
    return row


def render_grid(items: list[dict], out_path: Path, title: str, *, cols: int = 4, draw_boxes: bool = False) -> None:
    if not items:
        return
    rows = (len(items) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(cols * 4.2, rows * 2.9), dpi=135)
    axes_flat = np.atleast_1d(axes).ravel()
    for ax, it in zip(axes_flat, items):
        rgb = cv2.cvtColor(it["canvas"], cv2.COLOR_BGR2RGB)
        if draw_boxes:
            for b in it["boxes"]:
                x0, y0, x1, y1 = [int(round(v)) for v in b["bbox_xyxy"]]
                cv2.rectangle(rgb, (x0, y0), (x1, y1), (255, 70, 50), 5)
                cv2.putText(
                    rgb,
                    f"{b['label']} {b['conf']:.2f}",
                    (x0, max(28, y0 - 8)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    1.0,
                    (255, 70, 50),
                    3,
                    cv2.LINE_AA,
                )
        ax.imshow(cv2.resize(rgb, (480, 304), interpolation=cv2.INTER_AREA))
        ax.set_title(
            f"COCO {it['id']} | W32={it['w32_peak']:.2f} W48={it['w48_obj_max']:.2f}",
            fontsize=8.2,
            color="#b30000" if it["rejected"] else "#1b4332",
            fontweight="bold",
        )
        ax.axis("off")
    for ax in axes_flat[len(items) :]:
        ax.axis("off")
    fig.suptitle(title, fontsize=12, fontweight="bold")
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(out_path, bbox_inches="tight")
    plt.close(fig)


def update_manifests(root: Path, new_rows: list[dict]) -> dict:
    train_jsonl = root / "data/train.jsonl"
    pairs_path = root / "manifests/run9-pairs.jsonl"
    split_path = root / "manifests/run9-split.json"

    old_rows = [json.loads(l) for l in train_jsonl.read_text().splitlines() if l.strip()]
    kept_rows = [r for r in old_rows if r.get("dataset") != "backgrounds"]
    merged_rows = kept_rows + new_rows
    _write_jsonl_atomic(train_jsonl, merged_rows, compact=False)

    old_pairs = [json.loads(l) for l in pairs_path.read_text().splitlines() if l.strip()]
    kept_pairs = [p for p in old_pairs if p.get("dataset") != "backgrounds"]
    new_pairs = [
        {
            "dataset": "backgrounds",
            "sequence": r["sequence"],
            "prev": r["frame"],
            "curr": r["frame"],
            "identity": True,
            "split": "train",
            "synthetic": False,
            "prev_status": "confirmed_empty",
            "curr_status": "confirmed_empty",
        }
        for r in new_rows
    ]
    merged_pairs = kept_pairs + new_pairs
    _write_jsonl_atomic(pairs_path, merged_pairs, compact=True)

    split_doc = json.loads(split_path.read_text())
    split_doc["frames"] = [f for f in split_doc.get("frames", []) if f.get("dataset") != "backgrounds"] + [
        {"dataset": "backgrounds", "sequence": r["sequence"], "frame": r["frame"], "split": "train"}
        for r in new_rows
    ]
    recs = split_doc.setdefault("recordings", {})
    recs["backgrounds"] = {
        "test": [],
        "val": [],
        "train": [r["sequence"] for r in new_rows],
    }
    _write_json_atomic(split_path, split_doc)
    return {
        "train_jsonl_total": len(merged_rows),
        "run9_pairs_total": len(merged_pairs),
        "backgrounds_train_added": len(new_rows),
        "backgrounds_val_test_count": 0,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("/home/run9-jarvis"))
    parser.add_argument("--out-dir", type=Path, default=None)
    parser.add_argument("--dl-dir", type=Path, default=None)
    parser.add_argument("--target-count", type=int, default=20000)
    parser.add_argument("--w32-thresh", type=float, default=0.45)
    parser.add_argument("--w48-thresh", type=float, default=0.30)
    parser.add_argument("--batch-per-gpu", type=int, default=8)
    parser.add_argument("--keep-zips", action="store_true")
    args = parser.parse_args()

    t0 = time.monotonic()
    root = args.root
    trainable = root / "trainable"
    out_dir = args.out_dir or (root / "outputs/w32-v2-prep-audit")
    out_dir.mkdir(parents=True, exist_ok=True)
    has_attr = (trainable / "attributes").is_dir()

    dl_dir = pick_download_dir(args.dl_dir)
    ann_zip = dl_dir / "annotations_trainval2017.zip"
    img_zip = dl_dir / "train2017.zip"
    download_file(COCO_ANN_URL, ann_zip)
    download_file(COCO_IMG_URL, img_zip)

    candidates, stage1_stats = filter_coco_metadata(ann_zip, min_side=256, seed=20261213)
    # Remove any old backgrounds/ dir before fresh clean write
    for sub in ("images/backgrounds", "bounding_box_classes/backgrounds", "heatmap/backgrounds", "attributes/backgrounds"):
        target_sub = trainable / sub
        if target_sub.exists():
            shutil.rmtree(target_sub)

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    devices = [torch.device(f"cuda:{i}") for i in range(max(1, n_gpus))] if n_gpus else [torch.device("cpu")]
    workers = [PurityWorker(root, dev) for dev in devices]
    print(f"Running Stage-2 W32+W48 purity filter across {len(workers)} GPU(s)...", flush=True)

    # Pre-serialize one shared empty float16 heatmap .npy buffer
    import io

    hm_buf = io.BytesIO()
    np.save(hm_buf, np.zeros((1, 304, 480), dtype=np.float16))
    zero_hm_bytes = hm_buf.getvalue()

    kept_rows: list[dict] = []
    kept_preview: list[dict] = []
    rejected_samples: list[dict] = []
    scanned = 0
    rejected_count = 0
    chunk_size = args.batch_per_gpu * len(workers) * 4

    with ThreadPoolExecutor(max_workers=16) as dec_pool, ThreadPoolExecutor(max_workers=8) as io_pool:
        for start in range(0, len(candidates), chunk_size):
            if len(kept_rows) >= args.target_count:
                break
            chunk = candidates[start : start + chunk_size]
            decoded = decode_and_letterbox_batch(img_zip, chunk, dec_pool)
            scanned += len(decoded)

            # Dispatch sub-batches to GPUs concurrently (one dedicated thread per GPU worker)
            sub_size = args.batch_per_gpu
            sub_batches = [decoded[i : i + sub_size] for i in range(0, len(decoded), sub_size)]

            def _run_worker_batches(worker, indexed_batches):
                out = []
                for bi, sb in indexed_batches:
                    out.append(
                        (
                            bi,
                            worker.check_batch(
                                sb,
                                w32_peak_thresh=args.w32_thresh,
                                w48_obj_thresh=args.w48_thresh,
                            ),
                        )
                    )
                return out

            worker_queues = [[] for _ in workers]
            for bi, sb in enumerate(sub_batches):
                worker_queues[bi % len(workers)].append((bi, sb))

            ordered_chunks: dict[int, list[dict]] = {}
            with ThreadPoolExecutor(max_workers=len(workers)) as g_pool:
                futs = [
                    g_pool.submit(_run_worker_batches, workers[wi], worker_queues[wi])
                    for wi in range(len(workers))
                    if worker_queues[wi]
                ]
                for fut in futs:
                    for bi, res_list in fut.result():
                        ordered_chunks[bi] = res_list

            gpu_results: list[dict] = []
            for bi in range(len(sub_batches)):
                gpu_results.extend(ordered_chunks[bi])

            to_write = []
            for res in gpu_results:
                if res["rejected"]:
                    rejected_count += 1
                    if len(rejected_samples) < 16 or (res["boxes"] and len(rejected_samples) < 32):
                        rejected_samples.append(res)
                else:
                    if len(kept_rows) + len(to_write) < args.target_count:
                        to_write.append(res)
                        if len(kept_preview) < 24:
                            kept_preview.append(res)

            rows_written = list(
                io_pool.map(
                    lambda it: write_background_sample(trainable, it, has_attr=has_attr, zero_hm_bytes=zero_hm_bytes),
                    to_write,
                )
            )
            kept_rows.extend(rows_written)

            if len(kept_rows) % 2000 < chunk_size or len(kept_rows) >= args.target_count:
                elapsed = max(1e-3, time.monotonic() - t0)
                rate = len(kept_rows) / elapsed
                eta = (args.target_count - len(kept_rows)) / rate if rate > 0 else 0.0
                print(
                    f"[backgrounds] kept={len(kept_rows)}/{args.target_count} "
                    f"scanned={scanned} rejected_stage2={rejected_count} ({rejected_count/max(1,scanned)*100:.2f}%) "
                    f"rate={rate:.1f}/s eta={eta:.0f}s",
                    flush=True,
                )

    assert len(kept_rows) == args.target_count, f"Only collected {len(kept_rows)}/{args.target_count} backgrounds!"

    manifest_res = update_manifests(root, kept_rows)

    # Render spot-check contact sheets
    rej_vis = sorted(rejected_samples, key=lambda x: (len(x["boxes"]), x["w48_obj_max"], x["w32_peak"]), reverse=True)[:16]
    render_grid(
        rej_vis,
        out_dir / "backgrounds_rejected_sample_16.png",
        "Stage-2 Purity Filter Rejections — 16 Flagged COCO Images Excluded From Training",
        cols=4,
        draw_boxes=True,
    )
    render_grid(
        kept_preview[:24],
        out_dir / "backgrounds_kept_sample_24.png",
        "Verified Clean True-Negative Backgrounds — 24 Sampled COCO Images Kept (Zero Flying Objects)",
        cols=4,
        draw_boxes=False,
    )

    # Verify files on disk
    for r in kept_rows[::50]:
        assert (trainable / r["image"]).is_file()
        assert (trainable / r["bbox"]).is_file()
        assert (trainable / r["heatmap"]).is_file()

    if not args.keep_zips:
        for zp in (ann_zip, img_zip):
            zp.unlink(missing_ok=True)
        try:
            dl_dir.rmdir()
        except OSError:
            pass

    report = {
        "elapsed_s": round(time.monotonic() - t0, 2),
        "stage1_coco_filter": stage1_stats,
        "stage2_detector_filter": {
            "w32_thresh": args.w32_thresh,
            "w48_thresh": args.w48_thresh,
            "candidates_scanned": scanned,
            "rejected_stage2": rejected_count,
            "rejection_rate_pct": round(rejected_count / max(1, scanned) * 100.0, 2),
            "kept_target": len(kept_rows),
        },
        "manifests": manifest_res,
    }
    _write_json_atomic(out_dir / "backgrounds-ingest-report.json", report)
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
