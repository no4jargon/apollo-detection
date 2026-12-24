"""Dataset and Mode-2 crop geometry matching apollo-run7-gray-cascade (336x336)."""

from __future__ import annotations

import json
import math
import random
from pathlib import Path

import cv2
import numpy as np
import torch
from torch.utils.data import Dataset

SIDE = 336
CONTENT = 324
PAD = 6
PAD_VAL = 114
CANVAS_W = 1920
CANVAS_H = 1216

CLASS_TO_ID = {"bird": 0, "non-bird": 1, "nonbird": 1}


def exact_content_rect(original_size: tuple[int, int], canvas_wh: tuple[int, int] = (CANVAS_W, CANVAS_H)) -> tuple[int, int, int, int]:
    """Compute (x0, y0, x1, y1) unpadded content rect on the fixed 1920x1216 canvas."""
    ow, oh = float(original_size[0]), float(original_size[1])
    cw, ch = int(canvas_wh[0]), int(canvas_wh[1])
    scale = min(cw / max(ow, 1.0), ch / max(oh, 1.0))
    nw = min(int(round(ow * scale)), cw)
    nh = min(int(round(oh * scale)), ch)
    x0 = (cw - nw) // 2
    y0 = (ch - nh) // 2
    return (x0, y0, x0 + nw, y0 + nh)


def load_frame_records(
    trainable_root: Path,
    pairs_manifest: Path,
    *,
    split: str,
    backgrounds_manifest: Path | None = None,
    frames_manifest: Path | None = None,
) -> list[dict]:
    """Deduplicate (dataset, sequence, curr) frames from run9-pairs.jsonl for a split."""
    seq_bgs: dict[tuple[str, str], str] = {}
    if backgrounds_manifest is not None and backgrounds_manifest.is_file():
        payload = json.loads(backgrounds_manifest.read_text())
        for row in payload.get("sequences", []):
            seq_bgs[(row["dataset"], row["sequence"])] = row.get("broad_category", "unknown")

    frame_index: dict[tuple[str, str, str], dict] = {}
    if frames_manifest is not None and frames_manifest.is_file():
        with frames_manifest.open() as stream:
            for line in stream:
                if not line.strip():
                    continue
                row = json.loads(line)
                frame_index[(row["dataset"], row["sequence"], row["frame"])] = row

    seen: set[tuple[str, str, str]] = set()
    records: list[dict] = []
    with pairs_manifest.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            if row.get("split") != split:
                continue
            status = row.get("curr_status", "annotated")
            if status not in ("annotated", "confirmed_empty"):
                continue
            key = (row["dataset"], row["sequence"], row["curr"])
            if key in seen:
                continue
            seen.add(key)
            ds, sq, fr = key
            info = frame_index.get(key)
            if info is not None:
                image_path = trainable_root / info["image"]
                box_path = trainable_root / info["bbox"]
                raw_orig = info.get("original_size")
                orig_size = (int(raw_orig[0]), int(raw_orig[1])) if raw_orig else None
                classes = info.get("classes") or {}
                has_positives = False if status == "confirmed_empty" else (
                    (int(classes.get("bird", 0)) + int(classes.get("non-bird", 0))) > 0
                )
            else:
                folder = trainable_root / "images" / ds / sq
                matches = sorted(folder.glob(f"{fr}.*"))
                if not matches:
                    raise FileNotFoundError(f"Missing image for {ds}/{sq}/{fr} in {folder}")
                image_path = matches[0]
                box_path = trainable_root / "bounding_box_classes" / ds / sq / f"{fr}.json"
                orig_size = None
                has_positives = None
            records.append(
                {
                    "dataset": ds,
                    "sequence": sq,
                    "frame": fr,
                    "status": status,
                    "image_path": image_path,
                    "box_path": box_path,
                    "seq_bg": seq_bgs.get((ds, sq), "unknown"),
                    "orig_size": orig_size,
                    "has_positives": has_positives,
                }
            )
    return records


def load_box_payload(box_path: Path) -> tuple[list[dict], tuple[int, int] | None, tuple[int, int]]:
    """Read box JSON -> (boxes_px_xywh_norm, original_wh, canvas_wh)."""
    payload = json.loads(box_path.read_text())
    cw = int(payload.get("image_width", CANVAS_W))
    ch = int(payload.get("image_height", CANVAS_H))
    ow = payload.get("original_width")
    oh = payload.get("original_height")
    orig = (int(ow), int(oh)) if (ow and oh) else None
    boxes = []
    for b in payload.get("boxes", []):
        cls_name = b.get("class")
        if cls_name not in CLASS_TO_ID:
            continue
        cx = float(b["x_center"])
        cy = float(b["y_center"])
        bw = float(b["x_width"])
        bh = float(b["y_width"])
        boxes.append(
            {
                "cls": CLASS_TO_ID[cls_name],
                "cx": cx * cw,
                "cy": cy * ch,
                "w": bw * cw,
                "h": bh * ch,
            }
        )
    return boxes, orig, (cw, ch)


def load_w32_proposal_entries(
    proposals_path: Path | None,
    eligible_keys: set[tuple[str, str, str]],
) -> list[dict]:
    """Load train-only W32 proposal peaks from proposals-*.jsonl."""
    if proposals_path is None or not proposals_path.is_file():
        return []
    entries = []
    with proposals_path.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            for prop in row.get("proposals", []):
                pair = prop.get("pair") or {}
                key = (pair.get("dataset"), pair.get("sequence"), pair.get("curr"))
                if key in eligible_keys and "peak" in prop:
                    entries.append({"key": key, "peak": prop["peak"], "score": float(prop.get("score", 0.0))})
    return entries


def clamp_square_window(
    cx: float,
    cy: float,
    side: int,
    bounds: tuple[int, int, int, int],
) -> tuple[int, int]:
    """Clamp top-left of an SxS square inside bounds (x0, y0, x1, y1)."""
    bx0, by0, bx1, by1 = bounds
    bw = bx1 - bx0
    bh = by1 - by0
    if bw <= side:
        left = bx0 + (bw - side) // 2
    else:
        left = int(round(max(bx0, min(cx - 0.5 * side, bx1 - side))))
    if bh <= side:
        top = by0 + (bh - side) // 2
    else:
        top = int(round(max(by0, min(cy - 0.5 * side, by1 - side))))
    left = max(0, min(left, CANVAS_W - side))
    top = max(0, min(top, CANVAS_H - side))
    return left, top


def extract_crop_and_boxes(
    gray: np.ndarray,
    boxes_px: list[dict],
    content_rect: tuple[int, int, int, int],
    left: int,
    top: int,
    source_side: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Extract SxS crop, fill letterbox bars with 114, resize to 324x324, pad to 336x336."""
    img_h, img_w = gray.shape[:2]
    x0, y0, x1, y1 = content_rect
    # Copy only the source crop region and fill outside content_rect with PAD_VAL (114).
    crop_h = min(source_side, img_h - top)
    crop_w = min(source_side, img_w - left)
    patch = np.full((source_side, source_side), PAD_VAL, dtype=np.uint8)
    ix0 = max(left, x0)
    iy0 = max(top, y0)
    ix1 = min(left + crop_w, x1)
    iy1 = min(top + crop_h, y1)
    if ix1 > ix0 and iy1 > iy0:
        patch[iy0 - top : iy1 - top, ix0 - left : ix1 - left] = gray[iy0:iy1, ix0:ix1]

    if source_side != CONTENT:
        content_img = cv2.resize(patch, (CONTENT, CONTENT), interpolation=cv2.INTER_LINEAR)
    else:
        content_img = patch

    canvas = np.full((SIDE, SIDE), PAD_VAL, dtype=np.uint8)
    canvas[PAD : PAD + CONTENT, PAD : PAD + CONTENT] = content_img

    scale = CONTENT / float(source_side)
    out_boxes: list[list[float]] = []
    out_cls: list[int] = []
    for b in boxes_px:
        # Map center into 336x336 coordinates; keep if center falls in [PAD, PAD+CONTENT).
        mcx = PAD + (b["cx"] - left) * scale
        mcy = PAD + (b["cy"] - top) * scale
        if not (PAD <= mcx < PAD + CONTENT and PAD <= mcy < PAD + CONTENT):
            continue
        mx1 = max(float(PAD), PAD + (b["cx"] - 0.5 * b["w"] - left) * scale)
        my1 = max(float(PAD), PAD + (b["cy"] - 0.5 * b["h"] - top) * scale)
        mx2 = min(float(PAD + CONTENT), PAD + (b["cx"] + 0.5 * b["w"] - left) * scale)
        my2 = min(float(PAD + CONTENT), PAD + (b["cy"] + 0.5 * b["h"] - top) * scale)
        mw = mx2 - mx1
        mh = my2 - my1
        if mw < 2.0 or mh < 2.0:
            continue
        out_boxes.append([(mx1 + mx2) * 0.5 / SIDE, (my1 + my2) * 0.5 / SIDE, mw / SIDE, mh / SIDE])
        out_cls.append(int(b["cls"]))

    if out_boxes:
        boxes_arr = np.asarray(out_boxes, dtype=np.float32)
        cls_arr = np.asarray(out_cls, dtype=np.int64)
    else:
        boxes_arr = np.zeros((0, 4), dtype=np.float32)
        cls_arr = np.zeros((0,), dtype=np.int64)
    return canvas, boxes_arr, cls_arr


def _apply_motion_blur(img: np.ndarray, ksize: int, angle_deg: float) -> np.ndarray:
    kernel = np.zeros((ksize, ksize), dtype=np.float32)
    kernel[ksize // 2, :] = 1.0
    mat = cv2.getRotationMatrix2D((ksize / 2.0 - 0.5, ksize / 2.0 - 0.5), angle_deg, 1.0)
    kernel = cv2.warpAffine(kernel, mat, (ksize, ksize))
    s = kernel.sum()
    if s > 0:
        kernel /= s
    return cv2.filter2D(img, -1, kernel)


def apply_train_augmentations(
    canvas: np.ndarray,
    boxes_arr: np.ndarray,
    rng: random.Random,
) -> tuple[np.ndarray, np.ndarray]:
    """Apply horizontal flip + launch blur/noise only inside the [PAD:PAD+CONTENT] region."""
    content = canvas[PAD : PAD + CONTENT, PAD : PAD + CONTENT].copy()
    if rng.random() < 0.5:
        content = content[:, ::-1].copy()
        if len(boxes_arr):
            boxes_arr = boxes_arr.copy()
            boxes_arr[:, 0] = 1.0 - boxes_arr[:, 0]

    if rng.random() < 0.20:
        ksize = rng.choice((3, 5, 7, 9, 11))
        content = _apply_motion_blur(content, ksize, rng.uniform(0.0, 180.0))

    if rng.random() < 0.20:
        gain = rng.uniform(0.85, 1.15)
        bias = rng.uniform(-10.0, 10.0)
        content = np.clip(content.astype(np.float32) * gain + bias, 0.0, 255.0).astype(np.uint8)

    if rng.random() < 0.15:
        sigma = rng.uniform(2.0, 7.0)
        np_rng = np.random.default_rng(rng.randrange(0, 2**31 - 1))
        noise = np_rng.normal(0.0, sigma, size=content.shape).astype(np.float32)
        content = np.clip(content.astype(np.float32) + noise, 0.0, 255.0).astype(np.uint8)

    out = np.full((SIDE, SIDE), PAD_VAL, dtype=np.uint8)
    out[PAD : PAD + CONTENT, PAD : PAD + CONTENT] = content
    return out, boxes_arr


class Mode2CropTrainDataset(Dataset):
    """Mode-2 336x336 training sampler: 45% native positive, 25% looming, 15% W32 prop, 15% bg."""

    def __init__(
        self,
        records: list[dict],
        *,
        proposals: list[dict] | None = None,
        epoch_samples: int = 80_000,
        seed: int = 42,
    ):
        self.records = records
        self.by_key = {(r["dataset"], r["sequence"], r["frame"]): r for r in records}
        # Use manifest positive flags when available; fall back to box JSON scan otherwise.
        self.positives: list[dict] = []
        self._meta_cache: dict[tuple[str, str, str], tuple[list[dict], tuple[int, int, int, int]]] = {}
        for r in records:
            if r["status"] == "confirmed_empty":
                continue
            hp = r.get("has_positives")
            if hp is not None:
                if hp:
                    self.positives.append(r)
                continue
            boxes_px, orig, canvas_wh = load_box_payload(r["box_path"])
            rect = exact_content_rect(orig, canvas_wh) if orig else (0, 0, canvas_wh[0], canvas_wh[1])
            self._meta_cache[(r["dataset"], r["sequence"], r["frame"])] = (boxes_px, rect)
            if boxes_px:
                self.positives.append(r)
        if not self.positives:
            raise ValueError("Mode2CropTrainDataset requires at least one positive frame")
        self.proposals = proposals or []
        self.epoch_samples = epoch_samples
        self.seed = seed
        self.epoch = 0

    def set_epoch(self, epoch: int) -> None:
        self.epoch = int(epoch)

    def _get_meta(self, rec: dict) -> tuple[list[dict], tuple[int, int, int, int]]:
        key = (rec["dataset"], rec["sequence"], rec["frame"])
        cached = self._meta_cache.get(key)
        if cached is not None:
            return cached
        boxes_px, orig, canvas_wh = load_box_payload(rec["box_path"])
        rect = exact_content_rect(orig, canvas_wh) if orig else (0, 0, canvas_wh[0], canvas_wh[1])
        self._meta_cache[key] = (boxes_px, rect)
        return boxes_px, rect

    def __len__(self) -> int:
        return self.epoch_samples

    def _draw_positive(self, rng: random.Random) -> tuple[dict, list[dict], tuple[int, int, int, int], dict]:
        for _ in range(32):
            rec = rng.choice(self.positives)
            boxes_px, rect = self._get_meta(rec)
            if boxes_px:
                return rec, boxes_px, rect, rng.choice(boxes_px)
        raise RuntimeError("Unable to sample a non-empty positive frame from positives pool")

    def __getitem__(self, idx: int) -> dict:
        rng = random.Random((self.seed + self.epoch * 1000003) * 0x9E3779B9 + idx)
        p = rng.random()
        if p < 0.45:
            # 45% native 324x324 positive crop (2/3 tight +-35 px, 1/3 wide +-135 px)
            rec, boxes_px, rect, target_box = self._draw_positive(rng)
            jitter = 35.0 if rng.random() < (2.0 / 3.0) else 135.0
            cx = target_box["cx"] + rng.uniform(-jitter, jitter)
            cy = target_box["cy"] + rng.uniform(-jitter, jitter)
            source_side = CONTENT
        elif p < 0.70:
            # 25% multi-scale looming positive crop (S in [360, 1216] -> 324)
            rec, boxes_px, rect, target_box = self._draw_positive(rng)
            source_side = int(round(math.exp(rng.uniform(math.log(360.0), math.log(float(CANVAS_H))))))
            source_side = max(CONTENT, min(source_side, CANVAS_H))
            jitter = 0.35 * source_side
            cx = target_box["cx"] + rng.uniform(-jitter, jitter)
            cy = target_box["cy"] + rng.uniform(-jitter, jitter)
        elif p < 0.85 and self.proposals:
            # 15% W32 proposal hard-negative / proposal-centered crops
            prop = rng.choice(self.proposals)
            rec = self.by_key[prop["key"]]
            boxes_px, rect = self._get_meta(rec)
            cx, cy = float(prop["peak"][0]), float(prop["peak"][1])
            source_side = CONTENT if rng.random() < 0.5 else rng.randint(480, 960)
        else:
            # 15% random background crops across annotated + confirmed_empty
            rec = rng.choice(self.records)
            boxes_px, rect = self._get_meta(rec)
            source_side = CONTENT if rng.random() < 0.5 else rng.randint(CONTENT, CANVAS_H)
            x0, y0, x1, y1 = rect
            cx = rng.uniform(x0, max(x0 + 1, x1))
            cy = rng.uniform(y0, max(y0 + 1, y1))

        left, top = clamp_square_window(cx, cy, source_side, rect)
        gray = cv2.imread(str(rec["image_path"]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Failed to decode {rec['image_path']}")
        canvas, boxes_arr, cls_arr = extract_crop_and_boxes(gray, boxes_px, rect, left, top, source_side)
        canvas, boxes_arr = apply_train_augmentations(canvas, boxes_arr, rng)
        tensor = torch.from_numpy(canvas).unsqueeze(0).float().div_(255.0)
        return {
            "image": tensor,
            "bboxes": torch.from_numpy(boxes_arr),
            "cls": torch.from_numpy(cls_arr),
        }


class Mode2CropValDataset(Dataset):
    """Deterministic Mode-2 validation suite (native 324, looming multi-scale, background)."""

    def __init__(
        self,
        records: list[dict],
        *,
        n_native: int = 1536,
        n_looming: int = 1024,
        n_bg: int = 1536,
        seed: int = 20261211,
    ):
        rng = random.Random(seed)
        meta_cache: dict[tuple[str, str, str], tuple[list[dict], tuple[int, int, int, int]]] = {}

        def _meta(r: dict) -> tuple[list[dict], tuple[int, int, int, int]]:
            key = (r["dataset"], r["sequence"], r["frame"])
            cached = meta_cache.get(key)
            if cached is not None:
                return cached
            boxes_px, orig, canvas_wh = load_box_payload(r["box_path"])
            rect = exact_content_rect(orig, canvas_wh) if orig else (0, 0, canvas_wh[0], canvas_wh[1])
            meta_cache[key] = (boxes_px, rect)
            return boxes_px, rect

        if records and all(r.get("has_positives") is not None for r in records):
            pos_recs = [r for r in records if r["has_positives"]]
            all_recs = records
            if not pos_recs:
                raise ValueError("Mode2CropValDataset requires val positives and records")

            def _sample_pos() -> tuple[dict, list[dict], tuple[int, int, int, int]]:
                for _ in range(32):
                    r = rng.choice(pos_recs)
                    boxes_px, rect = _meta(r)
                    if boxes_px:
                        return r, boxes_px, rect
                raise RuntimeError("Unable to sample non-empty val positive record")
        else:
            positives: list[tuple[dict, list[dict], tuple[int, int, int, int]]] = []
            all_items: list[tuple[dict, list[dict], tuple[int, int, int, int]]] = []
            for r in records:
                boxes_px, rect = _meta(r)
                item = (r, boxes_px, rect)
                all_items.append(item)
                if boxes_px:
                    positives.append(item)
            if not positives or not all_items:
                raise ValueError("Mode2CropValDataset requires val positives and records")

            def _sample_pos() -> tuple[dict, list[dict], tuple[int, int, int, int]]:
                return rng.choice(positives)

            all_recs = [item[0] for item in all_items]

        self.samples: list[dict] = []
        for _ in range(n_native):
            rec, boxes_px, rect = _sample_pos()
            b = rng.choice(boxes_px)
            cx = b["cx"] + rng.uniform(-110.0, 110.0)
            cy = b["cy"] + rng.uniform(-110.0, 110.0)
            left, top = clamp_square_window(cx, cy, CONTENT, rect)
            self.samples.append(
                {
                    "rec": rec,
                    "boxes_px": boxes_px,
                    "rect": rect,
                    "left": left,
                    "top": top,
                    "source_side": CONTENT,
                    "kind": "native_324",
                }
            )
        for _ in range(n_looming):
            rec, boxes_px, rect = _sample_pos()
            b = rng.choice(boxes_px)
            s = int(round(math.exp(rng.uniform(math.log(380.0), math.log(float(CANVAS_H))))))
            s = max(CONTENT, min(s, CANVAS_H))
            cx = b["cx"] + rng.uniform(-0.25 * s, 0.25 * s)
            cy = b["cy"] + rng.uniform(-0.25 * s, 0.25 * s)
            left, top = clamp_square_window(cx, cy, s, rect)
            self.samples.append(
                {
                    "rec": rec,
                    "boxes_px": boxes_px,
                    "rect": rect,
                    "left": left,
                    "top": top,
                    "source_side": s,
                    "kind": "looming_multiscale",
                }
            )
        for _ in range(n_bg):
            rec = rng.choice(all_recs)
            boxes_px, rect = _meta(rec)
            s = CONTENT if rng.random() < 0.5 else rng.randint(CONTENT, CANVAS_H)
            x0, y0, x1, y1 = rect
            cx = rng.uniform(x0, max(x0 + 1, x1))
            cy = rng.uniform(y0, max(y0 + 1, y1))
            left, top = clamp_square_window(cx, cy, s, rect)
            self.samples.append(
                {
                    "rec": rec,
                    "boxes_px": boxes_px,
                    "rect": rect,
                    "left": left,
                    "top": top,
                    "source_side": s,
                    "kind": "background",
                }
            )

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> dict:
        s = self.samples[idx]
        rec = s["rec"]
        gray = cv2.imread(str(rec["image_path"]), cv2.IMREAD_GRAYSCALE)
        if gray is None:
            raise ValueError(f"Failed to decode {rec['image_path']}")
        canvas, boxes_arr, cls_arr = extract_crop_and_boxes(
            gray, s["boxes_px"], s["rect"], s["left"], s["top"], s["source_side"]
        )
        tensor = torch.from_numpy(canvas).unsqueeze(0).float().div_(255.0)
        return {
            "image": tensor,
            "bboxes": torch.from_numpy(boxes_arr),
            "cls": torch.from_numpy(cls_arr),
            "kind": s["kind"],
            "seq_bg": rec.get("seq_bg", "unknown"),
            "source_scale": float(CONTENT) / float(s["source_side"]),
        }


def collate_mode2_batch(batch: list[dict]) -> dict:
    images = torch.stack([item["image"] for item in batch], dim=0)
    bboxes = []
    cls = []
    batch_idx = []
    counts = []
    for i, item in enumerate(batch):
        n = len(item["bboxes"])
        counts.append(n)
        if n > 0:
            bboxes.append(item["bboxes"])
            cls.append(item["cls"].unsqueeze(1))
            batch_idx.append(torch.full((n,), i, dtype=torch.long))
    packed = {
        "bboxes": torch.cat(bboxes, dim=0) if bboxes else torch.zeros((0, 4), dtype=torch.float32),
        "cls": torch.cat(cls, dim=0) if cls else torch.zeros((0, 1), dtype=torch.long),
        "batch_idx": torch.cat(batch_idx, dim=0) if batch_idx else torch.zeros((0,), dtype=torch.long),
    }
    meta = [
        {"kind": item.get("kind", "train"), "seq_bg": item.get("seq_bg", "unknown"), "source_scale": item.get("source_scale", 1.0)}
        for item in batch
    ]
    return {"images": images, "packed": packed, "counts": counts, "meta": meta}
