"""Independent Pillow + CPU ONNX Runtime reference for the two-stage grayscale cascade."""
import argparse
import json
import math
from pathlib import Path

import numpy as np
import onnxruntime as ort
from PIL import Image

SIZE = (1920, 1216)
CROP = 324
PAD = 114
MODES = {"small": ((336, 336), 324, (6, 6)), "fit": ((768, 480), 480, (144, 0))}


def tensor(image):
    return np.asarray(image, dtype=np.float32)[None, None] / np.float32(255)


def heatmap_input(image):
    if image.size != SIZE or image.mode != "L":
        raise ValueError("Expected a 1920 x 1216 image in grayscale (L) mode")
    canvas = Image.new("L", (768, 480), PAD)
    canvas.paste(image.resize((758, 480), Image.Resampling.BILINEAR), (5, 0))
    return tensor(canvas)


def proposals(heatmap):
    h = np.asarray(heatmap, dtype=np.float32).copy()
    if h.shape != (120, 192):
        raise ValueError(f"Unexpected heatmap shape {h.shape}")
    h[:, [0, -1]] = -np.inf
    h[~np.isfinite(h)] = -np.inf
    if not np.isfinite(h).any():
        return []
    minimum = np.min(h[np.isfinite(h)])
    windows = np.lib.stride_tricks.sliding_window_view(
        np.pad(h, 1, constant_values=-np.inf), (3, 3))
    indices = np.flatnonzero((h == windows.max(axis=(2, 3))) & (h > minimum))
    result = []
    for index in indices[np.argsort(-h.flat[indices], kind="stable")]:
        y, x = divmod(int(index), h.shape[1])
        cx = float(np.float32(((x + .5) * 4 - 5) * 1920) / np.float32(758))
        cy = float(np.float32((y + .5) * 4 * 1216) / np.float32(480))
        left = max(0, min(SIZE[0] - CROP, math.floor(cx - CROP / 2 + .5)))
        top = max(0, min(SIZE[1] - CROP, math.floor(cy - CROP / 2 + .5)))
        box = [left, top, left + CROP, top + CROP]
        if any(math.dist((cx, cy), p["peak_xy"]) <= 128 or box == p["crop_xyxy"] for p in result):
            continue
        result.append(dict(peak_xy=[cx, cy], crop_xyxy=box, score=float(h[y, x]), heatmap_xy=[x, y]))
        if len(result) == 3:
            break
    return result


def crop_batch(image, regions, mode):
    size, content, pad = MODES[mode]
    planes = []
    for index in range(3):
        canvas = Image.new("L", size, PAD)
        if index < len(regions):
            crop = image.crop(regions[index]["crop_xyxy"])
            if content != CROP:
                crop = crop.resize((content, content), Image.Resampling.BILINEAR)
            canvas.paste(crop, pad)
        planes.append(tensor(canvas))
    return np.concatenate(planes, axis=0)


def iou(a, b):
    width = max(0., min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0., min(a[3], b[3]) - max(a[1], b[1]))
    shared = width * height
    return shared / ((a[2]-a[0]) * (a[3]-a[1]) + (b[2]-b[0]) * (b[3]-b[1]) - shared)


def map_boxes(candidates, regions, mode, threshold=.5, nms_iou=.65):
    _, content, (px, py) = MODES[mode]
    boxes = []
    for rank, region in enumerate(regions):
        left, top = region["crop_xyxy"][:2]
        for row in candidates[rank]:
            if not np.isfinite(row).all():
                continue
            x1, y1, x2, y2, score, cls = map(float, row)
            if score < threshold or cls not in (0., 1.):
                continue
            if not (px <= (x1+x2)/2 < px+content and py <= (y1+y2)/2 < py+content):
                continue
            def inverse(v, padding, offset):
                return offset + max(0., min(content, v-padding)) * CROP/content
            box = [inverse(x1,px,left), inverse(y1,py,top), inverse(x2,px,left), inverse(y2,py,top)]
            if box[0] < box[2] and box[1] < box[3]:
                boxes.append(dict(bbox_xyxy=box, score=score, class_id=int(cls), crop_rank=rank+1))
    kept = []
    for box in sorted(boxes, key=lambda b: -b["score"]):
        if all(b["class_id"] != box["class_id"] or iou(b["bbox_xyxy"], box["bbox_xyxy"]) <= nms_iou for b in kept):
            kept.append(box)
    return kept


class Reference:
    def __init__(self, models, modes):
        options = ort.SessionOptions()
        options.intra_op_num_threads = 3
        options.inter_op_num_threads = 1
        def load(stem):
            return ort.InferenceSession(str(models / (stem+".onnx")), options, providers=["CPUExecutionProvider"])
        self.primary = load("gray-heatmap")
        self.boxes = {m: load("gray-boxes-b3-small" if m == "small" else "gray-boxes-b3") for m in modes}

    def predict(self, image):
        heat, = self.primary.run(None, {"images": heatmap_input(image)})
        regions = proposals(heat[0, 0])
        out = {}
        for mode, model in self.boxes.items():
            candidates, = model.run(None, {"images": crop_batch(image, regions, mode)})
            out[mode] = dict(proposals=regions, detections=map_boxes(candidates, regions, mode))
        return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path)
    parser.add_argument("--models", type=Path, default=Path(__file__).resolve().parent.parent / "models")
    parser.add_argument("--mode", choices=MODES, default="small")
    args = parser.parse_args()
    with Image.open(args.image) as src:
        print(json.dumps(Reference(args.models, [args.mode]).predict(src.convert("L"))[args.mode], indent=2))
