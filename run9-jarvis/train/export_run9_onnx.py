#!/usr/bin/env python3
"""Export Run 9 W32 and W48 checkpoints to fixed-shape ONNX graphs and verify ORT parity."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
from collections import Counter
from pathlib import Path

import cv2
import numpy as np
import onnx
import onnxruntime as ort
import torch

RUN9_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = RUN9_DIR.parent
if str(RUN9_DIR) not in sys.path:
    sys.path.insert(0, str(RUN9_DIR))

from train import config as r9_config
from train.datasets import crop_pair
from train.eval import (
    DET_THRESHOLD,
    NMS_IOU,
    _greedy_decode,
    _iou,
    frame_windows,
    select_proposals,
    w32_predict,
    w48_predict_batch,
)
from train.w32_model import UNUSED_UPSTREAM_HEADS, W32Proposal
from train.w48_model import FROZEN_HEADS, W48CropDetector


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 * 1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


class W32OnnxWrapper(torch.nn.Module):
    def __init__(self, model: W32Proposal):
        super().__init__()
        self.model = model

    def forward(self, pair: torch.Tensor) -> torch.Tensor:
        features = self.model.graph.fuse(pair)
        return torch.sigmoid(self.model.heatmap(features))


class W48OnnxWrapper(torch.nn.Module):
    def __init__(self, model: W48CropDetector):
        super().__init__()
        self.model = model

    def forward(self, pair: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        features = self.model.graph.fuse(pair)
        objectness = torch.sigmoid(self.model.graph.fc_mask(features))
        offset = self.model.graph.fc_offset(features)
        size = self.model.graph.fc_size(features)
        class_probs = torch.softmax(self.model.class_head(features), dim=1)
        return objectness, offset, size, class_probs


def _ort_session(onnx_path: Path) -> ort.InferenceSession:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 2
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    return ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])


def _check_forbidden(graph: onnx.ModelProto, forbidden_substrings: tuple[str, ...], name: str) -> None:
    node_names = [n.name for n in graph.graph.node]
    init_names = [i.name for i in graph.graph.initializer]
    op_types = {n.op_type for n in graph.graph.node}
    if "OneHot" in op_types:
        raise RuntimeError(f"TRT-hostile OneHot op found in {name}")
    for sub in forbidden_substrings:
        hits = [s for s in node_names + init_names if sub in s]
        if hits:
            raise RuntimeError(f"Unexpected unused head {sub!r} found in {name}: {hits[:3]}")


@torch.inference_mode()
def export_w32(w32_ckpt: Path, out_path: Path, sample_pair: torch.Tensor) -> dict:
    payload = torch.load(w32_ckpt, map_location="cpu", weights_only=True)
    model = W32Proposal()
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    wrapped = W32OnnxWrapper(model).eval()

    torch.manual_seed(0)
    rand_pair = torch.rand(1, 2, 1216, 1920, dtype=torch.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp:
        temp_path = Path(tmp) / out_path.name
        torch.onnx.export(
            wrapped,
            (rand_pair,),
            str(temp_path),
            input_names=["pair"],
            output_names=["heatmap_probs"],
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
        )
        graph = onnx.load(str(temp_path))
        onnx.checker.check_model(graph)
        _check_forbidden(graph, UNUSED_UPSTREAM_HEADS, out_path.name)

        sess = _ort_session(temp_path)
        (inp,) = sess.get_inputs()
        (outp,) = sess.get_outputs()
        assert (inp.name, inp.shape) == ("pair", [1, 2, 1216, 1920]), inp
        assert (outp.name, outp.shape) == ("heatmap_probs", [1, 2, 152, 240]), outp

        rand_torch = wrapped(rand_pair).numpy()
        (rand_ort,) = sess.run(None, {"pair": rand_pair.numpy()})
        rand_diff = float(np.max(np.abs(rand_torch - rand_ort)))
        assert np.isfinite(rand_ort).all() and rand_diff < 1e-4, f"W32 rand diff={rand_diff}"

        samp_torch = wrapped(sample_pair).numpy()
        (samp_ort,) = sess.run(None, {"pair": sample_pair.numpy()})
        samp_diff = float(np.max(np.abs(samp_torch - samp_ort)))
        assert np.isfinite(samp_ort).all() and samp_diff < 1e-4, f"W32 sample diff={samp_diff}"

        temp_path.replace(out_path)

    return {
        "file": out_path.name,
        "sha256": sha256_file(out_path),
        "bytes": out_path.stat().st_size,
        "source_checkpoint": str(w32_ckpt),
        "source_checkpoint_sha256": sha256_file(w32_ckpt),
        "step": payload.get("step"),
        "best_metric": payload.get("best_metric"),
        "input_shape": [1, 2, 1216, 1920],
        "outputs": {"heatmap_probs": [1, 2, 152, 240]},
        "operators": dict(sorted(Counter(n.op_type for n in graph.graph.node).items())),
        "parity": {
            "random_max_abs_diff": rand_diff,
            "sample_max_abs_diff": samp_diff,
        },
    }


@torch.inference_mode()
def export_w48(w48_ckpt: Path, out_path: Path, sample_crops: torch.Tensor) -> dict:
    payload = torch.load(w48_ckpt, map_location="cpu", weights_only=True)
    model = W48CropDetector()
    model.load_state_dict(payload["model"], strict=True)
    model.eval()
    wrapped = W48OnnxWrapper(model).eval()

    torch.manual_seed(1)
    rand_crops = torch.rand(3, 2, 512, 512, dtype=torch.float32)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out_path.parent) as tmp:
        temp_path = Path(tmp) / out_path.name
        torch.onnx.export(
            wrapped,
            (rand_crops,),
            str(temp_path),
            input_names=["pair"],
            output_names=["objectness", "offset", "size", "class_probs"],
            opset_version=17,
            dynamo=False,
            do_constant_folding=True,
        )
        graph = onnx.load(str(temp_path))
        onnx.checker.check_model(graph)
        _check_forbidden(graph, FROZEN_HEADS + ("fc_cls",), out_path.name)

        sess = _ort_session(temp_path)
        (inp,) = sess.get_inputs()
        outs = sess.get_outputs()
        assert (inp.name, inp.shape) == ("pair", [3, 2, 512, 512]), inp
        expected_outs = [
            ("objectness", [3, 1, 64, 64]),
            ("offset", [3, 2, 64, 64]),
            ("size", [3, 2, 64, 64]),
            ("class_probs", [3, 2, 64, 64]),
        ]
        assert [(o.name, o.shape) for o in outs] == expected_outs, outs

        rand_torch = [t.numpy() for t in wrapped(rand_crops)]
        rand_ort = sess.run(None, {"pair": rand_crops.numpy()})
        rand_diffs = {
            name: float(np.max(np.abs(a - b)))
            for (name, _), a, b in zip(expected_outs, rand_torch, rand_ort)
        }
        for name, d in rand_diffs.items():
            assert d < 1e-4, f"W48 rand diff {name}={d}"

        samp_torch = [t.numpy() for t in wrapped(sample_crops)]
        samp_ort = sess.run(None, {"pair": sample_crops.numpy()})
        samp_diffs = {
            name: float(np.max(np.abs(a - b)))
            for (name, _), a, b in zip(expected_outs, samp_torch, samp_ort)
        }
        for name, d in samp_diffs.items():
            assert d < 1e-4, f"W48 sample diff {name}={d}"

        temp_path.replace(out_path)

    return {
        "file": out_path.name,
        "sha256": sha256_file(out_path),
        "bytes": out_path.stat().st_size,
        "source_checkpoint": str(w48_ckpt),
        "source_checkpoint_sha256": sha256_file(w48_ckpt),
        "step": payload.get("step"),
        "best_metric": payload.get("best_metric"),
        "input_shape": [3, 2, 512, 512],
        "outputs": {k: v for k, v in expected_outs},
        "operators": dict(sorted(Counter(n.op_type for n in graph.graph.node).items())),
        "parity": {
            "random_max_abs_diff": rand_diffs,
            "sample_max_abs_diff": samp_diffs,
        },
    }


def _decode_ort_end_to_end(
    w32_onnx: Path,
    w48_onnx: Path,
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    threshold: float = DET_THRESHOLD,
) -> tuple[list[dict], list[dict]]:
    h, w = curr_gray.shape
    pair_np = np.stack([prev_gray, curr_gray]).astype(np.float32)[None] / 255.0
    sess32 = _ort_session(w32_onnx)
    (probs32,) = sess32.run(None, {"pair": pair_np})
    probs32 = probs32[0]  # [2, 152, 240]
    score = cv2.resize(probs32.max(axis=0), None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)[:h, :w]
    cls_map = cv2.resize(probs32.argmax(axis=0).astype(np.uint8), None, fx=8, fy=8, interpolation=cv2.INTER_NEAREST)[:h, :w]
    proposals = select_proposals(score, cls_map, (h, w))
    windows = frame_windows((h, w), proposals)

    batch = np.zeros((3, 2, r9_config.CROP, r9_config.CROP), dtype=np.float32)
    for i, (x0, y0, _x1, _y1) in enumerate(windows[:3]):
        patches, _ = crop_pair(prev_gray, curr_gray, x0, y0, r9_config.CROP)
        batch[i] = patches.astype(np.float32) / 255.0

    sess48 = _ort_session(w48_onnx)
    obj, off, sz, cls_probs = sess48.run(None, {"pair": batch})
    dets = []
    for i, (x0, y0, x1, y1) in enumerate(windows[:3]):
        cls_logits_proxy = np.log(np.clip(cls_probs[i], 1e-12, 1.0))
        for item in _greedy_decode(obj[i, 0], off[i], sz[i], cls_logits_proxy, threshold, x_offset=x0, y_offset=y0):
            x, y = float(item["cx"]), float(item["cy"])
            bbox = [
                max(0.0, x - item["w"] / 2),
                max(0.0, y - item["h"] / 2),
                min(float(w), x + item["w"] / 2),
                min(float(h), y + item["h"] / 2),
            ]
            dets.append(
                {
                    "label": r9_config.CLASS_NAMES[item["class"]],
                    "bbox_xyxy": bbox,
                    "confidence": float(item["confidence"]),
                    "class": int(item["class"]),
                }
            )
    kept = []
    for det in sorted(dets, key=lambda d: -d["confidence"]):
        if not any(_iou(q["bbox_xyxy"], det["bbox_xyxy"]) >= NMS_IOU for q in kept):
            kept.append(det)
    return proposals, kept


def verify_existing_mode2_onnx(mode2_onnx_dir: Path) -> dict:
    ver_path = mode2_onnx_dir / "graph-verification.json"
    if not ver_path.is_file():
        return {"present": False}
    manifest = json.loads(ver_path.read_text())
    checks = []
    for g in manifest.get("graphs", []):
        fpath = mode2_onnx_dir / g["file"]
        actual_sha = sha256_file(fpath)
        assert actual_sha == g["sha256"], f"Mode-2 ONNX SHA mismatch for {fpath}: {actual_sha} != {g['sha256']}"
        checks.append({"file": g["file"], "sha256": actual_sha, "verified": True})
    return {"present": True, "checks": checks}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--w32", type=Path, required=True)
    parser.add_argument("--w48", type=Path, required=True)
    parser.add_argument("--sample-prev", type=Path, required=True)
    parser.add_argument("--sample-curr", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--mode2-onnx-dir",
        type=Path,
        default=REPO_ROOT / "experiments/gray1-crop336-convnext-tiny-yolox-mode2/onnx",
    )
    args = parser.parse_args()

    prev_gray = cv2.imread(str(args.sample_prev), cv2.IMREAD_GRAYSCALE)
    curr_gray = cv2.imread(str(args.sample_curr), cv2.IMREAD_GRAYSCALE)
    if prev_gray is None or curr_gray is None:
        raise FileNotFoundError("Could not read sample pair PNGs")
    if prev_gray.shape != (1216, 1920) or curr_gray.shape != (1216, 1920):
        raise ValueError(f"Expected 1216x1920 sample pair, got {prev_gray.shape} / {curr_gray.shape}")

    sample_pair = torch.from_numpy(np.stack([prev_gray, curr_gray])).unsqueeze(0).float().div_(255.0)

    # PyTorch reference proposals & detections on the real sample pair
    model32 = W32Proposal()
    model32.load_state_dict(torch.load(args.w32, map_location="cpu", weights_only=True)["model"], strict=True)
    model32.eval()
    model48 = W48CropDetector()
    model48.load_state_dict(torch.load(args.w48, map_location="cpu", weights_only=True)["model"], strict=True)
    model48.eval()

    pt_w32 = w32_predict(model32, prev_gray, curr_gray, device="cpu")
    pt_props = select_proposals(pt_w32["score"], pt_w32["class"], curr_gray.shape)
    pt_windows = frame_windows(curr_gray.shape, pt_props)
    pt_dets = w48_predict_batch(model48, prev_gray, curr_gray, pt_windows, threshold=DET_THRESHOLD, nms_iou=NMS_IOU, device="cpu")

    crop_batch = np.zeros((3, 2, 512, 512), dtype=np.float32)
    for i, (x0, y0, _, _) in enumerate(pt_windows[:3]):
        patches, _ = crop_pair(prev_gray, curr_gray, x0, y0, 512)
        crop_batch[i] = patches.astype(np.float32) / 255.0
    sample_crops = torch.from_numpy(crop_batch)

    w32_onnx = args.out_dir / "run9-w32-pair-1920x1216.onnx"
    w48_onnx = args.out_dir / "run9-w48-three-pairs-512.onnx"

    w32_rep = export_w32(args.w32, w32_onnx, sample_pair)
    w48_rep = export_w48(args.w48, w48_onnx, sample_crops)

    ort_props, ort_dets = _decode_ort_end_to_end(w32_onnx, w48_onnx, prev_gray, curr_gray, threshold=DET_THRESHOLD)
    assert len(ort_props) == len(pt_props), (len(ort_props), len(pt_props))
    assert len(ort_dets) == len(pt_dets), (len(ort_dets), len(pt_dets))
    max_det_score_diff = 0.0
    max_det_box_diff_px = 0.0
    for p_d, o_d in zip(pt_dets, ort_dets):
        assert p_d["label"] == o_d["label"], (p_d, o_d)
        max_det_score_diff = max(max_det_score_diff, abs(p_d["confidence"] - o_d["confidence"]))
        max_det_box_diff_px = max(
            max_det_box_diff_px,
            max(abs(a - b) for a, b in zip(p_d["bbox_xyxy"], o_d["bbox_xyxy"])),
        )
    assert max_det_score_diff < 1e-4 and max_det_box_diff_px < 1e-2, (max_det_score_diff, max_det_box_diff_px)

    mode2_check = verify_existing_mode2_onnx(args.mode2_onnx_dir)

    report = {
        "graphs": [w32_rep, w48_rep],
        "sample_end_to_end_parity": {
            "proposals": len(ort_props),
            "detections": len(ort_dets),
            "top_detection": ort_dets[0] if ort_dets else None,
            "max_det_score_diff": max_det_score_diff,
            "max_det_box_diff_px": max_det_box_diff_px,
        },
        "mode2_existing_onnx_verification": mode2_check,
    }
    (args.out_dir / "graph-verification.json").write_text(json.dumps(report, indent=2) + "\n")
    (args.out_dir / "SHA256SUMS").write_text(
        f"{w32_rep['sha256']}  {w32_rep['file']}\n{w48_rep['sha256']}  {w48_rep['file']}\n"
    )
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
