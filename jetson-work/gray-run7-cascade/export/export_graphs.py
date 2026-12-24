#!/usr/bin/env python3
"""Export fixed one-channel graphs from the converted Run 7 checkpoint."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
import tempfile
from collections import Counter

import numpy as np
import onnx
import onnxruntime as ort
from PIL import Image
import torch

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
PACKAGE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PACKAGE / "prepare"))
from reference import heatmap_input, crop_batch, proposals
from run import load_experiment
from models import build_model
from utils.export_onnx import compare_detections

CHECKPOINT = ROOT / "experiments/grayscale-768x480-convnext-tiny-yolox/run7-epoch1"
SHA = "68ec25eb99936c565a8d6689d1b053a7673a1175f5af8083e44e7dac48c0425b"
GRAPH_DIR = PACKAGE / "models"
TEST_FRAME = PACKAGE / "fixtures/aot/frame1.png"
SMALL_SIDE = 336


class Heatmap(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model.export_candidates(images)[1]


class Candidates(torch.nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        return self.model.export_candidates(images)[0].reshape(3, 50, 6)


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


@torch.inference_mode()
def sample(model):
    with Image.open(TEST_FRAME) as img:
        gray = img.convert("L")
    current = torch.from_numpy(heatmap_input(gray))
    regions = proposals(model.export_candidates(current)[1][0, 0].numpy())
    if len(regions) != 3:
        raise RuntimeError("The parity fixture must exercise all three detector batch slots")
    fit = torch.from_numpy(crop_batch(gray, regions, "fit"))
    small = torch.from_numpy(crop_batch(gray, regions, "small"))
    return current, fit, small, regions


def square_model(config, source, side):
    settings = {**config["model"], "image_size": [side, side]}
    resized = build_model({**config, "model": settings})
    # Only the nonpersistent grid/stride buffers are resolution dependent.
    resized.load_state_dict(source.state_dict(), strict=True)
    return resized.eval()


def verify_square_sizes(config, source):
    tested = {}
    with torch.inference_mode():
        for side in (128, 320, 324, SMALL_SIDE, 352):
            try:
                resized = square_model(config, source, side)
            except ValueError as exc:
                if side != 324 or "multiples of 16" not in str(exc):
                    raise
                tested[side] = {"status": "unsupported", "reason": str(exc)}
                continue
            raw, heatmap = resized.raw_outputs(torch.zeros(3, 1, side, side))
            candidates = resized.candidates(raw)
            anchors = sum((side // stride) ** 2 for stride in resized.feature_strides)
            if (raw.shape[1] != anchors or len(resized.grid) != anchors
                    or candidates.shape != (3, 50, 6) or not torch.isfinite(candidates).all()):
                raise ValueError(f"Invalid grid or decode at {side}")
            tested[side] = {"status": "passed", "anchor_count": anchors,
                            "heatmap_shape": list(heatmap.shape), "candidates_shape": list(candidates.shape)}
    return tested


def export(model, name, key, tensor, out):
    wrapped = Heatmap(model) if key == "heatmap" else Candidates(model)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_BASIC
    with tempfile.TemporaryDirectory(dir=out) as tmp, torch.inference_mode():
        temp = Path(tmp) / (name + ".onnx")
        torch.onnx.export(wrapped.eval(), (tensor,), str(temp), input_names=["images"],
                          output_names=[key], opset_version=17, dynamo=False,
                          do_constant_folding=False)
        graph = onnx.load(temp)
        onnx.checker.check_model(graph)
        unused_group = "box_heads" if key == "heatmap" else "heatmap_head"
        if any(unused_group in node.name for node in graph.graph.node):
            raise RuntimeError(f"Unused {unused_group} inflates {name}")
        output_shape = [1,1,120,192] if key == "heatmap" else [3,50,6]
        session = ort.InferenceSession(str(temp), sess_options=opts, providers=["CPUExecutionProvider"])
        inp, = session.get_inputs()
        outp, = session.get_outputs()
        if (inp.name, inp.shape, inp.type) != ("images", list(tensor.shape), "tensor(float)"):
            raise ValueError(f"Invalid input {inp}")
        if (outp.name, outp.shape, outp.type) != (key, output_shape, "tensor(float)"):
            raise ValueError(f"Invalid output {outp}")
        actual, = session.run(None, {"images": tensor.numpy()})
        expected = wrapped(tensor).numpy()
        if actual.shape != tuple(output_shape) or expected.shape != actual.shape or not np.isfinite(actual).all():
            raise ValueError("Output failed shape/finite validation")
        if key == "heatmap":
            np.testing.assert_allclose(actual, expected, rtol=2e-4, atol=2e-5)
            measurements = {"max_abs_error": float(np.abs(actual-expected).max()),
                            "source": "1920x1216 AOT fixture resized to 758x480 with 5px horizontal pads"}
        else:
            # Single-crop calls ensure batch rows 1 and 2 use their own image/anchor grids.
            measurements = []
            for n in range(tensor.shape[0]):
                single = model.export_candidates(tensor[n:n+1])[0].numpy()
                checked = compare_detections(single, actual[n:n+1])
                checked["vs_torch_batch"] = compare_detections(expected[n:n+1], actual[n:n+1])
                checked["batch_index"] = n
                measurements.append(checked)
        print(name, "passed PyTorch and ONNX parity", measurements, flush=True)
        target = out / temp.name
        temp.replace(target)
        return {"file": target.name, "sha256": sha(target), "bytes": target.stat().st_size,
                "input": {"name": "images", "shape": inp.shape, "type": inp.type},
                "output": {"name": key, "shape": outp.shape, "type": outp.type},
                "opset": 17, "operators": dict(sorted(Counter(n.op_type for n in graph.graph.node).items())),
                "parity": measurements}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, default=GRAPH_DIR)
    args = parser.parse_args()
    checkpoint = args.experiment / "best_checkpoint.pt"
    if sha(checkpoint) != SHA:
        raise ValueError("Expected the final converted Run 7 epoch-1 checkpoint")
    args.out.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(1)
    config, model = load_experiment(args.experiment)
    if (model.input_channels, model.input_mode, model.image_size, model.class_names) != (1, "grayscale", (480,768), ("bird","nonbird")):
        raise ValueError("Unexpected model contract")
    current, crops, small_crops, regions = sample(model)
    report = {
        "source_checkpoint_sha256": SHA, "source_run": "Run 7, r_93372ff5, epoch 1, single-frame grayscale conversion",
        "class_names": list(model.class_names), "heatmap_class": "nonbird", "heatmap_stride": 4,
        "input_value_range": [0,1], "bbox_fields": ["x1","y1","x2","y2","score","class_id"],
        "bbox_coordinates": "crop-model input boundary coordinates in pixels of the detector input tensor, before padding removal and clipping",
        "bbox_score": "YOLOX objectness times maximum class probability; pre-NMS, top 50 per crop",
        "torch_version": str(torch.__version__), "onnx_version": onnx.__version__, "ort_version": ort.__version__,
        "parity_fixture": {"image": str(TEST_FRAME.relative_to(PACKAGE)), "sha256": sha(TEST_FRAME),
                           "regions": regions, "small": "324x324 unchanged + 6px pads",
                           "fit": "324x324 resized to 480x480 + 144px horizontal pads"},
        "runtime": "CPU FP32", "tested_square_inputs": verify_square_sizes(config, model), "graphs": [],
    }
    small_model = square_model(config, model, SMALL_SIDE)
    for name, key, sample_tensor, graph_model in (("gray-heatmap","heatmap",current, model),
            ("gray-boxes-b3","candidates",crops, model), ("gray-boxes-b3-small","candidates",small_crops, small_model)):
        print("Exporting and checking", name, flush=True)
        report["graphs"].append(export(graph_model, name, key, sample_tensor, args.out))
    (args.out / "graph-verification.json").write_text(json.dumps(report, indent=2, allow_nan=False)+"\n")

if __name__ == "__main__":
    main()
