"""Export and verify the experiment's batch-one AVID detection + heatmap graph."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from dataloader import prepare_input, read_rgb, read_split
from run import load_experiment


OUTPUT_NAMES = ("detections", "heatmap")
SCORE_TOLERANCE = 2e-4
BOX_TOLERANCE_PX = 0.2
HEATMAP_TOLERANCE = 2e-4
CUTOFF_TIE_TOLERANCE = 1e-7


class ExportModel(nn.Module):
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, images):
        outputs = self.model(images, mode="predict")
        return outputs["bounding_box_class"], outputs["heatmaps"]


def sample_paths(experiment, root, count, overrides):
    if overrides:
        return overrides
    rows = read_split(root, experiment / "val.txt")
    if not rows:
        raise ValueError("Supply --sample-image or an experiment with validation frames")
    positions = np.linspace(0, len(rows) - 1, min(count, len(rows)), dtype=int)
    return [root / rows[index] for index in positions]


def compare_detections(reference, actual):
    """Allow top-k reorderings and ties at the cutoff while checking scores and boxes."""
    if reference.shape != actual.shape or not np.isfinite(reference).all() or not np.isfinite(actual).all():
        raise ValueError("Invalid detection shape or non-finite values in parity check")
    reference, actual = reference[0], actual[0]
    score_delta = float(np.abs(np.sort(reference[:, 4]) - np.sort(actual[:, 4])).max())
    if score_delta > SCORE_TOLERANCE:
        raise ValueError(f"ONNX top-k scores changed by up to {score_delta:.6g}")
    max_delta = 0.0
    matches_per_direction = []
    for expected, candidates in ((reference, actual), (actual, reference)):
        cutoff = float(expected[:, 4].min())
        unmatched = np.ones(len(candidates), dtype=bool)
        for row in expected:
            box_distances = np.abs(candidates[:, :4] - row[:4]).max(axis=1)
            matches = np.flatnonzero(
                unmatched & (candidates[:, 5] == row[5])
                & (np.abs(candidates[:, 4] - row[4]) <= SCORE_TOLERANCE)
                & (box_distances <= BOX_TOLERANCE_PX)
            )
            if not len(matches):
                if row[4] <= cutoff + CUTOFF_TIE_TOLERANCE:
                    continue
                raise ValueError(f"Missing corresponding ONNX box for class {row[5]} at score {row[4]:.6g}")
            index = matches[box_distances[matches].argmin()]
            unmatched[index] = False
            max_delta = max(max_delta, float(box_distances[index]))
        matches_per_direction.append(int((~unmatched).sum()))
    if min(matches_per_direction) == 0:
        raise ValueError("No ONNX box matched, including tied top-k scores")
    return {
        "max_score_delta": score_delta,
        "max_box_delta_px": max_delta,
        "checked_reference_boxes": matches_per_direction[0],
        "checked_onnx_boxes": matches_per_direction[1],
    }


@torch.inference_mode()
def export(experiment, checkpoint, root, output, count, overrides):
    # Compare the same unfused operators with single-threaded CPU kernels.
    torch.set_num_threads(1)
    config, model = load_experiment(experiment, checkpoint)
    root = root or Path(config["data"]["root"])
    paths = sample_paths(experiment, root, count, overrides)
    inputs = [prepare_input(read_rgb(path), model.image_size)[0][None] for path in paths]
    wrapped = ExportModel(model).eval()
    reference = [tuple(value.numpy() for value in wrapped(images)) for images in inputs]
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path = output.with_suffix(".parity.json")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".onnx-") as temp_directory:
        temp = Path(temp_directory) / output.name
        # Preserve calibrated BatchNorm in the graph. Conv/BatchNorm folding
        # can magnify FP32 rounding differences on small calibration sets.
        torch.onnx.export(
            wrapped, (inputs[0],), str(temp), input_names=["images"], output_names=list(OUTPUT_NAMES),
            opset_version=17, dynamo=False, do_constant_folding=False,
        )
        onnx_model = onnx.load(temp)
        onnx.checker.check_model(onnx_model)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(str(temp), sess_options=options, providers=["CPUExecutionProvider"])
        if tuple(port.name for port in session.get_outputs()) != OUTPUT_NAMES:
            raise ValueError("Expected two named ONNX outputs")
        checks = []
        for path, images, (boxes, heatmap) in zip(paths, inputs, reference, strict=True):
            onnx_boxes, onnx_heatmap = session.run(list(OUTPUT_NAMES), {"images": images.numpy()})
            if heatmap.shape != onnx_heatmap.shape or not np.isfinite(onnx_heatmap).all():
                raise ValueError(f"ONNX heatmap has an invalid shape or non-finite values for {path}")
            max_delta = float(np.abs(heatmap - onnx_heatmap).max())
            if max_delta > HEATMAP_TOLERANCE:
                raise ValueError(f"ONNX heatmap changed by up to {max_delta:.6g} for {path}")
            checks.append({"source": str(path), **compare_detections(boxes, onnx_boxes), "max_heatmap_delta": max_delta})
        report = {
            "passed": True,
            "checkpoint": str(checkpoint or experiment / "best_checkpoint.pt"),
            "input": {"images": list(inputs[0].shape)},
            "outputs": dict(zip(OUTPUT_NAMES, [list(value.shape) for value in reference[0]], strict=True)),
            "class_names": list(model.class_names),
            "parity_runtime": {"provider": "CPUExecutionProvider", "threads": 1, "graph_optimization": "disabled"},
            "samples": checks,
        }
        temporary_report = Path(temp_directory) / report_path.name
        temporary_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temp.replace(output)
        temporary_report.replace(report_path)
    print(f"Exported and verified {output} on {len(paths)} frame(s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    examples = parser.add_mutually_exclusive_group()
    examples.add_argument("--samples", type=int, default=3, help="Number of evenly spaced validation images")
    examples.add_argument("--sample-image", type=Path, action="append", help="Explicit calibration image, repeatable")
    args = parser.parse_args()
    if args.samples <= 0:
        parser.error("--samples must be positive")
    output = args.output or args.experiment / "deployment" / "model.onnx"
    if output.suffix.lower() != ".onnx":
        parser.error("--output must end in .onnx")
    export(args.experiment, args.checkpoint, args.data_root, output, args.samples, args.sample_image)


if __name__ == "__main__":
    main()
