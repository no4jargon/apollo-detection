"""Export and verify the experiment's batch-one detection and heatmap graph."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch
from torch import nn

from dataloader import (
    build_loader, prepare_input, prepare_temporal_path, previous_frames, read_rgb, read_split,
)
from run import load_experiment
from utils.temporal_feedback import GRAY3_HEATMAP, GRAYSCALE, heatmap_history_weights, replay_temporal_inputs


OUTPUT_NAMES = ("detections", "heatmap")
CANDIDATE_OUTPUT_NAMES = ("candidates", "heatmap")
SCORE_TOLERANCE = 2e-4
BOX_TOLERANCE_PX = 0.2
HEATMAP_TOLERANCE = 2e-4
CUTOFF_TIE_TOLERANCE = 1e-7


class ExportModel(nn.Module):
    def __init__(self, model, *, candidate_count=None):
        super().__init__()
        self.model = model
        self.candidate_count = candidate_count

    def forward(self, images):
        if self.candidate_count is not None:
            rows, heatmap = self.model.export_candidates(images)
            return rows.reshape(1, self.candidate_count, 6), heatmap
        outputs = self.model(images, mode="predict")
        return outputs["bounding_box_class"], outputs["heatmaps"]


def sample_paths(experiment, root, count, overrides, *, input_channels=3, metadata_root=None):
    if overrides:
        available = paths = overrides
    else:
        rows = read_split(root, experiment / "val.txt", metadata_root=metadata_root)
        available = [root / path for path in rows]
        positions = np.linspace(0, len(available) - 1, min(count, len(available)), dtype=int)
        paths = [available[index] for index in positions]
    previous_for = previous_frames(available) if input_channels == 4 else {}
    if not overrides and previous_for and not any(path in previous_for for path in paths):
        paths[-1] = next(iter(previous_for))
    return [(path, previous_for.get(path)) for path in paths]


def _has_temporal_history(path, previous_paths, history_count):
    for _ in range(history_count):
        path = previous_paths.get(path)
        if path is None:
            return False
    return True


def temporal_samples(config, model, experiment, root, count, overrides, metadata_root, *, history_count):
    if overrides:
        previous = previous_frames(overrides)
        return [
            (str(path), *prepare_temporal_path(path, previous, model.image_size, history_count=history_count)[:2])
            for path in overrides
        ]

    loader = build_loader(
        root, experiment / "val.txt", model.class_names, model.image_size, shuffle=False,
        class_map=config["data"].get("class_map"), split="val", metadata_root=metadata_root,
        input_channels=model.input_channels, input_mode=model.input_mode, temporal_history_count=history_count,
    )
    dataset = loader.dataset
    indices = np.linspace(0, len(dataset) - 1, min(count, len(dataset)), dtype=int).tolist()
    has_complete = any(
        _has_temporal_history(dataset.paths[index], dataset.previous_paths, history_count) for index in indices
    )
    if not has_complete:
        complete = next((
            index for index, path in enumerate(dataset.paths)
            if _has_temporal_history(path, dataset.previous_paths, history_count)
        ), None)
        if complete is not None:
            # Retain the first example when possible so parity also exercises an empty prior.
            indices[-1] = complete
    samples = []
    for index in indices:
        batch = loader.collate_fn([dataset[index]])
        samples.append((dataset.paths[index], batch["temporal_frames"][0], batch["history_valid"][0]))
    return samples


def compare_detections(reference, actual, *, allow_cutoff_ties=True):
    """Allow top-k reorderings and ties at the cutoff while checking scores and boxes."""
    if reference.shape != actual.shape or not np.isfinite(reference).all() or not np.isfinite(actual).all():
        raise ValueError("Invalid detection shape or non-finite values in parity check")
    reference, actual = reference[0], actual[0]
    if not len(reference):
        return {"max_score_delta": 0.0, "max_box_delta_px": 0.0,
                "checked_reference_boxes": 0, "checked_onnx_boxes": 0}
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
                if allow_cutoff_ties and row[4] <= cutoff + CUTOFF_TIE_TOLERANCE:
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


def compare_yolox_postprocessing(reference, actual, score_floor):
    from models.convnext_yolox import postprocess_candidates

    def survivors(boxes):
        rows = postprocess_candidates(torch.from_numpy(boxes), score_floor=score_floor)[0].numpy()
        return rows[None, rows[:, 4] >= score_floor]

    return compare_detections(survivors(reference), survivors(actual), allow_cutoff_ties=False)


@torch.inference_mode()
def export(experiment, checkpoint, root, output, count, overrides, *, metadata_root=None):
    # Compare the same unfused operators with single-threaded CPU kernels.
    torch.set_num_threads(1)
    config, model = load_experiment(experiment, checkpoint)
    root = root or Path(config["data"]["root"])
    metadata_root = metadata_root or config["data"].get("metadata_root")
    candidates_graph = config["model"]["architecture"] == "convnext_yolox"
    output_names = CANDIDATE_OUTPUT_NAMES if candidates_graph else OUTPUT_NAMES
    candidate_count = None
    if candidates_graph:
        from models.convnext_yolox import (
            DEPLOYMENT_SCORE_FLOOR, EVAL_SCORE_FLOOR, MAX_DETECTIONS, NMS_IOU, TOP_CANDIDATES,
        )
        candidate_count = TOP_CANDIDATES
    wrapped = ExportModel(model, candidate_count=candidate_count).eval()
    temporal = model.input_mode == GRAY3_HEATMAP
    if temporal:
        weights = heatmap_history_weights(config["model"])
        samples = temporal_samples(
            config, model, experiment, root, count, overrides, metadata_root, history_count=len(weights),
        )
        inputs = [
            replay_temporal_inputs(frames[None], valid[None], lambda image: wrapped(image)[1], weights=weights)
            for _, frames, valid in samples
        ]
    else:
        samples = sample_paths(
            experiment, root, count, overrides, input_channels=model.input_channels, metadata_root=metadata_root,
        )
        inputs = []
        for path, previous in samples:
            images, _ = prepare_input(
                read_rgb(path), model.image_size, input_channels=model.input_channels,
                previous_image=read_rgb(previous) if previous is not None else None,
            )
            inputs.append(images[None])
    if not inputs:
        raise ValueError("ONNX parity requires at least one input image")
    reference = [tuple(value.numpy() for value in wrapped(images)) for images in inputs]
    if candidates_graph:
        height, width = model.image_size
        expected_shapes = ((1, TOP_CANDIDATES, 6), (1, 1, height // 4, width // 4))
        if any(tuple(value.shape for value in outputs) != expected_shapes for outputs in reference):
            raise ValueError(f"Unexpected YOLOX export shapes. Expected {expected_shapes}")
    output.parent.mkdir(parents=True, exist_ok=True)
    report_path = output.with_suffix(".parity.json")
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".onnx-") as temp_directory:
        temp = Path(temp_directory) / output.name
        # Preserve calibrated BatchNorm in the graph. Conv/BatchNorm folding
        # can magnify FP32 rounding differences on small calibration sets.
        torch.onnx.export(
            wrapped, (inputs[0],), str(temp), input_names=["images"], output_names=list(output_names),
            opset_version=17, dynamo=False, do_constant_folding=False,
        )
        onnx_model = onnx.load(temp)
        onnx.checker.check_model(onnx_model)
        options = ort.SessionOptions()
        options.intra_op_num_threads = 1
        options.inter_op_num_threads = 1
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        session = ort.InferenceSession(str(temp), sess_options=options, providers=["CPUExecutionProvider"])
        if tuple(port.name for port in session.get_outputs()) != output_names:
            raise ValueError("Expected two named ONNX outputs")
        if candidates_graph and tuple(tuple(port.shape) for port in session.get_outputs()) != expected_shapes:
            raise ValueError(f"ONNX graph must declare fixed output shapes {expected_shapes}")
        def onnx_heatmap_for(images):
            return torch.from_numpy(session.run(["heatmap"], {"images": images.numpy()})[0])

        checks = []
        for sample, images, (boxes, heatmap) in zip(samples, inputs, reference, strict=True):
            path = sample[0]
            if temporal:
                _, frames, valid = sample
                images = replay_temporal_inputs(frames[None], valid[None], onnx_heatmap_for, weights=weights)
            onnx_boxes, onnx_heatmap = session.run(list(output_names), {"images": images.numpy()})
            if heatmap.shape != onnx_heatmap.shape or not np.isfinite(onnx_heatmap).all():
                raise ValueError(f"ONNX heatmap has an invalid shape or non-finite values for {path}")
            max_delta = float(np.abs(heatmap - onnx_heatmap).max())
            if max_delta > HEATMAP_TOLERANCE:
                raise ValueError(f"ONNX heatmap changed by up to {max_delta:.6g} for {path}")
            check = {"source": str(path), **compare_detections(boxes, onnx_boxes), "max_heatmap_delta": max_delta}
            if candidates_graph:
                check["postprocessed"] = {
                    "evaluation": compare_yolox_postprocessing(boxes, onnx_boxes, EVAL_SCORE_FLOOR),
                    "deployment": compare_yolox_postprocessing(boxes, onnx_boxes, DEPLOYMENT_SCORE_FLOOR),
                }
            if temporal:
                check["valid_heatmap_history"] = valid.tolist()
            checks.append(check)
        report = {
            "passed": True,
            "checkpoint": str(checkpoint or experiment / "best_checkpoint.pt"),
            "input": {"images": list(inputs[0].shape)},
            "outputs": dict(zip(output_names, [list(value.shape) for value in reference[0]], strict=True)),
            "class_names": list(model.class_names),
            "parity_runtime": {"provider": "CPUExecutionProvider", "threads": 1, "graph_optimization": "disabled"},
            "samples": checks,
        }
        if candidates_graph:
            with (checkpoint or experiment / "best_checkpoint.pt").open("rb") as checkpoint_file:
                report["checkpoint_sha256"] = hashlib.file_digest(checkpoint_file, "sha256").hexdigest()
            report["postprocessing"] = {
                "candidate_fields": ["x1", "y1", "x2", "y2", "score", "class_id"],
                "candidate_coordinates": "letterboxed_input_pixels",
                "heatmap_coordinates": "stride_4_letterboxed_input_grid",
                "nms": "class_aware",
                "nms_iou": NMS_IOU,
                "max_detections": MAX_DETECTIONS,
                "evaluation_score_floor": EVAL_SCORE_FLOOR,
                "deployment_score_floor": DEPLOYMENT_SCORE_FLOOR,
            }
        if temporal:
            report["input"].update({
                "mode": model.input_mode,
                "channels": ["gray(t-2)", "gray(t-1)", "gray(t)", "predicted_heatmap_history"],
                "history_weights": {f"t-{age}": weight for age, weight in enumerate(weights, start=1)},
                "history_fallback": "zero for absent maps, repeated earliest frame for absent grayscale",
                "heatmap_resize": "bilinear to input height and width",
            })
        elif model.input_mode == GRAYSCALE:
            report["input"].update({"mode": GRAYSCALE, "channels": ["gray(t)"]})
        temporary_report = Path(temp_directory) / report_path.name
        temporary_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
        temp.replace(output)
        temporary_report.replace(report_path)
    print(f"Exported and verified {output} on {len(samples)} frame(s)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--metadata-root", type=Path, help="Override the split manifest directory")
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
    export(
        args.experiment, args.checkpoint, args.data_root, output, args.samples, args.sample_image,
        metadata_root=args.metadata_root,
    )


if __name__ == "__main__":
    main()
