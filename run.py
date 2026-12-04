"""Predict on images, lists, folders, or video, or score an experiment's split."""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re

import cv2
import numpy as np
import torch
import yaml

from dataloader import build_loader, prepare_input, read_rgb
from models import build_model
from tasks import build_metrics
from tasks.bounding_box_class import original_detections


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_experiment(experiment, checkpoint=None):
    config_file = experiment / "config.yml"
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    weights_path = checkpoint or experiment / "best_checkpoint.pt"
    saved = torch.load(weights_path, map_location="cpu", weights_only=True)
    if saved.get("config", {}).get("model", config["model"]) != config["model"]:
        raise ValueError(f"Checkpoint architecture does not match {config_file}")
    model = build_model(config)
    model.load_state_dict(saved["model"])
    return config, model.float().eval()


def parse_device(device):
    if device != "auto":
        return torch.device(device)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _natural_path_key(path):
    return [int(token) if token.isdigit() else token.casefold() for token in re.split(r"(\d+)", str(path))]


def source_images(source, image_list):
    if image_list is not None:
        for line in image_list.read_text(encoding="utf-8").splitlines():
            if line.strip():
                path = image_list.parent / line.strip()
                yield str(path), None, read_rgb(path)
    elif source.is_dir():
        images = (path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES)
        for path in sorted(images, key=_natural_path_key):
            yield str(path), None, read_rgb(path)
    elif source.suffix.lower() in IMAGE_SUFFIXES:
        yield str(source), None, read_rgb(source)
    elif source.is_file():
        yield from _video_frames(source)
    else:
        raise FileNotFoundError(source)


def _video_frames(path):
    capture = cv2.VideoCapture(str(path))
    try:
        if not capture.isOpened():
            raise ValueError(f"Cannot decode video: {path}")
        fps = capture.get(cv2.CAP_PROP_FPS)
        index = 0
        while True:
            ok, frame = capture.read()
            if not ok:
                return
            timestamp = capture.get(cv2.CAP_PROP_POS_MSEC) / 1000
            if index > 0 and timestamp <= 0:
                timestamp = index / fps if fps > 0 else None
            yield str(path), timestamp, cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            index += 1
    finally:
        capture.release()


def _record_detections(detections, class_names, confidence):
    return [
        {"bbox_xyxy": [x1, y1, x2, y2], "score": score, "class": class_names[int(label)]}
        for x1, y1, x2, y2, score, label in detections.tolist()
        if score >= confidence
    ]


def _save_overlay(path, image, detections, heatmap, geometry):
    height, width = geometry.original_size
    input_height, input_width = geometry.input_size
    x1, y1, x2, y2 = map(round, geometry.content_bounds)
    heatmap_in = cv2.resize(heatmap, (input_width, input_height), interpolation=cv2.INTER_LINEAR)
    heatmap_src = cv2.resize(heatmap_in[y1:y2, x1:x2], (width, height), interpolation=cv2.INTER_LINEAR)
    colors = cv2.applyColorMap(np.uint8(heatmap_src.clip(0, 1) * 255), cv2.COLORMAP_INFERNO)
    canvas = cv2.addWeighted(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR), 0.65, colors, 0.35, 0)
    thickness = max(1, round(min(height, width) / 512))
    for detection in detections:
        left, top, right, bottom = map(round, detection["bbox_xyxy"])
        cv2.rectangle(canvas, (left, top), (right, bottom), (57, 218, 248), thickness)
        cv2.putText(
            canvas, "{} {:.2f}".format(detection["class"], detection["score"]),
            (left, max(10, top - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (57, 218, 248), thickness,
        )
    if not cv2.imwrite(str(path), canvas):
        raise OSError(f"Cannot write overlay {path}")


def _write_prediction(output, out_file, index, source, timestamp, image, geometry, rows, heatmap, model, args):
    detections = _record_detections(original_detections(rows, geometry), model.class_names, args.confidence)
    heatmap = heatmap[0].detach().cpu().float().numpy()
    output_stem = f"frame{index:06d}"
    heatmap_path = Path("heatmaps") / f"{output_stem}.npy"
    np.save(output / heatmap_path, heatmap, allow_pickle=False)
    record = {
        "source": source,
        "frame_index": index,
        "timestamp_s": timestamp,
        "original_size_hw": list(geometry.original_size),
        "input_size_hw": list(geometry.input_size),
        "input_content_xyxy": list(geometry.content_bounds),
        "detections": detections,
        "heatmap": {"path": heatmap_path.as_posix(), "shape_hw": list(heatmap.shape)},
    }
    if args.overlay:
        overlay_path = Path("overlays") / f"{output_stem}.png"
        _save_overlay(output / overlay_path, image, detections, heatmap, geometry)
        record["overlay"] = overlay_path.as_posix()
    out_file.write(json.dumps(record, allow_nan=False) + "\n")


def _split_predictions(config, model, experiment, split, args):
    data_root = Path(config["data"]["root"])
    loader = build_loader(
        data_root, experiment / f"{split}.txt", model.class_names, model.image_size,
        batch_size=config["training"]["batch_size"], workers=config["training"]["workers"],
        class_map=config["data"].get("class_map"),
    )
    diameter = float(config.get("tasks", {}).get("heatmaps", {}).get("diameter_scale", 3.0))
    # Keep metrics on CPU so the same scoring path works with CUDA, MPS, and CPU.
    metrics = build_metrics(model.class_names, diameter)
    for batch in loader:
        predictions = model(batch["images"].to(args.device))
        predictions = {name: values.cpu() for name, values in predictions.items()}
        metrics.update(predictions, batch)
        for path, geometry, rows, heatmap in zip(
            batch["paths"], batch["geometry"], predictions["bounding_box_class"], predictions["heatmaps"], strict=True,
        ):
            image = read_rgb(data_root / path) if args.overlay else None
            yield path, None, image, geometry, rows, heatmap
    result = metrics.compute()
    (args.output / "metrics.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(json.dumps(result, indent=2))


def _source_predictions(model, args):
    for source, timestamp, image in source_images(args.source, args.image_list):
        inputs, geometry = prepare_input(image, model.image_size)
        predictions = model(inputs[None].to(args.device))
        yield source, timestamp, image, geometry, predictions["bounding_box_class"][0], predictions["heatmaps"][0]


@torch.inference_mode()
def predict(args):
    args.experiment = args.experiment.resolve()
    config, model = load_experiment(args.experiment, args.checkpoint)
    args.device = parse_device(args.device)
    model.to(args.device)
    if args.data_root:
        config["data"]["root"] = str(args.data_root.resolve())
    if args.output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = args.experiment / "inference" / stamp
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Choose an empty output directory: {args.output}")
    (args.output / "heatmaps").mkdir(parents=True, exist_ok=True)
    if args.overlay:
        (args.output / "overlays").mkdir(exist_ok=True)
    if args.split is not None:
        predictions = _split_predictions(config, model, args.experiment, args.split, args)
    else:
        predictions = _source_predictions(model, args)
    count = 0
    with (args.output / "predictions.jsonl").open("w", encoding="utf-8") as out_file:
        for index, sample in enumerate(predictions):
            _write_prediction(args.output, out_file, index, *sample, model, args)
            count += 1
    if count == 0:
        raise ValueError("The selected input contained no images")
    print(f"Saved {count} predictions to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--confidence", type=float, default=0.25)
    parser.add_argument("--overlay", action="store_true")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--source", type=Path, help="Image, folder, or video")
    sources.add_argument("--image-list", type=Path, help="Text file of image paths relative to the list")
    sources.add_argument("--split", choices=("val", "test"))
    args = parser.parse_args()
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    predict(args)


if __name__ == "__main__":
    main()
