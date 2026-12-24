"""Predict on images, lists, folders, or video, or score an experiment's split."""

from __future__ import annotations

import argparse
from collections import deque
from contextlib import nullcontext
from datetime import datetime, timezone
import json
from pathlib import Path
import random
import re

import cv2
import numpy as np
import torch
import yaml

from dataloader import (
    build_loader, prepare_grayscale_frame, prepare_input, prepare_temporal_path, previous_frames, read_rgb,
)
from models import build_model
from tasks import build_metrics
from tasks.bounding_box_class import original_detections
from utils.dataset_layout import DatasetLayout
from utils.temporal_feedback import (
    GRAY3_HEATMAP, TemporalFeedback, heatmap_history_weights, input_mode, temporal_batch_inputs,
)


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


def load_experiment(experiment, checkpoint=None):
    config_file = experiment / "config.yml"
    config = yaml.safe_load(config_file.read_text(encoding="utf-8"))
    weights_path = checkpoint or experiment / "best_checkpoint.pt"
    saved = torch.load(weights_path, map_location="cpu", weights_only=True)
    settings = config["model"]
    implicit_settings = {key: value for key, value in settings.items() if key != "input_mode"}
    saved_settings = saved.get("config", {}).get("model", implicit_settings)
    saved_settings = {**saved_settings, "input_mode": input_mode(saved_settings)}
    if saved_settings != {**settings, "input_mode": input_mode(settings)}:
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


def source_images(source, image_list, *, shuffle=False):
    for name, timestamp, image, _ in _source_frames(source, image_list, shuffle=shuffle):
        yield name, timestamp, image


def _source_paths(source, image_list):
    if image_list is not None:
        lines = image_list.read_text(encoding="utf-8").splitlines()
        return [image_list.parent / line.strip() for line in lines if line.strip()]
    if source.is_dir():
        return sorted(
            (path for path in source.rglob("*") if path.is_file() and path.suffix.lower() in IMAGE_SUFFIXES),
            key=_natural_path_key,
        )
    if source.suffix.lower() in IMAGE_SUFFIXES:
        return [source]
    if source.is_file():
        return None
    raise FileNotFoundError(source)


def _source_frames(source, image_list, *, shuffle=False, with_previous=False):
    paths = _source_paths(source, image_list)
    if paths is None:
        previous = None
        for name, timestamp, image in _video_frames(source):
            yield name, timestamp, image, previous
            if with_previous:
                previous = image
        return
    previous_for = previous_frames(paths) if with_previous else {}
    if shuffle:
        random.shuffle(paths)
    last_path, last_image = None, None
    for path in paths:
        image = read_rgb(path)
        previous_path = previous_for.get(path)
        previous = last_image if previous_path == last_path else None
        if previous_path is not None and previous is None:
            previous = read_rgb(previous_path)
        yield str(path), None, image, previous
        last_path, last_image = path, image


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


def _heatmap_to_source(heatmap, geometry):
    height, width = geometry.original_size
    input_height, input_width = geometry.input_size
    x1, y1, x2, y2 = map(round, geometry.content_bounds)
    heatmap_in = cv2.resize(heatmap, (input_width, input_height), interpolation=cv2.INTER_LINEAR)
    return cv2.resize(heatmap_in[y1:y2, x1:x2], (width, height), interpolation=cv2.INTER_LINEAR)


def _render_overlay(image, detections, heatmap):
    height, width = heatmap.shape
    colors = cv2.applyColorMap(np.uint8(heatmap.clip(0, 1) * 255), cv2.COLORMAP_INFERNO)
    canvas = cv2.addWeighted(cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR), 0.65, colors, 0.35, 0)
    thickness = max(1, round(min(height, width) / 512))
    for detection in detections:
        left, top, right, bottom = map(round, detection["bbox_xyxy"])
        cv2.rectangle(canvas, (left, top), (right, bottom), (57, 218, 248), thickness)
        cv2.putText(
            canvas, "{} {:.2f}".format(detection["class"], detection["score"]),
            (left, max(10, top - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (57, 218, 248), thickness,
        )
    return canvas


def _write_prediction(output, out_file, index, source, timestamp, geometry, detections, heatmap, overlay,
                      *, source_heatmap=False):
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
    if source_heatmap:
        record["heatmap"]["coordinates"] = "source"
    if overlay is not None:
        overlay_path = Path("overlays") / f"{output_stem}.png"
        if not cv2.imwrite(str(output / overlay_path), overlay):
            raise OSError(f"Cannot write overlay {output / overlay_path}")
        record["overlay"] = overlay_path.as_posix()
    out_file.write(json.dumps(record, allow_nan=False) + "\n")


def _split_predictions(config, model, experiment, split, args, *, weights):
    data_root = Path(config["data"]["root"])
    metadata_root = args.metadata_root or config["data"].get("metadata_root")
    list_path = DatasetLayout(data_root, metadata_root).split_list(split, experiment / f"{split}.txt")
    loader = build_loader(
        data_root, list_path, model.class_names, model.image_size,
        batch_size=config["training"]["batch_size"], workers=config["training"]["workers"],
        class_map=config["data"].get("class_map"), shuffle=False, split=split, metadata_root=metadata_root,
        input_channels=model.input_channels, input_mode=model.input_mode, temporal_history_count=len(weights),
    )
    diameter = float(config.get("tasks", {}).get("heatmaps", {}).get("diameter_scale", 3.0))
    # Keep metrics on CPU so the same scoring path works with CUDA, MPS, and CPU.
    metrics = build_metrics(
        model.class_names, diameter, pixel_size_metrics=config["model"]["architecture"] == "convnext_yolox",
    )
    for batch in loader:
        if model.input_mode == GRAY3_HEATMAP:
            inputs = temporal_batch_inputs(model, batch, weights=weights)
        else:
            inputs = batch["images"].to(args.device)
        predictions = model(inputs)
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


def _temporal_path_predictions(model, paths, *, shuffle, layout, weights):
    """Replay each requested anchor against its supplied sequence history."""
    original_by_path = {}
    if layout is not None and layout.manifest_path.is_file():
        for path in paths:
            absolute = path.absolute()
            if absolute.is_relative_to(layout.root):
                original = layout.original_by_path.get(absolute.relative_to(layout.root))
                if original is not None:
                    original_by_path[path] = original
    previous_for = previous_frames(paths, original_by_path=original_by_path)
    if shuffle:
        random.shuffle(paths)
    for path in paths:
        image = read_rgb(path)
        frames, valid, geometry = prepare_temporal_path(
            path, previous_for, model.image_size, image=image, history_count=len(weights),
        )
        batch = {"temporal_frames": frames[None], "history_valid": valid[None]}
        prediction = model(temporal_batch_inputs(model, batch, weights=weights))
        yield str(path), None, image, geometry, prediction["bounding_box_class"][0], prediction["heatmaps"][0]


def _temporal_video_predictions(model, args, *, weights):
    """Predict at the decoded cadence and roll forward one state per video."""
    feedback = TemporalFeedback(weights=weights)
    gray_history = deque(maxlen=2)
    last_size = last_timestamp = last_interval = None
    for source, timestamp, image in _video_frames(args.source):
        current, geometry = prepare_grayscale_frame(image, model.image_size)
        interval = timestamp - last_timestamp if timestamp is not None and last_timestamp is not None else None
        timestamp_gap = interval is not None and (
            interval <= 0 or (last_interval is not None and interval > 3 * last_interval)
        )
        if geometry.original_size != last_size or timestamp_gap:
            gray_history.clear()
            feedback.reset()
            interval = None

        planes = (*gray_history, current)
        optical = torch.stack((planes[0],) * (3 - len(planes)) + planes)[None].to(args.device)
        prediction = model(feedback.compose(optical))
        feedback.update(prediction["heatmaps"])
        gray_history.append(current)
        last_size, last_timestamp, last_interval = geometry.original_size, timestamp, interval
        yield source, timestamp, image, geometry, prediction["bounding_box_class"][0], prediction["heatmaps"][0]


def _source_predictions(model, args, *, weights, layout=None):
    if model.input_mode == GRAY3_HEATMAP:
        paths = _source_paths(args.source, args.image_list)
        if paths is None:
            yield from _temporal_video_predictions(model, args, weights=weights)
        else:
            yield from _temporal_path_predictions(model, paths, shuffle=args.shuffle, layout=layout, weights=weights)
        return
    frames = _source_frames(
        args.source, args.image_list, shuffle=args.shuffle, with_previous=model.input_channels == 4,
    )
    for source, timestamp, image, previous in frames:
        inputs, geometry = prepare_input(
            image, model.image_size, input_channels=model.input_channels, previous_image=previous,
        )
        predictions = model(inputs[None].to(args.device))
        yield source, timestamp, image, geometry, predictions["bounding_box_class"][0], predictions["heatmaps"][0]


def _should_view(args):
    if args.view is not None:
        return args.view
    if args.output is not None or args.split is not None:
        return False
    return args.image_list is not None or args.source.is_dir() or args.source.suffix.lower() in IMAGE_SUFFIXES


def _show_image(window, canvas):
    cv2.imshow(window, canvas)
    while True:
        key = cv2.waitKey(100)
        if key in (27, ord("q"), ord("Q")):
            return False
        try:
            if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                return False
        except cv2.error:
            return False
        if key in (ord(" "), ord("n"), ord("N")):
            return True


def _prediction_output(args, view):
    if args.output is None:
        if view:
            return nullcontext()
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S%fZ")
        args.output = args.experiment / "inference" / stamp
    if args.output.exists() and any(args.output.iterdir()):
        raise ValueError(f"Choose an empty output directory: {args.output}")
    (args.output / "heatmaps").mkdir(parents=True, exist_ok=True)
    if args.overlay:
        (args.output / "overlays").mkdir(exist_ok=True)
    return (args.output / "predictions.jsonl").open("w", encoding="utf-8")


@torch.inference_mode()
def predict(args):
    view = _should_view(args)
    if view and not cv2.currentUIFramework():
        raise ValueError("OpenCV has no desktop window support. Use --no-view to save predictions.")
    args.experiment = args.experiment.resolve()
    config, model = load_experiment(args.experiment, args.checkpoint)
    weights = heatmap_history_weights(config["model"])
    source_heatmap = config["model"]["architecture"] == "convnext_yolox"
    args.device = parse_device(args.device)
    model.to(args.device)
    if args.data_root:
        config["data"]["root"] = str(args.data_root.resolve())
    if args.split is not None:
        predictions = _split_predictions(config, model, args.experiment, args.split, args, weights=weights)
    else:
        data = config.get("data", {})
        layout = None
        if model.input_mode == GRAY3_HEATMAP and data.get("root"):
            layout = DatasetLayout(data["root"], args.metadata_root or data.get("metadata_root"))
        predictions = _source_predictions(model, args, layout=layout, weights=weights)
    window = "Apollo predictions"
    count = 0
    with _prediction_output(args, view) as out_file:
        if view:
            cv2.namedWindow(window, cv2.WINDOW_NORMAL)
            print("Space or N for the next image. Esc or Q to close.", flush=True)
        try:
            for index, (source, timestamp, image, geometry, rows, heatmap) in enumerate(predictions):
                overlay = None
                if out_file is not None or args.overlay:
                    detections = _record_detections(
                        original_detections(rows, geometry), model.class_names, args.confidence,
                    )
                    heatmap = heatmap[0].detach().cpu().float().numpy()
                    if args.overlay or source_heatmap:
                        mapped_heatmap = _heatmap_to_source(heatmap, geometry)
                    if args.overlay:
                        overlay = _render_overlay(image, detections, mapped_heatmap)
                    if source_heatmap:
                        heatmap = mapped_heatmap
                if out_file is not None:
                    _write_prediction(
                        args.output, out_file, index, source, timestamp, geometry, detections, heatmap, overlay,
                        source_heatmap=source_heatmap,
                    )
                count += 1
                if view:
                    if out_file is not None:
                        out_file.flush()
                    print(source, flush=True)
                    canvas = overlay if overlay is not None else cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2BGR)
                    if not _show_image(window, canvas):
                        break
        finally:
            predictions.close()
            if view:
                cv2.destroyAllWindows()
    if count == 0:
        raise ValueError("The selected input contained no images")
    if args.output is not None:
        print(f"Saved {count} predictions to {args.output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--experiment", type=Path, required=True)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--data-root", type=Path)
    parser.add_argument("--metadata-root", type=Path, help="Override the split manifest directory")
    parser.add_argument("--output", type=Path, help="Save predictions in an empty directory")
    parser.add_argument(
        "--view", action=argparse.BooleanOptionalAction,
        help="Step through predictions in a window (default for images without --output)",
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument(
        "--confidence", "--confidence-threshold", type=float, default=0.25, metavar="SCORE",
        help="Minimum confidence for boxes in overlays and prediction exports (0 to 1, default: %(default)s)",
    )
    parser.add_argument("--overlay", action="store_true")
    parser.add_argument("--shuffle", action="store_true", help="Visit images in random order")
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--source", type=Path, help="Image, folder, or video")
    sources.add_argument("--image-list", type=Path, help="Text file of image paths relative to the list")
    sources.add_argument("--split", choices=("val", "test"))
    args = parser.parse_args()
    if args.split and args.view:
        parser.error("--split scores the full split and cannot be combined with --view")
    if args.shuffle and (
        args.split or (args.source and args.source.is_file() and args.source.suffix.lower() not in IMAGE_SUFFIXES)
    ):
        parser.error("--shuffle applies to image inputs")
    if not 0 <= args.confidence <= 1:
        parser.error("--confidence must be between 0 and 1")
    predict(args)


if __name__ == "__main__":
    main()
