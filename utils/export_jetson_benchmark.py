"""Export fixed-shape Apollo graphs for a batch-one Jetson speed comparison."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import onnx
import torch
from torch import nn
from torchvision import models as vision
from ultralytics import YOLO

from run import load_experiment
from utils.export_onnx import OUTPUT_NAMES, ExportModel


WIDTHS = (1920, 1280, 640, 320)
STRIDES = (4, 8, 16, 32)
YOLO_FEATURES = (2, 4, 6, 10)
CONVNEXT_FEATURES = (1, 3, 5, 7)
CONVNEXT_WEIGHTS = {
    "convnext-tiny": (vision.convnext_tiny, vision.ConvNeXt_Tiny_Weights.DEFAULT),
    "convnext-small": (vision.convnext_small, vision.ConvNeXt_Small_Weights.DEFAULT),
    "convnext-base": (vision.convnext_base, vision.ConvNeXt_Base_Weights.DEFAULT),
}
YOLO_MODELS = ("yolo26s", "yolo26m", "yolo26l", "yolo26x")
RGB_REFERENCE = "apollo-rgb"
TEMPORAL_REFERENCE = "apollo-gray3-smoke"
MODEL_NAMES = (*CONVNEXT_WEIGHTS, *YOLO_MODELS, RGB_REFERENCE, TEMPORAL_REFERENCE)


class Encoder(nn.Module):
    def __init__(self, layers, feature_indices):
        super().__init__()
        self.layers = layers[:feature_indices[-1] + 1]
        self.feature_indices = feature_indices

    def forward(self, images):
        features = []
        for index, layer in enumerate(self.layers):
            images = layer(images)
            if index in self.feature_indices:
                features.append(images)
        return features


class SharedApolloHead(nn.Module):
    """Use the same Apollo L neck, detection head and heatmap for every encoder."""

    def __init__(self, encoder, apollo):
        super().__init__()
        self.encoder = encoder
        layers = apollo.detector.model
        with torch.no_grad():
            sample = torch.zeros(1, 3, 64, 64)
            source = encoder.eval()(sample)
            target = Encoder(layers, YOLO_FEATURES).eval()(sample)
        expected_shapes = [(64 // stride, 64 // stride) for stride in STRIDES]
        if [tuple(feature.shape[-2:]) for feature in source] != expected_shapes:
            raise ValueError("Encoder must supply stride 4, 8, 16 and 32 feature maps")
        self.projections = nn.ModuleList(
            nn.Identity() if actual.shape[1] == expected.shape[1]
            else nn.Conv2d(actual.shape[1], expected.shape[1], kernel_size=1, bias=False)
            for actual, expected in zip(source, target, strict=True)
        )
        self.neck = layers[YOLO_FEATURES[-1] + 1:-1]
        self.detect = layers[-1]
        self.heatmap_head = apollo.heatmap_head
        self.detection_features = tuple(self.detect.f)

    def forward(self, images):
        features = {
            index: projection(feature)
            for index, projection, feature in zip(
                YOLO_FEATURES, self.projections, self.encoder(images), strict=True
            )
        }
        current = features[YOLO_FEATURES[-1]]
        for layer in self.neck:
            if isinstance(layer.f, list):
                layer_input = [current if index == -1 else features[index] for index in layer.f]
            else:
                layer_input = current if layer.f == -1 else features[layer.f]
            current = layer(layer_input)
            features[layer.i] = current
        detection_features = [features[index] for index in self.detection_features]
        detections, _ = self.detect(detection_features)
        return detections, self.heatmap_head(detection_features[0]).sigmoid()


def load_model(name, args):
    if name == TEMPORAL_REFERENCE:
        _, apollo = load_experiment(args.temporal_experiment)
        return ExportModel(apollo), apollo.input_channels

    _, apollo = load_experiment(args.rgb_experiment)
    if name == RGB_REFERENCE:
        return ExportModel(apollo), apollo.input_channels
    if name in CONVNEXT_WEIGHTS:
        factory, weights = CONVNEXT_WEIGHTS[name]
        encoder = Encoder(factory(weights=weights).features, CONVNEXT_FEATURES)
    else:
        checkpoint = (args.yolo_weights / f"{name}.pt").resolve(strict=True)
        stock = YOLO(str(checkpoint), task="detect").model.float()
        layers = stock.model
        if len(stock.yaml["backbone"]) != YOLO_FEATURES[-1] + 1:
            raise ValueError(f"Unexpected YOLO26 backbone layout in {checkpoint}")
        encoder = Encoder(layers, YOLO_FEATURES)

    return SharedApolloHead(encoder, apollo), 3


@torch.inference_mode()
def export_model(model, channels, width, output):
    height = width * 4 // 5
    images = torch.rand(1, channels, height, width)
    boxes, heatmap = model(images)
    if (tuple(boxes.shape), tuple(heatmap.shape)) != ((1, 300, 6), (1, 1, height // 4, width // 4)):
        raise ValueError(f"Unexpected Apollo outputs: {list(boxes.shape)}, {list(heatmap.shape)}")
    if not torch.isfinite(boxes).all() or not torch.isfinite(heatmap).all():
        raise ValueError("Found non-finite Apollo outputs on the smoke input")

    with TemporaryDirectory(dir=output.parent, prefix=".export-") as directory:
        temporary = Path(directory) / output.name
        torch.onnx.export(
            model, (images,), str(temporary), input_names=["images"], output_names=list(OUTPUT_NAMES),
            opset_version=17, dynamo=False, do_constant_folding=False,
        )
        onnx.checker.check_model(str(temporary))
        temporary.replace(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--width", type=int, choices=WIDTHS, required=True)
    parser.add_argument("--model", action="append", choices=MODEL_NAMES, help="Repeat to select models. Defaults to all.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--yolo-weights", type=Path, default=Path("weights/jetson"))
    parser.add_argument("--rgb-experiment", type=Path, default=Path("experiments/v1-train-only-100"))
    parser.add_argument(
        "--temporal-experiment", type=Path,
        default=Path("experiments/gray3-heatmap-75-25/smoke-1280-20261206-204531/mps-train"),
    )
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(4)
    for name in args.model or MODEL_NAMES:
        torch.manual_seed(0)
        width = args.width
        output = args.output_dir / f"{name}--{width}x{width * 4 // 5}.onnx"
        model, channels = load_model(name, args)
        export_model(model.eval(), channels, width, output)
        print(f"Exported {output}", flush=True)


if __name__ == "__main__":
    main()
