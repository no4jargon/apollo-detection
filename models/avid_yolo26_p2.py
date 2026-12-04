"""Single RGB frame, end-to-end boxes, and an auxiliary stride-four heatmap."""

import math
from pathlib import Path

from torch import nn
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel


class AvidYolo26P2(nn.Module):
    heatmap_stride = 4

    def __init__(self, settings):
        super().__init__()
        height, width = settings.get("image_size", [256, 320])
        if any(type(size) is not int or size < 32 or size % 32 for size in (height, width)):
            raise ValueError("AVID YOLO26-P2 image_size must be [height, width] in multiples of 32")
        self.image_size = height, width
        self.class_names = tuple(settings.get("class_names", ["airborne"]))
        if not self.class_names or len(set(self.class_names)) != len(self.class_names):
            raise ValueError("model.class_names must contain unique class names")
        scale = settings.get("model_scale", "l")
        if scale not in ("n", "s", "m", "l", "x"):
            raise ValueError(f"Unknown YOLO26 model_scale: {scale}")
        self.detector = DetectionModel(
            f"yolo26{scale}-p2.yaml", ch=3, nc=len(self.class_names), verbose=False
        )
        self.detector.end2end = True
        self.detector.names = dict(enumerate(self.class_names))
        if tuple(map(int, self.detector.stride)) != (4, 8, 16, 32) or not self.detector.end2end:
            raise RuntimeError("AVID heatmaps require end-to-end YOLO26 with P2–P5 features")
        channels = self.detector.model[-1].cv2[0][0].conv.in_channels
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(channels, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        nn.init.constant_(self.heatmap_head[-1].bias, math.log(0.05 / 0.95))

    def forward(self, images, mode=None):
        if mode is None:
            mode = "train" if self.training else "predict"
        if mode != ("train" if self.training else "predict"):
            raise ValueError("Use model.train() for training outputs or model.eval() for predictions")
        raw = self.detector.predict(images)
        detections, features = (raw, raw) if self.training else raw
        # The dense branch carries shared neck gradients during training.
        heatmap = self.heatmap_head(features["one2many"]["feats"][0])
        return {"bounding_box_class": detections, "heatmaps": heatmap if self.training else heatmap.sigmoid()}

    def load_pretrained(self, path):
        """Transfer matching weights from a trusted local Ultralytics detection checkpoint."""
        source = Path(path).expanduser().resolve(strict=True)
        pretrained = YOLO(str(source), task="detect").model
        self.detector.load(pretrained, verbose=False)
