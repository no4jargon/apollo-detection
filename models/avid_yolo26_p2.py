"""End-to-end boxes and a stride-four heatmap for Apollo image inputs."""

import math
from pathlib import Path

from torch import nn, no_grad
from ultralytics import YOLO
from ultralytics.nn.tasks import DetectionModel

from models.encoder import EncoderDetectionModel, TimmEncoder
from utils.temporal_feedback import GRAY3_HEATMAP, input_mode


@no_grad()
def _initialize_temporal_stem(destination, source):
    """Start the newest plane as an RGB stem evaluated on grayscale."""
    filters = min(len(destination), len(source))
    destination[:, :2].zero_()
    destination[:, 3].zero_()
    destination[:filters, 2].copy_(source[:filters, :3].to(destination).sum(dim=1))


class AvidYolo26P2(nn.Module):
    heatmap_stride = 4

    def __init__(self, settings):
        super().__init__()
        height, width = settings.get("image_size", [256, 320])
        if any(type(size) is not int or size < 32 or size % 32 for size in (height, width)):
            raise ValueError("AVID YOLO26-P2 image_size must be [height, width] in multiples of 32")
        self.image_size = height, width
        self.input_mode = input_mode(settings)
        self.input_channels = settings.get("input_channels", 3)
        if type(self.input_channels) is not int or self.input_channels not in (3, 4):
            raise ValueError("model.input_channels must be 3 or 4")
        self.class_names = tuple(settings.get("class_names", ["airborne"]))
        if not self.class_names or len(set(self.class_names)) != len(self.class_names):
            raise ValueError("model.class_names must contain unique class names")
        scale = settings.get("model_scale", "l")
        if scale not in ("n", "s", "m", "l", "x"):
            raise ValueError(f"Unknown YOLO26 model_scale: {scale}")
        self.encoder_name = settings.get("encoder")
        if self.encoder_name is None:
            self.detector = DetectionModel(
                f"yolo26{scale}-p2.yaml", ch=self.input_channels, nc=len(self.class_names), verbose=False
            )
            if self.input_channels == 4:
                with no_grad():
                    self.detector.model[0].conv.weight[:, 3].zero_()
        else:
            encoder = TimmEncoder(self.encoder_name, self.input_channels, self.input_mode)
            self.detector = EncoderDetectionModel(encoder, self.input_channels, scale, len(self.class_names))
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

    def load_apollo_weights(self, state, *, source_settings=None):
        """Load a compatible Apollo warm start and adapt RGB weights when needed."""
        source_settings = source_settings or {}
        source_mode = input_mode(source_settings)
        if source_settings.get("encoder") != self.encoder_name:
            raise ValueError("Apollo warm starts require matching encoders; use --pretrained to initialize an encoder")
        if self.encoder_name is not None:
            if source_mode != self.input_mode or source_settings.get("input_channels", 3) != self.input_channels:
                raise ValueError("Apollo warm starts with a timm encoder require matching input modes and channels")
            self.load_state_dict(state, strict=True)
            return
        stem_key = "detector.model.0.conv.weight"
        source = state.get(stem_key)
        destination = self.detector.model[0].conv.weight
        if source_mode != self.input_mode:
            if self.input_mode != GRAY3_HEATMAP:
                raise ValueError("A temporal Apollo checkpoint cannot initialize an RGB run")
            if (source is None or source.ndim != 4 or source.shape[1] not in (3, 4)
                    or source[:, :3].shape != destination[:, :3].shape):
                raise ValueError("Temporal warm start requires a compatible Apollo RGB stem")
            converted = source.new_zeros(destination.shape)
            _initialize_temporal_stem(converted, source)
            state = {**state, stem_key: converted}
        elif self.input_mode == "rgb" and self.input_channels == 4:
            if source is not None and source.shape == destination[:, :3].shape:
                expanded = source.new_zeros(destination.shape)
                expanded[:, :3] = source
                state = {**state, stem_key: expanded}
        self.load_state_dict(state, strict=True)

    def load_pretrained(self, path):
        """Initialize the selected encoder or transfer weights from a local YOLO checkpoint."""
        if self.encoder_name is not None:
            self.detector.model[0].load_pretrained(path)
            return
        source = Path(path).expanduser().resolve(strict=True)
        pretrained = YOLO(str(source), task="detect").model
        if self.input_mode == GRAY3_HEATMAP:
            source_stem = pretrained.state_dict().get("model.0.conv.weight")
            destination = self.detector.model[0].conv.weight
            if (source_stem is None or source_stem.ndim != 4 or source_stem.shape[1] != 3
                    or source_stem.shape[2:] != destination.shape[2:]):
                raise ValueError("Temporal warm start requires a compatible stock YOLO RGB stem")
        self.detector.load(pretrained, verbose=False)
        if self.input_mode == GRAY3_HEATMAP:
            _initialize_temporal_stem(destination, source_stem)
