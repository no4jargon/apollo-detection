"""Connect timm feature pyramids to the native Apollo YOLO26-P2 head."""

from copy import deepcopy
import logging
import math
from pathlib import Path

import torch
from torch import nn
from ultralytics.nn.tasks import BaseModel, DetectionModel, parse_model, yaml_model_load
from ultralytics.utils.torch_utils import initialize_weights

from utils.temporal_feedback import GRAY3_HEATMAP, GRAYSCALE


LOGGER = logging.getLogger("apollo.encoder")
PYRAMID_STRIDES = (4, 8, 16, 32)


class TimmEncoder(nn.Module):
    """Return native-width feature maps at the requested pyramid strides."""

    def __init__(self, name, input_channels, input_mode, *, strides=PYRAMID_STRIDES):
        super().__init__()
        import timm

        if not isinstance(name, str) or not timm.is_model(name):
            raise ValueError(f"model.encoder must name a built-in timm model, got {name!r}")
        self.name = name
        self.input_mode = input_mode
        self.features = timm.create_model(name, pretrained=False, features_only=True)
        features = self.features.feature_info.info
        # When several stages keep the same spatial resolution, use the deepest one.
        indices_by_stride = {stage["reduction"]: index for index, stage in enumerate(features)}
        missing = [stride for stride in strides if stride not in indices_by_stride]
        if missing:
            raise ValueError(f"Encoder {name!r} is missing feature strides {missing}; requires {strides}")
        self.feature_indices = tuple(indices_by_stride[stride] for stride in strides)
        self.channels = tuple(features[index]["num_chs"] for index in self.feature_indices)
        if any(type(width) is not int or width < 1 for width in self.channels):
            raise ValueError(f"Encoder {name!r} reports invalid feature widths {self.channels}")
        if tuple(self.features.feature_info.out_indices) != self.feature_indices:
            self.features = timm.create_model(
                name, pretrained=False, features_only=True, out_indices=self.feature_indices,
            )

        output_format = getattr(self.features, "output_fmt", "NCHW")
        if output_format not in ("NCHW", "NHWC"):
            raise ValueError(f"Encoder {name!r} must emit image feature maps, got format {output_format}")
        self.features_nhwc = output_format == "NHWC"

        data_config = timm.data.resolve_model_data_config(self.features)
        mean, std = data_config["mean"], data_config["std"]
        if (len(mean) != 3 or len(std) != 3 or not all(map(math.isfinite, (*mean, *std)))
                or any(value <= 0 for value in std)):
            raise ValueError(f"Encoder {name!r} must provide valid three-channel normalization")
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1), persistent=False)
        self.input_adapter = nn.Identity()
        if input_channels == 4:
            self.input_adapter = nn.Conv2d(4, 3, kernel_size=1, bias=False)
            with torch.no_grad():
                self.input_adapter.weight.copy_(self.initial_adapter_weight(input_mode))
        LOGGER.info("Encoder %s feature maps (stride, channels) %s", name,
                    tuple(zip(strides, self.channels, strict=True)))

    def initial_adapter_weight(self, input_mode):
        weight = torch.zeros_like(self.input_adapter.weight)
        if input_mode == GRAY3_HEATMAP:
            weight[:, 2, 0, 0] = 1
        else:
            weight[:, :3, 0, 0] = torch.eye(3, device=weight.device, dtype=weight.dtype)
        return weight

    def forward(self, images):
        if self.input_mode == GRAYSCALE:
            if images.ndim != 4 or images.shape[1] != 1:
                raise ValueError("The grayscale encoder expects an N×1×H×W input")
            optical = images.expand(-1, 3, -1, -1)
        else:
            optical = self.input_adapter(images)
        features = self.features((optical - self.mean) / self.std)
        if self.features_nhwc:
            return [feature.permute(0, 3, 1, 2) for feature in features]
        return features

    def load_pretrained(self, path):
        import timm

        path = Path(path).expanduser().resolve(strict=True)
        if path.suffix != ".safetensors":
            raise ValueError("A timm encoder requires a local .safetensors checkpoint for --pretrained")
        pretrained = timm.create_model(
            self.name, pretrained=True, features_only=True, out_indices=self.feature_indices,
            pretrained_cfg_overlay={"source": "timm", "file": str(path), "state_dict": None, "custom_load": False},
        )
        self.features.load_state_dict(pretrained.state_dict(), strict=True)


class EncoderDetectionModel(DetectionModel):
    """Use the stock YOLO26 neck and Detect with a different feature pyramid."""

    def __init__(self, encoder, input_channels, scale, class_count):
        # The stock constructor probes its original graph. The encoder supplies the
        # replacement graph's channels and strides before the Detect head is built.
        BaseModel.__init__(self)
        self.yaml = yaml_model_load(f"yolo26{scale}-p2.yaml")
        self.yaml.update(nc=class_count, channels=input_channels)
        self.inplace = self.yaml.get("inplace", True)
        self.names = {index: str(index) for index in range(class_count)}

        stock_count = len(self.yaml["backbone"])
        head_links = ([source] if isinstance(source, int) else source for source, *_ in self.yaml["head"])
        taps = sorted({index for links in head_links for index in links if 0 <= index < stock_count})
        if len(taps) != len(PYRAMID_STRIDES) or taps[-1] != stock_count - 1:
            raise ValueError("The stock YOLO26 neck must consume its P2–P5 backbone stage outputs")

        selectors = [[0, 1, "Index", [width, index]] for index, width in enumerate(encoder.channels)]
        self.yaml["backbone"] = [[-1, 1, "nn.Identity", []], *selectors]
        delta = len(self.yaml["backbone"]) - stock_count
        tap_indices = {old: new for new, old in enumerate(taps, start=1)}

        def route(index):
            if index < 0:
                return index
            return tap_indices[index] if index < stock_count else index + delta

        for row in self.yaml["head"]:
            source = row[0]
            row[0] = route(source) if isinstance(source, int) else [route(index) for index in source]
        self.model, self.save = parse_model(deepcopy(self.yaml), ch=input_channels, verbose=False)
        head = self.model[-1]
        head.inplace = self.inplace
        self.stride = head.stride = torch.tensor(PYRAMID_STRIDES, dtype=torch.float32)
        head.bias_init()
        initialize_weights(self)

        # Keep timm's pretrained-layer initialization and normalization settings.
        slot = self.model[0]
        encoder.i, encoder.f = slot.i, slot.f
        encoder.type = type(encoder).__name__
        encoder.np = sum(parameter.numel() for parameter in encoder.parameters())
        self.model[0] = encoder
