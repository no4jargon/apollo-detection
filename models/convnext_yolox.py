"""A narrow top-down pyramid and decoupled YOLOX heads for Apollo inputs."""

import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.ops import batched_nms

from models.encoder import PYRAMID_STRIDES, TimmEncoder
from utils.temporal_feedback import GRAY3_HEATMAP, GRAYSCALE, input_mode


RUN6_STRIDES = (4, 8, 16)
PYRAMID_CHANNELS = 64
TOP_CANDIDATES = 50
MAX_DETECTIONS = 10
NMS_IOU = 0.65
EVAL_SCORE_FLOOR = 0.5
DEPLOYMENT_SCORE_FLOOR = 0.6


def conv_block(in_channels, out_channels, kernel_size=1, *, groups=1):
    return nn.Sequential(
        nn.Conv2d(in_channels, out_channels, kernel_size, padding=kernel_size // 2, groups=groups, bias=False),
        nn.BatchNorm2d(out_channels, eps=1e-3, momentum=0.03),
        nn.SiLU(),
    )


def depthwise_block(channels):
    return nn.Sequential(
        conv_block(channels, channels, kernel_size=3, groups=channels),
        conv_block(channels, channels),
    )


class FeaturePyramid(nn.Module):
    def __init__(self, encoder_channels, channels):
        super().__init__()
        self.laterals = nn.ModuleList(conv_block(width, channels) for width in encoder_channels)
        self.smooth = nn.ModuleList(depthwise_block(channels) for _ in encoder_channels)

    def forward(self, inputs):
        levels = [project(feature) for project, feature in zip(self.laterals, inputs, strict=True)]
        for index in range(len(levels) - 2, -1, -1):
            levels[index] = levels[index] + F.interpolate(levels[index + 1], scale_factor=2, mode="nearest")
        return [smooth(feature) for smooth, feature in zip(self.smooth, levels, strict=True)]


class YOLOXHead(nn.Module):
    def __init__(self, channels, num_classes):
        super().__init__()
        self.stem = conv_block(channels, channels)
        self.cls_tower = nn.Sequential(depthwise_block(channels), depthwise_block(channels))
        self.box_tower = nn.Sequential(depthwise_block(channels), depthwise_block(channels))
        self.cls_pred = nn.Conv2d(channels, num_classes, 1)
        self.box_pred = nn.Conv2d(channels, 4, 1)
        self.obj_pred = nn.Conv2d(channels, 1, 1)
        for projection in (self.cls_pred, self.obj_pred):
            nn.init.constant_(projection.bias, math.log(0.01 / 0.99))
        nn.init.zeros_(self.box_pred.bias)

    def forward(self, feature):
        shared = self.stem(feature)
        box_feature = self.box_tower(shared)
        cls_feature = self.cls_tower(shared)
        output = torch.cat((self.box_pred(box_feature), self.obj_pred(box_feature), self.cls_pred(cls_feature)), dim=1)
        return output.flatten(2).transpose(1, 2)


def postprocess_candidates(candidates, score_floor=EVAL_SCORE_FLOOR):
    """Apply class-aware NMS in input coordinates and return up to ten padded rows."""
    result = candidates.new_zeros((candidates.shape[0], MAX_DETECTIONS, 6))
    for index, rows in enumerate(candidates):
        sizes = rows[:, 2:4] - rows[:, :2]
        valid = torch.isfinite(rows).all(dim=1) & (rows[:, 4] >= score_floor) & (sizes > 0).all(dim=1)
        rows = rows[valid].float()
        if len(rows) == 0:
            continue
        # torchvision's NMS CPU kernel also serves Apple's MPS device.
        nms_rows = rows.cpu() if rows.device.type == "mps" else rows
        # batched_nms offsets classes using the maximum coordinate and assumes nonnegative boxes.
        coordinates = nms_rows[:, :4]
        keep = batched_nms(coordinates - coordinates.amin(), nms_rows[:, 4], nms_rows[:, 5], NMS_IOU)
        selected = rows[keep[:MAX_DETECTIONS].to(rows.device)]
        result[index, :len(selected)] = selected
    return result


class ConvNeXtYOLOX(nn.Module):
    heatmap_stride = 4

    def __init__(self, settings):
        super().__init__()
        self.feature_strides = tuple(settings.get("feature_strides", RUN6_STRIDES))
        if self.feature_strides not in (RUN6_STRIDES, PYRAMID_STRIDES):
            raise ValueError("ConvNeXt-YOLOX requires P2–P4, with P5 optional")
        height, width = settings.get("image_size", [480, 768])
        stride = self.feature_strides[-1]
        if any(type(size) is not int or size < stride or size % stride for size in (height, width)):
            raise ValueError(f"ConvNeXt-YOLOX image_size must be [height, width] in multiples of {stride}")
        self.image_size = height, width
        self.input_mode = input_mode(settings)
        self.input_channels = settings.get("input_channels", 3)
        expected_channels = {"rgb": 3, GRAYSCALE: 1, GRAY3_HEATMAP: 4}[self.input_mode]
        if type(self.input_channels) is not int or self.input_channels != expected_channels:
            raise ValueError(f"ConvNeXt-YOLOX {self.input_mode} input requires {expected_channels} channels")
        self.class_names = tuple(settings.get("class_names", ["bird", "nonbird"]))
        if not self.class_names or len(set(self.class_names)) != len(self.class_names):
            raise ValueError("model.class_names must contain unique class names")

        self.encoder_name = settings.get("encoder")
        self.encoder = TimmEncoder(self.encoder_name, self.input_channels, self.input_mode, strides=self.feature_strides)
        self.pyramid = FeaturePyramid(self.encoder.channels, PYRAMID_CHANNELS)
        self.box_heads = nn.ModuleList(YOLOXHead(PYRAMID_CHANNELS, len(self.class_names)) for _ in self.feature_strides)
        self.heatmap_head = nn.Sequential(
            nn.Conv2d(PYRAMID_CHANNELS, 32, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(32, 1, kernel_size=1),
        )
        nn.init.constant_(self.heatmap_head[-1].bias, math.log(0.05 / 0.95))

        grids, strides = [], []
        for stride in self.feature_strides:
            y, x = torch.meshgrid(torch.arange(height // stride), torch.arange(width // stride), indexing="ij")
            grid = torch.stack((x, y), dim=-1).reshape(-1, 2).float()
            grids.append(grid)
            strides.append(torch.full((len(grid), 1), float(stride)))
        self.register_buffer("grid", torch.cat(grids), persistent=False)
        self.register_buffer("stride", torch.cat(strides), persistent=False)
        self.candidate_count = min(TOP_CANDIDATES, len(self.grid))
        self.candidate_padding = TOP_CANDIDATES - self.candidate_count

    def raw_outputs(self, images):
        levels = self.pyramid(self.encoder(images))
        predictions = torch.cat([head(level) for head, level in zip(self.box_heads, levels, strict=True)], dim=1)
        heatmap = self.heatmap_head(levels[0])
        return predictions, heatmap

    @staticmethod
    def decode_boxes(offsets, grid, stride):
        offsets = offsets.float()
        centers = (offsets[..., :2] + grid) * stride
        half_sizes = offsets[..., 2:].clamp(-10, 10).exp() * stride * 0.5
        return torch.cat((centers - half_sizes, centers + half_sizes), dim=-1)

    def candidates(self, raw):
        objectness = raw[..., 4].float().sigmoid()
        class_scores, labels = raw[..., 5:].float().sigmoid().max(dim=-1)
        scores, indices = (objectness * class_scores).topk(self.candidate_count, dim=-1)
        labels = labels.gather(1, indices)
        offsets = raw[..., :4].gather(1, indices.unsqueeze(-1).expand(-1, -1, 4))
        boxes = self.decode_boxes(offsets, self.grid[indices], self.stride[indices])
        rows = torch.cat((boxes, scores.unsqueeze(-1), labels.unsqueeze(-1)), dim=-1)
        if self.candidate_padding:
            rows = F.pad(rows, (0, 0, 0, self.candidate_padding))
        return rows

    def export_candidates(self, images):
        """Return fixed-count decoded candidates and the nonbird probability map."""
        raw, heatmap = self.raw_outputs(images)
        return self.candidates(raw), heatmap.sigmoid()

    def forward(self, images, mode=None):
        active_mode = "train" if self.training else "predict"
        if mode is not None and mode != active_mode:
            raise ValueError("Use model.train() for training outputs or model.eval() for predictions")
        if self.training:
            raw, heatmap = self.raw_outputs(images)
            predictions = {
                "boxes": self.decode_boxes(raw[..., :4], self.grid, self.stride),
                "objectness": raw[..., 4],
                "classes": raw[..., 5:],
                "centers": (self.grid + 0.5) * self.stride,
                "strides": self.stride.squeeze(-1),
            }
        else:
            candidates, heatmap = self.export_candidates(images)
            predictions = postprocess_candidates(candidates)
        return {"bounding_box_class": predictions, "heatmaps": heatmap}

    def load_pretrained(self, path):
        self.encoder.load_pretrained(path)

    def load_apollo_weights(self, state, *, source_settings=None):
        settings = source_settings or {}
        if (settings.get("architecture") != "convnext_yolox" or settings.get("encoder") != self.encoder_name
                or tuple(settings.get("class_names", ["bird", "nonbird"])) != self.class_names
                or tuple(settings.get("feature_strides", RUN6_STRIDES)) != self.feature_strides):
            raise ValueError("ConvNeXt-YOLOX warm starts require matching architectures, encoders, levels and classes")
        source_input = input_mode(settings), settings.get("input_channels", 3)
        target_input = self.input_mode, self.input_channels
        adapter_key = "encoder.input_adapter.weight"
        if source_input == ("rgb", 3) and target_input == (GRAY3_HEATMAP, 4):
            # Only the new input projection needs initialization. The original RGB
            # stem and its channel-specific normalization are both retained.
            if adapter_key in state:
                raise ValueError("An RGB checkpoint should not contain a learned input adapter")
            state = {**state, adapter_key: self.encoder.initial_adapter_weight(self.input_mode)}
        elif source_input == (GRAY3_HEATMAP, 4) and target_input == (GRAYSCALE, 1):
            if adapter_key not in state or state[adapter_key].shape != (3, 4, 1, 1):
                raise ValueError("A temporal checkpoint must provide a 4-to-3 input adapter")
            state = {name: tensor for name, tensor in state.items() if name != adapter_key}
        elif source_input != target_input:
            raise ValueError("Incompatible ConvNeXt-YOLOX checkpoint input mode or channel count")
        self.load_state_dict(state, strict=True)
