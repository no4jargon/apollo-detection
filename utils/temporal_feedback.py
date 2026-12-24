"""Build causal heatmap inputs from training labels or previous predictions."""

from collections import deque
from contextlib import contextmanager
from math import isclose

import torch
from torch.nn.functional import interpolate

GRAYSCALE = "grayscale"
GRAY3_HEATMAP = "gray3_heatmap"
HEATMAP_WEIGHTS = (0.75, 0.25)


def input_mode(settings):
    mode = settings.get("input_mode", "rgb")
    if mode not in ("rgb", GRAYSCALE, GRAY3_HEATMAP):
        raise ValueError(f"Unknown model.input_mode: {mode!r}")
    channels = settings.get("input_channels", 3)
    if mode == GRAYSCALE and (type(channels) is not int or channels != 1):
        raise ValueError("model.input_mode grayscale requires model.input_channels: 1")
    if mode == "rgb" and channels == 1:
        raise ValueError("model.input_channels: 1 requires model.input_mode: grayscale")
    if mode == GRAY3_HEATMAP and channels != 4:
        raise ValueError("model.input_mode gray3_heatmap requires model.input_channels: 4")
    return mode


def heatmap_history_weights(settings):
    """Read heatmap weights ordered from the newest prior frame to the oldest."""
    weights = settings.get("heatmap_history_weights", HEATMAP_WEIGHTS)
    if not isinstance(weights, (list, tuple)) or not 1 <= len(weights) <= 3:
        raise ValueError("model.heatmap_history_weights requires one to three weights")
    if any(type(weight) not in (float, int) or not 0 <= weight <= 1 for weight in weights):
        raise ValueError("model.heatmap_history_weights must contain finite numbers between zero and one")
    if not isclose(sum(weights), 1.0, rel_tol=0, abs_tol=1e-9):
        raise ValueError("model.heatmap_history_weights must sum to one")
    return tuple(float(weight) for weight in weights)


class TemporalFeedback:
    """Keep prior heatmaps at model output resolution, newest first."""

    def __init__(self, weights=HEATMAP_WEIGHTS):
        self.weights = tuple(weights)
        self.history = deque(maxlen=len(self.weights))

    def reset(self):
        self.history.clear()

    def update(self, probabilities):
        self.history.appendleft(probabilities.detach() if probabilities is not None else None)

    def compose(self, optical):
        weighted = [heatmap * weight for heatmap, weight in zip(self.history, self.weights) if heatmap is not None]
        if weighted:
            prior = interpolate(sum(weighted).float(), size=optical.shape[-2:], mode="bilinear", align_corners=False)
            prior = prior.to(optical)
        else:
            prior = optical.new_zeros((len(optical), 1, *optical.shape[-2:]))
        return torch.cat((optical, prior), dim=1)


@torch.no_grad()
def ground_truth_batch_inputs(batch, *, heatmap_stride, diameter_scale, weights=HEATMAP_WEIGHTS):
    """Append a blend of heatmaps from chronological ground-truth history."""
    from tasks.heatmaps import targets_for_batch

    optical = batch["images"]
    height, width = optical.shape[-2:]
    shape = (height // heatmap_stride, width // heatmap_stride)
    history = batch["history_targets"]
    if len(history) != len(weights):
        raise ValueError("Ground-truth heatmap history must match the configured weights")
    feedback = TemporalFeedback(weights)
    for targets in history:
        feedback.update(targets_for_batch({"images": optical, "targets": targets}, shape, diameter_scale))
    return feedback.compose(optical)


@contextmanager
def _history_eval(model):
    """Generate history without updating training or calibration BatchNorm statistics."""
    flags = [(module, module.training) for module in model.modules()]
    model.eval()
    try:
        yield
    finally:
        for module, training in flags:
            module.training = training


def replay_temporal_inputs(frames, valid, predict_heatmap, *, weights=HEATMAP_WEIGHTS):
    """Replay each valid prior frame using its own three-plane optical window."""
    count = len(weights)
    if frames.ndim != 4 or frames.shape[1] != count + 3 or valid.shape != (len(frames), count):
        raise ValueError("Temporal frames and validity must match the configured heatmap history")
    feedback = TemporalFeedback(weights)
    for time in range(count):
        active = valid[:, time]
        maps = None
        if active.any().item():
            previous = feedback.compose(frames[:, time:time + 3])[active]
            predictions = predict_heatmap(previous).float()
            maps = predictions.new_zeros((len(frames), *predictions.shape[1:]))
            maps[active] = predictions
        feedback.update(maps)
    return feedback.compose(frames[:, -3:])


@torch.no_grad()
def temporal_batch_inputs(model, batch, *, weights=HEATMAP_WEIGHTS):
    """Build the anchor input from earlier predictions made by this model."""
    device = next(model.parameters()).device
    frames = batch["temporal_frames"].to(device, non_blocking=device.type == "cuda")
    valid = batch["history_valid"].to(device, non_blocking=device.type == "cuda")
    with _history_eval(model):
        return replay_temporal_inputs(
            frames, valid, lambda inputs: model(inputs, mode="predict")["heatmaps"], weights=weights,
        )


def load_preview_model(config, checkpoint, device):
    from models import build_model
    from utils.experiment import load_checkpoint

    saved = load_checkpoint(checkpoint)
    model = build_model(config)
    model.load_apollo_weights(saved["model"], source_settings=saved.get("config", {}).get("model"))
    return model.to(device).eval()
