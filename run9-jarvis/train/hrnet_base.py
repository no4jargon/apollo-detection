"""Exact upstream AOT checkpoint graph shared by the W32 and W48 models.

The graph is re-implemented from the Airborne Object Tracking winning
solution's ``seg_tracker/models_segmentation.py`` (Amazon, CDLA-Sharing-1.0,
see the publisher's LICENSE in the reference bundle) so the Run 9 package is
self-contained on the training VM.  The state-dict layout must match timm
1.x ``hrnet_w32`` / ``hrnet_w48`` ``features_only`` outputs exactly:

    base_model.{conv1,bn1,conv2,bn2,layer1,transition1,stage2,transition2,
                stage3,transition3,stage4}
    fc_comb, fc_cls, fc_size, fc_offset, fc_distance, fc_tracking,
    fc_mask, fc_horizon

Both Run 9 checkpoints (``120_hrnet32_all_2220.pth`` and
``130_hrnet48_all_2220.pth``) contain 1,846 tensors under ``model_state_dict``
with ``output_binary_mask=True``, ``output_above_horizon=True``,
``combine_outputs_dim=512`` and ``NB_CLASSES=7``.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import timm
import torch
from torch import Tensor, nn
from torch.nn import functional as F

UPSTREAM_NB_CLASSES = 7
COMBINE_OUTPUTS_DIM = 512


class HRNetCheckpointGraph(nn.Module):
    """The upstream two-channel HRNet segmentation graph, byte-compatible with
    the AOT ``*_hrnet{32,48}_all_2220.pth`` checkpoints (pred_scale=8)."""

    def __init__(self, variant: str = "hrnet_w32", nb_classes: int = UPSTREAM_NB_CLASSES):
        super().__init__()
        if variant not in ("hrnet_w32", "hrnet_w48"):
            raise ValueError(f"Unsupported HRNet variant {variant!r}")
        self.variant = variant
        self.pred_scale = 8
        self.base_model = timm.create_model(
            variant,
            features_only=True,
            feature_location="",
            out_indices=(1, 2, 3, 4),
            in_chans=2,
            pretrained=False,
        )
        depths = list(self.base_model.feature_info.channels())
        combined = sum(depths)
        self.fc_comb = nn.Conv2d(combined, COMBINE_OUTPUTS_DIM, kernel_size=1)
        self.fc_cls = nn.Conv2d(COMBINE_OUTPUTS_DIM, nb_classes, kernel_size=1)
        self.fc_size = nn.Conv2d(COMBINE_OUTPUTS_DIM, 2, kernel_size=1)
        self.fc_offset = nn.Conv2d(COMBINE_OUTPUTS_DIM, 2, kernel_size=1)
        self.fc_distance = nn.Conv2d(COMBINE_OUTPUTS_DIM, 1, kernel_size=1)
        self.fc_tracking = nn.Conv2d(COMBINE_OUTPUTS_DIM, 2, kernel_size=1)
        self.fc_mask = nn.Conv2d(COMBINE_OUTPUTS_DIM, 1, kernel_size=1)
        self.fc_horizon = nn.Conv2d(COMBINE_OUTPUTS_DIM, 1, kernel_size=1)

    def fuse(self, inputs: Tensor) -> Tensor:
        """Fuse the four HRNet branches at stride 8 (pred_scale=8)."""
        stages = self.base_model(inputs)
        if self.pred_scale == 8:
            x = [
                F.avg_pool2d(stages[0], 2),
                stages[1],
                F.interpolate(stages[2], scale_factor=2, mode="nearest"),
                F.interpolate(stages[3], scale_factor=4, mode="nearest"),
            ]
        else:
            raise RuntimeError("Run 9 uses pred_scale=8 only")
        return F.relu(self.fc_comb(torch.cat(x, dim=1)))

    def forward(self, inputs: Tensor) -> dict[str, Tensor]:
        x = self.fuse(inputs)
        return {
            "cls": self.fc_cls(x),
            "size": self.fc_size(x),
            "offset": self.fc_offset(x),
            "distance": self.fc_distance(x),
            "tracking": self.fc_tracking(x),
            "mask": self.fc_mask(x),
            "above_horizon": self.fc_horizon(x),
        }


def load_checkpoint_state(checkpoint_path: Path, sha256: str | None = None) -> dict[str, Tensor]:
    """Load and digest-verify a Run 9 AOT checkpoint's ``model_state_dict``."""
    if sha256 is not None:
        digest = hashlib.sha256()
        with checkpoint_path.open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != sha256:
            raise ValueError(
                f"Checkpoint digest mismatch for {checkpoint_path}: "
                f"{digest.hexdigest()} != {sha256}"
            )
    payload = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    state = payload.get("model_state_dict")
    if state is None:
        raise ValueError(f"{checkpoint_path} has no 'model_state_dict' key")
    return state


def build_upstream_graph(
    variant: str, checkpoint_path: Path, sha256: str | None = None
) -> tuple[HRNetCheckpointGraph, dict]:
    """Build the upstream graph and strictly load every checkpoint tensor.

    Returns ``(graph, report)``.  ``report`` records the number of tensors
    transferred and confirms the state-dict key sets match exactly.
    """
    state = load_checkpoint_state(checkpoint_path, sha256)
    graph = HRNetCheckpointGraph(variant)
    missing, unexpected = graph.load_state_dict(state, strict=False)
    if missing or unexpected:
        raise ValueError(
            f"Checkpoint {checkpoint_path} does not match the {variant} graph: "
            f"missing={missing[:5]}... unexpected={unexpected[:5]}..."
        )
    report = {
        "checkpoint": str(checkpoint_path),
        "variant": variant,
        "tensors": len(state),
        "transferred": len(state),
        "missing": [],
        "unexpected": [],
        "sha256": sha256,
    }
    return graph, report


def assert_exact_transfer(
    model: nn.Module, checkpoint_state: dict[str, Tensor], *, replaced: tuple[str, ...] = ()
) -> dict:
    """Assert the model carries every checkpoint tensor (minus ``replaced`` keys)
    with identical values, and no extra shared-name mismatches.

    Raises ``AssertionError`` on any deviation; returns a transfer report.
    """
    model_state = model.state_dict()
    expected = set(checkpoint_state) - set(replaced)
    actual = set(model_state)
    missing = sorted(expected - actual)
    extra = sorted(actual - expected)
    mismatched = []
    for key in sorted(expected & actual):
        if not torch.equal(model_state[key].to("cpu"), checkpoint_state[key].to("cpu")):
            mismatched.append(key)
    report = {
        "checkpoint_tensors": len(checkpoint_state),
        "replaced": list(replaced),
        "transferred": len(expected & actual),
        "missing": missing,
        "extra": extra,
        "mismatched": mismatched,
    }
    assert not missing, f"checkpoint tensors missing from model: {missing[:5]}"
    assert not mismatched, f"tensors transferred with different values: {mismatched[:5]}"
    return report


def pad_to_multiple(pair: Tensor, multiple: int = 32) -> tuple[Tensor, tuple[int, int, int, int]]:
    """Right/bottom-pad a [B, C, H, W] tensor so H and W are multiples of 32."""
    _, _, height, width = pair.shape
    pad_h = (-height) % multiple
    pad_w = (-width) % multiple
    if pad_h or pad_w:
        pair = F.pad(pair, (0, pad_w, 0, pad_h))
    return pair, (0, pad_w, 0, pad_h)


def heatmap_bias_init(conv: nn.Conv2d, value: float) -> None:
    """Focal-loss friendly prior on a heatmap head (AirTrack reconstruction)."""
    nn.init.normal_(conv.weight, std=0.001)
    nn.init.constant_(conv.bias, value)
