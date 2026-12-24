"""Run 9 W48 512x512 paired-crop detector.

HRNet-W48 initialized exactly from ``130_hrnet48_all_2220.pth`` (1,844 of the
1,846 checkpoint tensors transfer bit-exact; the upstream 7-class ``fc_cls``
head is intentionally superseded by a fresh trainable 2-class bird/non-bird
classifier head, per the Run 9 spec).

Input: identical 512x512 windows from the aligned previous and current
frames, stacked as ``[B, 2, 512, 512]``.

Heads (all at stride 8, 64x64 for a 512 crop):
- ``objectness``  sigmoid probability map (upstream fc_mask)
- ``offset``      center offset within the cell (upstream fc_offset)
- ``size``        log2 box width/height in native pixels (upstream fc_size)
- ``class_logits`` 2-channel bird/non-bird logits (fresh head)
"""

from __future__ import annotations

from pathlib import Path

import torch
from torch import Tensor, nn

from . import config
from .hrnet_base import (
    HRNetCheckpointGraph,
    assert_exact_transfer,
    build_upstream_graph,
    heatmap_bias_init,
    pad_to_multiple,
)

REPLACED_HEADS = ("fc_cls",)  # superseded by the Run 9 class head
FROZEN_HEADS = ("fc_distance", "fc_tracking", "fc_horizon")


class W48CropDetector(nn.Module):
    """Paired-crop detector: upstream HRNet-W48 graph minus fc_cls plus class head."""

    def __init__(self, graph: HRNetCheckpointGraph | None = None):
        super().__init__()
        self.graph = graph if graph is not None else HRNetCheckpointGraph("hrnet_w48")
        if hasattr(self.graph, "fc_cls"):
            delattr(self.graph, "fc_cls")
        self.class_head = nn.Conv2d(512, len(config.CLASS_NAMES), kernel_size=1)
        heatmap_bias_init(self.class_head, 0.0)
        for head in FROZEN_HEADS:
            for param in getattr(self.graph, head).parameters():
                param.requires_grad_(False)

    def forward(self, pair: Tensor) -> dict[str, Tensor]:
        """pair: [B, 2, H, W] (aligned previous, current) in [0, 1]."""
        padded, _ = pad_to_multiple(pair, 32)
        features = self.graph.fuse(padded)
        height, width = pair.shape[-2:]
        out_h, out_w = (height + 7) // 8, (width + 7) // 8
        features = features[..., :out_h, :out_w]
        return {
            "objectness": self.graph.fc_mask(features),
            "offset": self.graph.fc_offset(features),
            "size": self.graph.fc_size(features),
            "class_logits": self.class_head(features),
        }


def load_w48(
    checkpoint_path: Path | None = None,
    sha256: str | None = config.W48_SHA256,
    device: str | torch.device = "cpu",
) -> tuple[W48CropDetector, dict]:
    """Build the Run 9 W48 model from the real checkpoint.

    Every checkpoint tensor except the superseded ``fc_cls`` head transfers
    exactly (verified); the bird/non-bird classifier head starts fresh.
    Returns ``(model, transfer_report)``.
    """
    checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else config.W48_CKPT
    graph, load_report = build_upstream_graph("hrnet_w48", checkpoint_path, sha256)
    replaced = tuple(f"fc_cls.{suffix}" for suffix in ("weight", "bias"))
    checkpoint_state = graph.state_dict()  # captured before fc_cls is superseded
    model = W48CropDetector(graph)
    transfer = assert_exact_transfer(model.graph, checkpoint_state, replaced=replaced)
    transfer["fresh_heads"] = ["class_head.weight", "class_head.bias"]
    transfer["load"] = load_report
    return model.to(device), transfer
