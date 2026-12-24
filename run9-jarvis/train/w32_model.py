"""Run 9 W32 full-frame proposal model.

HRNet-W32 initialized exactly from ``120_hrnet32_all_2220.pth`` (all 1,846
checkpoint tensors transfer), plus a fresh trainable 2-channel
(bird, non-bird) stride-8 heatmap head trained with focal loss.

Input: a 2-channel full-resolution grayscale pair
``[B, 2, H, W]`` = (aligned previous via frozen CamFlow, current).
Output: ``heatmap`` logits ``[B, 2, ceil(H/8), ceil(W/8)]``.

The upstream segmentation heads that Run 9 does not use (fc_cls, fc_size,
fc_offset, fc_distance, fc_tracking, fc_mask, fc_horizon) stay in the state
dict exactly as loaded but are frozen so DDP never sees unused parameters.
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

UNUSED_UPSTREAM_HEADS = (
    "fc_cls",
    "fc_size",
    "fc_offset",
    "fc_distance",
    "fc_tracking",
    "fc_mask",
    "fc_horizon",
)


class W32Proposal(nn.Module):
    """Full-frame proposal heatmap: upstream HRNet-W32 graph + 2-class head."""

    def __init__(self, graph: HRNetCheckpointGraph | None = None):
        super().__init__()
        self.graph = graph if graph is not None else HRNetCheckpointGraph("hrnet_w32")
        self.heatmap = nn.Conv2d(512, len(config.CLASS_NAMES), kernel_size=1)
        heatmap_bias_init(self.heatmap, -4.6)
        for head in UNUSED_UPSTREAM_HEADS:
            for param in getattr(self.graph, head).parameters():
                param.requires_grad_(False)

    def forward(self, pair: Tensor) -> dict[str, Tensor]:
        """pair: [B, 2, H, W] (aligned previous, current) in [0, 1]."""
        padded, _ = pad_to_multiple(pair, 32)
        features = self.graph.fuse(padded)
        height, width = pair.shape[-2:]
        out_h, out_w = (height + 7) // 8, (width + 7) // 8
        return {"heatmap": self.heatmap(features)[..., :out_h, :out_w]}


def load_w32(
    checkpoint_path: Path | None = None,
    sha256: str | None = config.W32_SHA256,
    device: str | torch.device = "cpu",
) -> tuple[W32Proposal, dict]:
    """Build the Run 9 W32 model from the real checkpoint.

    The upstream graph is loaded strictly (every tensor transfers, verified
    by ``assert_exact_transfer``) and the fresh 2-channel heatmap head is
    added on top.  Returns ``(model, transfer_report)``.
    """
    checkpoint_path = Path(checkpoint_path) if checkpoint_path is not None else config.W32_CKPT
    graph, load_report = build_upstream_graph("hrnet_w32", checkpoint_path, sha256)
    model = W32Proposal(graph)
    transfer = assert_exact_transfer(model.graph, graph.state_dict())
    transfer["load"] = load_report
    return model.to(device), transfer
