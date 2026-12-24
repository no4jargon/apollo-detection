"""Frozen CamFlow camera-motion alignment (Run 9, Apollo).

Loads the official CamFlow ICCV'25 model (``camflow-source`` +
``camflow-weights/ckpt.pth`` + ``basis_24.pt``), estimates camera motion from
the bottom 60% and central 90% of the frame, fits an affine, and warps the
WHOLE previous frame into current-frame coordinates.

The loading recipe follows ``camflow_pair.py`` and
``airtrack-heatmap-native/alignment_roi.py`` in the reference bundle; those
files document the portrait-rotation handling and the RANSAC affine fit on a
40x64 flow grid (the raw CamFlow mask is frequently zero, so the fit samples
spatially instead of gating on it).
"""

from __future__ import annotations

import fcntl
import json
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np
import torch

from . import config


_MEAN_I = (118.93, 113.97, 102.60)
_STD_I = (69.85, 68.81, 72.45)
_GRAY_SCALE = float(np.mean([1.0 / s for s in _STD_I]))
_GRAY_BIAS = float(-np.mean([m / s for m, s in zip(_MEAN_I, _STD_I)]))


@dataclass
class AlignResult:
    """One aligned pair. ``affine`` maps current-frame coordinates into
    previous-frame coordinates (2x3, float64)."""

    aligned: np.ndarray  # uint8 HxW, previous warped into current coordinates
    valid: np.ndarray  # bool HxW, sampled inside the previous frame
    affine: np.ndarray  # 2x3 float64 current -> previous
    roi: tuple[int, int, int, int]  # (x0, y0, x1, y1) used for the fit
    qc: dict  # quality-control numbers for the coordinator's logs


def roi_bounds(shape: tuple[int, int], side_margin: float = 0.05, bottom_fraction: float = 0.60):
    """Full-resolution (x0, y0, x1, y1) crop; right and bottom bounds exclusive."""
    if not 0 <= side_margin < 0.5 or not 0 < bottom_fraction <= 1:
        raise ValueError("Invalid crop fractions")
    h, w = shape[:2]
    margin = round(w * side_margin)
    top = h - round(h * bottom_fraction)
    if w - 2 * margin < 3 or h - top < 3:
        raise ValueError("Camera-motion crop must be at least 3x3 pixels")
    return margin, top, w - margin, h


def fit_crop_backward(flow: np.ndarray, roi: tuple[int, int, int, int]):
    """Robustly approximate a crop's backward camera flow in global pixel coordinates."""
    x0, y0, x1, y1 = roi
    h, w = y1 - y0, x1 - x0
    if flow.shape != (h, w, 2) or not np.isfinite(flow).all():
        raise ValueError("Invalid backward flow dimensions or values")
    ys = np.linspace(0, h - 1, num=min(40, h)).round().astype(int)
    xs = np.linspace(0, w - 1, num=min(64, w)).round().astype(int)
    xx, yy = np.meshgrid(xs, ys)
    local = np.column_stack((xx.ravel(), yy.ravel())).astype(np.float32)
    offsets = flow[yy.ravel(), xx.ravel()].astype(np.float32)
    destination = local + offsets
    inside = (
        (destination[:, 0] >= 0) & (destination[:, 0] <= w - 1)
        & (destination[:, 1] >= 0) & (destination[:, 1] <= h - 1)
    )
    points = local[inside] + np.array([x0, y0], np.float32)
    offsets = offsets[inside]
    endpoints = points + offsets
    threshold = max(1.0, 0.0025 * w)
    affine = None
    if len(points) >= 3:
        affine, _ = cv2.estimateAffine2D(
            points, endpoints, method=cv2.RANSAC, ransacReprojThreshold=threshold,
            maxIters=2000, confidence=0.99, refineIters=10,
        )
    method = "affine_ransac"
    if affine is None or not np.isfinite(affine).all() or np.linalg.det(affine[:, :2]) <= 1e-6:
        affine = np.eye(2, 3, dtype=np.float64)
        method = "identity_no_crop_overlap"
        if len(offsets):
            affine[:, 2] = np.median(offsets, axis=0)
            method = "median_translation_degenerate_fit"
    error = np.linalg.norm(points @ affine[:, :2].T + affine[:, 2] - endpoints, axis=1)
    qc = {
        "fit_method": method,
        "fit_sample_count": len(points),
        "fit_threshold_px": threshold,
        "fit_inlier_fraction": float(np.mean(error <= threshold)) if len(error) else None,
        "flow_fit_median_error_px": float(np.median(error)) if len(error) else None,
    }
    return affine.astype(np.float64), qc


def fit_crop_backward_grid(flow_grid: np.ndarray, roi: tuple[int, int, int, int]):
    """Approximate a crop's backward camera flow from a pre-sampled (gh, gw, 2) grid."""
    x0, y0, x1, y1 = roi
    h, w = y1 - y0, x1 - x0
    gh, gw = flow_grid.shape[:2]
    if flow_grid.ndim != 3 or flow_grid.shape[2] != 2 or not np.isfinite(flow_grid).all():
        raise ValueError("Invalid flow grid dimensions or values")
    ys = np.linspace(0, h - 1, num=gh, dtype=np.float32)
    xs = np.linspace(0, w - 1, num=gw, dtype=np.float32)
    xx, yy = np.meshgrid(xs, ys)
    local = np.column_stack((xx.ravel(), yy.ravel()))
    offsets = flow_grid.reshape(-1, 2).astype(np.float32)
    destination = local + offsets
    inside = (
        (destination[:, 0] >= 0) & (destination[:, 0] <= w - 1)
        & (destination[:, 1] >= 0) & (destination[:, 1] <= h - 1)
    )
    points = local[inside] + np.array([x0, y0], np.float32)
    offsets = offsets[inside]
    endpoints = points + offsets
    threshold = max(1.0, 0.0025 * w)
    affine = None
    if len(points) >= 3:
        affine, _ = cv2.estimateAffine2D(
            points, endpoints, method=cv2.RANSAC, ransacReprojThreshold=threshold,
            maxIters=2000, confidence=0.99, refineIters=10,
        )
    method = "affine_ransac"
    if affine is None or not np.isfinite(affine).all() or np.linalg.det(affine[:, :2]) <= 1e-6:
        affine = np.eye(2, 3, dtype=np.float64)
        method = "identity_no_crop_overlap"
        if len(offsets):
            affine[:, 2] = np.median(offsets, axis=0)
            method = "median_translation_degenerate_fit"
    error = np.linalg.norm(points @ affine[:, :2].T + affine[:, 2] - endpoints, axis=1)
    qc = {
        "fit_method": method,
        "fit_sample_count": len(points),
        "fit_threshold_px": threshold,
        "fit_inlier_fraction": float(np.mean(error <= threshold)) if len(error) else None,
        "flow_fit_median_error_px": float(np.median(error)) if len(error) else None,
    }
    return affine.astype(np.float64), qc


def prepare_roi_patch(
    prev_gray: np.ndarray,
    curr_gray: np.ndarray,
    side_margin: float = 0.05,
    bottom_fraction: float = 0.60,
    content_rect: tuple[int, int, int, int] | None = None,
):
    """CPU-only ROI crop, portrait rotation, and 576x320 CamFlow normalization."""
    x0, y0, x1, y1 = content_rect if content_rect is not None else content_bounds(prev_gray)
    prev_c = prev_gray[y0:y1, x0:x1]
    curr_c = curr_gray[y0:y1, x0:x1]
    roi_local = roi_bounds(prev_c.shape, side_margin, bottom_fraction)
    left, top, right, bottom = roi_local
    p_roi = prev_c[top:bottom, left:right]
    c_roi = curr_c[top:bottom, left:right]
    h_roi, w_roi = p_roi.shape
    portrait = h_roi > w_roi
    if portrait:
        p_roi = cv2.rotate(p_roi, cv2.ROTATE_90_CLOCKWISE)
        c_roi = cv2.rotate(c_roi, cv2.ROTATE_90_CLOCKWISE)
        h_eff, w_eff = w_roi, h_roi
    else:
        h_eff, w_eff = h_roi, w_roi
    p_rs = cv2.resize(p_roi, (576, 320), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    c_rs = cv2.resize(c_roi, (576, 320), interpolation=cv2.INTER_LINEAR).astype(np.float32)
    p_rs = p_rs * _GRAY_SCALE + _GRAY_BIAS
    c_rs = c_rs * _GRAY_SCALE + _GRAY_BIAS
    return p_rs, c_rs, (x0, y0, x1, y1), roi_local, (h_eff, w_eff), portrait


def content_bounds(gray: np.ndarray) -> tuple[int, int, int, int]:
    """(x0, y0, x1, y1) of the real content inside the letterboxed canvas.

    Uses the same constant-border detector as the training masks; if the
    detected content is implausibly small (a uniform image), the full frame is
    returned so the caller never crops everything away.
    """
    from .targets import border_mask

    mask = border_mask(gray)
    if not mask.any():
        return 0, 0, gray.shape[1], gray.shape[0]
    ys, xs = np.where(mask)
    x0, x1 = int(xs.min()), int(xs.max()) + 1
    y0, y1 = int(ys.min()), int(ys.max()) + 1
    if x1 - x0 < 64 or y1 - y0 < 64:
        return 0, 0, gray.shape[1], gray.shape[0]
    return x0, y0, x1, y1


def embed_affine(affine: np.ndarray, offset: tuple[int, int]) -> np.ndarray:
    """Map a crop-coordinate current->previous affine onto full-frame coords."""
    off = np.asarray(offset, dtype=np.float64)
    linear = np.asarray(affine, dtype=np.float64)[:, :2]
    shift = np.asarray(affine, dtype=np.float64)[:, 2] + off - linear @ off
    return np.column_stack([linear, shift])


def warp_previous(
    previous: np.ndarray,
    affine: np.ndarray,
    content_rect: tuple[int, int, int, int] | None = None,
):
    """Sample previous at positions given by the current-to-previous affine."""
    h, w = previous.shape
    aligned = cv2.warpAffine(
        previous, affine, (w, h),
        flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
        borderMode=cv2.BORDER_CONSTANT, borderValue=0,
    )
    y, x = np.ogrid[:h, :w]
    px = affine[0, 0] * x + affine[0, 1] * y + affine[0, 2]
    py = affine[1, 0] * x + affine[1, 1] * y + affine[1, 2]
    if content_rect is not None:
        x0, y0, x1, y1 = content_rect
        valid = (px >= x0) & (py >= y0) & (px <= x1 - 1) & (py <= y1 - 1)
    else:
        valid = (px >= 0) & (py >= 0) & (px <= w - 1) & (py <= h - 1)
    return aligned, valid


class CamFlowAligner:
    """Frozen CamFlow model + the bottom-center ROI affine pipeline."""

    def __init__(
        self,
        repo: Path | None = None,
        checkpoint: Path | None = None,
        basis: Path | None = None,
        side_margin: float | None = None,
        bottom_fraction: float | None = None,
        threads: int = 4,
        device: str | torch.device = "cpu",
    ):
        self.repo = Path(repo) if repo is not None else config.CAMFLOW_REPO
        self.checkpoint = Path(checkpoint) if checkpoint is not None else config.CAMFLOW_CKPT
        self.basis = Path(basis) if basis is not None else config.CAMFLOW_BASIS
        self.side_margin = (
            config.RunConfig().camflow_side_margin if side_margin is None else side_margin
        )
        self.bottom_fraction = (
            config.RunConfig().camflow_bottom_fraction if bottom_fraction is None else bottom_fraction
        )
        self.threads = threads
        self.device = torch.device(device)
        self._model = None
        self._config = None
        self._dataset_type = None

    # ------------------------------------------------------------------ model

    def _load(self):
        """Lazy one-time load of the frozen CamFlow network."""
        if self._model is not None:
            return
        for path, label in ((self.repo / "blind_inference.py", "repo"),
                            (self.checkpoint, "checkpoint"), (self.basis, "basis")):
            if not path.is_file():
                raise FileNotFoundError(f"Missing CamFlow {label}: {path}")
        if self.device.type == "cpu":
            torch.set_num_threads(self.threads)
        else:
            torch.set_num_threads(1)
        source = str(self.repo.resolve())
        if source not in sys.path:
            sys.path.insert(0, source)
        from blind_inference import InferenceConfig  # CamFlow repo import
        from dataset.data_loader import BlindInference
        from model.net import fetch_net

        net_config = InferenceConfig()
        net_config.cuda = self.device.type == "cuda"
        basis = torch.load(self.basis, map_location="cpu", weights_only=True)
        with tempfile.TemporaryDirectory(prefix="camflow-basis-") as work:
            # The upstream constructor loads this file internally without a
            # device override, so it must live at a fixed filename.
            torch.save(basis, Path(work) / "basis_24.pt")
            net_config.basis_dir = work + "/"
            model = fetch_net(net_config).eval()
        checkpoint = torch.load(self.checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(checkpoint["state_dict"], strict=True)
        for param in model.parameters():
            param.requires_grad_(False)
        model = model.to(self.device)
        self._basis = model.basis.to(self.device)
        self._model, self._config, self._dataset_type = model, net_config, BlindInference

    @property
    def frozen(self) -> bool:
        return True

    # ------------------------------------------------------------------ flow

    @torch.inference_mode()
    def compute_flow(self, previous_gray: np.ndarray, current_gray: np.ndarray, roi):
        """Raw backward flow and mask on an arbitrary crop (exposed for the
        smoke test's comparison against the reference bundle)."""
        self._load()
        left, top, right, bottom = roi
        if (previous_gray.ndim != 2 or previous_gray.shape != current_gray.shape
                or previous_gray.dtype != np.uint8 or current_gray.dtype != np.uint8):
            raise ValueError("Expected two equal-size uint8 grayscale images")
        net_config = self._config
        net_config.imgs = [
            cv2.cvtColor(image[top:bottom, left:right], cv2.COLOR_GRAY2RGB)
            for image in (previous_gray, current_gray)
        ]
        from torch.utils.data import default_collate

        data = default_collate([self._dataset_type(net_config)[0]])
        if self.device.type == "cuda":
            data = {
                k: v.to(self.device, non_blocking=True) if isinstance(v, torch.Tensor) else v
                for k, v in data.items()
            }
        output = self._model(data)
        flow = output["flow_b"][0].detach().cpu().numpy()
        mask = output["mask_b"][0, 0].detach().cpu().numpy()
        if bottom - top > right - left:
            # BlindInference rotates portrait crops clockwise before predicting.
            rotated = np.rot90(flow)
            flow = np.stack((rotated[..., 1], -rotated[..., 0]), axis=-1)
            mask = np.rot90(mask)
        return flow, mask

    # ------------------------------------------------------------------ align

    def align_pair(
        self,
        previous_gray: np.ndarray,
        current_gray: np.ndarray,
        *,
        compute_qc_mae: bool = True,
        content_rect: tuple[int, int, int, int] | None = None,
    ) -> AlignResult:
        """Warp the whole previous frame into current-frame coordinates.

        Motion is estimated on the real content rectangle only: on the fixed
        1920x1216 canvas a small source has large black bars, and fitting the
        affine on those constant regions biases the result toward identity.
        The fitted crop affine is mapped back to full-canvas coordinates.
        """
        self._load()
        if (previous_gray.ndim != 2 or previous_gray.shape != current_gray.shape
                or previous_gray.dtype != np.uint8 or current_gray.dtype != np.uint8):
            raise ValueError("Expected two equal-size uint8 grayscale images")
        x0, y0, x1, y1 = content_rect if content_rect is not None else content_bounds(previous_gray)
        prev_c = previous_gray[y0:y1, x0:x1]
        curr_c = current_gray[y0:y1, x0:x1]
        roi_local = roi_bounds(prev_c.shape, self.side_margin, self.bottom_fraction)
        flow, mask = self.compute_flow(prev_c, curr_c, roi_local)
        if mask.shape != (roi_local[3] - roi_local[1], roi_local[2] - roi_local[0]) \
                or not np.isfinite(mask).all():
            raise ValueError("Invalid crop mask")
        affine_local, qc = fit_crop_backward(flow, roi_local)
        affine = embed_affine(affine_local, (x0, y0))
        if compute_qc_mae:
            aligned, valid = warp_previous(previous_gray, affine, content_rect=(x0, y0, x1, y1))
            qc["mask_positive_fraction"] = float(np.mean(mask > 0))
            qc["valid_fraction"] = float(valid.mean())
            qc["content_rect"] = [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]
            before = cv2.absdiff(previous_gray, current_gray)
            after = cv2.absdiff(aligned, current_gray)
            crop_window = np.zeros(current_gray.shape, dtype=bool)
            left, top, right, bottom = roi_local
            crop_window[top + y0:bottom + y0, left + x0:right + x0] = True
            for name, region in (("roi", crop_window), ("outside_roi", ~crop_window)):
                shared = valid & region
                for stage, error in (("before", before), ("after", after)):
                    qc[f"{name}_mae_{stage}"] = float(error[shared].mean()) if shared.any() else None
        else:
            aligned = np.empty((0, 0), dtype=np.uint8)
            valid = np.empty((0, 0), dtype=bool)
            qc["mask_positive_fraction"] = float(np.mean(mask > 0))
            qc["content_rect"] = [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]
        return AlignResult(aligned=aligned, valid=valid, affine=affine, roi=roi_local,
                           qc=qc)

    @torch.inference_mode()
    def align_prepared_batch(self, prepared: list[tuple]) -> list[tuple[np.ndarray, dict]]:
        """Fast batched GPU backward-flow alignment from ``prepare_roi_patch`` items."""
        self._load()
        if not prepared:
            return []
        img1 = torch.from_numpy(np.stack([item[0] for item in prepared])).unsqueeze(1).to(
            self.device, non_blocking=True
        )
        img2 = torch.from_numpy(np.stack([item[1] for item in prepared])).unsqueeze(1).to(
            self.device, non_blocking=True
        )
        fea1 = self._model.fea_extra(img1)
        fea2 = self._model.fea_extra(img2)
        weight_b = self._model.h_net(torch.cat([fea2, fea1], dim=1))
        flow_b = (self._basis * weight_b).sum(1).reshape(len(prepared), 2, 320, 576)
        grid_land = (
            torch.nn.functional.interpolate(
                flow_b, size=(40, 64), mode="bilinear", align_corners=True
            )
            .permute(0, 2, 3, 1)
            .cpu()
            .numpy()
        )
        results: list[tuple[np.ndarray, dict]] = []
        for i, (_, _, (x0, y0, x1, y1), roi_local, (h_eff, w_eff), portrait) in enumerate(prepared):
            gh = min(40, h_eff if not portrait else w_eff)
            gw = min(64, w_eff if not portrait else h_eff)
            if portrait or gh != 40 or gw != 64:
                th, tw = (gw, gh) if portrait else (gh, gw)
                grid_p = (
                    torch.nn.functional.interpolate(
                        flow_b[i : i + 1], size=(th, tw), mode="bilinear", align_corners=True
                    )[0]
                    .permute(1, 2, 0)
                    .cpu()
                    .numpy()
                )
                grid_p[..., 0] *= w_eff / 576.0
                grid_p[..., 1] *= h_eff / 320.0
                if portrait:
                    rot = np.rot90(grid_p)
                    grid = np.stack((rot[..., 1], -rot[..., 0]), axis=-1)
                else:
                    grid = grid_p
            else:
                grid = grid_land[i].copy()
                grid[..., 0] *= w_eff / 576.0
                grid[..., 1] *= h_eff / 320.0
            affine_local, qc = fit_crop_backward_grid(grid, roi_local)
            affine = embed_affine(affine_local, (x0, y0))
            qc["content_rect"] = [int(x0), int(y0), int(x1 - x0), int(y1 - y0)]
            results.append((affine, qc))
        return results

    def align_batch(
        self, previous_stack: np.ndarray, current_stack: np.ndarray
    ) -> list[AlignResult]:
        """Align a stack of equal-size uint8 pairs [B, H, W]."""
        if previous_stack.shape != current_stack.shape or previous_stack.ndim != 3:
            raise ValueError("Expected two equal-shape uint8 stacks")
        return [
            self.align_pair(previous_stack[i], current_stack[i])
            for i in range(len(previous_stack))
        ]


class WarpCache:
    """Deterministic affine cache keyed by (dataset, sequence, prev, curr, h, w).

    CamFlow is frozen, so an affine computed once for a pair is reused for the
    whole run.  Persisted as one JSON line per key so the W32 and W48 trainers
    can share alignment work and resume reuses previous measurements.
    """

    def __init__(self, path: Path | None = None, *, read_only: bool = False):
        self.path = Path(path) if path is not None else None
        self.read_only = read_only
        self.memory: dict[str, np.ndarray] = {}
        if self.path is not None and self.path.is_file():
            with self.path.open() as stream:
                for line in stream:
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    affine = np.asarray(row["affine"], dtype=np.float64)
                    if affine.shape == (2, 3) and np.isfinite(affine).all():
                        self.memory[row["key"]] = affine

    @staticmethod
    def key(dataset: str, sequence: str, prev: str, curr: str, height: int, width: int) -> str:
        return f"{dataset}/{sequence}/{prev}->{curr}@{width}x{height}"

    def get(self, key: str) -> np.ndarray | None:
        return self.memory.get(key)

    def put(self, key: str, affine: np.ndarray, qc: dict | None = None) -> None:
        arr = np.asarray(affine, dtype=np.float64)
        if arr.shape != (2, 3) or not np.isfinite(arr).all():
            raise ValueError(f"Invalid affine for {key}: shape={arr.shape}")
        self.memory[key] = arr
        if self.path is not None and not self.read_only:
            row = {"key": key, "affine": arr.tolist(), "qc": qc or {}}
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with self.path.open("a") as stream:
                fcntl.flock(stream.fileno(), fcntl.LOCK_EX)
                try:
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                finally:
                    fcntl.flock(stream.fileno(), fcntl.LOCK_UN)
