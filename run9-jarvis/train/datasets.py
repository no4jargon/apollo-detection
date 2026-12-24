"""Run 9 datasets and samplers (Apollo Detection Project).

- ``FrameSource`` reads the corrected ``trainable/`` tree (images, box JSONs).
- ``W32PairDataset`` draws an epoch of ``epoch_pairs`` full-frame aligned
  pairs with stride-8 two-class heatmap targets and content masks.
- ``W48CropDataset`` draws an epoch of ``epoch_crops`` paired 512x512 crops
  with the 50% object-centered / 25% W32-proposal / 25% random mixture;
  proposal slots fall back to random crops until the pool exists.
- ``MicrobatchSampler`` maps DDP rank + accumulation microbatches to a
  deterministic global batch index, so a resume at step k replays exactly
  the same batches as an uninterrupted run (no RNG state is carried).

Every ``__getitem__`` is a pure function of the index and the seed: all
per-item randomness comes from ``random.Random(seed * K + idx)`` so DataLoader
workers never affect reproducibility.
"""

from __future__ import annotations

import json
import random
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset, Sampler

from . import config
from .camflow_align import CamFlowAligner, WarpCache, warp_previous
from .targets import (
    border_mask,
    combined_content_mask,
    detection_targets,
    exact_content_rect,
    rect_mask,
    two_class_heatmap_targets,
)

MIX = 0x9E3779B9  # splitmix-style per-item seed mixing constant


def pair_key(pair: dict) -> str:
    return f"{pair['dataset']}/{pair['sequence']}/{pair['prev']}->{pair['curr']}"


def load_box_counts(manifest_jsonl: Path) -> dict[tuple[str, str, str], int]:
    """Map (dataset, sequence, frame) -> box count from train.jsonl."""
    counts: dict[tuple[str, str, str], int] = {}
    with manifest_jsonl.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            counts[(row["dataset"], row["sequence"], row["frame"])] = int(row["boxes"])
    return counts


def load_original_sizes(manifest_jsonl: Path) -> dict[tuple[str, str, str], tuple[int, int]]:
    """Map (dataset, sequence, frame) -> (original_width, original_height)."""
    sizes: dict[tuple[str, str, str], tuple[int, int]] = {}
    with manifest_jsonl.open() as stream:
        for line in stream:
            if not line.strip():
                continue
            row = json.loads(line)
            osize = row.get("original_size")
            if osize and len(osize) == 2:
                sizes[(row["dataset"], row["sequence"], row["frame"])] = (int(osize[0]), int(osize[1]))
    return sizes


# ------------------------------------------------------------------------- frame I/O


class FrameSource:
    """Reads corrected images and box JSONs from the trainable tree."""

    def __init__(self, trainable_root: Path | str, manifest_jsonl: Path | str | None = None):
        self.root = Path(trainable_root)
        self._paths: dict[tuple, Path] = {}
        manifest = Path(manifest_jsonl) if manifest_jsonl is not None else config.DATA_MANIFEST
        if not manifest.is_file():
            fallback = self.root.parent / "data" / "train.jsonl"
            if fallback.is_file():
                manifest = fallback
        self._original_sizes = load_original_sizes(manifest) if manifest.is_file() else {}

    def content_rect(
        self, dataset: str, sequence: str, stem: str, shape: tuple[int, int]
    ) -> tuple[int, int, int, int] | None:
        osize = self._original_sizes.get((dataset, sequence, stem))
        if osize is None:
            return None
        return exact_content_rect(osize, shape)

    def image_path(self, dataset: str, sequence: str, stem: str) -> Path:
        key = ("image", dataset, sequence, stem)
        if key not in self._paths:
            folder = self.root / "images" / dataset / sequence
            matches = sorted(folder.glob(stem + ".*"))
            if len(matches) != 1:
                raise FileNotFoundError(f"Expected exactly one image for {stem!r} in {folder}")
            self._paths[key] = matches[0]
        return self._paths[key]

    def box_path(self, dataset: str, sequence: str, stem: str) -> Path:
        return self.root / "bounding_box_classes" / dataset / sequence / f"{stem}.json"

    def read_gray(self, dataset: str, sequence: str, stem: str) -> np.ndarray:
        import cv2

        path = self.image_path(dataset, sequence, stem)
        image = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
        if image is None:
            raise ValueError(f"Could not decode image {path}")
        return image

    def read_boxes(self, dataset: str, sequence: str, stem: str) -> list[dict]:
        from .targets import load_box_json

        return load_box_json(self.box_path(dataset, sequence, stem))


class InMemorySource(FrameSource):
    """Synthetic frames + boxes for self-tests (no files on disk)."""

    def __init__(
        self,
        frames: dict[tuple[str, str, str], np.ndarray],
        boxes: dict[tuple[str, str, str], list[dict]] | None = None,
    ):
        self.root = Path("memory:")
        self._paths = {}
        self._original_sizes = {}
        self.frames = frames
        self.boxes = boxes or {}

    def read_gray(self, dataset: str, sequence: str, stem: str) -> np.ndarray:
        return self.frames[(dataset, sequence, stem)].copy()

    def read_boxes(self, dataset: str, sequence: str, stem: str) -> list[dict]:
        return [dict(b) for b in self.boxes.get((dataset, sequence, stem), [])]


# ------------------------------------------------------------------------- W32 pairs


class W32PairDataset(Dataset):
    """Epoch of full-frame aligned pairs for the W32 proposal model."""

    def __init__(
        self,
        pairs: list[dict],
        source: FrameSource,
        aligner: CamFlowAligner | None = None,
        warp_cache: WarpCache | None = None,
        epoch_pairs: int = 100_000,
        seed: int = 0,
        require_known_status: bool = True,
        diameter_scale: float = 3.0,
        pool_pointer: Path | str | None = None,
    ):
        if require_known_status:
            pairs = [
                p for p in pairs
                if p.get("prev_status", "annotated") != "unknown"
                and p.get("curr_status", "annotated") != "unknown"
            ]
        if not pairs:
            raise ValueError("W32PairDataset requires at least one eligible pair")
        self.pairs = pairs
        self.source = source
        self.aligner = aligner
        self.warp_cache = warp_cache
        self.epoch_pairs = epoch_pairs
        self.seed = seed
        self.diameter_scale = diameter_scale
        self._cycle_orders: dict[int, list[int]] = {}

    def _order_for_cycle(self, cycle: int) -> list[int]:
        order = self._cycle_orders.get(cycle)
        if order is None:
            order = list(range(len(self.pairs)))
            random.Random(self.seed + cycle * MIX).shuffle(order)
            if len(self._cycle_orders) >= 2:
                self._cycle_orders.clear()
            self._cycle_orders[cycle] = order
        return order

    def __len__(self) -> int:
        return self.epoch_pairs

    def __getitem__(self, idx: int) -> dict:
        n = len(self.pairs)
        cycle = idx // n
        offset = idx % n
        pair = self.pairs[self._order_for_cycle(cycle)[offset]]
        prev = self.source.read_gray(pair["dataset"], pair["sequence"], pair["prev"])
        curr = self.source.read_gray(pair["dataset"], pair["sequence"], pair["curr"])
        if prev.shape != curr.shape:
            raise ValueError(f"Pair frames differ in size: {pair_key(pair)}")
        prev_rect = self.source.content_rect(pair["dataset"], pair["sequence"], pair["prev"], prev.shape)
        curr_rect = self.source.content_rect(pair["dataset"], pair["sequence"], pair["curr"], curr.shape)
        if pair.get("identity") or pair["prev"] == pair["curr"]:
            aligned, valid = prev, np.ones(prev.shape, dtype=bool)
        else:
            key = WarpCache.key(pair["dataset"], pair["sequence"], pair["prev"],
                                pair["curr"], *prev.shape)
            affine = self.warp_cache.get(key) if self.warp_cache is not None else None
            if affine is not None:
                aligned, valid = warp_previous(prev, affine, content_rect=prev_rect)
            else:
                if self.aligner is None:
                    raise RuntimeError(f"Pair {key} needs alignment but no aligner was provided")
                result = self.aligner.align_pair(prev, curr, content_rect=prev_rect)
                aligned, valid = result.aligned, result.valid
                if self.warp_cache is not None:
                    self.warp_cache.put(key, result.affine, result.qc)
        boxes = self.source.read_boxes(pair["dataset"], pair["sequence"], pair["curr"])
        target = two_class_heatmap_targets(
            [boxes], curr.shape, stride=config.STRIDE, diameter_scale=self.diameter_scale
        )[0]
        content = combined_content_mask(
            aligned, curr, valid, stride=config.STRIDE, content_rect=curr_rect
        ).numpy()[0]
        # A confirmed empty from a two-class source is a true negative for both
        # channels.  Empties from non-bird-only sources (M2c ``limited_negative``)
        # only supervise the non-bird channel; the bird channel is unknown.
        if pair.get("curr_status") == "limited_negative":
            mask = np.stack([np.zeros_like(content), content])
        else:
            mask = np.stack([content, content])
        return {
            "pair": pair_key(pair),
            "images": np.stack([aligned, curr]).astype(np.uint8),
            "target": target.numpy(),  # [2, H8, W8] float32
            "mask": mask,  # [2, H8, W8] float32, per-class supervision
            "meta": {"shape": list(curr.shape), "has_boxes": len(boxes),
                     "synthetic": bool(pair.get("synthetic"))},
        }


def w32_collate(batch: list[dict]) -> dict:
    max_h = max(item["images"].shape[1] for item in batch)
    max_w = max(item["images"].shape[2] for item in batch)
    size = len(batch)
    images = np.zeros((size, 2, max_h, max_w), dtype=np.uint8)
    targets = np.zeros((size, 2, (max_h + 7) // 8, (max_w + 7) // 8), dtype=np.float32)
    masks = np.zeros((size, 2, (max_h + 7) // 8, (max_w + 7) // 8), dtype=np.float32)
    meta = []
    for i, item in enumerate(batch):
        h, w = item["images"].shape[1:]
        images[i, :, :h, :w] = item["images"]
        t_h, t_w = item["target"].shape[-2:]
        targets[i, :, :t_h, :t_w] = item["target"]
        masks[i, :, :t_h, :t_w] = item["mask"]
        meta.append(item["meta"])
    return {
        "images": torch.from_numpy(images),
        "target": torch.from_numpy(targets),
        "mask": torch.from_numpy(masks),
        "meta": meta,
    }


# ------------------------------------------------------------------------- W48 crops


def clamp_window(cx: float, cy: float, crop: int, height: int, width: int) -> tuple[int, int]:
    """Top-left of a crop-sized window centered near (cx, cy), shifted fully
    inside the image; images smaller than the crop anchor at the origin."""
    left = 0 if width <= crop else int(np.clip(cx - crop / 2, 0, width - crop))
    top = 0 if height <= crop else int(np.clip(cy - crop / 2, 0, height - crop))
    return left, top


def crop_pair(aligned: np.ndarray, current: np.ndarray, left: int, top: int, crop: int):
    """Extract the same window from both frames, zero-padding to crop x crop.
    Returns (uint8 [2, crop, crop], content bool [crop, crop])."""
    height, width = current.shape
    x0, y0 = left, top
    x1, y1 = min(width, left + crop), min(height, top + crop)
    out = np.zeros((2, crop, crop), dtype=np.uint8)
    out[0, : y1 - y0, : x1 - x0] = aligned[y0:y1, x0:x1]
    out[1, : y1 - y0, : x1 - x0] = current[y0:y1, x0:x1]
    content = np.zeros((crop, crop), dtype=bool)
    content[: y1 - y0, : x1 - x0] = True
    return out, content


def pair_from_key(key: str) -> dict:
    dataset, rest = key.split("/", 1)
    sequence, span = rest.split("/", 1)
    prev, curr = span.split("->", 1)
    return {"dataset": dataset, "sequence": sequence, "prev": prev, "curr": curr,
            "identity": False, "synthetic": False}


def load_proposal_pool_file(path: Path) -> dict[str, list[dict]]:
    """Read a W32 proposal pool JSONL file into ``{pair_key: proposals}``."""
    pool: dict[str, list[dict]] = {}
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        pool[row["key"]] = row["proposals"]
    return pool


class W48CropDataset(Dataset):
    """Epoch of paired 512x512 crops for the W48 detector.

    Per microbatch of 8 crops: 4 object-centered jittered (<= jitter px),
    2 W32 proposals (false positives included), 2 random crops from fully
    annotated frames.  Proposal slots use random crops until the pool is
    populated.  ``__getitem__`` is pure in the index."""

    MICRO_OBJECTS = 4
    MICRO_PROPOSALS = 2
    MICRO_RANDOM = 2
    MICRO = MICRO_OBJECTS + MICRO_PROPOSALS + MICRO_RANDOM

    def __init__(
        self,
        pairs: list[dict],
        source: FrameSource,
        aligner: CamFlowAligner | None = None,
        warp_cache: WarpCache | None = None,
        proposal_pool: dict[str, list[dict]] | None = None,
        box_counts: dict[tuple[str, str, str], int] | None = None,
        epoch_crops: int = 100_000,
        seed: int = 0,
        crop: int = config.CROP,
        jitter: int = 128,
        require_known_status: bool = True,
        diameter_scale: float = 3.0,
        pool_pointer: Path | str | None = None,
    ):
        if require_known_status:
            pairs = [
                p for p in pairs
                if p.get("prev_status", "annotated") != "unknown"
                and p.get("curr_status", "annotated") != "unknown"
            ]
        if not pairs:
            raise ValueError("W48CropDataset requires at least one eligible pair")
        if crop % 32:
            raise ValueError("crop must be a multiple of 32")
        self.pairs = pairs
        # Random crops may come from fully annotated frames, including explicit
        # two-class empties; limited negatives are excluded (bird unknown).
        self.annotated = [
            p for p in pairs
            if p.get("curr_status", "annotated") in ("annotated", "confirmed_empty")
        ] or pairs
        self.source = source
        self.aligner = aligner
        self.warp_cache = warp_cache
        self.proposal_pool = proposal_pool or {}
        self._proposal_keys: list[str] = sorted(self.proposal_pool)
        self._pool_pointer: Path | None = Path(pool_pointer) if pool_pointer is not None else None
        self._pool_mtime_ns = 0
        self._pool_poll = 0
        self.box_counts = box_counts or {}
        self.epoch_crops = epoch_crops
        self.seed = seed
        self.crop = crop
        self.jitter = jitter
        self.diameter_scale = diameter_scale
        if self.box_counts:
            self.foreground = [
                p for p in self.annotated
                if self.box_counts.get((p["dataset"], p["sequence"], p["curr"]), 0) > 0
            ]
        else:
            self.foreground = list(self.annotated)

    def set_proposal_pool(self, proposal_pool: dict[str, list[dict]] | None) -> None:
        self.proposal_pool = proposal_pool or {}
        self._proposal_keys = sorted(self.proposal_pool)

    def _maybe_reload_pool(self) -> None:
        if self._pool_pointer is None:
            return
        self._pool_poll += 1
        if self._pool_poll != 1 and self._pool_poll % 32 != 0:
            return
        try:
            stat = self._pool_pointer.stat()
            if stat.st_mtime_ns == self._pool_mtime_ns:
                return
            name = self._pool_pointer.read_text().strip()
            if not name:
                return
            target = Path(name) if Path(name).is_absolute() else self._pool_pointer.parent / name
            pool = load_proposal_pool_file(target)
        except (OSError, json.JSONDecodeError):
            return
        self.set_proposal_pool(pool)
        self._pool_mtime_ns = stat.st_mtime_ns

    def __len__(self) -> int:
        return self.epoch_crops

    def _aligned_pair(self, pair: dict):
        prev = self.source.read_gray(pair["dataset"], pair["sequence"], pair["prev"])
        curr = self.source.read_gray(pair["dataset"], pair["sequence"], pair["curr"])
        if prev.shape != curr.shape:
            raise ValueError(f"Pair frames differ in size: {pair_key(pair)}")
        prev_rect = self.source.content_rect(pair["dataset"], pair["sequence"], pair["prev"], prev.shape)
        if pair.get("identity") or pair["prev"] == pair["curr"]:
            return prev, curr, np.ones(prev.shape, dtype=bool)
        key = WarpCache.key(pair["dataset"], pair["sequence"], pair["prev"],
                            pair["curr"], *prev.shape)
        affine = self.warp_cache.get(key) if self.warp_cache is not None else None
        if affine is not None:
            aligned, valid = warp_previous(prev, affine, content_rect=prev_rect)
        else:
            if self.aligner is None:
                raise RuntimeError(f"Pair {key} needs alignment but no aligner was provided")
            result = self.aligner.align_pair(prev, curr, content_rect=prev_rect)
            aligned, valid = result.aligned, result.valid
            if self.warp_cache is not None:
                self.warp_cache.put(key, result.affine, result.qc)
        return aligned, curr, valid

    def __getitem__(self, idx: int) -> dict:
        self._maybe_reload_pool()
        if self.epoch_crops % self.MICRO:
            raise ValueError("epoch_crops must be a multiple of 8 (the microbatch pattern)")
        rng = random.Random(self.seed * MIX + idx)
        cat = idx % self.MICRO
        if cat < self.MICRO_OBJECTS:
            pair = rng.choice(self.foreground or self.annotated)
            boxes = self.source.read_boxes(pair["dataset"], pair["sequence"], pair["curr"])
            aligned, curr, warp_valid = self._aligned_pair(pair)
            height, width = curr.shape
            if boxes:
                box = rng.choice(boxes)
                cx = box["bbox"][0] * width + rng.uniform(-self.jitter, self.jitter)
                cy = box["bbox"][1] * height + rng.uniform(-self.jitter, self.jitter)
                left, top = clamp_window(cx, cy, self.crop, height, width)
                kind = "object"
            else:
                left, top = clamp_window(rng.uniform(0, width), rng.uniform(0, height),
                                         self.crop, height, width)
                kind = "random_fallback"
        elif cat < self.MICRO_OBJECTS + self.MICRO_PROPOSALS and self._proposal_keys:
            key = rng.choice(self._proposal_keys)
            proposal = rng.choice(self.proposal_pool[key])
            pair = dict(proposal.get("pair") or pair_from_key(key))
            aligned, curr, warp_valid = self._aligned_pair(pair)
            height, width = curr.shape
            x0, y0 = float(proposal["crop"][0]), float(proposal["crop"][1])
            left, top = clamp_window(x0 + self.crop / 2, y0 + self.crop / 2,
                                     self.crop, height, width)
            kind = "proposal"
        else:
            pair = rng.choice(self.annotated)
            aligned, curr, warp_valid = self._aligned_pair(pair)
            height, width = curr.shape
            left = 0 if width <= self.crop else rng.randint(0, width - self.crop)
            top = 0 if height <= self.crop else rng.randint(0, height - self.crop)
            kind = "random"
        images, content = crop_pair(aligned, curr, left, top, self.crop)
        curr_rect = self.source.content_rect(pair["dataset"], pair["sequence"], pair["curr"], curr.shape)
        base_valid = rect_mask(curr.shape, curr_rect) if curr_rect is not None else (
            border_mask(aligned) & border_mask(curr)
        )
        valid_full = base_valid & warp_valid
        crop_h = min(curr.shape[0] - top, self.crop)
        crop_w = min(curr.shape[1] - left, self.crop)
        content[:crop_h, :crop_w] &= valid_full[top : top + crop_h, left : left + crop_w]
        boxes = self.source.read_boxes(pair["dataset"], pair["sequence"], pair["curr"])
        boxes_in_crop = []
        for box in boxes:
            height, width = curr.shape
            cx = box["bbox"][0] * width - left
            cy = box["bbox"][1] * height - top
            boxes_in_crop.append({
                "class": box["class"],
                "bbox": [cx, cy, box["bbox"][2] * width, box["bbox"][3] * height],
            })
        targets = detection_targets(
            boxes_in_crop, crop=self.crop, stride=config.STRIDE,
            diameter_scale=self.diameter_scale, content=content,
        )
        return {
            "pair": pair_key(pair),
            "images": images,  # [2, crop, crop] uint8
            "targets": {k: v.numpy() for k, v in targets.items()},
            "meta": {"kind": kind, "window": [left, top], "has_boxes": len(boxes),
                     "synthetic": bool(pair.get("synthetic"))},
        }


def w48_collate(batch: list[dict]) -> dict:
    images = np.stack([item["images"] for item in batch])
    targets = {
        key: torch.from_numpy(np.stack([item["targets"][key] for item in batch]))
        for key in batch[0]["targets"]
    }
    return {
        "images": torch.from_numpy(images),
        "targets": targets,
        "meta": [item["meta"] for item in batch],
    }


# ------------------------------------------------------------------------- sampler


class MicrobatchSampler(Sampler):
    """Deterministic rank-local microbatch order.

    Batch index ``b = step * (world * accum) + rank * accum + microbatch``;
    dataset item ``idx`` belongs to batch ``idx // B``.  Resuming at ``start``
    replays exactly the same batches as an uninterrupted run."""

    def __init__(self, total_steps: int, world: int, rank: int, accum: int,
                 batch_size: int, start: int = 0):
        if total_steps < 0 or world < 1 or rank < 0 or rank >= world or accum < 1 \
                or batch_size < 1:
            raise ValueError("Invalid MicrobatchSampler arguments")
        self.total_steps = total_steps
        self.world = world
        self.rank = rank
        self.accum = accum
        self.batch_size = batch_size
        self.start = start

    def __iter__(self):
        for step in range(self.start, self.total_steps):
            base = step * (self.world * self.accum) + self.rank * self.accum
            for microbatch in range(self.accum):
                batch = base + microbatch
                for offset in range(self.batch_size):
                    yield batch * self.batch_size + offset

    def __len__(self) -> int:
        return (self.total_steps - self.start) * self.accum * self.batch_size


def _worker_init(worker_id: int) -> None:
    import signal

    import cv2

    signal.signal(signal.SIGTERM, signal.SIG_IGN)
    cv2.setNumThreads(1)
    torch.set_num_threads(1)


def loader_for(dataset: Dataset, batch_size: int, sampler: Sampler, workers: int = 0,
               collate_fn=None) -> DataLoader:
    return DataLoader(
        dataset, batch_size=batch_size, sampler=sampler, shuffle=False,
        num_workers=workers, pin_memory=torch.cuda.is_available(), drop_last=False,
        collate_fn=collate_fn,
        worker_init_fn=_worker_init if workers > 0 else None,
        persistent_workers=workers > 0,
    )
