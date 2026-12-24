"""Test the Apollo optical dataloader or view the exact inputs it produces."""

import argparse
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from hashlib import blake2b, sha256
import json
import logging
import math
from pathlib import Path, PurePosixPath
from random import Random
from tempfile import TemporaryDirectory

import numpy as np
from PIL import Image, ImageDraw, ImageFont, ImageOps
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler

from utils.dataset_layout import DatasetLayout, FRAME_NAME, IMAGE_EXTENSIONS, label_path
from utils.moving_crops import moving_crop_clip, moving_crop_frames
from utils.temporal_feedback import GRAY3_HEATMAP, GRAYSCALE, HEATMAP_WEIGHTS, heatmap_history_weights
from utils.temporal_feedback import input_mode as validate_input_mode


LOGGER = logging.getLogger("apollo.dataloader")
DEFAULT_DATA_ROOT = Path("data031226")
TEMPORAL_CAPTION_HEIGHT = 70
NATIVE_CROP_POLICY = "cover_if_undersized"


def read_split(data_root, list_path, *, split=None, metadata_root=None):
    return _read_split(DatasetLayout(data_root, metadata_root), Path(list_path), split)


def _read_split(layout, list_path, split):
    split = split or list_path.stem
    paths = []
    seen = set()
    for line in list_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        relative = layout.resolve_image(line, split=split)
        if relative.with_suffix("") in seen:
            raise ValueError(f"Duplicate frame in {list_path}: {line}")
        if not (layout.root / relative).is_file():
            raise FileNotFoundError(f"Missing image in {list_path}: {layout.root / relative}")
        seen.add(relative.with_suffix(""))
        paths.append(relative.as_posix())
    if not paths:
        raise ValueError(f"The split list is empty: {list_path}")
    LOGGER.info("Found %d images in split list %s", len(paths), list_path)
    return paths


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


def _canonical_frames(directory):
    return (
        path for path in directory.glob("frame*.*")
        if path.suffix.lower() in IMAGE_EXTENSIONS and FRAME_NAME.fullmatch(path.stem) and path.is_file()
    )


def _singleton_sequences(layout, paths):
    listed = Counter(Path(path).parent for path in paths)
    held_out = {
        original.parent for original, published in layout.published.items() if published.parts[0] == "test"
    } if layout.manifest_path.is_file() else set()
    singletons = set()
    for sequence, count in listed.items():
        if count != 1:
            continue
        source_sequence = Path(*sequence.parts[-3:])
        if source_sequence in held_out:
            continue
        test_sequence = layout.root / "test" / source_sequence
        if layout.partitioned and next(_canonical_frames(test_sequence), None) is not None:
            continue
        frames = _canonical_frames(layout.root / sequence)
        if next(frames, None) is not None and next(frames, None) is None:
            singletons.add(sequence)
    return singletons


def previous_frames(paths, *, original_by_path=None):
    """Find each frame's immediate predecessor among the supplied sequence paths."""
    indexed = {}
    ambiguous = set()
    for path in paths:
        frame = Path(path)
        original = original_by_path.get(PurePosixPath(path), frame) if original_by_path else frame
        match = FRAME_NAME.fullmatch(original.stem)
        if match is None or frame.suffix.lower() not in IMAGE_EXTENSIONS or frame.parent.name == "variants":
            continue
        key = frame.parent, int(match[1])
        if key in indexed and Path(indexed[key]) != frame:
            ambiguous.add(key)
        indexed[key] = path
    for key in ambiguous:
        del indexed[key]
    return {
        path: indexed[parent, number - 1]
        for (parent, number), path in indexed.items()
        if (parent, number - 1) in indexed
    }


@dataclass(frozen=True)
class Geometry:
    original_size: tuple[int, int]
    input_size: tuple[int, int]
    scale: tuple[float, float]
    offset: tuple[float, float]
    content_bounds: tuple[int, int, int, int]

    def to_input(self, boxes):
        """Map source XYXY pixels to the coordinates in the input tensor."""
        return boxes * boxes.new_tensor(self.scale * 2) + boxes.new_tensor(self.offset * 2)

    def to_original(self, boxes, clip=True):
        """Map input XYXY pixels back to the source image."""
        boxes = (boxes - boxes.new_tensor(self.offset * 2)) / boxes.new_tensor(self.scale * 2)
        if clip:
            height, width = self.original_size
            boxes[..., 0::2].clamp_(0, width)
            boxes[..., 1::2].clamp_(0, height)
        return boxes


@dataclass(frozen=True)
class NativeCrop:
    geometry: Geometry
    window: tuple[float, float, float, float]

    def image(self, source, mode):
        height, width = self.geometry.input_size
        if self.geometry.scale[0] == 1 and source.size != (width, height):
            source = source.crop(self.window)
        if source.mode != mode:
            source = source.convert(mode)
        if self.geometry.scale[0] > 1:
            source = source.resize((width, height), Image.Resampling.BILINEAR, box=self.window)
        return source


def _as_image(image):
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.ascontiguousarray(image))
    return image


def _rgb_image(image):
    return _as_image(image).convert("RGB")


@lru_cache(maxsize=16)
def _alignment_window(width, height):
    import cv2

    return cv2.createHanningWindow((width, height), cv2.CV_32F)


def _aligned_difference(current, previous):
    """Estimate a global translation and subtract only where both frames overlap."""
    import cv2

    width, height = current.size
    difference = np.zeros((height, width), dtype=np.float32)
    if min(width, height) < 8:
        return difference

    gray = np.asarray(current.convert("L"))
    earlier = np.asarray(previous.convert("L"))
    scale = min(1.0, 160 / max(width, height))
    # Even FFT sizes keep the correlation center on a pixel and avoid implicit padding.
    size = tuple(2 * cv2.getOptimalDFTSize(max(4, round(dim * scale / 2))) for dim in (width, height))
    small_width, small_height = size
    earlier_small = cv2.resize(earlier, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    gray_small = cv2.resize(gray, size, interpolation=cv2.INTER_AREA).astype(np.float32)
    if min(earlier_small.std(), gray_small.std()) < 2.0:
        return difference

    (dx, dy), response = cv2.phaseCorrelate(earlier_small, gray_small, _alignment_window(*size))
    if not (response >= 0.15 and abs(dx) < small_width / 4 and abs(dy) < small_height / 4):
        return difference
    dx, dy = dx * width / small_width, dy * height / small_height
    dx = 0.0 if abs(dx) < 0.5 else dx
    dy = 0.0 if abs(dy) < 0.5 else dy

    transform = np.array(((1, 0, dx), (0, 1, dy)), dtype=np.float32)
    aligned = cv2.warpAffine(earlier, transform, (width, height), flags=cv2.INTER_LINEAR)
    x0, x1 = max(0, math.ceil(dx)), min(width, math.floor(width + dx))
    y0, y1 = max(0, math.ceil(dy)), min(height, math.floor(height + dy))
    overlap = np.s_[y0:y1, x0:x1]
    difference[overlap] = np.subtract(gray[overlap], aligned[overlap], dtype=np.float32) / 255
    return difference


def _crop_difference(current, previous, translation):
    """Subtract native pixels in the overlap of crops with known integer alignment."""
    width, height = current.size
    dx, dy = translation
    x0, x1 = max(0, dx), min(width, width + dx)
    y0, y1 = max(0, dy), min(height, height + dy)
    difference = np.zeros((height, width), dtype=np.float32)
    if x0 < x1 and y0 < y1:
        current_gray = np.asarray(current.convert("L"))[y0:y1, x0:x1]
        previous_gray = np.asarray(previous.convert("L"))[y0 - dy:y1 - dy, x0 - dx:x1 - dx]
        overlap = difference[y0:y1, x0:x1]
        np.subtract(current_gray, previous_gray, out=overlap, dtype=np.float32)
        overlap /= 255
    return difference


def _resize_for_input(image, image_size):
    if len(image_size) != 2 or any(type(size) is not int or size < 1 for size in image_size):
        raise ValueError("image_size must be [height, width] in positive pixels")
    width, height = image.size
    out_h, out_w = image_size
    scale = min(out_h / height, out_w / width)
    resized_w = max(1, min(out_w, round(width * scale)))
    resized_h = max(1, min(out_h, round(height * scale)))
    left, top = (out_w - resized_w) // 2, (out_h - resized_h) // 2
    if image.size != (resized_w, resized_h):
        image = image.resize((resized_w, resized_h), Image.Resampling.BILINEAR)
    geometry = Geometry(
        (height, width), (out_h, out_w), (resized_w / width, resized_h / height), (left, top),
        (left, top, left + resized_w, top + resized_h),
    )
    return image, geometry


def _pad_input(image, geometry, fill):
    out_h, out_w = geometry.input_size
    if image.size == (out_w, out_h):
        return image
    canvas = Image.new(image.mode, (out_w, out_h), fill)
    canvas.paste(image, geometry.content_bounds[:2])
    return canvas


def _rgb_tensor(image):
    return torch.from_numpy(np.array(image)).permute(2, 0, 1).contiguous().float().div_(255)


def _grayscale_tensor(image):
    return torch.from_numpy(np.array(image)).float().div_(255)


def prepare_grayscale_frame(image, image_size):
    """Return one normalized, letterboxed grayscale plane and its geometry."""
    image, geometry = _resize_for_input(_as_image(image).convert("L"), image_size)
    image = _pad_input(image, geometry, 114)
    return _grayscale_tensor(image), geometry


def _read_grayscale(path):
    with Image.open(path) as image:
        return image.convert("L")


def prepare_temporal_path(path, previous_for, image_size, *, image=None, root=None,
                          history_count=len(HEATMAP_WEIGHTS)):
    """Read the optical frames needed to replay the requested heatmap history."""
    frames, prior_paths, geometry = _prepare_temporal_clip(
        path, previous_for, image_size, history_count + 3, history_count, image=image, root=root,
    )
    valid = torch.tensor([prior is not None for prior in prior_paths[-history_count:]], dtype=torch.bool)
    return frames, valid, geometry


def _prepare_temporal_clip(path, previous_for, image_size, length, history_count, *, image=None, root=None, crop=None):
    root = Path() if root is None else Path(root)
    image = _read_grayscale(root / path) if image is None else _as_image(image)

    def prepare_frame(frame):
        if crop is None:
            return prepare_grayscale_frame(frame, image_size)
        return _grayscale_tensor(crop.image(frame, "L")), crop.geometry

    current, geometry = prepare_frame(image)
    newest_first = [current]
    history = []
    path_count = max(length - 1, history_count)
    for offset in range(path_count):
        path = previous_for.get(path)
        if path is None:
            break
        try:
            with Image.open(root / path) as earlier:
                if earlier.size != image.size:
                    break
                if offset < length - 1:
                    plane, _ = prepare_frame(earlier.convert("L"))
                    newest_first.append(plane)
        except FileNotFoundError:
            break
        history.append(path)
    newest_first.extend([newest_first[-1]] * (length - len(newest_first)))
    frames = torch.stack(tuple(reversed(newest_first)))
    prior_paths = (None,) * (path_count - len(history)) + tuple(reversed(history))
    return frames, prior_paths, geometry


def prepare_input(image, image_size, *, input_channels=3, previous_image=None, previous_translation=None):
    """Return letterboxed grayscale or RGB, optionally with a signed motion plane for RGB."""
    if type(input_channels) is not int or input_channels not in (1, 3, 4):
        raise ValueError("input_channels must be 1 (grayscale), 3 (RGB), or 4 (RGB and aligned difference)")
    if input_channels == 1:
        grayscale, geometry = prepare_grayscale_frame(image, image_size)
        return grayscale.unsqueeze(0), geometry
    native = _rgb_image(image)
    image, geometry = _resize_for_input(native, image_size)
    if input_channels == 4:
        motion = np.zeros(geometry.input_size, dtype=np.float32)
        if previous_image is not None:
            previous = _rgb_image(previous_image)
            if previous.size == native.size:
                if previous_translation is None:
                    if previous.size != image.size:
                        previous = previous.resize(image.size, Image.Resampling.BILINEAR)
                    aligned = _aligned_difference(image, previous)
                else:
                    aligned = _crop_difference(native, previous, previous_translation)
                    if native.size != image.size:
                        aligned = np.asarray(Image.fromarray(aligned).resize(image.size, Image.Resampling.BILINEAR))
                left, top, right, bottom = geometry.content_bounds
                motion[top:bottom, left:right] = aligned
    image = _pad_input(image, geometry, (114, 114, 114))
    image_tensor = _rgb_tensor(image)
    if input_channels == 4:
        image_tensor = torch.cat((image_tensor, torch.from_numpy(motion)[None]))
    return image_tensor, geometry


def _read_source_targets(path, source_size, class_ids, class_map):
    raw, annotated = {}, False
    if path is not None:
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            pass
        except (json.JSONDecodeError, UnicodeError) as error:
            raise ValueError(f"Invalid label JSON: {path}") from error
        else:
            annotated = True
    if not isinstance(raw, dict) or set(raw) != {f"object_{index}" for index in range(len(raw))}:
        raise ValueError(f"Expected sequential object_N keys in {path}")
    width, height = source_size
    boxes, labels, is_bird = [], [], []
    for index in range(len(raw)):
        name = f"object_{index}"
        item = raw[name]
        if not isinstance(item, dict) or set(item) != {"class", "bbox"} or not isinstance(item["class"], str):
            raise ValueError(f"Invalid {name} in {path}")
        raw_class = item["class"]
        class_name = class_map.get(raw_class, raw_class)
        if class_name not in class_ids:
            raise ValueError(f"Unmapped class {raw_class!r} in {path}")
        box = item["bbox"]
        if (
            not isinstance(box, list) or len(box) != 4
            or any(type(value) not in (int, float) or not math.isfinite(value) for value in box)
        ):
            raise ValueError(f"Expected normalized [cx, cy, w, h] for {name} in {path}")
        cx, cy, w, h = box
        left, top, right, bottom = cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2
        # A small tolerance accommodates rounded serialized normalized coordinates.
        if w <= 0 or h <= 0 or min(left, top) < -1e-5 or max(right, bottom) > 1 + 1e-5:
            raise ValueError(f"Out-of-image bounding box for {name} in {path}: {box}")
        boxes.append([max(0, left) * width, max(0, top) * height, min(1, right) * width, min(1, bottom) * height])
        labels.append(class_ids[class_name])
        is_bird.append(raw_class.casefold() == "bird")
    return {
        "original_boxes": torch.tensor(boxes, dtype=torch.float64).reshape(-1, 4),
        "labels": torch.tensor(labels, dtype=torch.int64),
        "is_bird": torch.tensor(is_bird, dtype=torch.bool),
        "annotated": annotated,
    }


def read_targets(path, geometry, class_ids, class_map, *, crop=None):
    height, width = geometry.original_size
    target = _read_source_targets(path, (width, height), class_ids, class_map)
    return _project_targets(target, geometry, crop)


def _project_targets(target, geometry, crop=None):
    if crop is not None:
        left, top, right, bottom = crop.window
        boxes = target["original_boxes"]
        boxes[:, 0::2].clamp_(left, right)
        boxes[:, 1::2].clamp_(top, bottom)
        visible = ((boxes[:, 2:] - boxes[:, :2]) > 0).all(dim=1)
        for key in ("original_boxes", "labels", "is_bird"):
            target[key] = target[key][visible]
        target["crop_origin"] = (left, top)
    target["boxes"] = geometry.to_input(target["original_boxes"]).to(torch.float32)
    return target


def _native_crop_window(source_size, image_size):
    width, height = source_size
    out_h, out_w = image_size
    scale = max(1.0, out_w / width, out_h / height)
    if scale == 1:
        return scale, (out_w, out_h)
    return scale, (min(width, out_w / scale), min(height, out_h / scale))


def _native_crop_origins(boxes, source_size, crop_size, *, integer):
    """List inclusive source origin bounds for crops that contain each box."""
    width, height = source_size
    crop_w, crop_h = crop_size
    max_x, max_y = width - crop_w, height - crop_h
    epsilon = 1e-9  # Ignore roundoff from converting normalized labels to pixels.
    options = []
    for left, top, right, bottom in boxes.tolist():
        if right <= left or bottom <= top:
            continue
        xmin, ymin = right - crop_w, bottom - crop_h
        xmax, ymax = left, top
        if integer:
            xmin, ymin = math.ceil(xmin - epsilon), math.ceil(ymin - epsilon)
            xmax, ymax = math.floor(xmax + epsilon), math.floor(ymax + epsilon)
        xmin, ymin = max(0, xmin), max(0, ymin)
        xmax, ymax = min(max_x, xmax), min(max_y, ymax)
        if xmin <= xmax + epsilon and ymin <= ymax + epsilon:
            options.append((min(xmin, xmax), min(ymin, ymax), xmax, ymax))
    return options


def audit_native_crop_split(data_root, paths, class_names, image_size, class_map):
    """Preflight the training list using image headers and the same box parser as the loader."""
    data_root = Path(data_root)
    class_ids = {name: index for index, name in enumerate(class_names)}
    class_map = class_map or {}
    kept, excluded = [], []
    upscaled = kept_upscaled = confirmed_negatives = unannotated = 0
    for path in paths:
        with Image.open(data_root / path) as image:
            size = image.size
        scale, crop_size = _native_crop_window(size, image_size)
        upscaled += scale > 1
        target = _read_source_targets(label_path(data_root, path), size, class_ids, class_map)
        boxes = target["original_boxes"]
        if len(boxes) and not _native_crop_origins(boxes, size, crop_size, integer=scale == 1):
            excluded.append(path)
            continue
        kept.append(path)
        kept_upscaled += scale > 1
        confirmed_negatives += target["annotated"] and not len(boxes)
        unannotated += not target["annotated"]
    if not kept:
        raise ValueError("No training frames are eligible for the native crop")
    LOGGER.info("Native crop audit kept %d of %d training frames (%d need upscaling when cropped)",
                len(kept), len(paths), kept_upscaled)
    return kept, {
        "crop_policy": NATIVE_CROP_POLICY,
        "image_size_hw": list(image_size),
        "training_listed": len(paths),
        "training_retained": len(kept),
        "training_listed_requiring_upscale": upscaled,
        "training_retained_requiring_upscale": kept_upscaled,
        "training_confirmed_negatives": confirmed_negatives,
        "training_unannotated": unannotated,
        "excluded_positive_count": len(excluded),
        "excluded_positives_by_dataset": dict(Counter(PurePosixPath(path).parts[-3] for path in excluded)),
        "excluded_positive_paths": excluded,
    }


def _is_prepared_native_crop_split(list_path, image_size):
    audit_path = list_path.with_name("native_crop_audit.json")
    if not audit_path.is_file():
        return False
    audit = json.loads(audit_path.read_text(encoding="utf-8"))
    return (
        audit.get("crop_policy") == NATIVE_CROP_POLICY
        and audit.get("image_size_hw") == list(image_size)
        and audit.get("split_hashes", {}).get("train") == sha256(list_path.read_bytes()).hexdigest()
    )


def _sample_native_crop(source_size, boxes, image_size, path, crop_seed):
    width, height = source_size
    out_h, out_w = image_size
    scale, crop_size = _native_crop_window(source_size, image_size)
    crop_w, crop_h = crop_size
    left = top = 0
    if crop_size != source_size:
        options = (_native_crop_origins(boxes, source_size, crop_size, integer=scale == 1)
                   if len(boxes) else [(0, 0, width - crop_w, height - crop_h)])
        if not options:
            raise ValueError(f"No bounding box fits the native crop for {path}")
        rng = Random(crop_seed)
        xmin, ymin, xmax, ymax = rng.choice(options)
        sample_origin = rng.randint if scale == 1 else rng.uniform
        left, top = sample_origin(xmin, xmax), sample_origin(ymin, ymax)
    right, bottom = min(width, left + crop_w), min(height, top + crop_h)
    geometry = Geometry(
        (height, width), (out_h, out_w), (scale, scale), (-left * scale, -top * scale), (0, 0, out_w, out_h),
    )
    return NativeCrop(geometry, (left, top, right, bottom))


def _crop_targets(target, geometry, origin, object_offsets):
    boxes = target["original_boxes"]
    offsets = torch.as_tensor(object_offsets, dtype=boxes.dtype) - boxes.new_tensor(origin)
    boxes = boxes + torch.cat((offsets, offsets), dim=1)
    height, width = geometry.original_size
    boxes[:, 0::2].clamp_(0, width)
    boxes[:, 1::2].clamp_(0, height)
    visible = ((boxes[:, 2:] - boxes[:, :2]) > 0).all(dim=1)
    boxes = boxes[visible]
    return {
        "boxes": geometry.to_input(boxes).to(torch.float32),
        "original_boxes": boxes,
        "labels": target["labels"][visible],
        "is_bird": target["is_bird"][visible],
        "annotated": target["annotated"],
    }


class ApolloDataset(Dataset):
    def __init__(self, data_root, list_path, class_names, image_size, class_map, *,
                 input_channels=3, input_mode="rgb", split=None, metadata_root=None,
                 singleton_moving_crops=False, ground_truth_history=False, native_random_crop=False,
                 native_random_crop_probability=1.0, seed=0, temporal_history_count=len(HEATMAP_WEIGHTS)):
        self.data_root = Path(data_root)
        layout = DatasetLayout(data_root, metadata_root)
        list_path = Path(list_path)
        split = split or list_path.stem
        self.paths = _read_split(layout, list_path, split)
        if not class_names or any(not isinstance(name, str) or not name for name in class_names):
            raise ValueError("class_names must contain at least one nonempty name")
        self.class_ids = {name: index for index, name in enumerate(class_names)}
        if len(self.class_ids) != len(class_names):
            raise ValueError("class_names contains duplicates")
        self.class_map = class_map or {}
        if set(self.class_map.values()) - self.class_ids.keys():
            raise ValueError("class_map values must be listed in class_names")
        self.image_size = tuple(image_size)
        self.input_channels = input_channels
        self.input_mode = validate_input_mode({"input_mode": input_mode, "input_channels": input_channels})
        if type(native_random_crop) is not bool:
            raise ValueError("training.native_random_crop must be true or false")
        if type(native_random_crop_probability) not in (int, float) or not 0 <= native_random_crop_probability <= 1:
            raise ValueError("training.native_random_crop_probability must be a number from 0 to 1")
        self.native_random_crop = native_random_crop and split == "train"
        self.native_random_crop_probability = native_random_crop_probability
        if self.native_random_crop:
            if self.input_mode == "rgb" and (singleton_moving_crops or input_channels != 3):
                raise ValueError("Native random crops in RGB mode require three channels and disabled singleton moving crops")
            if len(self.image_size) != 2 or any(type(size) is not int or size < 1 for size in self.image_size):
                raise ValueError("image_size must be [height, width] in positive pixels")
        if type(ground_truth_history) is not bool or ground_truth_history and self.input_mode != GRAY3_HEATMAP:
            raise ValueError("ground_truth_history must be false unless gray3_heatmap is selected")
        self.ground_truth_history = ground_truth_history
        self.temporal_history_count = temporal_history_count
        original_by_path = None
        if self.input_mode == GRAY3_HEATMAP and layout.manifest_path.is_file():
            original_by_path = layout.original_by_path
        self.previous_paths = {}
        if input_channels == 4:
            self.previous_paths = previous_frames(self.paths, original_by_path=original_by_path)
        self.epoch_seed = seed
        self.samples = None
        if singleton_moving_crops and split == "train":
            singletons = _singleton_sequences(layout, self.paths)
            self.samples = [
                (path, step) for path in self.paths
                for step in ((0, 1, 2) if Path(path).parent in singletons else (None,))
            ]
            LOGGER.info("Expanded %d singleton sequences to %d total training samples", len(singletons), len(self))

    def retain_paths(self, paths):
        """Keep the same requested subset across real paths, temporal history, and synthetic samples."""
        self.paths = paths
        kept = set(paths)
        self.previous_paths = {
            path: prior for path, prior in self.previous_paths.items() if path in kept and prior in kept
        }
        if self.samples is not None:
            self.samples = [(path, step) for path, step in self.samples if path in kept]

    def __len__(self):
        return len(self.paths if self.samples is None else self.samples)

    def __getitem__(self, index):
        path, step = (self.paths[index], None) if self.samples is None else self.samples[index]
        if step is not None:
            return self._moving_crop(path, step)
        crop = None
        source = target = None
        if self.native_random_crop and self.native_random_crop_probability:
            digest = blake2b(f"{self.epoch_seed}:{path}".encode("utf-8"), digest_size=8).digest()
            crop_seed = int.from_bytes(digest, "little")
            if crop_seed < self.native_random_crop_probability * (1 << 64):
                with Image.open(self.data_root / path) as image:
                    target = _read_source_targets(label_path(self.data_root, path), image.size,
                                                  self.class_ids, self.class_map)
                    crop = _sample_native_crop(image.size, target["original_boxes"], self.image_size, path, crop_seed)
                    if self.input_mode == "rgb":
                        return (_rgb_tensor(crop.image(image, "RGB")), _project_targets(target, crop.geometry, crop),
                                path, crop.geometry)
                    if self.input_mode == GRAYSCALE:
                        grayscale = _grayscale_tensor(crop.image(image, "L")).unsqueeze(0)
                        return grayscale, _project_targets(target, crop.geometry, crop), path, crop.geometry
                    source = image.convert("L")
        if self.input_mode == GRAY3_HEATMAP:
            history_count = self.temporal_history_count
            length = 3 if self.ground_truth_history else history_count + 3
            frames, prior_paths, geometry = _prepare_temporal_clip(
                path, self.previous_paths, self.image_size, length, history_count,
                root=self.data_root, image=source, crop=crop,
            )
            if crop is not None:
                target = _project_targets(target, geometry, crop)
            else:
                target = read_targets(label_path(self.data_root, path), geometry, self.class_ids, self.class_map)
                if self.native_random_crop:
                    target["full_frame"] = True
            target["optical_history_valid"] = tuple(prior is not None for prior in prior_paths[-2:])
            prior_paths = prior_paths[-history_count:]
            valid = torch.tensor([prior is not None for prior in prior_paths], dtype=torch.bool)
            sample = frames, target, path, geometry, valid
            if not self.ground_truth_history:
                return sample
            prior_targets = tuple(
                read_targets(
                    label_path(self.data_root, prior) if prior is not None else None,
                    geometry, self.class_ids, self.class_map, crop=crop,
                )
                for prior in prior_paths
            )
            return (*sample, prior_targets)
        previous = self.previous_paths.get(path)
        image, geometry = prepare_input(
            read_rgb(self.data_root / path), self.image_size, input_channels=self.input_channels,
            previous_image=read_rgb(self.data_root / previous) if previous is not None else None,
        )
        target = read_targets(label_path(self.data_root, path), geometry, self.class_ids, self.class_map)
        if self.native_random_crop:
            target["full_frame"] = True
        return image, target, path, geometry

    def _moving_crop(self, path, step):
        source = read_rgb(self.data_root / path)
        target = _read_source_targets(label_path(self.data_root, path), source.size, self.class_ids, self.class_map)
        digest = blake2b(f"{self.epoch_seed}:{path}".encode("utf-8"), digest_size=8).digest()
        seed = int.from_bytes(digest, "little")
        if self.input_mode == GRAY3_HEATMAP:
            return self._moving_temporal_crop(source, target, path, seed, step)
        current, previous, origin, previous_origin, offsets = moving_crop_frames(
            source, target["original_boxes"], self.image_size, seed, step, self.input_channels == 4,
        )
        translation = None
        if previous_origin is not None:
            translation = tuple(earlier - now for earlier, now in zip(previous_origin, origin, strict=True))
        image, geometry = prepare_input(
            current, self.image_size, input_channels=self.input_channels, previous_image=previous,
            previous_translation=translation,
        )
        target = _crop_targets(target, geometry, origin, offsets)
        target["crop_step"] = step
        return image, target, path, geometry

    def _moving_temporal_crop(self, source, target, path, seed, step):
        rendered = moving_crop_clip(source, target["original_boxes"], self.image_size, seed, step)
        frames, targets = [], []
        for image, origin, offsets in rendered:
            plane, geometry = prepare_grayscale_frame(image, self.image_size)
            frames.append(plane)
            targets.append(_crop_targets(target, geometry, origin, offsets))
        targets[-1]["crop_step"] = step
        targets[-1]["optical_history_valid"] = (step >= 2, step >= 1)
        history_count = self.temporal_history_count
        length = 3 if self.ground_truth_history else history_count + 3
        padded = [frames[0]] * (length - len(frames)) + frames
        available = min(step, history_count)
        missing_count = history_count - available
        valid = torch.tensor([False] * missing_count + [True] * available, dtype=torch.bool)
        sample = torch.stack(padded), targets[-1], path, geometry, valid
        if not self.ground_truth_history:
            return sample
        missing = read_targets(None, geometry, self.class_ids, self.class_map)
        history = [missing] * missing_count + targets[-1 - available:-1]
        return (*sample, history)


def collate(samples):
    images, targets, paths, geometry = zip(*samples, strict=True)
    return {"images": torch.stack(images), "targets": list(targets), "paths": list(paths), "geometry": list(geometry)}


def collate_temporal(samples):
    clips, targets, paths, geometry, valid = zip(*samples, strict=True)
    frames = torch.stack(clips)
    return {
        "images": frames[:, -3:], "targets": list(targets), "paths": list(paths), "geometry": list(geometry),
        "temporal_frames": frames, "history_valid": torch.stack(valid),
    }


def collate_ground_truth_history(samples):
    images, targets, paths, geometry, valid, history = zip(*samples, strict=True)
    return {
        "images": torch.stack(images), "targets": list(targets), "paths": list(paths), "geometry": list(geometry),
        "history_valid": torch.stack(valid), "history_targets": [list(step) for step in zip(*history, strict=True)],
    }


def build_loader(data_root, list_path, class_names, image_size, shuffle, *, batch_size=8, workers=0,
                 seed=0, class_map=None, rank=None, world_size=1,
                 generate_splits=False, split_options=None, split=None, metadata_root=None, input_channels=3,
                 input_mode="rgb", singleton_moving_crops=False, ground_truth_history=False, native_random_crop=False,
                 native_random_crop_probability=1.0, temporal_history_count=len(HEATMAP_WEIGHTS)):
    """Load an existing split, optionally generating train.txt and val.txt first."""
    if world_size < 1 or rank is not None and not 0 <= rank < world_size or world_size > 1 and rank is None:
        raise ValueError("rank must identify a process in world_size")
    if type(singleton_moving_crops) is not bool:
        raise ValueError("training.singleton_moving_crops must be true or false")
    split_options = dict(split_options or {})
    generation_metadata = split_options.pop("metadata_root", None)
    metadata_root = metadata_root or generation_metadata
    if generate_splits:
        from utils.make_splits import SPLITS, make_splits

        list_path = Path(list_path)
        if list_path.suffix != ".txt" or list_path.stem not in SPLITS or split not in (None, *SPLITS):
            raise ValueError("Split generation requires a list named train.txt or val.txt")
        LOGGER.info("Generating split lists in %s", list_path.parent)
        make_splits(data_root, list_path.parent, metadata_root=metadata_root, **split_options)
        LOGGER.info("Split generation completed in %s", list_path.parent)
    else:
        LOGGER.info("Split generation skipped")
    dataset = ApolloDataset(
        data_root, list_path, class_names, image_size, class_map, input_channels=input_channels, input_mode=input_mode,
        split=split, metadata_root=metadata_root, singleton_moving_crops=singleton_moving_crops,
        ground_truth_history=ground_truth_history, native_random_crop=native_random_crop, seed=seed,
        native_random_crop_probability=native_random_crop_probability, temporal_history_count=temporal_history_count,
    )
    collate_samples = collate
    if ground_truth_history:
        collate_samples = collate_ground_truth_history
    elif input_mode == GRAY3_HEATMAP:
        collate_samples = collate_temporal
    sampler = None
    if world_size > 1:
        if shuffle:
            sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
        else:
            # Keep every evaluation sample once, even when split length is not divisible by world_size.
            sampler = range(rank, len(dataset), world_size)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle and sampler is None, sampler=sampler,
        num_workers=workers, collate_fn=collate_samples,
        generator=torch.Generator().manual_seed(seed),
    )


def set_loader_epoch(loader, seed):
    """Reset shuffling and crop sampling before the next loader iteration."""
    loader.generator.manual_seed(seed)
    loader.dataset.epoch_seed = seed
    if isinstance(loader.sampler, DistributedSampler):
        loader.sampler.seed = seed
        loader.sampler.set_epoch(0)


def _render_difference(values, display_limit):
    """Color the signed plane without changing its scale between frames."""
    values = values.detach().cpu().float().div(display_limit).clamp_(-1, 1)[..., None]
    zero = values.new_tensor((21, 25, 30))
    darker = values.new_tensor((92, 169, 255))
    brighter = values.new_tensor((255, 159, 80))
    colors = torch.where(values < 0, darker, brighter)
    pixels = torch.lerp(zero, colors, values.abs()).round().to(torch.uint8).numpy()
    return Image.fromarray(pixels)


def _draw_boxes(panel, target, class_names):
    draw = ImageDraw.Draw(panel)
    for box, class_id in zip(target["boxes"].tolist(), target["labels"].tolist(), strict=True):
        draw.rectangle(box, outline="#67e8b0", width=1)
        draw.text((box[0] + 1, max(0, box[1] - 12)), class_names[class_id], fill="#67e8b0", stroke_width=1,
                  stroke_fill="#15191e")


def render_batch(batch, class_names, *, heatmaps=None, show_boxes=True):
    """Render grayscale or RGB, optional labels, and any signed motion channel."""
    images = batch["images"]
    count, channels, height, width = images.shape
    show_difference = channels == 4
    difference_limit = 0.15
    columns = min(1 if show_difference else 3, count)
    rows = (count + columns - 1) // columns
    cell_width = 2 * width if show_difference else width
    caption_height = 32
    contact_sheet = Image.new("RGB", (columns * cell_width, rows * (height + caption_height)), "#15191e")
    caption = ImageDraw.Draw(contact_sheet)
    if heatmaps is not None:
        heatmaps = torch.nn.functional.interpolate(
            heatmaps.detach().cpu().float(), size=(height, width), mode="bilinear", align_corners=False,
        ).clamp_(0, 1)
    heat_color = torch.tensor((255, 135, 48), dtype=torch.float32)[:, None, None]
    for index, (tensor, target, path) in enumerate(zip(images, batch["targets"], batch["paths"], strict=True)):
        pixels = tensor[:3].detach().cpu().clamp(0, 1) * 255
        if channels == 1:
            pixels = pixels.expand(3, -1, -1)
        show_heatmap = heatmaps is not None and target["annotated"] and bool(heatmaps[index].any())
        if show_heatmap:
            pixels = torch.lerp(pixels, heat_color, 0.62 * heatmaps[index])
        pixels = pixels.round().to(torch.uint8).permute(1, 2, 0).numpy()
        panel = Image.fromarray(pixels)
        if show_boxes:
            _draw_boxes(panel, target, class_names)
        x = (index % columns) * cell_width
        y = (index // columns) * (height + caption_height)
        contact_sheet.paste(panel, (x, y + caption_height))
        if not target["annotated"]:
            status = "Unannotated"
        elif not len(target["boxes"]):
            status = "Confirmed negative"
        else:
            status = f"{len(target['boxes'])} objects"
            if show_heatmap:
                status += " + heatmap target"
        if "crop_step" in target:
            status = f"Crop {target['crop_step'] + 1}/3 · {status}"
        if "crop_origin" in target:
            left, top = target["crop_origin"]
            scale = batch["geometry"][index].scale[0]
            crop_label = "Random crop"
            if scale > 1:
                crop_label += f" · Zoom {scale:.2f}×"
            status = f"{crop_label} at ({left:g}, {top:g}) · {status}"
        elif target.get("full_frame"):
            status = f"Full frame · {status}"
        image_path = path.removeprefix("images/")
        if show_difference:
            image_path = f"RGB · {image_path}"
        elif channels == 1:
            image_path = f"Grayscale · {image_path}"
        caption.text((x + 4, y + 1), image_path, fill="#ebeff2")
        caption.text((x + 4, y + 15), status, fill="#a9bdcb")
        if show_difference:
            contact_sheet.paste(_render_difference(tensor[3], difference_limit), (x + width, y + caption_height))
            caption.text((x + width + 4, y + 1), "Aligned difference (channel 4)", fill="#ebeff2")
            legend = f"Blue darker · Orange brighter · Display ±{difference_limit:g}"
            caption.text((x + width + 4, y + 15), legend, fill="#a9bdcb")
    return contact_sheet


def _render_temporal_sample(batch, inputs, class_names, *, heatmaps, show_boxes, checkpoint_label, weights):
    if len(inputs) != 1:
        raise ValueError("Temporal input preview expects one sample")
    tensor = inputs[0].detach().cpu().float().clamp(0, 1)
    _, height, width = tensor.shape
    valid_history = batch["history_valid"][0].tolist()
    history_count = len(weights)
    target = batch["targets"][0]
    older_valid, recent_valid = target["optical_history_valid"]
    caption_height = TEMPORAL_CAPTION_HEIGHT
    canvas = Image.new("RGB", (2 * width, 2 * (height + caption_height)), "#15191e")
    captions = ImageDraw.Draw(canvas)
    heading = ImageFont.load_default(size=18)
    detail = ImageFont.load_default(size=14)
    panels = [Image.fromarray((plane * 255).round().to(torch.uint8).numpy()).convert("RGB") for plane in tensor[:3]]
    if heatmaps is not None and target["annotated"]:
        overlay = torch.nn.functional.interpolate(heatmaps, size=(height, width), mode="bilinear", align_corners=False)
        weight = np.uint8(0.62 * overlay[0, 0].detach().cpu().clamp(0, 1).numpy() * 255)
        color = Image.new("RGB", (width, height), (255, 135, 48))
        panels[2] = Image.composite(color, panels[2], Image.fromarray(weight))
    if show_boxes:
        _draw_boxes(panels[2], target, class_names)

    feedback = Image.fromarray((tensor[3] * 255).round().to(torch.uint8).numpy())
    panels.append(ImageOps.colorize(feedback, "#15191e", "#fff3aa", mid="#d64e24"))
    anchor = Path(batch["paths"][0])
    prior_title = "4  ·  Predicted heatmap prior"
    prior_detail = f"{sum(valid_history)}/{history_count} prior predictions"
    if checkpoint_label:
        prior_detail += f" · {checkpoint_label}"
    label_details = ["", ""]
    if "history_targets" in batch:
        history_targets = [targets[0] for targets in batch["history_targets"]]
        annotated_count = sum(prior["annotated"] for prior in history_targets)
        prior_title = "4  ·  Ground-truth heatmap prior"
        prior_detail = f"{annotated_count}/{history_count} prior frames with labels"
        visible_priors = zip(valid_history[-2:], history_targets[-2:], strict=True)
        for index, (valid, prior) in enumerate(visible_priors, start=max(0, 2 - history_count)):
            if not valid:
                label_details[index] = "No historical frame"
            elif not prior["annotated"]:
                label_details[index] = "Labels missing"
            elif not len(prior["boxes"]):
                label_details[index] = "Confirmed negative"
            else:
                nonbird_count = int((~prior["is_bird"]).sum().item())
                label_details[index] = f"{nonbird_count} nonbird boxes" if nonbird_count else "Only bird labels"
    titles = ("1  ·  Grayscale t-2", "2  ·  Grayscale t-1", "3  ·  Current grayscale t", prior_title)
    if "crop_step" in target:
        view = f"Synthetic moving crop {target['crop_step'] + 1}/3"
    elif "crop_origin" in target:
        left, top = target["crop_origin"]
        view = f"Shared crop at ({left:g}, {top:g}) · {batch['geometry'][0].scale[0]:.2f}×"
    else:
        view = "Full frame"
    blend = " + ".join(f"{weight:.0%} t-{index}" for index, weight in enumerate(weights, start=1))
    details = (
        (view if older_valid else "Padded with the earliest available frame", label_details[0]),
        (view if recent_valid else "Padded with the earliest available frame", label_details[1]),
        (f"{anchor.parent.name}/{anchor.name}", view),
        (f"{blend} · {prior_detail}",
         f"Display 0-1 · Tensor peak {tensor[3].max().item():.4f}"),
    )
    for index, (panel, title, (line_one, line_two)) in enumerate(zip(panels, titles, details, strict=True)):
        x, y = index % 2 * width, index // 2 * (height + caption_height)
        canvas.paste(panel, (x, y + caption_height))
        captions.text((x + 8, y + 5), title, fill="#ebeff2", font=heading)
        captions.text((x + 8, y + 29), line_one, fill="#a9bdcb", font=detail)
        captions.text((x + 8, y + 48), line_two, fill="#a9bdcb", font=detail)
    return canvas


def render_experiment_batch(batch, config, *, overlay=True, preview_model=None, checkpoint_label=""):
    model = config["model"]
    temporal = validate_input_mode(model) == GRAY3_HEATMAP
    ground_truth_history = temporal and "history_targets" in batch
    heatmaps = None
    settings = config.get("tasks", {}).get("heatmaps")
    show_heatmaps = overlay and settings is not None and settings.get("weight", 1.0) > 0
    if show_heatmaps or ground_truth_history:
        from models import MODELS

        stride = MODELS[model["architecture"]].heatmap_stride
        diameter_scale = (settings or {}).get("diameter_scale", 3.0)
    if show_heatmaps:
        from tasks.heatmaps import targets_for_batch

        height, width = batch["images"].shape[-2:]
        heatmaps = targets_for_batch(batch, (height // stride, width // stride), diameter_scale)
    if temporal:
        from utils.temporal_feedback import ground_truth_batch_inputs, temporal_batch_inputs

        weights = heatmap_history_weights(model)
        if ground_truth_history:
            inputs = ground_truth_batch_inputs(batch, heatmap_stride=stride, diameter_scale=diameter_scale,
                                               weights=weights)
        else:
            if preview_model is None:
                raise ValueError("Predicted temporal input preview requires a checkpoint-backed model")
            inputs = temporal_batch_inputs(preview_model, batch, weights=weights)
        return _render_temporal_sample(
            batch, inputs, model["class_names"], heatmaps=heatmaps, show_boxes=overlay, checkpoint_label=checkpoint_label,
            weights=weights,
        )
    return render_batch(batch, model["class_names"], heatmaps=heatmaps, show_boxes=overlay)


def self_test():
    """Check image preprocessing, label handling, and batching on a small fixture."""
    with TemporaryDirectory(prefix="apollo-dataloader-") as directory:
        root = Path(directory)
        paths = [f"images/sample/sequence/frame{index}.png" for index in range(3)]
        (root / paths[0]).parent.mkdir(parents=True)
        for path in paths:
            Image.new("RGB", (8, 4), "red").save(root / path)

        positive = label_path(root, paths[0])
        positive.parent.mkdir(parents=True)
        positive.write_text(json.dumps({"object_0": {"class": "object", "bbox": [0.5, 0.5, 0.5, 0.5]}}),
                            encoding="utf-8")
        label_path(root, paths[1]).write_text("{}", encoding="utf-8")
        split = root / "val.txt"
        split.write_text("\n".join(paths) + "\n", encoding="utf-8")

        batch = next(iter(build_loader(root, split, ["object"], (8, 8), shuffle=False, batch_size=3)))
        expected = torch.full((3, 3, 8, 8), 114 / 255, dtype=torch.float32)
        expected[:, :, 2:6] = torch.tensor([1.0, 0.0, 0.0]).view(1, 3, 1, 1)
        torch.testing.assert_close(batch["images"], expected)
        torch.testing.assert_close(batch["targets"][0]["boxes"], torch.tensor([[2.0, 3.0, 6.0, 5.0]]))
        if batch["paths"] != paths:
            raise RuntimeError("Dataloader self-test returned unexpected image paths")
        annotation_states = [(target["annotated"], target["labels"].tolist()) for target in batch["targets"]]
        if annotation_states != [(True, [0]), (True, []), (False, [])]:
            raise RuntimeError("Dataloader self-test returned unexpected annotations")
    print("Dataloader self-test passed with 3 synthetic images.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true", help="Preview one sample at a time")
    parser.add_argument("--overlay", action=argparse.BooleanOptionalAction, default=True, help="Show boxes and heatmaps in --view")
    parser.add_argument("--shuffle", action="store_true", help="Shuffle dataset before loading")
    parser.add_argument("--config", type=Path, help="YAML config beside the default split-list directory")
    parser.add_argument(
        "--data-root", type=Path,
        help=f"Dataset directory (defaults to config data.root or {DEFAULT_DATA_ROOT})",
    )
    parser.add_argument("--metadata-root", type=Path, help="Override the recording metadata directory")
    parser.add_argument("--split", choices=("train", "val", "test"), help="Experiment split (default: val)")
    parser.add_argument("--epoch", type=int, default=1, help="Epoch to use for reproducible training crops")
    parser.add_argument(
        "--split-list", type=Path, metavar="FILE",
        help="Text file of image paths relative to the dataset root (default: root test.txt for partitioned test, or <split>.txt beside the config)",
    )
    parser.add_argument("--generate-splits", action="store_true",
                        help="Write or replace train.txt and val.txt before loading the selected split")
    parser.add_argument("--save", type=Path, help="With --view, write the first sample as an image and exit")
    parser.add_argument(
        "--prior-source", choices=("ground-truth", "predicted"),
        help="Heatmap source in a temporal preview (defaults to ground-truth unless --checkpoint is supplied)",
    )
    parser.add_argument("--checkpoint", type=Path, help="Checkpoint for a predicted temporal preview")
    parser.add_argument("--device", help="Device for a predicted temporal preview (defaults to auto)")
    args = parser.parse_args()
    if args.save and not args.view:
        parser.error("--save requires --view")
    if args.epoch < 1:
        parser.error("--epoch must be positive")
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.config is None:
        if args.view or args.generate_splits or any(
            value is not None for value in (
                args.data_root, args.metadata_root, args.split, args.split_list,
                args.prior_source, args.checkpoint, args.device,
            )
        ):
            parser.error("Split and preview options require --config")
        self_test()
        return

    import yaml

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model, data, training = config["model"], config["data"], config["training"]
    mode = validate_input_mode(model)
    temporal = mode == GRAY3_HEATMAP
    if (not args.view or not temporal) and any(
        value is not None for value in (args.prior_source, args.checkpoint, args.device)
    ):
        parser.error("--prior-source, --checkpoint, and --device apply to temporal --view only")
    prior_source = args.prior_source or ("predicted" if args.checkpoint is not None else "ground-truth")
    ground_truth_history = temporal and prior_source == "ground-truth"
    checkpoint = None
    if temporal and prior_source == "predicted":
        trained = args.config.with_name("best_checkpoint.pt")
        preview_weights = args.checkpoint or (trained if trained.is_file() else training.get("init_from"))
        if preview_weights is None:
            parser.error("Predicted temporal preview requires --checkpoint or training.init_from")
        checkpoint = Path(preview_weights).expanduser()
        if not checkpoint.is_file():
            parser.error(f"Temporal preview checkpoint could not be found at {checkpoint}")
    elif args.checkpoint is not None or args.device is not None:
        parser.error("--checkpoint and --device apply to predicted temporal previews only")
    split = args.split or "val"
    singleton_moving_crops = split == "train" and training.get("singleton_moving_crops", False)
    native_random_crop = split == "train" and training.get("native_random_crop", False)
    data_root = args.data_root or data.get("root") or DEFAULT_DATA_ROOT
    metadata_root = args.metadata_root or data.get("metadata_root")
    layout = DatasetLayout(data_root, metadata_root)
    split_list = args.split_list or layout.split_list(split, args.config.with_name(f"{split}.txt"))
    split_options = None
    if args.generate_splits:
        split_options = {
            key: value for key, value in config.get("split", {}).items()
            if key not in {"test_seed", "test_fraction", "test_list"}
        }
        split_options["datasets"] = data.get("datasets")
    loader = build_loader(
        data_root, split_list, model["class_names"], model["image_size"],
        class_map=data.get("class_map"), batch_size=1 if args.view else training["batch_size"],
        workers=training["workers"],
        shuffle=args.shuffle, generate_splits=args.generate_splits, split_options=split_options,
        split=split, metadata_root=metadata_root, input_channels=model.get("input_channels", 3),
        input_mode=mode,
        seed=training.get("seed", 0) + args.epoch * int(bool(singleton_moving_crops or native_random_crop)),
        singleton_moving_crops=singleton_moving_crops, ground_truth_history=ground_truth_history,
        native_random_crop=native_random_crop,
        native_random_crop_probability=training.get("native_random_crop_probability", 1.0),
        temporal_history_count=len(heatmap_history_weights(model)),
    )
    if native_random_crop and (
        args.data_root is not None or not _is_prepared_native_crop_split(split_list, model["image_size"])
    ):
        kept, _ = audit_native_crop_split(
            data_root, loader.dataset.paths, model["class_names"], model["image_size"], data.get("class_map"),
        )
        loader.dataset.retain_paths(kept)
    if not args.view:
        batch = next(iter(loader))
        print(f"Dataloader check passed for the first {split} batch with optical shape {tuple(batch['images'].shape)}.")
        return
    render_options = {"overlay": args.overlay}
    if checkpoint is not None:
        from run import parse_device
        from utils.temporal_feedback import load_preview_model

        device = parse_device(args.device or "auto")
        LOGGER.info("Previewing temporal inputs using %s on %s", checkpoint.resolve(), device)
        render_options.update(
            preview_model=load_preview_model(config, checkpoint, device),
            checkpoint_label=f"{checkpoint.parent.name}/{checkpoint.name}" if checkpoint.parent.name else checkpoint.name,
        )
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        render_experiment_batch(next(iter(loader)), config, **render_options).save(args.save)
        print(args.save)
        return

    import cv2

    if not cv2.currentUIFramework():
        parser.error("OpenCV has no desktop window support. Use --save to inspect a batch.")
    print("O toggles the label overlay. Space or N for next sample. Esc or Q to close.", flush=True)
    window = "Apollo model input"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    if temporal:
        height, width = model["image_size"]
        panel_width, panel_height = 2 * width, 2 * (height + TEMPORAL_CAPTION_HEIGHT)
        scale = min(1.0, 1120 / panel_width, 820 / panel_height)
        cv2.resizeWindow(window, round(panel_width * scale), round(panel_height * scale))
    try:
        for batch in loader:
            views = {}
            displayed_overlay = None
            while True:
                overlay = render_options["overlay"]
                if overlay != displayed_overlay:
                    if overlay not in views:
                        panel = render_experiment_batch(batch, config, **render_options)
                        views[overlay] = np.asarray(panel)[:, :, ::-1].copy()
                    cv2.imshow(window, views[overlay])
                    displayed_overlay = overlay
                key = cv2.waitKey(100)
                try:
                    if cv2.getWindowProperty(window, cv2.WND_PROP_VISIBLE) < 1:
                        return
                except cv2.error:
                    return
                if key in (27, ord("q")):
                    return
                if key in (ord(" "), ord("n")):
                    break
                if key in (ord("o"), ord("O")):
                    render_options["overlay"] = not overlay
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
