"""Generate a short moving crop from an annotated optical still."""

from dataclasses import dataclass
import math
import random

import cv2
import numpy as np
from PIL import Image


FEATHER = 2
DIRECTIONS = ((1, 0), (1, 1), (0, 1), (-1, 1), (-1, 0), (-1, -1), (0, -1), (1, -1))


def _crop_path(size, rng):
    width, height = size
    crop_width, crop_height = (max(1, round(dim * 0.95)) for dim in size)
    if max(width - crop_width, height - crop_height) < 2 and max(size) >= 3:
        if width >= height:
            crop_width = width - 2
        else:
            crop_height = height - 2
    slack_x, slack_y = width - crop_width, height - crop_height
    directions = [
        (dx, dy) for dx, dy in DIRECTIONS
        if (not dx or slack_x >= 2) and (not dy or slack_y >= 2)
    ]
    direction_x, direction_y = rng.choice(directions) if directions else (0, 0)
    dx = direction_x * (slack_x // 2)
    dy = direction_y * (slack_y // 2)
    x = rng.randint(max(0, -2 * dx), slack_x - max(0, 2 * dx))
    y = rng.randint(max(0, -2 * dy), slack_y - max(0, 2 * dy))
    origins = [(x + frame * dx, y + frame * dy) for frame in range(3)]
    return (crop_width, crop_height), origins


def _intersection(first, second):
    left, top = max(first[0], second[0]), max(first[1], second[1])
    right, bottom = min(first[2], second[2]), min(first[3], second[3])
    return (left, top, right, bottom) if left < right and top < bottom else None


def _translated(box, xy):
    left, top, right, bottom = box
    dx, dy = xy
    return left + dx, top + dy, right + dx, bottom + dy


def _padded(box, padding, size):
    left, top, right, bottom = box
    return (max(0, left - padding), max(0, top - padding),
            min(size[0], right + padding), min(size[1], bottom + padding))


def _window(box, origin=(0, 0)):
    left, top, right, bottom = _translated(box, (-origin[0], -origin[1]))
    return np.s_[top:bottom, left:right]


def _bounds(boxes):
    left, top, right, bottom = zip(*boxes, strict=True)
    return min(left), min(top), max(right), max(bottom)


@dataclass
class _MotionGroup:
    indices: list[int]
    footprints: list[tuple[int, int, int, int]]
    bounds: tuple[int, int, int, int]
    velocity: tuple[int, int] = (0, 0)


def _group_footprints(boxes, size):
    footprints = [_padded(box, FEATHER, size) for box in boxes]
    groups = []
    for index, footprint in enumerate(footprints):
        matches = [group for group in groups if any(_intersection(footprint, box) for box in group.footprints)]
        indices = [index]
        for group in matches:
            groups.remove(group)
            indices.extend(group.indices)
        members = [footprints[index] for index in indices]
        groups.append(_MotionGroup(indices, members, _bounds(members)))
    return groups


def _collides(group, offset, other, other_offset):
    if not _intersection(_translated(group.bounds, offset), _translated(other.bounds, other_offset)):
        return False
    return any(
        _intersection(_translated(box, offset), _translated(other_box, other_offset))
        for box in group.footprints for other_box in other.footprints
    )


def _choose_velocities(groups, source_size, crop_size, model_size, rng):
    width, height = source_size
    scale = min(model_size[1] / crop_size[0], model_size[0] / crop_size[1])
    source_bounds = (0, 0, width, height)
    for group in groups:
        choices = [(axis, distance) for axis in DIRECTIONS for distance in (2, 3, 4, 5, 6)]
        rng.shuffle(choices)
        candidates = []
        for (x, y), distance in choices:
            length = distance / (scale * math.hypot(x, y))
            velocity = (round(x * length), round(y * length))
            if any(velocity) and velocity not in candidates:
                candidates.append(velocity)
        fallback = list(DIRECTIONS)
        rng.shuffle(fallback)
        others = [other for other in groups if other is not group]
        for dx, dy in dict.fromkeys(candidates + fallback):
            endpoint = _translated(group.bounds, (2 * dx, 2 * dy))
            if _intersection(source_bounds, endpoint) != endpoint:
                continue
            if any(
                _collides(group, (step * dx, step * dy), other, (0, 0))
                or _collides(group, (step * dx, step * dy), other,
                             (step * other.velocity[0], step * other.velocity[1]))
                for other in others for step in (1, 2)
            ):
                continue
            group.velocity = (dx, dy)
            break


def _patch_alpha(group, boxes):
    left, top, right, bottom = group.bounds
    alpha = np.zeros((bottom - top, right - left), dtype=np.float32)
    for index, footprint in zip(group.indices, group.footprints, strict=True):
        x0, y0, x1, y1 = boxes[index]
        columns = np.arange(footprint[0], footprint[2])
        rows = np.arange(footprint[1], footprint[3])
        x_dist = np.maximum(x0 - columns, columns - (x1 - 1)).clip(min=0)
        y_dist = np.maximum(y0 - rows, rows - (y1 - 1)).clip(min=0)
        distance = np.maximum(x_dist[None, :], y_dist[:, None])
        region = alpha[_window(footprint, (left, top))]
        np.maximum(region, 1 - distance / (FEATHER + 1), out=region)
    return alpha


def _prepare_patches(source, boxes, groups, size):
    background = source.copy()
    patches = []
    for group in groups:
        if group.velocity == (0, 0):
            continue
        alpha = _patch_alpha(group, boxes)
        roi = _padded(group.bounds, 12, size)
        source_roi = source[_window(roi)]
        mask = np.zeros(source_roi.shape[:2], dtype=np.uint8)
        footprint = _window(group.bounds, roi[:2])
        mask[footprint] = (alpha > 0).astype(np.uint8) * 255
        filled = cv2.inpaint(source_roi, mask, 3, cv2.INPAINT_TELEA)
        source_region = _window(group.bounds)
        np.copyto(background[source_region], filled[footprint], where=(alpha > 0)[..., None])
        patches.append((group, source[source_region], alpha[..., None]))
    return background, patches


def _compose_crop(background, patches, crop, step):
    output = background[_window(crop)].copy()
    for group, pixels, alpha in patches:
        bounds = _translated(group.bounds, (step * group.velocity[0], step * group.velocity[1]))
        visible = _intersection(crop, bounds)
        if visible is None:
            continue
        patch_window = _window(visible, bounds[:2])
        crop_window = _window(visible, crop[:2])
        opacity = alpha[patch_window]
        output[crop_window] = np.rint(pixels[patch_window] * opacity + output[crop_window] * (1 - opacity))
    return Image.fromarray(output)


def _moving_crops(image, boxes, image_size, seed, steps):
    rng = random.Random(seed)
    crop_size, origins = _crop_path(image.size, rng)
    crop_width, crop_height = crop_size
    bounds = [(x, y, x + crop_width, y + crop_height) for x, y in origins]
    velocities = np.zeros((len(boxes), 2), dtype=np.int64)
    background, patches = None, []
    if max(steps) > 0:
        raster_boxes = [
            (math.floor(left), math.floor(top), math.ceil(right), math.ceil(bottom))
            for left, top, right, bottom in np.asarray(boxes)
        ]
        groups = _group_footprints(raster_boxes, image.size)
        _choose_velocities(groups, image.size, crop_size, image_size, rng)
        for group in groups:
            velocities[group.indices] = group.velocity
        if velocities.any():
            background, patches = _prepare_patches(np.asarray(image), raster_boxes, groups, image.size)

    return [
        (
            _compose_crop(background, patches, bounds[step], step) if step and patches else image.crop(bounds[step]),
            origins[step],
            step * velocities,
        )
        for step in steps
    ]


def moving_crop_frames(image, boxes, image_size, seed, step, include_previous):
    """Return current/previous RGB crops, their (x, y) origins, and current box offsets."""
    if step not in range(3):
        raise ValueError("moving crop frame index must be 0, 1, or 2")
    if include_previous and step:
        (previous, previous_origin, _), (current, origin, offsets) = _moving_crops(
            image, boxes, image_size, seed, (step - 1, step),
        )
    else:
        (current, origin, offsets), = _moving_crops(image, boxes, image_size, seed, (step,))
        previous = previous_origin = None
    return current, previous, origin, previous_origin, offsets


def moving_crop_clip(image, boxes, image_size, seed, step):
    """Render synthetic instants from 0 through step, with each crop's origin and box offsets."""
    if step not in range(3):
        raise ValueError("moving crop frame index must be 0, 1, or 2")
    return _moving_crops(image, boxes, image_size, seed, range(step + 1))
