"""Write train and validation lists without splitting sequences."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from decimal import Decimal
import fcntl
import json
import logging
import math
import os
from pathlib import Path, PurePosixPath
import random
from shutil import copy2
from tempfile import TemporaryDirectory

from dataloader import read_split
from utils.dataset_layout import DatasetLayout, FRAME_NAME, IMAGE_EXTENSIONS, canonical_image_path, label_path


LOGGER = logging.getLogger("apollo.splits")
LEGACY_TINY_BOX_PERCENT = 1.0
SPLITS = ("train", "val")
RECORDING_FIELDS = {
    # Several AOD-4 export sequences may come from one YouTube recording.
    "AOD-4": ("source", "session_id"),
    "ARD-MAV": ("source", "video_member"),
    "Cranfield-Synthetic": ("subset",),
    "DroneDetectionData-training": ("source", "sequence"),
    "LRDD_v1": ("source", "sequence_id"),
    # Environments and sorties keep synchronized camera views together.
    "MIDGARD": ("source", "environment"),
    "MMFW-UAV": ("sortie",),
}
SOURCE_WITHOUT_RECORDINGS = {"DUT-Anti-UAV", "UB-SOD"}
SUPPORTED_DATASETS = {*RECORDING_FIELDS, *SOURCE_WITHOUT_RECORDINGS, "avid"}


@dataclass(frozen=True)
class Frame:
    image: str
    group: str
    official_holdout: bool


def _canonical_image_files(directory, pattern):
    for path in directory.glob(pattern):
        if path.suffix.lower() in IMAGE_EXTENSIONS and FRAME_NAME.fullmatch(path.stem) and path.is_file():
            yield path


def _sequence_of(image):
    return PurePosixPath(image).parent


def _tiny_box_width_fraction(percentage):
    if isinstance(percentage, bool):
        percentage = LEGACY_TINY_BOX_PERCENT if percentage else 0
    if type(percentage) not in (int, float) or not 0 <= percentage <= 100:
        raise ValueError("exclude_tiny_box_sequences must be a percentage between 0 and 100")
    # Scale in decimal so boxes exactly at the configured cutoff stay outside the count.
    return float(Decimal(str(percentage)).scaleb(-2))


def _has_majority_tiny_boxes(annotation_file, width_fraction):
    try:
        objects = json.loads(annotation_file.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None
    except (ValueError, UnicodeError) as error:
        raise ValueError(f"Invalid label JSON: {annotation_file}") from error
    if not isinstance(objects, dict):
        raise ValueError(f"Expected a JSON object in {annotation_file}")
    tiny_boxes = 0
    for key, item in objects.items():
        try:
            width = item["bbox"][2]
        except (TypeError, KeyError, IndexError) as error:
            raise ValueError(f"Invalid {key} bounding box in {annotation_file}") from error
        if type(width) not in (int, float) or not math.isfinite(width) or not 0 < width <= 1:
            raise ValueError(f"Invalid {key} normalized bounding-box width in {annotation_file}: {width!r}")
        tiny_boxes += width < width_fraction
    return tiny_boxes * 2 > len(objects)


def _excluded_tiny_box_sequences(data_root, images, width_fraction):
    excluded = set()
    for sequence in sorted({_sequence_of(image) for image in images}):
        annotated = qualifying = 0
        for path in _canonical_image_files(data_root / sequence, "frame*.*"):
            annotation = label_path(data_root, path.relative_to(data_root).as_posix())
            result = _has_majority_tiny_boxes(annotation, width_fraction)
            if result is not None:
                annotated += 1
                qualifying += result
        if qualifying * 2 > annotated:
            excluded.add(sequence)
            LOGGER.debug("Excluded %s: %d/%d annotated frames have a majority of boxes under %g%% width",
                         sequence, qualifying, annotated, width_fraction * 100)
    return excluded


def _required_string(value, field):
    if not isinstance(value, str) or not value:
        raise ValueError(f"Missing source identity field {field!r}")
    return value


def _recording(dataset, row):
    if dataset == "avid":
        split = _required_string(row.get("source_split"), "source_split")
        if split not in {"train", "val"}:
            raise ValueError(f"Unexpected official AVID split {split!r}")
        return _required_string(row.get("video_id"), "video_id"), split == "val"
    if dataset in SOURCE_WITHOUT_RECORDINGS:
        # Their published still-image provenance does not establish which
        # original recordings the images came from.
        return "whole dataset", False
    if dataset not in RECORDING_FIELDS:
        raise ValueError(f"No original-recording policy for dataset {dataset!r}")
    value = row
    fields = RECORDING_FIELDS[dataset]
    for field in fields:
        value = value.get(field, {})
    return _required_string(value, ".".join(fields)), False


def _provenance(dataset, metadata_root):
    metadata = metadata_root / dataset / "provenance.jsonl"
    if not metadata.is_file():
        raise FileNotFoundError(f"Cannot verify original recordings for {dataset}: missing {metadata}")
    indexed = {}
    with metadata.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                raw = _required_string(row.get("image_file", row.get("image")), "image_file")
                relative = raw.removeprefix("images/").removeprefix(f"{dataset}/")
                parts = PurePosixPath(relative).parts
                if len(parts) == 3 and parts[1] == "variants":
                    continue
                image = canonical_image_path(f"images/{dataset}/{relative}").as_posix()
                group, official_holdout = _recording(dataset, row)
            except (ValueError, TypeError, AttributeError) as error:
                raise ValueError(f"{metadata}:{line_number}: {error}") from error
            frame = Frame(image, group, official_holdout)
            if indexed.setdefault(image, frame) != frame:
                raise ValueError(f"Conflicting provenance for {image} in {metadata}")
    return indexed


def _frames(layout, dataset, *, include_avid_holdout=False):
    indexed = _provenance(dataset, layout.metadata_root)
    groups = defaultdict(list)
    source_assignments = defaultdict(set)
    available = set()
    seen = set()
    unannotated = 0
    holdout = 0
    for path in _canonical_image_files(layout.train_images / dataset, "*/frame*.*"):
        relative = path.relative_to(layout.root).as_posix()
        stem = PurePosixPath(relative).with_suffix("")
        if stem in seen:
            raise ValueError(f"Multiple canonical images for frame {stem}. Put alternatives in variants/.")
        seen.add(stem)
        original = layout.original_image(relative)
        available.add(original)
        if original not in indexed:
            raise ValueError(f"Missing original-recording provenance for {relative}")
        frame = indexed[original]
        source_assignments[frame.group].add(frame.official_holdout)
        if frame.official_holdout and not include_avid_holdout:
            holdout += 1
        elif label_path(layout.root, relative).is_file():
            groups[frame.group].append(Frame(relative, frame.group, frame.official_holdout))
        else:
            unannotated += 1
    if {False, True} in source_assignments.values():
        raise ValueError(f"{dataset} shares an original recording across its official train and holdout assignments")
    if len(indexed) != len(available):
        moved_to_test = {old.as_posix() for old, current in layout.published.items() if current.parts[0] == "test"}
        missing = indexed.keys() - available - moved_to_test
        if missing:
            LOGGER.warning("%s: skipped %d provenance rows without published images", dataset, len(missing))
    return groups, len(available), unannotated, holdout


def validate_splits(data_root, lists, *, metadata_root=None, exclude_tiny_box_sequences=0,
                    include_avid_holdout=False):
    """Validate train/val in place, ignoring any legacy test list in a directory."""
    width_fraction = _tiny_box_width_fraction(exclude_tiny_box_sequences)
    layout = DatasetLayout(data_root, metadata_root)
    data_root = layout.root
    metadata_root = layout.metadata_root
    if not isinstance(lists, Mapping):
        lists = {split: Path(lists) / f"{split}.txt" for split in SPLITS}
    if set(lists) != set(SPLITS):
        raise ValueError("Provide exactly one train list and one val list")
    original_paths = {
        split: read_split(data_root, lists[split], split=split, metadata_root=metadata_root) for split in SPLITS
    }
    paths = original_paths.copy()
    excluded = set()
    if width_fraction:
        images = (image for entries in paths.values() for image in entries)
        excluded = _excluded_tiny_box_sequences(data_root, images, width_fraction)
        for split, images in paths.items():
            kept = [image for image in images if _sequence_of(image) not in excluded]
            if not kept:
                raise ValueError(f"The tiny-box sequence filter removed all {split} frames in {lists[split]}")
            if len(kept) != len(images):
                LOGGER.info("%s: excluded %d listed frames from tiny-box sequences", split, len(images) - len(kept))
            paths[split] = kept
    datasets = {PurePosixPath(image).parts[-3] for images in original_paths.values() for image in images}
    indexed = {
        dataset: _provenance(dataset, metadata_root)
        for dataset in sorted(datasets & SUPPORTED_DATASETS)
        if (metadata_root / dataset / "provenance.jsonl").is_file()
    }
    avid_holdout = {frame.group for frame in indexed.get("avid", {}).values() if frame.official_holdout}
    split_by_frame = {}
    split_by_group = {}
    missing_recordings = Counter()
    missing_annotations = Counter()
    for split, images in original_paths.items():
        for image in images:
            relative = PurePosixPath(image)
            dataset, sequence, _ = relative.parts[-3:]
            frame_key = relative.with_suffix("")
            if split_by_frame.setdefault(frame_key, split) != split:
                raise ValueError(f"Frame {image} appears in both {split_by_frame[frame_key]} and {split}")
            # Keep exported sequences intact even when some provenance rows are missing.
            groups = [("export sequence", sequence)]
            frame = indexed.get(dataset, {}).get(layout.original_image(image))
            if frame is None:
                missing_recordings[dataset] += 1
            else:
                groups.append(("source group", frame.group))
                if not include_avid_holdout and dataset == "avid" and frame.group in avid_holdout:
                    raise ValueError(f"Official AVID holdout frame {image} must stay outside train and val, found in {split}")
            for kind, group in groups:
                other_split, other_image = split_by_group.setdefault((dataset, kind, group), (split, image))
                if other_split != split:
                    raise ValueError(
                        f"{dataset} {kind} {group!r} crosses splits: {other_image} ({other_split}) and {image} ({split})"
                    )
            if _sequence_of(image) not in excluded and not label_path(data_root, image).is_file():
                missing_annotations[split] += 1
    for dataset, count in sorted(missing_recordings.items()):
        LOGGER.warning(
            "%s: original recordings cannot be verified for %d listed frames. Checked export sequences only for them.",
            dataset, count,
        )
    for split, count in missing_annotations.items():
        LOGGER.warning("%s: %d listed frames without source annotations will be masked", split, count)
    return paths


def _sample_groups(names, count, seed):
    return set(random.Random(seed).sample(sorted(names), count))


def _frame_order(frame):
    path = PurePosixPath(frame.image)
    return path.parent.as_posix(), int(path.stem.removeprefix("frame"))


def _keep_sequences_together(groups):
    """Join groups that share a published sequence before assigning either split."""
    parents = {group: group for group in groups}

    def root(group):
        while parents[group] != group:
            parents[group] = parents[parents[group]]
            group = parents[group]
        return group

    sequence_groups = {}
    for group, frames in groups.items():
        for frame in frames:
            sequence = frame.image.rsplit("/", 1)[0]
            first_group = sequence_groups.setdefault(sequence, group)
            if first_group != group:
                first, second = sorted((root(first_group), root(group)))
                parents[second] = first

    combined = defaultdict(list)
    for group, frames in groups.items():
        combined[root(group)].extend(frames)
    return combined


def _assign(groups, *, dataset, seed, val_fraction):
    groups = _keep_sequences_together(groups)
    val_count = min(len(groups) - 1, max(1, round(len(groups) * val_fraction))) if groups else 0
    val = _sample_groups(groups, val_count, f"{seed}:{dataset}:val")
    result = {split: {} for split in SPLITS}
    for group, frames in groups.items():
        split = "val" if group in val else "train"
        result[split][(dataset, group)] = sorted(frames, key=_frame_order)
    return result


def _selection(groups, *, split, seed, max_groups, max_frames):
    keys = sorted(groups)
    if max_groups is not None and len(keys) > max_groups:
        keys = sorted(_sample_groups(keys, max_groups, f"{seed}:smoke:{split}"))
    selected = []
    for key in keys:
        frames = groups[key]
        if max_frames is not None and len(frames) > max_frames:
            frames = [frames[index * len(frames) // max_frames] for index in range(max_frames)]
        selected.extend(frame.image for frame in frames)
    return selected


def _write_lists(output_dir, contents):
    paths = {split: output_dir / f"{split}.txt" for split in SPLITS}
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".splits-", dir=output_dir) as temporary:
        staging = Path(temporary)
        for split, path in paths.items():
            (staging / path.name).write_text(contents[split], encoding="utf-8")

        directory = os.open(output_dir, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(directory, fcntl.LOCK_EX)
            backups = {}
            for path in paths.values():
                if path.exists() or path.is_symlink():
                    backups[path] = staging / f"previous-{path.name}"
                    copy2(path, backups[path], follow_symlinks=False)

            replaced = []
            try:
                for path in paths.values():
                    (staging / path.name).replace(path)
                    replaced.append(path)
            except OSError:
                for path in replaced:
                    if path in backups:
                        backups[path].replace(path)
                    else:
                        path.unlink()
                raise
        finally:
            os.close(directory)
    return paths


def make_splits(data_root, output_dir, *, metadata_root=None, datasets=None, seed=0, val_fraction=0.15,
                smoke_groups_per_split=None, smoke_frames_per_group=None, exclude_tiny_box_sequences=0,
                include_avid_holdout=False):
    """Select train and validation recordings by run seed.

    Reserve AVID's official validation recordings by default. With
    include_avid_holdout, assign them alongside the other recordings.
    """
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    width_fraction = _tiny_box_width_fraction(exclude_tiny_box_sequences)
    for limit in (smoke_groups_per_split, smoke_frames_per_group):
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("Smoke caps must be positive integers")
    layout = DatasetLayout(data_root, metadata_root)
    data_root = layout.root
    available = {path.name for path in layout.train_images.iterdir() if path.is_dir()}
    selected = sorted(available if datasets is None else set(datasets))
    if not selected or set(selected) - available:
        raise ValueError(f"Select existing datasets under {layout.train_images}. Available: {', '.join(sorted(available))}")
    LOGGER.info("Split seed %s, validation target %g%%%s", seed, val_fraction * 100,
                ", including AVID official validation" if include_avid_holdout and "avid" in selected else "")
    partitions = {split: {} for split in SPLITS}
    dataset_counts = {}
    excluded = set()
    for dataset in selected:
        groups, total, unannotated, holdout = _frames(
            layout, dataset, include_avid_holdout=include_avid_holdout,
        )
        dataset_counts[dataset] = (total, unannotated, holdout)
        if width_fraction and groups:
            images = (frame.image for frames in groups.values() for frame in frames)
            excluded_sequences = _excluded_tiny_box_sequences(data_root, images, width_fraction)
            excluded.update(excluded_sequences)
            filtered_groups = {
                group: [frame for frame in frames if _sequence_of(frame.image) not in excluded_sequences]
                for group, frames in groups.items()
            }
            groups = {group: frames for group, frames in filtered_groups.items() if frames}
        assignment = _assign(groups, dataset=dataset, seed=seed, val_fraction=val_fraction)
        for split, assigned in assignment.items():
            partitions[split].update(assigned)
    if smoke_groups_per_split is not None or smoke_frames_per_group is not None:
        LOGGER.info("Smoke limits: %s groups per split, %s images per group",
                    smoke_groups_per_split or "unlimited", smoke_frames_per_group or "unlimited")
    contents = {}
    split_counts = {}
    for split, groups in partitions.items():
        frames = _selection(
            groups, split=split, seed=seed,
            max_groups=smoke_groups_per_split, max_frames=smoke_frames_per_group,
        )
        if not frames:
            if width_fraction and excluded:
                raise ValueError(f"No {split} frames remain after excluding tiny-box sequences")
            raise ValueError(f"No {split} frames. Select datasets with more independent sequences.")
        contents[split] = "\n".join(frames) + "\n"
        counts = defaultdict(Counter)
        for image in frames:
            dataset, sequence, _ = PurePosixPath(image).parts[-3:]
            counts[dataset][sequence] += 1
        split_counts[split] = counts
    for dataset, (total, unannotated, holdout) in dataset_counts.items():
        train, val = split_counts["train"][dataset], split_counts["val"][dataset]
        LOGGER.info("%s: total %d images; train %d images, %d seq; val %d images, %d seq%s%s",
                    dataset, total, sum(train.values()), len(train), sum(val.values()), len(val),
                    f"; {unannotated} unlabeled" if unannotated else "",
                    f"; {holdout} reserved" if holdout else "")
    return _write_lists(Path(output_dir), contents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data031226"))
    parser.add_argument("--metadata-root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path, help="Write or replace train.txt and val.txt in this directory")
    mode.add_argument("--validate-dir", type=Path, help="Check existing train.txt and val.txt in place")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--include-avid-holdout", action="store_true",
                        help="Allow AVID's official validation sequences in train and val")
    parser.add_argument("--smoke-groups-per-split", type=int)
    parser.add_argument("--smoke-frames-per-group", type=int)
    parser.add_argument("--exclude-tiny-box-sequences", nargs="?", type=float, default=0,
                        const=LEGACY_TINY_BOX_PERCENT, metavar="PERCENT",
                        help="Box width threshold as a percentage of original image width (0 disables)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    validate_dir = vars(args).pop("validate_dir")
    if validate_dir is not None:
        paths = validate_splits(
            args.data_root, validate_dir, metadata_root=args.metadata_root,
            exclude_tiny_box_sequences=args.exclude_tiny_box_sequences,
            include_avid_holdout=args.include_avid_holdout,
        )
        for split, images in paths.items():
            LOGGER.info("%s: validated %d listed frames", split, len(images))
        return
    make_splits(**vars(args))


if __name__ == "__main__":
    main()
