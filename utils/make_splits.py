"""Write recording-disjoint Apollo split lists from the existing optical export."""

import argparse
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
import json
import logging
import math
from pathlib import Path, PurePosixPath
import random
from tempfile import TemporaryDirectory

from dataloader import FRAME_NAME, IMAGE_EXTENSIONS, canonical_image_path, label_path, read_split


LOGGER = logging.getLogger("apollo.splits")
TINY_BOX_WIDTH = 0.01
SPLITS = ("train", "val", "test")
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
    official_test: bool


def _canonical_image_files(directory, pattern):
    for path in directory.glob(pattern):
        if path.suffix.lower() in IMAGE_EXTENSIONS and FRAME_NAME.fullmatch(path.stem) and path.is_file():
            yield path


def _sequence_of(image):
    return PurePosixPath(image).parent


def _has_majority_tiny_boxes(annotation_file):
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
        tiny_boxes += width < TINY_BOX_WIDTH
    return tiny_boxes * 2 > len(objects)


def _excluded_tiny_box_sequences(data_root, images):
    excluded = set()
    for sequence in sorted({_sequence_of(image) for image in images}):
        annotated = qualifying = 0
        for path in _canonical_image_files(data_root / sequence, "frame*.*"):
            result = _has_majority_tiny_boxes(label_path(data_root, path.relative_to(data_root).as_posix()))
            if result is not None:
                annotated += 1
                qualifying += result
        if qualifying * 2 > annotated:
            excluded.add(sequence)
            LOGGER.info("Excluded %s: %d/%d annotated frames have a majority of boxes under 1%% width",
                        sequence, qualifying, annotated)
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
                group, official_test = _recording(dataset, row)
            except (ValueError, TypeError, AttributeError) as error:
                raise ValueError(f"{metadata}:{line_number}: {error}") from error
            frame = Frame(image, group, official_test)
            if indexed.setdefault(image, frame) != frame:
                raise ValueError(f"Conflicting provenance for {image} in {metadata}")
    return indexed


def _frames(data_root, dataset, metadata_root, supplied):
    indexed = _provenance(dataset, metadata_root)
    groups = defaultdict(list)
    source_assignments = defaultdict(set)
    available = set()
    seen = set()
    unannotated = 0
    for path in _canonical_image_files(data_root / "images" / dataset, "*/frame*.*"):
        relative = path.relative_to(data_root).as_posix()
        stem = PurePosixPath(relative).with_suffix("")
        if stem in seen:
            raise ValueError(f"Multiple canonical images for frame {stem}. Put alternatives in variants/.")
        seen.add(stem)
        available.add(relative)
        if relative not in indexed:
            raise ValueError(f"Missing original-recording provenance for {relative}")
        frame = indexed[relative]
        source_assignments[frame.group].add(frame.official_test)
        if label_path(data_root, relative).is_file():
            groups[frame.group].append(frame)
        else:
            unannotated += 1
    if not groups:
        raise ValueError(f"No canonical labeled frames for dataset {dataset}")
    if len(indexed) != len(available):
        LOGGER.warning("%s: skipped %d provenance rows without published images", dataset, len(indexed.keys() - available))
    if unannotated:
        LOGGER.info("%s: skipped %d frames without source labels", dataset, unannotated)
    if dataset in SOURCE_WITHOUT_RECORDINGS:
        LOGGER.warning("%s has no verified recording IDs. Its published frames stay together.", dataset)
    if {False, True} in source_assignments.values():
        raise ValueError(f"{dataset} shares an original recording across its official train and test assignments")
    official_test_groups = {group for group, flags in source_assignments.items() if flags == {True}}
    if dataset == "avid" and not official_test_groups:
        raise ValueError("The selected AVID export has no verified official validation recordings for test")
    supplied_groups = {indexed[image].group for image in supplied & available}
    return groups, supplied_groups, official_test_groups


def validate_splits(data_root, lists, *, metadata_root=None, exclude_tiny_box_sequences=False):
    """Validate supplied lists in place and return their ordered relative paths."""
    if type(exclude_tiny_box_sequences) is not bool:
        raise ValueError("exclude_tiny_box_sequences must be a boolean")
    data_root = Path(data_root).absolute()
    metadata_root = Path(metadata_root) if metadata_root else data_root.with_name(f"{data_root.name}_metadata")
    if not isinstance(lists, Mapping):
        lists = {split: Path(lists) / f"{split}.txt" for split in SPLITS}
    if set(lists) != set(SPLITS):
        raise ValueError("Provide exactly one list for each of train, val, and test")
    original_paths = {split: read_split(data_root, lists[split]) for split in SPLITS}
    paths = original_paths.copy()
    excluded = set()
    if exclude_tiny_box_sequences:
        excluded = _excluded_tiny_box_sequences(data_root, (image for images in paths.values() for image in images))
        for split, images in paths.items():
            kept = [image for image in images if _sequence_of(image) not in excluded]
            if not kept:
                raise ValueError(f"The tiny-box sequence filter removed all {split} frames in {lists[split]}")
            if len(kept) != len(images):
                LOGGER.info("%s: excluded %d listed frames from tiny-box sequences", split, len(images) - len(kept))
            paths[split] = kept
    datasets = {PurePosixPath(image).parts[1] for images in original_paths.values() for image in images}
    indexed = {
        dataset: _provenance(dataset, metadata_root)
        for dataset in sorted(datasets & SUPPORTED_DATASETS)
        if (metadata_root / dataset / "provenance.jsonl").is_file()
    }
    split_by_frame = {}
    split_by_group = {}
    missing_recordings = Counter()
    missing_annotations = Counter()
    for split, images in original_paths.items():
        for image in images:
            relative = PurePosixPath(image)
            _, dataset, sequence, _ = relative.parts
            frame_key = relative.with_suffix("")
            if split_by_frame.setdefault(frame_key, split) != split:
                raise ValueError(f"Frame {image} appears in both {split_by_frame[frame_key]} and {split}")
            # Keep exported sequences intact even when some provenance rows are missing.
            groups = [("export sequence", sequence)]
            frame = indexed.get(dataset, {}).get(image)
            if frame is None:
                missing_recordings[dataset] += 1
            else:
                groups.append(("source group", frame.group))
                if frame.official_test and split != "test":
                    raise ValueError(f"Official AVID holdout frame {image} belongs in test, found in {split}")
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


def _assign(groups, *, dataset, supplied, supplied_groups, official_groups, seed, test_seed, val_fraction,
            test_fraction):
    official = official_groups & groups.keys()
    manual = supplied_groups & groups.keys()
    test = official | manual
    available = set(groups) - test
    if test_fraction is not None and dataset != "avid" and len(available) >= 3:
        test_count = min(len(available) - 2, max(1, round(len(available) * test_fraction)))
        test = _sample_groups(available, test_count, f"{test_seed}:{dataset}:test")
        available -= test
    val_count = min(len(available) - 1, max(1, round(len(available) * val_fraction))) if available else 0
    val = _sample_groups(available, val_count, f"{seed}:{dataset}:val")
    result = {"train": {}, "val": {}, "test": {}}
    for group, frames in groups.items():
        if group in test:
            split = "test"
            if group in manual and group not in official:
                frames = [frame for frame in frames if frame.image in supplied]
        else:
            split = "val" if group in val else "train"
        if frames:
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
    for split, path in paths.items():
        if path.exists() and path.read_text(encoding="utf-8") != contents[split]:
            raise FileExistsError(f"{path} already has different splits. Use a new experiment directory.")
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".splits-", dir=output_dir) as temporary:
        for split, path in paths.items():
            if not path.exists():
                staged = Path(temporary) / path.name
                staged.write_text(contents[split], encoding="utf-8")
                staged.replace(path)
    return paths


def make_splits(data_root, output_dir, *, metadata_root=None, datasets=None, seed=0, val_fraction=0.15,
                test_fraction=0.2, test_seed=0, test_list=None, smoke_groups_per_split=None,
                smoke_frames_per_group=None, exclude_tiny_box_sequences=False):
    """Select train/validation by run seed, with fixed held-out source groups.

    AVID's official validation recordings are always held out. An explicit
    test list replaces automatic test selection for the other datasets. Only
    its listed frames are scored, and their entire recordings are reserved.
    """
    if not 0 < val_fraction < 1 or not 0 < test_fraction < 1:
        raise ValueError("val_fraction and test_fraction must be between 0 and 1")
    if type(exclude_tiny_box_sequences) is not bool:
        raise ValueError("exclude_tiny_box_sequences must be a boolean")
    for limit in (smoke_groups_per_split, smoke_frames_per_group):
        if limit is not None and (type(limit) is not int or limit < 1):
            raise ValueError("Smoke caps must be positive integers")
    data_root = Path(data_root).absolute()
    metadata_root = Path(metadata_root) if metadata_root else data_root.with_name(f"{data_root.name}_metadata")
    available = {path.name for path in (data_root / "images").iterdir() if path.is_dir()}
    selected = sorted(available if datasets is None else set(datasets))
    if not selected or set(selected) - available:
        raise ValueError(f"Select existing datasets under {data_root / 'images'}. Available: {', '.join(sorted(available))}")
    supplied = set(read_split(data_root, test_list)) if test_list is not None else set()
    partitions = {split: {} for split in SPLITS}
    found = set()
    excluded = set()
    for dataset in selected:
        groups, supplied_groups, official_groups = _frames(data_root, dataset, metadata_root, supplied)
        found.update(frame.image for frames in groups.values() for frame in frames if frame.image in supplied)
        if exclude_tiny_box_sequences:
            excluded_sequences = _excluded_tiny_box_sequences(
                data_root, (frame.image for frames in groups.values() for frame in frames),
            )
            excluded.update(excluded_sequences)
            filtered_groups = {
                group: [frame for frame in frames if _sequence_of(frame.image) not in excluded_sequences]
                for group, frames in groups.items()
            }
            groups = {group: frames for group, frames in filtered_groups.items() if frames}
            if not groups:
                LOGGER.info("%s: all sequences with labeled frames were excluded", dataset)
                continue
        assignment = _assign(
            groups, dataset=dataset, supplied=supplied, supplied_groups=supplied_groups,
            official_groups=official_groups, seed=seed, test_seed=test_seed, val_fraction=val_fraction,
            test_fraction=test_fraction if test_list is None else None,
        )
        for split in SPLITS:
            partitions[split].update(assignment[split])
    removed_supplied = {image for image in supplied if _sequence_of(image) in excluded}
    if removed_supplied:
        LOGGER.info("Excluded %d supplied test frames from tiny-box sequences", len(removed_supplied))
    if supplied - found - removed_supplied:
        raise ValueError(
            f"Test list must contain labeled frames from selected datasets: {min(supplied - found - removed_supplied)}"
        )
    contents = {}
    for split, groups in partitions.items():
        frames = _selection(
            groups, split=split, seed=test_seed if split == "test" else seed,
            max_groups=smoke_groups_per_split, max_frames=smoke_frames_per_group,
        )
        if not frames:
            if exclude_tiny_box_sequences and excluded:
                raise ValueError(f"No {split} frames remain after excluding tiny-box sequences")
            raise ValueError(f"No {split} frames. Select datasets with more verified independent recording groups.")
        contents[split] = "\n".join(frames) + "\n"
        LOGGER.info("%s: %d selected frames, %d assigned recording groups", split, len(frames), len(groups))
    return _write_lists(Path(output_dir), contents)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data031226"))
    parser.add_argument("--metadata-root", type=Path)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output-dir", type=Path)
    mode.add_argument("--validate-dir", type=Path, help="Check existing train.txt, val.txt, and test.txt in place")
    parser.add_argument("--datasets", nargs="+")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--test-seed", type=int, default=0)
    parser.add_argument("--val-fraction", type=float, default=0.15)
    parser.add_argument("--test-fraction", type=float, default=0.2)
    parser.add_argument("--test-list", type=Path)
    parser.add_argument("--smoke-groups-per-split", type=int)
    parser.add_argument("--smoke-frames-per-group", type=int)
    parser.add_argument("--exclude-tiny-box-sequences", action="store_true")
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    validate_dir = vars(args).pop("validate_dir")
    if validate_dir is not None:
        paths = validate_splits(
            args.data_root, validate_dir, metadata_root=args.metadata_root,
            exclude_tiny_box_sequences=args.exclude_tiny_box_sequences,
        )
        for split, images in paths.items():
            LOGGER.info("%s: validated %d listed frames", split, len(images))
        return
    make_splits(**vars(args))


if __name__ == "__main__":
    main()
