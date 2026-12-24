"""Move the local optical export into train and test, with an undo journal."""

import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
from tempfile import NamedTemporaryFile


SEED = 20261205
MIN_TEST_FRAMES = 6
MAX_TEST_FRAMES = 50
EXPECTED_TEST_IMAGES = 1017
MODALITIES = {
    "images": "images",
    "bounding_box_class": "bounding_box_classes",
    "heatmaps": "heatmap",
}
SELECTION = {
    "AOD-4": (
        "yt_Sxllj6Q8kis", "yt_cDIM2IhFnHU", "yt_yYCWG5RrinY", "yt_FA7tylomWQg",
        "yt_DHnviIET3Uk",
    ),
    "ARD-MAV": ("phantom06", "phantom28", "phantom47"),
    "DroneDetectionData-training": ("disorder", "meadow", "city"),
    "LRDD_v1": ("DRONE_008", "DRONE_020 - Trim", "DRONE_013 - Trim"),
    "MIDGARD": ("urban__appartment-buildings",),
    "MMFW-UAV": tuple(
        f"Fixed-wing-UAV-A-prime__{view}__{sensor}"
        for view in ("Bottom_Up", "Horizontal", "Top_Down")
        for sensor in ("Wide", "Zoom")
    ),
    "avid": ("DRONE_089199", "BIRD_03897"),
}
FRAME = re.compile(r"frame(0|[1-9][0-9]*)")
VARIANT = re.compile(r"frame(0|[1-9][0-9]*)(_variant[1-9][0-9]*)")
IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg"}
JOURNAL_NAME = ".split_migration_journal.json"
STAGE_NAME = ".split_migration_stage"
MANIFEST_NAME = "split_manifest.json"
PHASES = ("roots", "stage", "publish")


def _edge(dataset, sequence, seed):
    group = sequence.rsplit("__", 1)[0] if dataset == "MMFW-UAV" else sequence
    digest = hashlib.sha256(f"{seed}:{dataset}:{group}:edge".encode()).digest()
    return "first" if digest[0] % 2 == 0 else "last"


def _layout(root, split=None):
    if split is None:
        return {name: root / name for name in MODALITIES}
    return {old: root / split / new for old, new in MODALITIES.items()}


def _inventory(layouts):
    counts = Counter()
    fingerprints = {}
    labels_classes = set()
    for split, layout in layouts.items():
        paired = {}
        for modality, directory in layout.items():
            if not directory.is_dir() or directory.is_symlink():
                raise ValueError(f"Expected a local modality directory: {directory}")
            tokens = []
            frames = set()
            for current, dirs, files in os.walk(directory):
                location = Path(current)
                for name in dirs:
                    if (location / name).is_symlink():
                        raise ValueError(f"Dataset directory symlink: {location / name}")
                for name in files:
                    path = location / name
                    if path.is_symlink() or not path.is_file():
                        raise ValueError(f"Expected a local regular file: {path}")
                    stat = path.stat()
                    tokens.append((stat.st_dev, stat.st_ino, stat.st_size))
                    relative = path.relative_to(directory)
                    if modality == "heatmaps" or name.startswith("."):
                        counts[f"{modality}:other"] += 1
                        continue
                    variant = len(relative.parts) == 4 and relative.parts[2] == "variants"
                    valid_depth = len(relative.parts) == 3 or variant
                    if modality == "images":
                        valid_extension = path.suffix.lower() in IMAGE_EXTENSIONS
                    else:
                        valid_extension = path.suffix == ".json"
                    if not valid_depth or not valid_extension or not (
                        VARIANT if variant else FRAME
                    ).fullmatch(path.stem):
                        raise ValueError(f"Unrecognized export file: {path}")
                    frame_key = relative.with_suffix("").as_posix()
                    if frame_key in frames:
                        raise ValueError(f"Duplicate {modality} frame: {path}")
                    frames.add(frame_key)
                    counts[f"{modality}:{'variant' if variant else 'primary'}"] += 1
                    if modality == "bounding_box_class":
                        objects = json.loads(path.read_text(encoding="utf-8"))
                        if not isinstance(objects, dict):
                            raise ValueError(f"Expected a label object: {path}")
                        labels_classes.update(obj["class"] for obj in objects.values())
            fingerprints.setdefault(modality, []).extend(tokens)
            paired[modality] = frames
        unpaired = paired["bounding_box_class"] - paired["images"]
        if unpaired:
            raise ValueError(f"Annotation without matching image in {split}: {min(unpaired)}")
        for key in paired["images"]:
            if "/variants/" not in key:
                continue
            sequence, variant = key.rsplit("/variants/", 1)
            primary = variant.split("_variant", 1)[0]
            if f"{sequence}/{primary}" not in paired["images"]:
                raise ValueError(f"Variant without a canonical frame in {split}: {key}")
    digests = {}
    for modality, tokens in fingerprints.items():
        fingerprint = hashlib.sha256()
        for token in sorted(tokens):
            fingerprint.update(f"{token[0]}:{token[1]}:{token[2]}\n".encode())
        digests[modality] = fingerprint.hexdigest()
    return {
        "counts": dict(counts),
        "fingerprints": digests,
        "classes": sorted(labels_classes),
    }


def _check_classes(root, inventory):
    registry = (root / "classes.txt").read_text(encoding="utf-8").splitlines()
    if registry != inventory["classes"]:
        raise ValueError("classes.txt differs from the sorted classes in the published labels")


def _frame_index(path):
    pattern = VARIANT if path.parent.name == "variants" else FRAME
    match = pattern.fullmatch(path.stem)
    if match is None:
        raise ValueError(f"Unrecognized frame name: {path}")
    return int(match[1]), match[2] if pattern is VARIANT else ""


def _sequence_folders(root, dataset, sequence, ranges, moves, final_dirs, image_paths, variant_paths):
    folders = []
    for modality, new_modality in MODALITIES.items():
        relative = PurePosixPath(modality, dataset, sequence)
        source = root / relative
        if modality in {"images", "heatmaps"} and not source.is_dir():
            raise ValueError(f"Missing selected sequence directory: {source}")
        for split in ranges:
            final_dirs.add(f"{split}/{new_modality}/{dataset}/{sequence}")
        if "train" in ranges and not source.parent.is_dir():
            final_dirs.add(f"train/{new_modality}/{dataset}")
        if not source.is_dir():
            continue
        folders.append(relative.as_posix())
        for current, dirs, files in os.walk(source):
            directory = Path(current)
            if directory != source and directory.relative_to(source).parts != ("variants",):
                raise ValueError(f"Unexpected selected sequence subdirectory: {directory}")
            if directory != source and not dirs and not files:
                split = "train" if "train" in ranges else "test"
                final_dirs.add(f"{split}/{new_modality}/{dataset}/{sequence}/variants")
            for name in sorted(files):
                path = directory / name
                variant = directory != source
                hidden = name.startswith(".")
                if hidden:
                    split = "train" if "train" in ranges else "test"
                    output_name = name
                else:
                    index, variant_suffix = _frame_index(path)
                    split = next((key for key, frames in ranges.items() if index in frames), None)
                    if split is None:
                        raise ValueError(f"Sidecar without a selected sequence frame: {path}")
                    output_name = f"frame{index - ranges[split].start}{variant_suffix}{path.suffix}"
                parent = PurePosixPath(split, new_modality, dataset, sequence)
                if variant:
                    parent /= "variants"
                    final_dirs.add(parent.as_posix())
                target = (parent / output_name).as_posix()
                old = path.relative_to(root).as_posix()
                moves.append([old, target])
                if modality == "images" and not hidden:
                    (variant_paths if variant else image_paths)[old] = target
    return folders


def build_plan(root, metadata, *, selection=SELECTION, seed=SEED, min_frames=MIN_TEST_FRAMES,
               max_frames=MAX_TEST_FRAMES,
               expected_test_images=None):
    """Build and verify a relocation plan without writing to disk."""
    if not 1 <= min_frames <= max_frames:
        raise ValueError("The test frame bounds must satisfy 1 <= minimum <= maximum")
    for item in ("train", "test", "test.txt"):
        if (root / item).exists():
            raise ValueError(f"Destination already exists: {root / item}")
    for item in (MANIFEST_NAME, STAGE_NAME):
        if (metadata / item).exists():
            raise ValueError(f"Destination already exists: {metadata / item}")
    if not metadata.is_dir() or root.stat().st_dev != metadata.stat().st_dev:
        raise ValueError("The existing dataset and metadata directories must share a filesystem")
    inventory = _inventory({"pre-migration": _layout(root)})
    _check_classes(root, inventory)

    entries = []
    final_dirs = {f"{split}/{modality}" for split in ("train", "test") for modality in MODALITIES.values()}
    folders = []
    moves = []
    image_paths = {}
    variant_paths = {}
    for dataset, sequences in sorted(selection.items()):
        for sequence in sorted(sequences):
            directory = root / "images" / dataset / sequence
            indices = sorted(
                int(path.stem.removeprefix("frame"))
                for path in directory.iterdir()
                if path.suffix.lower() in IMAGE_EXTENSIONS and FRAME.fullmatch(path.stem)
            )
            if not indices or indices != list(range(len(indices))):
                raise ValueError(f"Expected consecutive source frames beginning at frame0: {directory}")
            size = len(indices)
            count = min(max_frames, size)
            if count < min_frames:
                raise ValueError(f"Selected sequence has fewer than {min_frames} frames: {directory}")
            edge = _edge(dataset, sequence, seed) if count < size else "whole"
            if edge == "whole":
                ranges = {"test": range(size)}
            elif edge == "first":
                ranges = {"test": range(count), "train": range(count, size)}
            else:
                ranges = {"train": range(size - count), "test": range(size - count, size)}
            entry = {
                "dataset": dataset,
                "sequence": sequence,
                "edge": edge,
            }
            for split, frames in ranges.items():
                entry[split] = {
                    "original_first": frames.start,
                    "original_last": frames.stop - 1,
                    "frames": len(frames),
                }
            entries.append(entry)
            folders.extend(
                _sequence_folders(root, dataset, sequence, ranges, moves, final_dirs, image_paths, variant_paths)
            )

    if not entries or len(moves) != len({target for _, target in moves}):
        raise ValueError("Empty selection or conflicting migration destinations")
    test_paths = [
        new for _, new in sorted(
            image_paths.items(),
            key=lambda item: (PurePosixPath(item[0]).parent, _frame_index(PurePosixPath(item[0]))[0]),
        )
        if new.startswith("test/")
    ]
    if expected_test_images is not None and len(test_paths) != expected_test_images:
        raise ValueError(f"Expected {expected_test_images} test frames, found {len(test_paths)}")
    manifest = {"schema_version": 1, "seed": seed, "sequences": entries, "image_paths": image_paths}
    if variant_paths:
        manifest["variant_image_paths"] = variant_paths
    return {
        "root": str(root),
        "metadata": str(metadata),
        "phase": "roots",
        "direction": "apply",
        "original_inventory": inventory,
        "manifest": manifest,
        "test_paths": test_paths,
        "folders": folders,
        "moves": moves,
        "final_dirs": sorted(final_dirs),
    }


def _atomic_write(path, content):
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
        finally:
            temporary.unlink(missing_ok=True)


def _json_text(value):
    return json.dumps(value, ensure_ascii=False, separators=(",", ":")) + "\n"


def _write_journal(metadata, journal):
    _atomic_write(metadata / JOURNAL_NAME, _json_text(journal))


def _load_journal(root, metadata):
    path = metadata / JOURNAL_NAME
    if not path.exists():
        return None
    journal = json.loads(path.read_text(encoding="utf-8"))
    if (journal["root"], journal["metadata"]) != (str(root), str(metadata)):
        raise ValueError(f"Journal belongs to a different dataset location: {path}")
    return journal


@contextmanager
def _lock(metadata):
    with (metadata / ".split_migration.lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def _rename(source, target):
    """Apply one idempotent rename within a phase with disjoint sources and destinations."""
    source_exists = os.path.lexists(source)
    target_exists = os.path.lexists(target)
    if source_exists == target_exists:
        raise ValueError(f"Ambiguous rename state: {source} -> {target}")
    if source_exists:
        target.parent.mkdir(parents=True, exist_ok=True)
        source.rename(target)


def _relocate(root, metadata, journal, phase, *, rollback=False):
    stage = metadata / STAGE_NAME
    if phase == "roots":
        old = _layout(root)
        new = _layout(root, "train")
        pairs = [(old[modality], new[modality]) for modality in MODALITIES]
    elif phase == "stage":
        pairs = []
        for folder in journal["folders"]:
            modality, dataset, sequence = PurePosixPath(folder).parts
            pairs.append((root / "train" / MODALITIES[modality] / dataset / sequence, stage / folder))
    else:
        pairs = [(stage / source, root / target) for source, target in journal["moves"]]
    if phase == "publish" and not rollback:
        for directory in journal["final_dirs"]:
            (root / directory).mkdir(parents=True, exist_ok=True)
    for source, target in pairs:
        if rollback:
            _rename(target, source)
        else:
            _rename(source, target)


def _published_files(root, metadata, journal):
    return {
        root / "test.txt": "\n".join(journal["test_paths"]) + "\n",
        metadata / MANIFEST_NAME: _json_text(journal["manifest"]),
    }


def _publish_files(root, metadata, journal):
    for path, expected in _published_files(root, metadata, journal).items():
        if path.exists():
            if path.read_text(encoding="utf-8") != expected:
                raise ValueError(f"Migration output already contains different data: {path}")
        else:
            _atomic_write(path, expected)


def _verify_dataset(root, journal):
    layouts = {split: _layout(root, split) for split in ("train", "test")}
    actual = _inventory(layouts)
    if actual != journal["original_inventory"]:
        raise ValueError(f"Published inventory differs from the original: {actual}")
    _check_classes(root, actual)
    for source, target in journal["moves"]:
        if not (root / target).is_file():
            raise ValueError(f"Missing output for {source}: {target}")
    actual_test_paths = {
        path.relative_to(root).as_posix()
        for path in layouts["test"]["images"].glob("*/*/*")
        if path.suffix.lower() in IMAGE_EXTENSIONS and FRAME.fullmatch(path.stem) and path.is_file()
    }
    if actual_test_paths != set(journal["test_paths"]):
        raise ValueError("Published test images differ from the planned test list")


def _verify_outputs(root, metadata, journal):
    for path, expected in _published_files(root, metadata, journal).items():
        if not path.is_file() or path.read_text(encoding="utf-8") != expected:
            raise ValueError(f"Published migration metadata differs from the journal: {path}")


def _apply(root, metadata, journal):
    if journal["direction"] == "rollback":
        raise ValueError("Rollback is in progress. Rerun with --rollback to finish it.")
    if journal["phase"] == "done":
        _verify_dataset(root, journal)
        _verify_outputs(root, metadata, journal)
        return
    for phase, next_phase in zip(PHASES, (*PHASES[1:], "verify")):
        if journal["phase"] != phase:
            continue
        _relocate(root, metadata, journal, phase)
        journal["phase"] = next_phase
        _write_journal(metadata, journal)
    _verify_dataset(root, journal)
    _publish_files(root, metadata, journal)
    _verify_outputs(root, metadata, journal)
    journal["phase"] = "done"
    _write_journal(metadata, journal)


def _remove_empty_dirs(directories):
    for directory in sorted(set(directories), key=lambda path: (len(path.parts), str(path)), reverse=True):
        if directory.is_dir():
            directory.rmdir()


def _publish_dirs(root, journal):
    created = [
        root / path for path in journal["final_dirs"]
        if path.startswith("train/") and len(PurePosixPath(path).parts) > 2
    ]
    test = root / "test"
    test_dirs = [root / path for path in journal["final_dirs"] if path.startswith("test/")]
    return set(created + test_dirs) | {
        parent for path in test_dirs for parent in path.parents if parent == test or test in parent.parents
    }


def _check_rollback_outputs(root, journal):
    expected = {root / target for _, target in journal["moves"]}
    directories = _publish_dirs(root, journal)
    for directory in directories:
        if directory.is_dir():
            for path in directory.iterdir():
                if path not in directories and path not in expected:
                    raise ValueError(f"Preserving a file added after migration: {path}")


def _rollback(root, metadata, journal):
    published = _published_files(root, metadata, journal)
    for path, expected in published.items():
        if path.exists() and path.read_text(encoding="utf-8") != expected:
            raise ValueError(f"Preserving modified migration metadata: {path}")
    if journal["phase"] in ("verify", "done"):
        journal["phase"] = "publish"
    if journal["phase"] == "publish":
        _check_rollback_outputs(root, journal)
    journal["direction"] = "rollback"
    _write_journal(metadata, journal)
    for phase, previous_phase in zip(reversed(PHASES), ("stage", "roots", "rolled_back")):
        if journal["phase"] != phase:
            continue
        _relocate(root, metadata, journal, phase, rollback=True)
        if phase == "publish":
            _remove_empty_dirs(_publish_dirs(root, journal))
        journal["phase"] = previous_phase
        _write_journal(metadata, journal)
    for path in published:
        path.unlink(missing_ok=True)
    stage = metadata / STAGE_NAME
    if stage.is_dir():
        _remove_empty_dirs([stage, *(path for path in stage.rglob("*") if path.is_dir())])
    _remove_empty_dirs([root / "train", root / "test"])
    (metadata / JOURNAL_NAME).unlink()


def _report(journal):
    by_dataset = Counter()
    by_edge = Counter()
    for entry in journal["manifest"]["sequences"]:
        by_dataset[entry["dataset"]] += entry["test"]["frames"]
        by_edge[entry["edge"]] += 1
    print(json.dumps({
        "test_images": len(journal["test_paths"]),
        "test_images_by_dataset": dict(by_dataset),
        "sequences_by_edge": dict(by_edge),
        "original_inventory": journal["original_inventory"]["counts"],
    }, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data031226"))
    parser.add_argument("--metadata-root", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="Check the source and print the planned counts")
    mode.add_argument("--apply", action="store_true", help="Apply or resume the migration")
    mode.add_argument("--verify", action="store_true", help="Verify the completed migration")
    mode.add_argument("--rollback", action="store_true", help="Restore the old directory layout")
    args = parser.parse_args()
    root = args.data_root.resolve()
    metadata = (args.metadata_root or root.with_name(root.name + "_metadata")).resolve()
    if not (args.apply or args.verify or args.rollback):
        _report(build_plan(root, metadata, expected_test_images=EXPECTED_TEST_IMAGES))
        return
    with _lock(metadata):
        journal = _load_journal(root, metadata)
        if args.apply:
            if journal is None:
                journal = build_plan(root, metadata, expected_test_images=EXPECTED_TEST_IMAGES)
                _write_journal(metadata, journal)
            _apply(root, metadata, journal)
            _report(journal)
        elif journal is None:
            raise SystemExit(f"No migration journal in {metadata}")
        elif args.verify:
            if journal["direction"] != "apply" or journal["phase"] != "done":
                raise SystemExit("Migration is incomplete")
            _verify_dataset(root, journal)
            _verify_outputs(root, metadata, journal)
            _report(journal)
        else:
            _rollback(root, metadata, journal)
            print(f"Restored the original layout at {root}")


if __name__ == "__main__":
    main()
