"""Paths and frame identities for flat and train/test optical datasets."""

from functools import cached_property
import json
from pathlib import Path, PurePosixPath
import re


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
FRAME_NAME = re.compile(r"frame(0|[1-9][0-9]*)")


def canonical_image_path(value):
    value = str(value)
    path = PurePosixPath(value)
    parts = path.parts
    flat = len(parts) == 4 and parts[0] == "images"
    partitioned = len(parts) == 5 and parts[0] in {"train", "test"} and parts[1] == "images"
    if (
        not (flat or partitioned) or ".." in parts or path.suffix.lower() not in IMAGE_EXTENSIONS
        or not FRAME_NAME.fullmatch(path.stem) or "\\" in value or path.as_posix() != value
    ):
        raise ValueError(f"Expected [train/ or test/]images/<dataset>/<sequence>/frameN.<ext>, got {value!r}")
    return path


class DatasetLayout:
    def __init__(self, data_root, metadata_root=None):
        self.root = Path(data_root).absolute()
        self.metadata_root = (
            Path(metadata_root).absolute() if metadata_root else self.root.parent / f"{self.root.name}_metadata"
        )
        self.partitioned = any((self.root / lane / "images").is_dir() for lane in ("train", "test"))
        self.train_images = self.root / ("train/images" if self.partitioned else "images")

    @property
    def manifest_path(self):
        return self.metadata_root / "split_manifest.json"

    @cached_property
    def published(self):
        if not self.partitioned:
            return {}
        raw = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict) or raw.get("schema_version") != 1 or not isinstance(raw.get("image_paths"), dict):
            raise ValueError(f"Invalid split manifest: {self.manifest_path}")
        published = {}
        for old, new in raw["image_paths"].items():
            original = canonical_image_path(old)
            current = canonical_image_path(new)
            if (len(original.parts) != 4 or len(current.parts) != 5
                    or original.parts[-3:-1] != current.parts[-3:-1] or original.suffix != current.suffix):
                raise ValueError(f"Invalid frame mapping in {self.manifest_path}: {old!r} to {new!r}")
            published[original] = current
        if len(set(published.values())) != len(published):
            raise ValueError(f"Duplicate destination in split manifest: {self.manifest_path}")
        return published

    @cached_property
    def original_by_path(self):
        return {new: old for old, new in self.published.items()}

    def original_image(self, image):
        path = canonical_image_path(image)
        if path.parts[0] == "test" and path not in self.original_by_path:
            raise ValueError(f"No original frame identity in {self.manifest_path}: {path}")
        return self.original_by_path.get(path, PurePosixPath(*path.parts[-4:])).as_posix()

    def resolve_image(self, image, split=None):
        path = canonical_image_path(image)
        if not self.partitioned:
            if len(path.parts) != 4:
                raise ValueError(f"Partitioned image path {path} requires a train/test dataset root")
            return path

        expected = {"train": "train", "val": "train", "test": "test"}.get(split)
        if len(path.parts) == 4:
            original = path
            path = self.published.get(original, PurePosixPath("train", original))
            if expected == "train" and path.parts[0] == "test":
                raise ValueError(f"Legacy image {original} moved to test. Regenerate the train/val lists or use the original dataset snapshot.")
        if expected is not None and path.parts[0] != expected:
            raise ValueError(f"The {split} list requires {expected}/images paths, got {path}")
        return path

    def split_list(self, split, legacy_path):
        return self.root / "test.txt" if split == "test" and self.partitioned else legacy_path


def label_path(data_root, image):
    path = canonical_image_path(image)
    if len(path.parts) == 5:
        return Path(data_root, path.parts[0], "bounding_box_classes", *path.parts[-3:]).with_suffix(".json")
    return Path(data_root, "bounding_box_class", *path.parts[-3:]).with_suffix(".json")
