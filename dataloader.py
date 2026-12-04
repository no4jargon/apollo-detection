"""Load Apollo optical images and show exact training inputs with their boxes."""

import argparse
from dataclasses import dataclass
import json
import math
from pathlib import Path, PurePosixPath
import random
import re

import numpy as np
from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader, Dataset, DistributedSampler


IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}
FRAME_NAME = re.compile(r"frame(0|[1-9][0-9]*)")


def canonical_image_path(value):
    """Validate an image path in a split list, relative to the data root."""
    path = PurePosixPath(value)
    if (
        len(path.parts) != 4 or path.parts[0] != "images" or ".." in path.parts
        or path.suffix.lower() not in IMAGE_EXTENSIONS or not FRAME_NAME.fullmatch(path.stem)
        or "\\" in value or path.as_posix() != value
    ):
        raise ValueError(f"Expected images/<dataset>/<sequence>/frameN.<ext>, got {value!r}")
    return path


def label_path(data_root, image):
    path = canonical_image_path(image)
    return Path(data_root, "bounding_box_class", *path.parts[1:]).with_suffix(".json")


def read_split(data_root, list_path):
    list_path = Path(list_path)
    paths = []
    seen = set()
    for line in list_path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        relative = canonical_image_path(line)
        if relative.with_suffix("") in seen:
            raise ValueError(f"Duplicate frame in {list_path}: {line}")
        if not Path(data_root, relative).is_file():
            raise FileNotFoundError(f"Missing image in {list_path}: {Path(data_root, relative)}")
        seen.add(relative.with_suffix(""))
        paths.append(line)
    if not paths:
        raise ValueError(f"The split list is empty: {list_path}")
    return paths


def read_rgb(path):
    with Image.open(path) as image:
        return image.convert("RGB")


@dataclass(frozen=True)
class Geometry:
    original_size: tuple[int, int]
    input_size: tuple[int, int]
    scale: tuple[float, float]
    offset: tuple[int, int]
    content_bounds: tuple[int, int, int, int]
    horizontal_flip: bool = False

    def _flip(self, boxes):
        if not self.horizontal_flip:
            return boxes
        width = self.original_size[1]
        flipped = boxes.clone()
        flipped[..., 0] = width - boxes[..., 2]
        flipped[..., 2] = width - boxes[..., 0]
        return flipped

    def to_input(self, boxes):
        """Map source XYXY pixels to the coordinates in the input tensor."""
        boxes = self._flip(boxes)
        return boxes * boxes.new_tensor(self.scale * 2) + boxes.new_tensor(self.offset * 2)

    def to_original(self, boxes, clip=True):
        """Undo letterboxing and any training flip for input XYXY boxes."""
        boxes = (boxes - boxes.new_tensor(self.offset * 2)) / boxes.new_tensor(self.scale * 2)
        boxes = self._flip(boxes)
        if clip:
            height, width = self.original_size
            boxes[..., 0::2].clamp_(0, width)
            boxes[..., 1::2].clamp_(0, height)
        return boxes


def prepare_input(image, image_size, *, horizontal_flip=False):
    """Letterbox RGB into a contiguous float32 CHW tensor in [0, 1]."""
    if len(image_size) != 2 or any(type(size) is not int or size < 1 for size in image_size):
        raise ValueError("image_size must be [height, width] in positive pixels")
    if not isinstance(image, Image.Image):
        image = Image.fromarray(np.ascontiguousarray(image))
    image = image.convert("RGB")
    width, height = image.size
    out_h, out_w = image_size
    scale = min(out_h / height, out_w / width)
    resized_w = max(1, min(out_w, round(width * scale)))
    resized_h = max(1, min(out_h, round(height * scale)))
    left, top = (out_w - resized_w) // 2, (out_h - resized_h) // 2
    if horizontal_flip:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if image.size != (resized_w, resized_h):
        image = image.resize((resized_w, resized_h), Image.Resampling.BILINEAR)
    if image.size != (out_w, out_h):
        canvas = Image.new("RGB", (out_w, out_h), (114, 114, 114))
        canvas.paste(image, (left, top))
        image = canvas
    image_tensor = torch.from_numpy(np.array(image)).permute(2, 0, 1).contiguous().float().div_(255)
    geometry = Geometry(
        (height, width), (out_h, out_w), (resized_w / width, resized_h / height), (left, top),
        (left, top, left + resized_w, top + resized_h), horizontal_flip,
    )
    return image_tensor, geometry


def read_targets(path, geometry, class_ids, class_map):
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raw, annotated = {}, False
    except (json.JSONDecodeError, UnicodeError) as error:
        raise ValueError(f"Invalid label JSON: {path}") from error
    else:
        annotated = True
    if not isinstance(raw, dict) or set(raw) != {f"object_{index}" for index in range(len(raw))}:
        raise ValueError(f"Expected sequential object_N keys in {path}")
    height, width = geometry.original_size
    boxes, labels = [], []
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
    original_boxes = torch.tensor(boxes, dtype=torch.float64).reshape(-1, 4)
    return {
        "boxes": geometry.to_input(original_boxes).to(torch.float32),
        "original_boxes": original_boxes,
        "labels": torch.tensor(labels, dtype=torch.int64),
        "annotated": annotated,
    }


class ApolloDataset(Dataset):
    def __init__(self, data_root, list_path, class_names, image_size, class_map, augmentation, seed):
        self.data_root = Path(data_root)
        self.paths = read_split(data_root, list_path)
        if not class_names or any(not isinstance(name, str) or not name for name in class_names):
            raise ValueError("class_names must contain at least one nonempty name")
        self.class_ids = {name: index for index, name in enumerate(class_names)}
        if len(self.class_ids) != len(class_names):
            raise ValueError("class_names contains duplicates")
        self.class_map = class_map or {}
        if set(self.class_map.values()) - self.class_ids.keys():
            raise ValueError("class_map values must be listed in class_names")
        self.image_size = tuple(image_size)
        augmentation = augmentation or {}
        if set(augmentation) - {"horizontal_flip"}:
            raise ValueError("Supported augmentation: horizontal_flip probability")
        self.flip_probability = augmentation.get("horizontal_flip", 0)
        if not 0 <= self.flip_probability <= 1:
            raise ValueError("horizontal_flip probability must be between 0 and 1")
        self.seed = seed

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path = self.paths[index]
        flip = self.flip_probability and random.Random(f"{self.seed}:{index}").random() < self.flip_probability
        image, geometry = prepare_input(read_rgb(self.data_root / path), self.image_size, horizontal_flip=bool(flip))
        target = read_targets(label_path(self.data_root, path), geometry, self.class_ids, self.class_map)
        return image, target, path, geometry


def collate(samples):
    images, targets, paths, geometry = zip(*samples, strict=True)
    return {"images": torch.stack(images), "targets": list(targets), "paths": list(paths), "geometry": list(geometry)}


def build_loader(data_root, list_path, class_names, image_size, *, batch_size=8, workers=0,
                 shuffle=False, seed=0, class_map=None, augmentation=None, rank=None, world_size=1):
    """Use the same CPU preprocessing for training, validation and browsing."""
    if world_size < 1 or rank is not None and not 0 <= rank < world_size or world_size > 1 and rank is None:
        raise ValueError("rank must identify a process in world_size")
    dataset = ApolloDataset(data_root, list_path, class_names, image_size, class_map, augmentation, seed)
    sampler = None
    if world_size > 1:
        if shuffle:
            sampler = DistributedSampler(dataset, num_replicas=world_size, rank=rank, shuffle=True, seed=seed)
        else:
            # Keep every evaluation sample once, even when split length is not divisible by world_size.
            sampler = range(rank, len(dataset), world_size)
    return DataLoader(
        dataset, batch_size=batch_size, shuffle=shuffle and sampler is None, sampler=sampler,
        num_workers=workers, collate_fn=collate, generator=torch.Generator().manual_seed(seed),
    )


def set_loader_epoch(loader, seed):
    """Reset shuffle and augmentation as if the loader were built for this seed."""
    loader.dataset.seed = seed
    loader.generator.manual_seed(seed)
    if isinstance(loader.sampler, DistributedSampler):
        loader.sampler.seed = seed
        loader.sampler.set_epoch(0)


def render_batch(batch, class_names, *, heatmaps=None):
    """Render the exact tensors and labels returned by the loader."""
    images = batch["images"]
    count, _, height, width = images.shape
    columns = min(3, count)
    rows = (count + columns - 1) // columns
    caption_height = 32
    contact_sheet = Image.new("RGB", (columns * width, rows * (height + caption_height)), "#15191e")
    if heatmaps is not None:
        heatmaps = torch.nn.functional.interpolate(
            heatmaps.detach().cpu().float(), size=(height, width), mode="bilinear", align_corners=False,
        ).clamp_(0, 1)
    heat_color = torch.tensor((255, 135, 48), dtype=torch.float32)[:, None, None]
    for index, (tensor, target, path) in enumerate(zip(images, batch["targets"], batch["paths"], strict=True)):
        pixels = tensor.detach().cpu().clamp(0, 1) * 255
        if heatmaps is not None and target["annotated"]:
            pixels = torch.lerp(pixels, heat_color, 0.62 * heatmaps[index])
        pixels = pixels.round().to(torch.uint8).permute(1, 2, 0).numpy()
        panel = Image.fromarray(pixels)
        draw = ImageDraw.Draw(panel)
        for box, class_id in zip(target["boxes"].tolist(), target["labels"].tolist(), strict=True):
            draw.rectangle(box, outline="#67e8b0", width=1)
            draw.text((box[0] + 1, max(0, box[1] - 12)), class_names[class_id], fill="#67e8b0", stroke_width=1,
                      stroke_fill="#15191e")
        x = (index % columns) * width
        y = (index // columns) * (height + caption_height)
        contact_sheet.paste(panel, (x, y + caption_height))
        if not target["annotated"]:
            status = "Unannotated"
        elif not len(target["boxes"]):
            status = "Confirmed negative"
        else:
            status = f"{len(target['boxes'])} objects"
            if heatmaps is not None:
                status += " + heatmap target"
        caption = ImageDraw.Draw(contact_sheet)
        caption.text((x + 4, y + 1), path.removeprefix("images/"), fill="#ebeff2")
        caption.text((x + 4, y + 15), status, fill="#a9bdcb")
    return contact_sheet


def render_experiment_batch(batch, config):
    model = config["model"]
    heatmaps = None
    settings = config.get("tasks", {}).get("heatmaps")
    if settings is not None and settings.get("weight", 1.0) > 0:
        from models import MODELS
        from tasks.heatmaps import targets_for_batch

        height, width = batch["images"].shape[-2:]
        stride = MODELS[model["architecture"]].heatmap_stride
        heatmaps = targets_for_batch(batch, (height // stride, width // stride), settings.get("diameter_scale", 3.0))
    return render_batch(batch, model["class_names"], heatmaps=heatmaps)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--view", action="store_true", required=True)
    parser.add_argument("--config", type=Path, required=True, help="Experiment config.yml beside the split lists")
    parser.add_argument("--data-root", type=Path, help="Override the dataset root from the experiment config")
    parser.add_argument("--split", choices=("train", "val", "test"), default="val")
    parser.add_argument("--list", type=Path, help="Override the split list")
    parser.add_argument("--epoch", type=int, default=1, help="Training epoch number used to reproduce its batches")
    parser.add_argument("--save", type=Path, help="Write the first batch as an image and exit")
    args = parser.parse_args()
    if args.epoch < 1:
        parser.error("--epoch must be at least 1")

    import yaml

    config = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    model, data, training = config["model"], config["data"], config["training"]
    is_train = args.split == "train"
    loader = build_loader(
        args.data_root or data["root"], args.list or args.config.with_name(f"{args.split}.txt"),
        model["class_names"], model["image_size"],
        class_map=data.get("class_map"), batch_size=training["batch_size"], workers=training["workers"],
        shuffle=is_train, seed=training["seed"] + args.epoch,
        augmentation=training.get("augmentation") if is_train else None,
    )
    if args.save:
        args.save.parent.mkdir(parents=True, exist_ok=True)
        render_experiment_batch(next(iter(loader)), config).save(args.save)
        print(args.save)
        return

    import cv2

    if not cv2.currentUIFramework():
        parser.error("OpenCV has no desktop window support. Use --save to inspect a batch.")
    print("Space or N for next batch. Esc or Q to close.")
    window = "Apollo model input"
    cv2.namedWindow(window, cv2.WINDOW_NORMAL)
    try:
        for batch in loader:
            panel = render_experiment_batch(batch, config)
            cv2.imshow(window, np.asarray(panel)[:, :, ::-1].copy())
            while True:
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
    finally:
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
