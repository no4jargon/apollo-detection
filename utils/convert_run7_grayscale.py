"""Package the selected Run 7 weights for single-frame grayscale inference."""

from __future__ import annotations

import argparse
from hashlib import file_digest, sha256
from pathlib import Path
from tempfile import TemporaryDirectory

import torch

from models import build_model
from utils.experiment import load_checkpoint, read_config, save_checkpoint, write_config, write_json
from utils.temporal_feedback import GRAYSCALE


ROOT = Path(__file__).resolve().parents[1]
RECIPE = ROOT / "configs/grayscale-768x480-convnext-tiny-yolox.yml"
SOURCE = ROOT / "experiments/gray3-heatmap-768x480-convnext-tiny-yolox/r_93372ff5/artifacts/best_checkpoint.pt"
SOURCE_SHA256 = "670e9b493b3ce6f36f0350818791bb90f426c4e4e82e5e445665dd964b35ba92"
SOURCE_SPLITS = ROOT / "experiments/rgb-768x480-convnext-tiny-yolox/effective-splits"
SOURCE_SPLIT_SHA256 = {
    "train.txt": "8731ab6d5a9111456492d66261b26c2b8d5a5b1528aa8a9b0d4bd6e95e068297",
    "val.txt": "b474d4b551d55891fdbc9211671785f3508fac59c633d2d350e51e22a328969c",
}
ADAPTER_KEY = "encoder.input_adapter.weight"


def checkpoint_hash(path):
    with path.open("rb") as checkpoint:
        return file_digest(checkpoint, "sha256").hexdigest()


def convert(checkpoint, output, data_root, splits, *, metadata_root=None):
    output = output.absolute()
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"Choose a new experiment directory: {output}")
    checkpoint = checkpoint.resolve(strict=True)
    source_hash = checkpoint_hash(checkpoint)
    if source_hash != SOURCE_SHA256:
        raise ValueError(f"Checkpoint does not match the selected Run 7 SHA-256: {checkpoint}")

    config = read_config(RECIPE)
    data = config["data"]
    data["root"] = str(data_root.resolve(strict=True))
    if metadata_root is not None:
        data["metadata_root"] = str(metadata_root.resolve(strict=True))

    source = load_checkpoint(checkpoint)
    source_model = source["config"]["model"]
    if config["model"] != {**source_model, "input_mode": GRAYSCALE, "input_channels": 1}:
        raise ValueError("The grayscale recipe must match the Run 7 architecture apart from the input")
    model = build_model(config)
    source_weights = source["model"]
    model.load_apollo_weights(source_weights, source_settings=source_model)
    weights = model.state_dict()
    if ADAPTER_KEY not in source_weights or weights.keys() != source_weights.keys() - {ADAPTER_KEY}:
        raise ValueError("Conversion must remove only the Run 7 input adapter")
    if any(not torch.equal(value, source_weights[key]) for key, value in weights.items()):
        raise ValueError("Conversion changed an inherited Run 7 tensor")

    split_contents = {name: (splits / name).read_bytes() for name in SOURCE_SPLIT_SHA256}
    split_hashes = {name: sha256(content).hexdigest() for name, content in split_contents.items()}
    if split_hashes != SOURCE_SPLIT_SHA256:
        raise ValueError(f"Split lists do not match the effective Run 7 train/validation membership: {splits}")

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent, prefix=f".{output.name}-") as directory:
        staged = Path(directory)
        write_config(staged / "config.yml", config)
        weights_path = staged / "best_checkpoint.pt"
        save_checkpoint(weights_path, {"model": weights, "config": config})
        for name, content in split_contents.items():
            (staged / name).write_bytes(content)
        write_json(staged / "conversion.json", {
            "source_run_id": source["run_id"],
            "source_checkpoint": str(checkpoint),
            "source_checkpoint_sha256": source_hash,
            "source_epoch": source["epoch"],
            "source_split_sha256": split_hashes,
            "checkpoint_sha256": checkpoint_hash(weights_path),
            "training_epochs_added": 0,
            "input_channels": ["gray(t)"],
            "removed_parameter": ADAPTER_KEY,
            "retained_tensors": len(weights),
        })
        output.mkdir()
        try:
            staged.rename(output)
        except OSError:
            output.rmdir()
            raise
    return output


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path, help="New experiment directory")
    parser.add_argument("--checkpoint", type=Path, default=SOURCE, help="Selected Run 7 checkpoint")
    parser.add_argument("--data-root", type=Path, default=ROOT / "data031226")
    parser.add_argument("--metadata-root", type=Path)
    parser.add_argument("--splits", type=Path, default=SOURCE_SPLITS, help="Effective Run 7 train and validation lists")
    args = parser.parse_args()
    output = convert(args.checkpoint, args.output, args.data_root, args.splits, metadata_root=args.metadata_root)
    print(f"Converted Run 7 to single-frame grayscale in {output}")


if __name__ == "__main__":
    main()
