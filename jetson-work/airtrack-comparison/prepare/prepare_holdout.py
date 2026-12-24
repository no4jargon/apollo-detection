"""Build the shared ARD-MAV quality sample from Apollo's published test split."""
import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

SEQUENCES = ("phantom06", "phantom28", "phantom47")
WIDTH, HEIGHT, TOP_PADDING = 1920, 1080, 68


def image_hash(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def build(repo, destination):
    manifest = json.loads((repo / "data031226_metadata/split_manifest.json").read_text())
    sequences = {s["sequence"]: s for s in manifest["sequences"] if s["dataset"] == "ARD-MAV"}
    provenance = {}
    with (repo / "data031226_metadata/ARD-MAV/provenance.jsonl").open() as stream:
        for line in stream:
            item = json.loads(line)
            provenance[item["image_file"]] = item["source"]
    data = repo / "data031226"
    images, pairs = {}, []
    for seq in SEQUENCES:
        entry = sequences[seq]
        if entry.get("edge") != "whole" or "train" in entry:
            raise ValueError(f"{seq} is not a whole-recording holdout")
        total = entry["test"]["frames"]
        # Sample beginning, two interior points and end by index, without looking at annotations.
        currents = [1 + round(i * (total - 2) / 3) for i in range(4)]
        for cur in currents:
            pair_paths = []
            for idx in (cur - 1, cur):
                key = f"{seq}/frame{idx}.png"
                source_key = f"images/ARD-MAV/{key}"
                source_image = manifest["image_paths"][source_key]
                if source_image != "test/" + source_key:
                    raise ValueError(f"Unexpected renumbering or split for {key}: {source_image}")
                src = data / source_image
                dest = destination / key
                if key not in images:
                    dest.parent.mkdir(parents=True, exist_ok=True)
                    with Image.open(src) as raw:
                        if raw.size != (WIDTH, HEIGHT):
                            raise ValueError(f"Unexpected size for {src}: {raw.size}")
                        padded = Image.new("L", (WIDTH, HEIGHT + 2*TOP_PADDING), 0)
                        padded.paste(raw.convert("L"), (0, TOP_PADDING))
                        padded.save(dest, "PNG", compress_level=6)
                    images[key] = dict(sha256=image_hash(dest), source_image=source_image,
                                       source_sha256=image_hash(src), provenance=provenance[key])
                pair_paths.append(key)
            prev, current = pair_paths
            src_gap = images[current]["provenance"]["source_frame_index"] - images[prev]["provenance"]["source_frame_index"]
            if src_gap <= 0:
                raise ValueError(f"Non-increasing source frame indices: {pair_paths}")
            rel_label = f"test/bounding_box_classes/ARD-MAV/{seq}/frame{cur}.json"
            label = json.loads((data / rel_label).read_text())
            refs = []
            for obj in label.values():
                cx, cy, w, h = obj["bbox"]
                xyxy = [(cx-w/2)*WIDTH, (cy-h/2)*HEIGHT+TOP_PADDING,
                        (cx+w/2)*WIDTH, (cy+h/2)*HEIGHT+TOP_PADDING]
                refs.append(dict(source_class=obj["class"], bbox_xyxy=[round(v, 6) for v in xyxy]))
            pairs.append(dict(id=f"{seq}-{cur-1}-{cur}", previous=prev, current=current,
                              source_frame_gap=src_gap, source_label=rel_label, objects=refs))
    payload = dict(dataset="ARD-MAV", apollo_split="test", whole_recordings=list(SEQUENCES),
                   selection="First, last and two evenly spaced adjacent exported-frame pairs per whole recording; original source-frame intervals in each row.",
                   source_wh=[WIDTH, HEIGHT], input_wh=[WIDTH, HEIGHT+TOP_PADDING*2],
                   transform="PIL grayscale at native pixel size; black pad 68 rows at top and bottom; current-frame boxes translated by +68 in y.",
                   images=images, pairs=pairs)
    target = destination / "manifest.json"
    target.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"{len(pairs)} pairs, {len(images)} images, {sum(len(p['objects']) for p in pairs)} references; manifest SHA256 {image_hash(target)}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    build(args.repo, args.out)
