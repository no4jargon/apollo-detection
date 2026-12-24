"""Build the 13-frame CPU reference and its held-out counts from the earlier benchmark fixtures."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import sys
import time

from PIL import Image
from reference import Reference

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "handoff"))
from measurements import geometry, score_frames

FIXTURES = ROOT / "fixtures"
VALIDATION = ROOT / "validation"
OLD = ROOT.parent / "airtrack-comparison/assets/holdout"
AOT = ROOT.parent / "airtrack-trt/sample"


def dump(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")


def place(source, name):
    target = FIXTURES / name
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        try:
            os.link(source, target)
        except OSError:
            shutil.copyfile(source, target)
    if source.read_bytes() != target.read_bytes():
        raise ValueError(f"Image bytes differ in {name}")
    return hashlib.sha256(target.read_bytes()).hexdigest()


def main():
    start = time.monotonic()
    entries = []
    sample = json.loads((AOT/"sample-evaluation.json").read_text())
    name = "aot/frame1.png"
    entries.append(dict(image=name, sha256=place(AOT/"frame1.png", name), split="smoke",
        provenance={k: sample[k] for k in ("dataset","source_split","sequence","source_frames","input_crop_xyxy")},
        gt=[dict(bbox_xyxy=sample["gt_current_xyxy"], class_id=1, source_class=sample["label"])]))
    earlier = json.loads((OLD/"manifest.json").read_text())
    for pair in earlier["pairs"]:
        name = pair["current"]
        src = earlier["images"][name]
        checksum = place(OLD/name, name)
        if checksum != src["sha256"]:
            raise ValueError(f"Previous benchmark fixture checksum differs for {name}")
        entries.append(dict(image=name, sha256=checksum, split="test",
            provenance=dict(dataset=earlier["dataset"], source_image=src["source_image"],
                source_label=pair["source_label"], transform=earlier["transform"], **src["provenance"]),
            gt=[dict(class_id=0 if o["source_class"]=="bird" else 1, **o) for o in pair["objects"]]))
    ref = Reference(ROOT/"models", ("small","fit"))
    for index, entry in enumerate(entries, start=1):
        with Image.open(FIXTURES/entry["image"]) as image:
            pred = ref.predict(image.convert("L"))
        for result in pred.values():
            geometry(result)
        entry.update(reference=pred["fit"], reference_small=pred["small"])
        elapsed = time.monotonic()-start
        total = len(entries)
        progress=f"CPU inference for both crop shapes: {index}/{total} frames; {index/elapsed:.2f} frames/s; {elapsed:.1f}s elapsed; {(total-index)*elapsed/index:.1f}s estimated remaining."
        (VALIDATION/"progress.txt").write_text(progress+"\n")
        print(progress, flush=True)
    dump(FIXTURES/"manifest.json", dict(smoke_index=0,frames=entries))
    test = [e for e in entries if e["split"] == "test"]
    summary = {mode:score_frames([e[key] for e in test],test)["counts"]
               for mode,key in (("small","reference_small"),("fit","reference"))}
    dump(VALIDATION/"cpu-holdout.json", dict(backend="ONNX Runtime CPU FP32",score_cutoff=.5,
        match_iou=.5,nms_iou=.65,split="Apollo test / ARD-MAV",**summary))
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
