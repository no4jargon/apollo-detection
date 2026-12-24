"""One untimed-for-speed accuracy pass over the package's shared labeled holdout."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

from measurements import check_geometry, iou

SCORE_THRESHOLD = 0.35
IOU_THRESHOLD = 0.5


def digest(data):
    return hashlib.sha256(data).hexdigest()


def score_pairs(manifest, raw, fixture):
    direct = raw["scenario"] == "w32-alone"
    if abs(raw["threshold"] - SCORE_THRESHOLD) > 1e-6 or raw["input_wh"] != manifest["input_wh"]:
        raise ValueError("Holdout threshold or input dimensions changed")
    if len(raw["pairs"]) != len(manifest["pairs"]) or raw["measured_pairs"] != len(manifest["pairs"]):
        raise ValueError("Incorrect held-out pair count")
    counts = dict(pairs=0, reference_objects=0, detections=0, matched=0, false_positives=0,
                  misses=0, centers_in_proposals=None if direct else 0)
    rows, all_windows = [], []
    for entry, observed in zip(manifest["pairs"], raw["pairs"]):
        for key in ("previous", "current"):
            if Path(observed[key]).resolve() != (fixture / entry[key]).resolve():
                raise ValueError(f"Pair mismatch for {entry['id']}: {key}")
        check_geometry(observed, direct)
        expected = [obj["bbox_xyxy"] for obj in entry["objects"]]
        detections = sorted(observed["detections"], key=lambda d: d["score"], reverse=True)
        if any(d["score"] + 1e-6 < SCORE_THRESHOLD for d in detections):
            raise ValueError("Runner emitted a box below its configured score threshold")
        windows = [p["crop_xyxy"] for p in observed["proposals"]]
        available = set(range(len(expected)))
        matches = []
        for k, found in enumerate(detections):
            if not available:
                break
            best_iou, target = max((iou(found["bbox_xyxy"], expected[t]), t) for t in available)
            if best_iou >= IOU_THRESHOLD:
                available.remove(target)
                matches.append({"detection": k, "object": target, "iou": best_iou})
        covered = None
        if not direct:
            covered = 0
            for l, t, r, b in expected:
                cx, cy = (l+r)/2, (t+b)/2
                covered += any(left <= cx < right and top <= cy < bottom for left, top, right, bottom in windows)
            counts["centers_in_proposals"] += covered
        counts["pairs"] += 1
        counts["reference_objects"] += len(expected)
        counts["detections"] += len(detections)
        counts["matched"] += len(matches)
        counts["false_positives"] += len(detections) - len(matches)
        counts["misses"] += len(available)
        rows.append({"id": entry["id"], "sequence": entry["current"].split("/")[0],
                     "gt_xyxy": expected, "proposals": observed["proposals"], "detections": detections,
                     "matches": matches, "centers_in_proposals": covered})
        all_windows.append([entry["id"], windows])
    return counts, rows, None if direct else digest(json.dumps(all_windows, separators=(",", ":")).encode())


def run_heldout(root, out, runner, engines):
    root, out, runner, engines = [Path(p).resolve() for p in (root, out, runner, engines)]
    fixture = root / "holdout"
    manifest_bytes = (fixture / "manifest.json").read_bytes()
    manifest = json.loads(manifest_bytes)
    for key, meta in manifest["images"].items():
        if digest((fixture / key).read_bytes()) != meta["sha256"]:
            raise ValueError(f"Held-out image integrity failure: {key}")
    out.mkdir(parents=True, exist_ok=True)
    raw_path = out / "heldout-native.json"
    args = [str(runner)]
    for i, row in enumerate(manifest["pairs"]):
        if i:
            args.append("--pair")
        args.extend(str(fixture / row[key]) for key in ("previous", "current"))
    args.extend(["--engines", str(engines), "--out", str(raw_path), "--slots", "1", "--warmup", "0",
                 "--repeat", "1", "--threshold", str(SCORE_THRESHOLD)])
    with (out / "heldout-stdout.log").open("w") as stdout, (out / "heldout-stderr.log").open("w") as stderr:
        subprocess.run(args, cwd=root, stdout=stdout, stderr=stderr, timeout=600, check=True)
    raw = json.loads(raw_path.read_text())
    counts, pairs, windows_hash = score_pairs(manifest, raw, fixture)
    result = {"dataset": manifest["dataset"], "scenario": raw["scenario"], "data_digest": digest(manifest_bytes),
              "whole_recordings": manifest["whole_recordings"], "proposals_digest": windows_hash,
              "score_threshold": SCORE_THRESHOLD, "iou_threshold": IOU_THRESHOLD, "counts": counts,
              "selection": manifest["selection"], "transform": manifest["transform"],
              "matching": "Class-agnostic current-frame boxes, confidence-descending greedy one-to-one IoU >= 0.50; center coverage is inside any proposed crop.",
              "pairs": pairs}
    (out / "heldout.json").write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path.cwd())
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--runner", type=Path, required=True)
    parser.add_argument("--engines", type=Path, required=True)
    args = parser.parse_args()
    print(json.dumps(run_heldout(args.root, args.out, args.runner, args.engines)["counts"], indent=2))
