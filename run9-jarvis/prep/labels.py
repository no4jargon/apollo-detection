#!/usr/bin/env python3
"""Module M2c - label and supervision checks for Run 9.

Owned by: agent C.  Task brief: run9-jarvis/agents/C-labels.md.

What this module does
---------------------
1. Zero-box trace: every manifest row with ``boxes == 0`` is joined to the
   source archive's own annotation evidence and classified as
   ``confirmed_empty`` (the source explicitly has no objects for that frame)
   or ``unknown`` (no reliable join / contradictory annotation).  Unknown rows
   are excluded from supervised scoring, never silently filled.
2. Heatmap-vs-box consistency: for every checked frame, the regenerated
   stride-4 heatmap must carry gaussian signal within one stride-4 cell of
   every labeled box center.  Zero-box frames must have an all-zero map.
   Synthetic triplet frames are checked through the triplet receipts.
3. ``staging/label-check-report.json`` per the shared contract, plus the
   class-coverage split that drives the training-time channel masks.

Class coverage (from the real annotation payloads, Dec 11)
----------------------------------------------------------
* ``AOD-4`` and ``UB-SOD`` annotate both classes, so their explicit empties
  are full two-class negatives (``negative_supervision``).
* ``ARD-MAV``, ``DUT-Anti-UAV``, ``DroneDetectionData-training``,
  ``LRDD_v1``, ``MIDGARD`` and ``MMFW-UAV`` annotate only non-bird objects.
  Their explicit empties are non-bird negatives; the bird channel is unknown
  for those frames (``limited_negative``; the trainer masks the bird channel).
* Anything unmatched is ``unknown_excluded``.

Usage on the VM (after M2a repair and M2b triplets)::

    python prep/labels.py \
        --manifest data/train.jsonl \
        --trainable-root /mnt/disk-12942/run9/trainable \
        --archive-root  /mnt/disk-12942/run9/apollo-aot/raw \
        --triplet-receipt staging/triplet-receipt.jsonl \
        --heatmap-all \
        --out staging/label-check-report.json

Local proof without the archives: ``python prep/labels.py --self-test``.
"""
from __future__ import annotations

import argparse
import json
import math
import os
import posixpath
import sys
import time
import xml.etree.ElementTree as ET
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
if HERE not in sys.path:
    sys.path.insert(0, HERE)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

from prep import io as pio  # noqa: E402

STRIDE = pio.HEATMAP_STRIDE
TWO_CLASS_SOURCES = ("AOD-4", "UB-SOD")
CLASS_COVERAGE = {
    "AOD-4": ["bird", "non-bird"],
    "UB-SOD": ["bird", "non-bird"],
    "ARD-MAV": ["non-bird"],
    "DUT-Anti-UAV": ["non-bird"],
    "DroneDetectionData-training": ["non-bird"],
    "LRDD_v1": ["non-bird"],
    "MIDGARD": ["non-bird"],
    "MMFW-UAV": ["non-bird"],
}
# The plan requires the peak within one stride-4 cell of the labeled center.
# Gaussians are clipped at 1.0, so large objects produce a saturated plateau
# over many cells; there the labeled cell itself is already at the global max
# and the argmax is not meaningful.  We accept either "center cell is at the
# global max" (plateau) or an argmax offset within this tolerance.
PEAK_TOL_CELLS = 1.5
PEAK_SEARCH_CELLS = 3
EMPTY_MAP_EPS = 1e-3
FAILURE_DETAIL_CAP = 250


# --------------------------------------------------------------------- misc --

def _stem(path: str) -> str:
    return os.path.splitext(posixpath.basename(path))[0]


def _read_json(path):
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _read_npy(path):
    arr = np.load(path, allow_pickle=False)
    if arr.ndim == 3:
        arr = arr[0]
    return arr


def _record(dataset, sequence, frame, source, classification, reason, evidence):
    scope = "two_class" if dataset in TWO_CLASS_SOURCES else "non_bird_only"
    return {
        "dataset": dataset,
        "sequence": sequence,
        "frame": frame,
        "source": source,
        "classification": classification,
        "scope": scope,
        "reason": reason,
        "evidence": evidence,
    }


# ------------------------------------------------------ annotation joining --

def annotation_candidates(row):
    """Candidate source-annotation members for a zero-box manifest row."""
    ds = row["dataset"]
    source = (row.get("source") or "").replace("\\", "/")
    stem = _stem(source)
    frame = row.get("frame") or stem
    seq = row.get("sequence") or ""

    if ds == "AOD-4":
        split = source.split("/")[0] if "/" in source else (row.get("split") or "train")
        return [
            ("voc", f"AOD 4/Annotations/PASCAL VOC Annotation format/{split}/{stem}.xml"),
            ("yolo", f"AOD 4/Annotations/YOLOv8 format/{split}/labels/{stem}.txt"),
            ("yolo_obb", f"AOD 4/Annotations/YOLOv8 OBB format/{split}/labels/{stem}.txt"),
        ]
    if ds == "ARD-MAV":
        return [("voc", f"ARD-MAV/ARD-MAV/Annotations/{seq}/{stem}.xml")]
    if ds == "DUT-Anti-UAV":
        parts = source.split("/")
        split = parts[0] if len(parts) == 3 else "train"
        return [("voc", f"{split}/xml/{stem}.xml")]
    if ds == "LRDD_v1":
        return [("yolo", f"labels/{stem}.txt")]
    if ds == "MIDGARD":
        seq_path = seq.replace("__", "/")
        return [("csv", f"MIDGARD/{seq_path}/annotation/{frame.replace('image_', 'annot_', 1)}.csv")]
    if ds == "DroneDetectionData-training":
        return [("coco", f"DroneDetectionData-training/{seq}/ground-truth/ground_truth.json")]
    if ds == "MMFW-UAV":
        return [("voc", f"MMFW-UAV/Annotations/{seq}/{stem}.xml")]
    if ds == "UB-SOD":
        return [("voc", f"UB-SOD/Annotations/{seq}/{stem}.xml")]
    return []


def _count_voc_objects(xml_bytes):
    """(object_count, parsed_objects) for a PASCAL-VOC payload."""
    root = ET.fromstring(xml_bytes)
    raw = sum(1 for _ in root.iter("object"))
    return raw, pio.parse_pascal_voc(xml_bytes)


def _classify_voc(xml_bytes):
    """Empty VOC -> confirmed_empty; objects -> contradictory -> unknown."""
    n_raw, parsed = _count_voc_objects(xml_bytes)
    if n_raw == 0:
        return "confirmed_empty", "voc_without_objects", {"objects": 0, "bytes": len(xml_bytes)}
    cls = Counter(obj[4] for obj in parsed)
    return "unknown", "voc_has_objects_but_manifest_zero", {
        "objects": n_raw, "classes": dict(cls), "bytes": len(xml_bytes)}


def _classify_yolo(txt_bytes):
    if len(txt_bytes.strip()) == 0:
        return "confirmed_empty", "empty_yolo_sidecar", {"bytes": len(txt_bytes)}
    return "unknown", "yolo_sidecar_has_content_but_manifest_zero", {"bytes": len(txt_bytes)}


def _classify_coco(doc, frame):
    stem = _stem(frame) if "." in frame else frame
    images = {os.path.splitext(im.get("file_name", ""))[0]: im.get("id")
              for im in doc.get("images", [])}
    if stem not in images:
        return "unknown", "coco_image_not_listed", {
            "json_images": len(images), "wanted_stem": stem}
    iid = images[stem]
    n_ann = sum(1 for a in doc.get("annotations", []) if a.get("image_id") == iid)
    if n_ann == 0:
        return "confirmed_empty", "coco_image_with_zero_annotations", {
            "image_id": iid, "annotations": 0}
    return "unknown", "coco_image_has_annotations_but_manifest_zero", {
        "image_id": iid, "annotations": n_ann}


def trace_zero_row(row, pool, coco_cache=None):
    """Join one zero-box row to its source annotation and classify it."""
    ds = row["dataset"]
    archive = pool.locate(ds)
    evidence = {"archive": archive}
    if not archive:
        rec = _record(ds, row.get("sequence"), row.get("frame"), row.get("source"),
                      "unknown", "source_archive_not_found", evidence)
        rec["image"] = row.get("image")
        return rec

    candidates = annotation_candidates(row)
    if not candidates:
        rec = _record(ds, row.get("sequence"), row.get("frame"), row.get("source"),
                      "unknown", "no_join_rule_for_dataset", evidence)
        rec["image"] = row.get("image")
        return rec

    found = []
    for kind, member in candidates:
        try:
            data = pool.extract_member(archive, member)
        except (KeyError, FileNotFoundError, OSError):
            continue
        except Exception as exc:  # noqa: BLE001 - never abort a 100k-row pass
            evidence.setdefault("read_errors", []).append(
                {"member": member, "error": f"{type(exc).__name__}: {exc}"})
            continue
        found.append((kind, member, data))

    if not found:
        evidence["tried_members"] = [m for _, m in candidates]
        rec = _record(ds, row.get("sequence"), row.get("frame"), row.get("source"),
                      "unknown", "annotation_member_not_found", evidence)
        rec["image"] = row.get("image")
        return rec

    # Prefer the primary format, then any other candidate that agrees.
    kind, member, data = found[0]
    evidence.update({"member": member, "kind": kind, "bytes": len(data)})
    try:
        if kind == "coco":
            doc = (coco_cache or {}).get(member)
            if doc is None:
                doc = json.loads(data)
                if coco_cache is not None:
                    coco_cache[member] = doc
            classification, reason, extra = _classify_coco(doc, row.get("frame", ""))
        elif kind == "voc":
            classification, reason, extra = _classify_voc(data)
        elif kind == "csv":
            # MIDGARD per-frame CSVs list detections.  A zero-byte CSV has no
            # rows, but a sidecar test alone is not accepted as a negative
            # here (readiness-plan caveat); the one run-9 row stays unknown.
            if len(data.strip()) == 0:
                classification, reason, extra = "unknown", "midgard_empty_csv_not_accepted", {}
            else:
                classification, reason, extra = "unknown", "midgard_csv_has_rows_but_manifest_zero", {}
        else:
            classification, reason, extra = _classify_yolo(data)
    except ET.ParseError as exc:
        classification, reason, extra = "unknown", "annotation_unparseable", {"error": str(exc)}
    except Exception as exc:  # noqa: BLE001
        classification, reason, extra = "unknown", "annotation_error", {
            "error": f"{type(exc).__name__}: {exc}"}

    evidence.update(extra)
    if len(found) > 1:
        evidence["other_members"] = [{"kind": k, "member": m, "bytes": len(d)}
                                     for k, m, d in found[1:]]
    rec = _record(ds, row.get("sequence"), row.get("frame"), row.get("source"),
                  classification, reason, evidence)
    rec["image"] = row.get("image")
    return rec


# --------------------------------------------------------- heatmap checking --

def peak_check(arr, doc, tol_cells=PEAK_TOL_CELLS, search_cells=PEAK_SEARCH_CELLS):
    """Compare one heatmap array with its box JSON.

    Returns a dict: shape_ok, empty, max, n_boxes, n_ok, max_offset_cells,
    max_offset_px, reason.  The map is expected at stride-4 resolution of the
    image described by the box JSON.  A box passes when the local maximum
    within ``search_cells`` cells of its center is positive and the local
    maximum's offset from the labeled center is <= ``tol_cells``.
    """
    if arr.ndim != 2:
        return {"ok": False, "reason": "heatmap_not_2d", "shape": list(arr.shape)}
    rows, cols = arr.shape
    w_img = float(doc.get("image_width") or 0)
    h_img = float(doc.get("image_height") or 0)
    exp_rows = int(math.ceil(h_img / STRIDE))
    exp_cols = int(math.ceil(w_img / STRIDE))
    out = {"shape": [rows, cols], "expected_shape": [exp_rows, exp_cols],
           "shape_ok": (rows, cols) == (exp_rows, exp_cols)}
    m = arr.astype(np.float64, copy=False)
    finite = np.isfinite(m)
    out["finite"] = bool(finite.all())
    if not out["finite"] or not out["shape_ok"]:
        out.update({"ok": False, "reason": "invalid_map",
                    "max": None if not out["finite"] else float(m.max())})
        return out
    vmax = float(m.max())
    boxes = doc.get("boxes") or []
    out["max"] = vmax
    out["n_boxes"] = len(boxes)
    if not boxes:
        out["empty"] = True
        out["ok"] = vmax <= EMPTY_MAP_EPS
        out["reason"] = "zero_map_ok" if out["ok"] else "zero_box_row_with_nonzero_map"
        return out

    offsets = []
    ok_boxes = 0
    bad = []
    for b in boxes:
        gx = float(b["x_center"]) * cols - 0.5   # continuous array coords (col)
        gy = float(b["y_center"]) * rows - 0.5   # continuous array coords (row)
        jc, ic = int(round(gx)), int(round(gy))
        jc = min(max(jc, 0), cols - 1)
        ic = min(max(ic, 0), rows - 1)
        v_center = float(m[ic, jc])
        if v_center <= 0.0:
            bad.append("no_signal_at_center")
            offsets.append(None)
            continue
        # Saturated gaussian: the labeled cell is already the global maximum.
        if v_center >= vmax * (1.0 - 1e-6):
            ok_boxes += 1
            offsets.append(0.0)
            continue
        i0, i1 = max(ic - search_cells, 0), min(ic + search_cells + 1, rows)
        j0, j1 = max(jc - search_cells, 0), min(jc + search_cells + 1, cols)
        if i0 >= i1 or j0 >= j1:
            bad.append("box_outside_map")
            offsets.append(None)
            continue
        win = m[i0:i1, j0:j1]
        if float(win.max()) <= 0.0:
            bad.append("no_signal_near_center")
            offsets.append(None)
            continue
        wi, wj = np.unravel_index(int(np.argmax(win)), win.shape)
        cell_i, cell_j = i0 + wi, j0 + wj
        # Cell (i, j) center in continuous array coordinates is (j + 0.5, i + 0.5).
        dx = (cell_j + 0.5) - gx
        dy = (cell_i + 0.5) - gy
        dist = math.hypot(dx, dy)
        offsets.append(dist)
        if dist <= tol_cells:
            ok_boxes += 1
        else:
            bad.append(f"offset_{dist:.2f}cells")
    valid = [o for o in offsets if o is not None]
    out["n_ok"] = ok_boxes
    out["max_offset_cells"] = round(max(valid), 3) if valid else None
    out["max_offset_px"] = round(max(valid) * STRIDE, 2) if valid else None
    out["ok"] = (ok_boxes == len(boxes)) and not bad
    if not out["ok"]:
        out["reason"] = ";".join(bad[:3])
    return out


def _check_frame(job):
    """Worker: one frame's heatmap-vs-box check."""
    dataset, frame, src_root, image_rel, bbox_rel, heat_rel, synthetic = job
    try:
        doc = _read_json(os.path.join(src_root, bbox_rel))
        arr = _read_npy(os.path.join(src_root, heat_rel))
    except Exception as exc:  # noqa: BLE001
        return {"dataset": dataset, "frame": frame, "path": image_rel, "synthetic": synthetic,
                "ok": False, "reason": f"read_error:{type(exc).__name__}:{exc}"}
    res = peak_check(arr, doc)
    res.update({"dataset": dataset, "frame": frame, "path": image_rel,
                "synthetic": synthetic})
    return res


def plan_frame_check(row):
    image_rel = row["image"]
    stem = _stem(image_rel)
    seq_dir = posixpath.dirname(image_rel)          # images/<ds>/<seq>
    rel_seq = seq_dir.split("/", 1)[1]              # <ds>/<seq>
    bbox_rel = f"bounding_box_classes/{rel_seq}/{stem}.json"
    heat_rel = f"heatmap/{rel_seq}/{stem}.npy"
    return (row["dataset"], row.get("frame") or stem, None, image_rel,
            bbox_rel, heat_rel, False)


def plan_synthetic_check(receipt):
    """Turn a triplet receipt into per-frame check jobs."""
    jobs = []
    ds = receipt["dataset"]
    seq = receipt["sequence"]
    for syn in receipt.get("syn_frames", []):
        stem = _stem(syn)
        jobs.append((ds, stem, None,
                     f"images/{ds}/{seq}/{stem}",  # rel used for reporting
                     f"bounding_box_classes/{ds}/{seq}/{stem}.json",
                     f"heatmap/{ds}/{seq}/{stem}.npy",
                     True))
    return jobs


def _fmt_eta(done, total, started):
    elapsed = max(time.time() - started, 1e-6)
    rate = done / elapsed
    remaining = max(total - done, 0)
    eta = remaining / rate if rate > 0 else float("inf")
    return f"{done}/{total} ({rate:.1f}/s, ETA {eta/60:.1f} min)"


def run_heatmap_checks(jobs, trainable_root, workers, label=""):
    """Run check jobs with progress and aggregate the result."""
    total = len(jobs)
    agg = {"checked": 0, "passed": 0, "failed": 0, "empty_maps": 0,
           "by_dataset": {}, "failures": [], "max_offset_cells": 0.0}
    started = time.time()
    if total == 0:
        return agg

    def add(res):
        agg["checked"] += 1
        ds = res.get("dataset", "?")
        d = agg["by_dataset"].setdefault(
            ds, {"checked": 0, "passed": 0, "failed": 0, "empty_maps": 0,
                 "max_offset_cells": 0.0})
        d["checked"] += 1
        if res.get("ok"):
            agg["passed"] += 1
            d["passed"] += 1
        else:
            agg["failed"] += 1
            d["failed"] += 1
            if len(agg["failures"]) < FAILURE_DETAIL_CAP:
                agg["failures"].append({
                    "path": res.get("path"), "dataset": ds, "frame": res.get("frame"),
                    "synthetic": res.get("synthetic", False),
                    "reason": res.get("reason"), "shape": res.get("shape"),
                    "expected_shape": res.get("expected_shape"),
                    "max_offset_cells": res.get("max_offset_cells")})
        if res.get("empty"):
            agg["empty_maps"] += 1
            d["empty_maps"] += 1
        off = res.get("max_offset_cells")
        if isinstance(off, (int, float)):
            agg["max_offset_cells"] = max(agg["max_offset_cells"], float(off))
            d["max_offset_cells"] = max(d["max_offset_cells"], float(off))

    # Jobs carry the source root in slot 2 so the worker call stays picklable.
    jobs = [(j[0], j[1], trainable_root, j[3], j[4], j[5], j[6]) for j in jobs]
    if workers <= 1:
        for i, job in enumerate(jobs, 1):
            add(_check_frame(job))
            if i % 2000 == 0 or i == total:
                print(f"  {label} heatmap {_fmt_eta(i, total, started)}", flush=True)
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for i, res in enumerate(ex.map(_check_frame, jobs, chunksize=64), 1):
                add(res)
                if i % 2000 == 0 or i == total:
                    print(f"  {label} heatmap {_fmt_eta(i, total, started)}", flush=True)
    agg["max_offset_cells"] = round(agg["max_offset_cells"], 3)
    return agg


# --------------------------------------------------------------- self-test ----

class _StubPool:
    """In-memory ArchivePool stand-in for the offline self-test."""

    def __init__(self, mapping):
        self.mapping = mapping
        self.queries = []

    def locate(self, dataset):
        return f"{dataset}.tar" if any(k[0] == f"{dataset}.tar" for k in self.mapping) else None

    def extract_member(self, archive, member):
        self.queries.append((archive, member))
        try:
            return self.mapping[(archive, member)]
        except KeyError:
            raise KeyError(member) from None

    def close(self):
        pass


def _selftest_annotations():
    """Prove the join/classification logic on the real payloads we probed."""
    aod_xml = (b'<annotation>\n\t<folder></folder>\n\t<filename>x.jpg</filename>\n'
               b'\t<size><width>1024</width><height>1024</height><depth>3</depth></size>\n'
               b'\t<segmented>0</segmented>\n</annotation>\n')
    dut_xml = (b'<annotation>\n\t<folder>train</folder>\n\t<filename>00579.jpg</filename>\n'
               b'\t<path>./train/00579.jpg</path>\n\t<source><database>DUT</database></source>\n'
               b'\t<size><width>1280</width><height>720</height><depth>3</depth></size>\n'
               b'\t<segmented>0</segmented>\n</annotation>\n')
    ard_xml = (b'<annotation>\r\n\t<folder>Desktop</folder>\r\n\t<filename>phantom08_0292.jpg</filename>\r\n'
               b'\t<size><width>1920</width><height>1080</height><depth>3</depth></size>\r\n'
               b'\t<segmented>0</segmented>\r\n</annotation>')
    voc_with_obj = (b'<annotation><size><width>550</width><height>412</height></size>'
                    b'<object><name>UAV</name><bndbox><xmin>1</xmin><ymin>1</ymin>'
                    b'<xmax>11</xmax><ymax>11</ymax></bndbox></object></annotation>')
    coco_empty = json.dumps({
        "images": [{"id": 7, "file_name": "0001.png"}], "annotations": []}).encode()
    coco_missing = json.dumps({
        "images": [{"id": 7, "file_name": "001.png"}], "annotations": []}).encode()

    mapping = {
        ("AOD-4.tar", "AOD 4/Annotations/PASCAL VOC Annotation format/test/a.xml"): aod_xml,
        ("AOD-4.tar", "AOD 4/Annotations/YOLOv8 format/test/labels/a.txt"): b"",
        ("DUT-Anti-UAV.tar", "train/xml/00579.xml"): dut_xml,
        ("ARD-MAV.tar", "ARD-MAV/ARD-MAV/Annotations/phantom08/phantom08_0292.xml"): ard_xml,
        ("LRDD_v1.tar", "labels/DRONE_001_0.txt"): b"",
        ("LRDD_v1.tar", "labels/DRONE_012_225.txt"): b"2 0.53 0.05 0.04 0.02\n",
        ("MIDGARD.tar", "MIDGARD/countryside-natural/south-narrow/annotation/annot_00429.csv"): b"",
        ("DroneDetectionData-training.tar",
         "DroneDetectionData-training/campus/ground-truth/ground_truth.json"): coco_empty,
        ("DroneDetectionData-training.tar",
         "DroneDetectionData-training/container/ground-truth/ground_truth.json"): coco_missing,
    }
    pool = _StubPool(mapping)
    cases = [
        ({"dataset": "AOD-4", "sequence": "s", "frame": "a", "source": "test/a.jpg",
          "split": "test"}, "confirmed_empty", "two_class"),
        ({"dataset": "DUT-Anti-UAV", "sequence": "s", "frame": "00579",
          "source": "train/img/00579.jpg"}, "confirmed_empty", "non_bird_only"),
        ({"dataset": "ARD-MAV", "sequence": "phantom08", "frame": "phantom08_0292",
          "source": "phantom08/phantom08_0292.png"}, "confirmed_empty", "non_bird_only"),
        ({"dataset": "LRDD_v1", "sequence": "s", "frame": "DRONE_001_0",
          "source": "DRONE_001/DRONE_001_0.jpg"}, "confirmed_empty", "non_bird_only"),
        ({"dataset": "LRDD_v1", "sequence": "s", "frame": "DRONE_012_225",
          "source": "DRONE_012/DRONE_012_225.jpg"}, "unknown", "non_bird_only"),
        ({"dataset": "MIDGARD", "sequence": "countryside-natural__south-narrow",
          "frame": "image_00429",
          "source": "countryside-natural__south-narrow/images/image_00429.png"},
         "unknown", "non_bird_only"),
        ({"dataset": "DroneDetectionData-training", "sequence": "campus", "frame": "0001",
          "source": "campus/0001.png"}, "confirmed_empty", "non_bird_only"),
        ({"dataset": "DroneDetectionData-training", "sequence": "container", "frame": "0001",
          "source": "container/0001.png"}, "unknown", "non_bird_only"),
    ]
    cache = {}
    results = []
    for row, want, want_scope in cases:
        rec = trace_zero_row(row, pool, cache)
        ok = rec["classification"] == want and rec["scope"] == want_scope
        results.append({"row": f"{row['dataset']}/{row['frame']}", "want": want,
                        "got": rec["classification"], "scope": rec["scope"],
                        "reason": rec["reason"], "ok": ok})
    # A contradictory VOC/COCO join must be unknown, never silently emptied.
    mapping[("AOD-4.tar", "AOD 4/Annotations/PASCAL VOC Annotation format/test/a.xml")] = voc_with_obj
    rec = trace_zero_row(cases[0][0], pool, {})
    results.append({"row": "AOD-4/a(contradictory)", "want": "unknown",
                    "got": rec["classification"], "scope": rec["scope"],
                    "reason": rec["reason"], "ok": rec["classification"] == "unknown"})
    return results


def _selftest_heatmaps(sample_root):
    """Peak-check every real local original+synthetic frame under sample_root."""
    bboxes = []
    for dirpath, _, files in os.walk(os.path.join(sample_root, "bounding_box_classes")):
        for fn in files:
            if fn.endswith(".json"):
                rel = os.path.relpath(os.path.join(dirpath, fn), sample_root).replace(os.sep, "/")
                bboxes.append(rel)
    bboxes.sort()
    jobs = []
    for rel in bboxes:
        parts = rel.split("/")            # bounding_box_classes/<ds>/<seq>/<stem>.json
        ds, seq, stem = parts[1], parts[2], _stem(parts[3])
        jobs.append((ds, stem, sample_root, f"images/{ds}/{seq}/{stem}",
                     rel, f"heatmap/{ds}/{seq}/{stem}.npy", "_syn" in stem))
    res = run_heatmap_checks(jobs, sample_root, workers=1, label="self-test")
    return res


def selftest(sample_root):
    started = time.time()
    ann = _selftest_annotations()
    heat = _selftest_heatmaps(sample_root)
    report = {
        "module": "M2c labels",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "annotation_cases": ann,
        "annotation_ok": all(c["ok"] for c in ann),
        "heatmap_check": heat,
        "heatmap_ok": heat["failed"] == 0 and heat["checked"] > 0,
        "ok": all(c["ok"] for c in ann) and heat["failed"] == 0 and heat["checked"] > 0,
        "seconds": round(time.time() - started, 2),
    }
    os.makedirs(os.path.join(ROOT, "outputs"), exist_ok=True)
    out = os.path.join(ROOT, "outputs", "agent-c-self-test.json")
    with open(out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(json.dumps({k: report[k] for k in
                      ("annotation_ok", "heatmap_ok", "ok", "seconds")}))
    for c in ann:
        print(f"  {'PASS' if c['ok'] else 'FAIL'} {c['row']}: want={c['want']} "
              f"got={c['got']} ({c['reason']})")
    print(f"  heatmaps: checked={heat['checked']} passed={heat['passed']} "
          f"failed={heat['failed']} empty={heat['empty_maps']} "
          f"max_offset={heat['max_offset_cells']} cells")
    for fail in heat["failures"][:5]:
        print("   FAIL", fail)
    return 0 if report["ok"] else 1


# --------------------------------------------------------------------- main --

def main(argv=None):
    ap = argparse.ArgumentParser(description="Run 9 label/supervision checks (M2c)")
    ap.add_argument("--manifest", default="data/train.jsonl")
    ap.add_argument("--trainable-root", default="trainable")
    ap.add_argument("--archive-root", default=None,
                    help="directory holding the eight source archives")
    ap.add_argument("--triplet-receipt", default=None,
                    help="M2b triplet receipts for synthetic-frame checks")
    ap.add_argument("--out", default="staging/label-check-report.json")
    ap.add_argument("--zero-limit", type=int, default=0,
                    help="only trace the first N zero-box rows")
    ap.add_argument("--heatmap-limit", type=int, default=5000,
                    help="check at most N manifest frames (0 = all)")
    ap.add_argument("--heatmap-all", action="store_true", help="check every manifest frame")
    ap.add_argument("--skip-heatmaps", action="store_true")
    ap.add_argument("--skip-zero-trace", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--self-test", action="store_true")
    ap.add_argument("--sample-root", default="tests/agent-b/tree",
                    help="local tree used by --self-test")
    args = ap.parse_args(argv)

    if args.self_test:
        return selftest(args.sample_root)

    rows = []
    with open(args.manifest, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    zero_rows = [r for r in rows if int(r.get("boxes") or 0) == 0]
    print(f"manifest rows={len(rows)} zero_box_rows={len(zero_rows)}", flush=True)

    started = time.time()
    zero_report = []
    if not args.skip_zero_trace:
        if not args.archive_root:
            ap.error("--archive-root is required unless --skip-zero-trace")
        pool = pio.ArchivePool(args.archive_root)
        coco_cache = {}
        limit = args.zero_limit or len(zero_rows)
        for i, row in enumerate(zero_rows[:limit], 1):
            zero_report.append(trace_zero_row(row, pool, coco_cache))
            if i % 200 == 0 or i == limit:
                print(f"  zero trace {_fmt_eta(i, limit, started)}", flush=True)
        pool.close()

    by_ds = defaultdict(Counter)
    for rec in zero_report:
        by_ds[rec["dataset"]][rec["classification"]] += 1
        by_ds[rec["dataset"]][f"scope_{rec['scope']}"] += 1

    negative, limited, unknown = [], [], []
    for rec in zero_report:
        rel = rec.get("image")
        if not rel:
            continue
        if rec["classification"] == "confirmed_empty":
            (negative if rec["scope"] == "two_class" else limited).append(rel)
        else:
            unknown.append(rel)

    heat_orig = {"checked": 0, "passed": 0, "failed": 0, "by_dataset": {},
                 "failures": [], "max_offset_cells": 0.0}
    heat_syn = dict(heat_orig)
    if not args.skip_heatmaps:
        n = len(rows) if args.heatmap_all else min(len(rows), args.heatmap_limit)
        jobs = [plan_frame_check(r) for r in rows[:n]]
        print(f"heatmap check: {len(jobs)} manifest frames, workers={args.workers}", flush=True)
        heat_orig = run_heatmap_checks(jobs, args.trainable_root, args.workers, "manifest")
        if args.triplet_receipt and os.path.exists(args.triplet_receipt):
            syn_jobs = []
            with open(args.triplet_receipt, "r", encoding="utf-8") as f:
                for line in f:
                    line = line.strip()
                    if line:
                        syn_jobs.extend(plan_synthetic_check(json.loads(line)))
            print(f"heatmap check: {len(syn_jobs)} synthetic frames", flush=True)
            heat_syn = run_heatmap_checks(syn_jobs, args.trainable_root, args.workers, "synthetic")

    # Provisional eligibility by published split; M2d finalises fresh splits.
    status_by_key = {(r["dataset"], r["sequence"], r["frame"]): r for r in zero_report}
    eligible = defaultdict(Counter)
    for row in rows:
        rec = status_by_key.get((row["dataset"], row["sequence"], row.get("frame")))
        split = row.get("split") or "unknown"
        eligible[split]["rows"] += 1
        if rec and rec["classification"] == "unknown":
            eligible[split]["unknown"] += 1
        elif rec and rec["classification"] == "confirmed_empty":
            eligible[split]["confirmed_empty"] += 1
            eligible[split]["limited_class_negative" if rec["scope"] == "non_bird_only"
                           else "full_negative"] += 1
        else:
            eligible[split]["annotated"] += 1

    report = {
        "schema_version": 1,
        "module": "M2c label and supervision checks",
        "generated_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "manifest": os.path.abspath(args.manifest),
        "trainable_root": args.trainable_root,
        "n_rows": len(rows),
        "n_zero_box_rows": len(zero_rows),
        "n_zero_rows_traced": len(zero_report),
        "class_coverage": CLASS_COVERAGE,
        "zero_box_summary": {ds: dict(c) for ds, c in sorted(by_ds.items())},
        "zero_box_rows": zero_report,
        "negative_supervision": negative,
        "limited_negative": limited,
        "unknown_excluded": unknown,
        "heatmap_box_consistency": {
            "stride": STRIDE,
            "tolerance_cells": PEAK_TOL_CELLS,
            "search_cells": PEAK_SEARCH_CELLS,
            "manifest_frames": heat_orig,
            "synthetic_frames": heat_syn,
        },
        "eligible_counts": {
            "note": "provisional by published split; M2d finalises fresh splits",
            "by_published_split": {k: dict(v) for k, v in sorted(eligible.items())},
        },
    }
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(report, f, indent=1)
    print(f"wrote {args.out}", flush=True)
    print(f"  confirmed_empty(full)={len(negative)} "
          f"confirmed_empty(limited)={len(limited)} unknown={len(unknown)}")
    print(f"  zero rows: {dict(Counter(r['classification'] for r in zero_report))}")
    print(f"  heatmaps: manifest {heat_orig['checked']} checked / "
          f"{heat_orig['failed']} failed; synthetic {heat_syn['checked']} checked / "
          f"{heat_syn['failed']} failed")
    return 0


def _image_ext(rows, rec):
    """Recover the image extension for a row (kept for external callers)."""
    for row in rows:
        if (row["dataset"] == rec["dataset"] and row["sequence"] == rec["sequence"]
                and row.get("frame") == rec["frame"]):
            return os.path.splitext(row.get("image", ""))[1]
    return ""


if __name__ == "__main__":
    raise SystemExit(main())
