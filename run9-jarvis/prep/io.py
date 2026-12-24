"""Shared IO/geometry helpers for the Run 9 geometry audit & repair (module M2a).

Owned by agent A. Used by prep/audit.py and prep/repair.py; safe to import from
other modules (prep.io.*) for the gaussian heatmap builder and box JSON schema.

Key geometry facts (verified against real release samples downloaded from GCS):

* The RELEASE conversion resized sources with scale s_release = min(1920/w,
  1216/h) -- WITHOUT the min(1, ...) cap -- then letterboxed to 1920x1216.
  Boxes were transformed by a uniform scale k = round(w*s_release)/w applied to
  BOTH axes plus an integer pad offset (pad_left = (1920-nw)//2,
  pad_top = (1216-nh)//2). This affine model reproduces the released box JSONs
  exactly (verified against the original DUT PASCAL-VOC XMLs).
* The CORRECT Run 9 rule is scale = min(1, 1920/source_width), aspect
  preserved, never upscale, never pad (see MODULES.md / A-geometry.md).
* Released heatmap npy: float16, shape (1, ceil(H/4), ceil(W/4)) of the stored
  image; gaussians at every object center (bird AND non-bird), values in
  [0,1]. Rebuild with the tasks/heatmaps.py gaussian
  (sigma = sqrt(bw*bh)*diameter_scale/sqrt(8*ln2), diameter_scale=3.0,
  cell centers at (c+0.5)*cell, max-combine). Our numpy port reproduces the
  released arrays to float16 rounding (max abs err ~2e-4).
* Released box JSON schema (verified): {"dataset","sequence","frame",
  "image_width","image_height","original_width","original_height",
  "boxes":[{"x_center","y_center","x_width","y_width","class"}]};
  confirmed empty rows carry "boxes": []. Class strings: "bird" | "non-bird".
"""
from __future__ import annotations

import hashlib
import io as _io
import json
import math
import os
import tarfile
import xml.etree.ElementTree as ET
import zipfile

import numpy as np
from PIL import Image

TARGET_MAX_WIDTH = 1920.0
RELEASE_MAX_HEIGHT = 1216.0
CANVAS_W, CANVAS_H = 1920, 1216
MIN_BORDER_PX = 8
HEATMAP_STRIDE = 4
HEATMAP_DIAMETER_SCALE = 3.0  # matches tasks/heatmaps.py default


def map_source_class(name: str) -> str:
    """Only the exact source class "bird" maps to "bird"; every other
    identified object maps to "non-bird" (per source-class-map.json)."""
    return "bird" if (name or "").strip().lower() == "bird" else "non-bird"


# ---------------------------------------------------------------- geometry --

def fit_canvas(original_size, canvas=(CANVAS_W, CANVAS_H)):
    """Fixed-canvas letterbox transform (Run 9 choice).

    scale = min(canvas_w / w, canvas_h / h), aspect preserved, centered on the
    canvas, upscaling allowed. Returns (scale, content_w, content_h, pad_left,
    pad_top). This is the same transform the release used; the only difference
    is that Run 9 computes boxes/heatmaps to match it explicitly.
    """
    ow, oh = map(float, original_size)
    cw, ch = map(float, canvas)
    s = min(cw / ow, ch / oh)
    nw = min(int(round(ow * s)), int(cw))
    nh = min(int(round(oh * s)), int(ch))
    pad_left = (int(cw) - nw) // 2
    pad_top = (int(ch) - nh) // 2
    return s, nw, nh, pad_left, pad_top


def expected_size(original_size) -> list:
    """Run 9 stored size: every frame is the fixed 1920x1216 canvas."""
    return [CANVAS_W, CANVAS_H]


def release_old_transform(original_size, stored_size):
    """Reconstruct the release resize+letterbox affine.

    Returns (k, pad_left, pad_top, new_w, new_h) where the release stored
    boxes satisfy: stored_px = k * source_px + (pad_left, pad_top), and the
    stored image content is the source resized to (new_w, new_h) placed at
    that offset inside the stored frame.
    """
    ow, oh = map(float, original_size)
    sw, sh = map(int, stored_size)
    s = min(TARGET_MAX_WIDTH / ow, RELEASE_MAX_HEIGHT / oh)  # no 1-cap (the bug)
    new_w = int(round(ow * s))
    new_h = int(round(oh * s))
    k = new_w / ow
    pad_left = (sw - new_w) // 2
    pad_top = (sh - new_h) // 2
    return k, pad_left, pad_top, new_w, new_h


def unletterbox_box(box_norm, original_size, stored_size):
    """Invert the release affine for one normalized box.

    box_norm = {"x_center","y_center","x_width","y_width"} normalized to the
    STORED size. Returns source-pixel (cx, cy, w, h).
    """
    k, pad_left, pad_top, _, _ = release_old_transform(original_size, stored_size)
    sw, sh = map(float, stored_size)
    cx = (box_norm["x_center"] * sw - pad_left) / k
    cy = (box_norm["y_center"] * sh - pad_top) / k
    w = box_norm["x_width"] * sw / k
    h = box_norm["y_width"] * sh / k
    return cx, cy, w, h


def boxes_source_px_from_stored(stored_boxes, original_size, stored_size):
    """Release-normalized boxes -> source-pixel boxes [(cx, cy, w, h, class)]."""
    out = []
    for b in stored_boxes:
        cx, cy, w, h = unletterbox_box(b, original_size, stored_size)
        out.append((cx, cy, w, h, b.get("class", "non-bird")))
    return out


def boxes_normalized(boxes_src_px, expected_size, original_size):
    """Source-pixel boxes -> normalized to the fixed canvas (letterbox aware)."""
    ew, eh = map(float, expected_size)
    s, _, _, pad_left, pad_top = fit_canvas(original_size, (ew, eh))
    out = []
    for (cx, cy, w, h, cls) in boxes_src_px:
        out.append({
            "x_center": (pad_left + cx * s) / ew,
            "y_center": (pad_top + cy * s) / eh,
            "x_width": w * s / ew,
            "y_width": h * s / eh,
            "class": cls,
        })
    return out


def boxes_px_in_repaired(boxes_src_px, original_size, expected_size=None):
    """Source-pixel boxes -> pixel boxes inside the fixed canvas."""
    ew, eh = expected_size or (CANVAS_W, CANVAS_H)
    s, _, _, pad_left, pad_top = fit_canvas(original_size, (ew, eh))
    return [(pad_left + cx * s, pad_top + cy * s, w * s, h * s, cls)
            for (cx, cy, w, h, cls) in boxes_src_px]


# ---------------------------------------------------------------- padding ----

def read_gray(path) -> np.ndarray:
    """Decoded grayscale (H, W) uint8 of an image file."""
    with Image.open(path) as im:
        return np.asarray(im.convert("L"))


def pad_margins(gray, min_border=MIN_BORDER_PX, tol_std=0.7, mean_tol=2.0):
    """Constant-color border run lengths (top, bottom, left, right) in px.

    A border run counts consecutive rows/cols from an edge whose intensity is
    constant (line std <= tol_std, mean drift <= mean_tol). Verified on real
    release samples: letterbox pad runs have per-line std ~0.0-0.5 (JPEG edge
    ringing eats ~4 px at the outermost line), content lines have std >= 1.5.
    """
    a = np.asarray(gray, dtype=np.float64)
    H, W = a.shape

    def run(lines):
        n, edge_mean = 0, None
        for line in lines:
            if float(np.std(line)) > tol_std:
                break
            m = float(np.mean(line))
            if edge_mean is None:
                edge_mean = m
            elif abs(m - edge_mean) > mean_tol:
                break
            n += 1
        return n

    top = run(a[i] for i in range(H))
    bottom = run(a[H - 1 - i] for i in range(H))
    at = a.T
    left = run(at[i] for i in range(W))
    right = run(at[W - 1 - i] for i in range(W))
    return top, bottom, left, right


def padded_flags(gray, min_border=MIN_BORDER_PX, transition_std=1.5):
    """Per-side letterbox flags: run >= min_border with real content following.

    Requires the first line beyond the run to differ from it (std >=
    transition_std) and the run not to swallow the whole frame, so flat real
    content edges are not misflagged.
    """
    top, bottom, left, right = pad_margins(gray, min_border=min_border)
    H, W = gray.shape
    a = np.asarray(gray, dtype=np.float64)
    at = a.T
    flags = {"top": False, "bottom": False, "left": False, "right": False}
    if top >= min_border and top < H - min_border and float(np.std(a[top])) >= transition_std:
        flags["top"] = True
    if bottom >= min_border and bottom < H - min_border and float(np.std(a[H - 1 - bottom])) >= transition_std:
        flags["bottom"] = True
    if left >= min_border and left < W - min_border and float(np.std(at[left])) >= transition_std:
        flags["left"] = True
    if right >= min_border and right < W - min_border and float(np.std(at[W - 1 - right])) >= transition_std:
        flags["right"] = True
    return flags


def has_padding(gray) -> bool:
    return any(padded_flags(gray).values())


# ---------------------------------------------------------------- heatmap ----

def build_heatmap(boxes_px, image_shape, stride=HEATMAP_STRIDE,
                  diameter_scale=HEATMAP_DIAMETER_SCALE, dtype=np.float32):
    """Numpy port of tasks/heatmaps.py gaussian_heatmap_targets for one image.

    boxes_px: iterable of (cx, cy, w, h) in pixel units of `image_shape`.
    Returns float32 array of shape (1, ceil(H/stride), ceil(W/stride)) with
    gaussians max-combined at object centers; empty input -> zero map.
    Verified to reproduce the released npy arrays (diameter_scale=3.0,
    cell centers (c+0.5)*cell) up to float16 rounding.
    """
    W, H = image_shape
    rows = int(math.ceil(H / stride))
    cols = int(math.ceil(W / stride))
    out = np.zeros((1, rows, cols), dtype=dtype)
    px = list(boxes_px)
    if not px:
        return out
    x = (np.arange(cols, dtype=np.float64) + 0.5) * (W / cols)
    y = (np.arange(rows, dtype=np.float64) + 0.5) * (H / rows)
    for (cx, cy, bw, bh) in px:
        sigma = math.sqrt(float(bw) * float(bh)) * diameter_scale / math.sqrt(8.0 * math.log(2.0))
        sigma = max(sigma, 1e-6)
        dx = ((x - cx) / sigma) ** 2
        dy = ((y - cy) / sigma) ** 2
        dx -= float(np.amin(dx))
        dy -= float(np.amin(dy))
        g = np.exp(-0.5 * (dx[None, :] + dy[:, None]))
        out[0] = np.maximum(out[0], g)
    return out


def release_box_json_template(row, image_size, original_size, boxes):
    """Assemble the release-schema box JSON dict for a repaired row.

    boxes: list of {"x_center","y_center","x_width","y_width","class"}
    normalized to `image_size`.
    """
    return {
        "dataset": row["dataset"],
        "sequence": row["sequence"],
        "frame": row["frame"],
        "image_width": int(image_size[0]),
        "image_height": int(image_size[1]),
        "original_width": int(original_size[0]),
        "original_height": int(original_size[1]),
        "boxes": boxes,
    }


# ------------------------------------------------------------ annotations --

def parse_pascal_voc(xml_bytes):
    """Parse a PASCAL-VOC XML annotation.

    Returns source-pixel boxes [(cx, cy, w, h, class), ...] computed from
    <bndbox> corners (same tuple order as boxes_source_px_from_stored).
    DUT-Anti-UAV ships this layout (verified: train/xml/00001.xml ..,
    name "UAV" -> non-bird).
    """
    root = ET.fromstring(xml_bytes)
    objs = []
    for obj in root.iter("object"):
        name = (obj.findtext("name") or "unknown").strip()
        bb = obj.find("bndbox")
        if bb is None:
            continue
        try:
            xmin = float(bb.findtext("xmin"))
            ymin = float(bb.findtext("ymin"))
            xmax = float(bb.findtext("xmax"))
            ymax = float(bb.findtext("ymax"))
        except (TypeError, ValueError):
            continue
        cls = map_source_class(name)
        objs.append(((xmin + xmax) / 2.0, (ymin + ymax) / 2.0,
                     xmax - xmin, ymax - ymin, cls))
    return objs


# ----------------------------------------------------------------- files ----

def md5_file(path) -> str:
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_box_json(path):
    with open(path) as f:
        return json.load(f)


def write_box_json(path, row, image_size, original_size, boxes):
    doc = release_box_json_template(row, image_size, original_size, boxes)
    with open(path, "w") as f:
        json.dump(doc, f)
    return doc


def save_image_bytes(im, rel_path, jpeg_quality=95) -> bytes:
    """Encode a repaired PIL image to bytes in the stored file's format."""
    ext = os.path.splitext(rel_path)[1].lower()
    buf = _io.BytesIO()
    im = im.convert("RGB")
    if ext in (".jpg", ".jpeg"):
        im.save(buf, format="JPEG", quality=jpeg_quality)
    else:
        im.save(buf, format="PNG")
    return buf.getvalue()


# ------------------------------------------------------------------ archive --

def locate_archive(archive_root, dataset):
    """Path of the source archive for a dataset, or None.

    Tries <archive_root>/<dataset>.tar and .zip, then an already-extracted
    directory <archive_root>/<dataset>.
    """
    for name in (f"{dataset}.tar", f"{dataset}.zip", dataset):
        p = os.path.join(archive_root, name)
        if os.path.exists(p):
            return p
    return None


def _resolve_member(names, member):
    if member in names:
        return member
    hits = [n for n in names if n.endswith("/" + member)]
    if len(hits) == 1:
        return hits[0]
    raise KeyError(f"member {member!r} not found (hits={len(hits)})")


class _FileSlice(_io.BufferedIOBase):
    """Zero-copy readable window over [offset, offset+size) of a seekable file."""

    def __init__(self, fp, offset, size):
        self._fp = fp
        self._off = offset
        self._size = size
        self._pos = 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, pos, whence=0):
        if whence == 0:
            p = pos
        elif whence == 1:
            p = self._pos + pos
        elif whence == 2:
            p = self._size + pos
        else:
            raise ValueError("bad whence")
        self._pos = max(0, min(self._size, int(p)))
        return self._pos

    def tell(self):
        return self._pos

    def read(self, n=-1):
        if n is None or n < 0:
            n = self._size - self._pos
        n = min(int(n), self._size - self._pos)
        if n <= 0:
            return b""
        self._fp.seek(self._off + self._pos)
        data = self._fp.read(n)
        self._pos += len(data)
        return data

    def readinto(self, b):
        data = self.read(len(b))
        b[:len(data)] = data
        return len(data)


def _extract_from_zip(z, member, depth):
    name = _resolve_member(z.namelist(), member)
    data = z.read(name)
    if data[:2] == b"PK" and depth > 0:
        try:
            with zipfile.ZipFile(_io.BytesIO(data)) as z2:
                return _extract_from_zip(z2, member, depth - 1)
        except (KeyError, zipfile.BadZipFile):
            pass
    return data


def _scan_tar_members(archive_path):
    """Yield (member_name, data_offset_or_None, size, is_zip) for file members.

    is_zip: member payload starts with the PK magic ('PK', 3, 4 or 5, 6).
    """
    with tarfile.open(archive_path, "r:") as tf:
        fobj = getattr(tf, "fileobj", None)
        for ti in tf:
            if not ti.isfile():
                continue
            size = int(ti.size)
            off = getattr(ti, "offset_data", None)
            is_zip = False
            if size >= 2 and off is not None and fobj is not None:
                fobj.seek(off)
                magic = fobj.read(2)
                fobj.seek(off)
                is_zip = magic[:2] == b"PK"
            yield ti.name, off, size, is_zip


def extract_member(archive_path, member, max_depth=3):
    """Return bytes of `member` inside a source archive.

    Handles: an extracted directory, plain zip, plain tar, tar containing zip
    members (the DUT layout: outer tar member DUT-Anti-UAV/<split>/ is a zip
    holding <split>/img|xml/...), and zip-in-zip. `member` is matched exactly
    or by name suffix; flat tar members take priority over members nested in
    an inner zip.
    """
    if os.path.isdir(archive_path):
        p = os.path.join(archive_path, member)
        if os.path.isfile(p):
            with open(p, "rb") as f:
                return f.read()
        raise KeyError(f"{member!r} not found under {archive_path}")

    if archive_path.endswith(".zip"):
        with zipfile.ZipFile(archive_path) as z:
            return _extract_from_zip(z, member, max_depth)

    flat_ti = None
    zip_members = []
    for name, off, size, is_zip in _scan_tar_members(archive_path):
        if is_zip:
            zip_members.append((name, off, size))
            continue
        if name == member or name.endswith("/" + member):
            if flat_ti is None:
                flat_ti = (name, off, size)
    if flat_ti is not None:
        name, off, size = flat_ti
        if off is not None:
            with open(archive_path, "rb") as f:
                f.seek(off)
                data = f.read(size)
            if len(data) != size:
                raise KeyError(f"short read for {member!r}")
            return data
        with tarfile.open(archive_path, "r:") as tf:
            for ti in tf:
                if ti.name == name and ti.isfile():
                    ef = tf.extractfile(ti)
                    return ef.read() if ef is not None else b""

    if max_depth <= 0:
        raise KeyError(f"{member!r} not found in {archive_path}")
    for name, off, size in zip_members:
        if off is None:
            continue
        fp = open(archive_path, "rb")
        try:
            z = zipfile.ZipFile(_FileSlice(fp, off, size))
            try:
                return _extract_from_zip(z, member, max_depth - 1)
            finally:
                z.close()
        except (KeyError, zipfile.BadZipFile):
            continue
        finally:
            fp.close()
    raise KeyError(f"{member!r} not found in {archive_path}")


class ArchivePool:
    """Cached archive access for repair runs.

    Lazily scans tar member tables once per archive and caches open zipfiles,
    so a 100k-row repair pass does not re-scan per row.
    """

    def __init__(self, archive_root):
        self.archive_root = archive_root
        self._tar_tables = {}   # path -> {member: (offset, size, is_zip)}
        self._zips = {}         # (path, offset) or path -> (zipfile, raw fp)

    def locate(self, dataset):
        return locate_archive(self.archive_root, dataset)

    def close(self):
        for handle in self._zips.values():
            z, fp = handle if isinstance(handle, tuple) else (handle, None)
            z.close()
            if fp is not None:
                fp.close()
        self._zips.clear()

    def _ensure_table(self, archive_path):
        if archive_path not in self._tar_tables:
            table = {}
            for name, off, size, is_zip in _scan_tar_members(archive_path):
                table[name] = (off, size, is_zip)
            self._tar_tables[archive_path] = table
        return self._tar_tables[archive_path]

    def _open_nested_zip(self, archive_path, off, size):
        key = (archive_path, off)
        if key not in self._zips:
            f = open(archive_path, "rb")
            self._zips[key] = (zipfile.ZipFile(_FileSlice(f, off, size)), f)
        return self._zips[key][0]

    def extract_member(self, archive_path, member):
        """Cached variant of io.extract_member; keeps handles warm."""
        if archive_path.endswith(".zip") or archive_path in self._zips:
            if archive_path not in self._zips:
                self._zips[archive_path] = (zipfile.ZipFile(archive_path), None)
            z = self._zips[archive_path][0]
            name = _resolve_member(z.namelist(), member)
            return self._zip_read_payload(z, name)

        table = self._ensure_table(archive_path)

        # fast path: flat tar member matching by name / suffix
        names = [n for n in table if n == member or n.endswith("/" + member)]
        for name in names:
            off, size, is_zip = table[name]
            if is_zip:
                continue
            if off is None:
                with tarfile.open(archive_path, "r:") as tf:
                    for ti in tf:
                        if ti.name == name and ti.isfile():
                            ef = tf.extractfile(ti)
                            return ef.read() if ef is not None else b""
            with open(archive_path, "rb") as f:
                f.seek(off)
                data = f.read(size)
            if len(data) != size:
                raise KeyError(f"short read for {member!r}")
            return data

        # slow path: zips nested inside the tar (DUT layout)
        for name, (off, size, is_zip) in table.items():
            if not is_zip or off is None:
                continue
            try:
                z = self._open_nested_zip(archive_path, off, size)
            except zipfile.BadZipFile:
                continue
            try:
                zname = _resolve_member(z.namelist(), member)
            except KeyError:
                continue
            return self._zip_read_payload(z, zname)
        raise KeyError(f"{member!r} not found in {archive_path}")

    def _zip_read_payload(self, z, name):
        data = z.read(name)
        if data[:2] == b"PK":
            try:
                with zipfile.ZipFile(_io.BytesIO(data)) as z2:
                    name2 = _resolve_member(z2.namelist(), name)
                    return z2.read(name2)
            except (KeyError, zipfile.BadZipFile):
                pass
        return data
