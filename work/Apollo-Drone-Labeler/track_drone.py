#!/usr/bin/env python3
"""Draw and review a single drone track with SAM 2.1 in a video or image sequence."""

import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import tempfile

import cv2
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
BUNDLED_SOURCE = SCRIPT_DIR / "inputs" / "drone-chasing-banniuk"
DEFAULT_VIDEO = BUNDLED_SOURCE if BUNDLED_SOURCE.is_dir() else (
    Path.home() / "Downloads" / "Apollo-FPV-Chase-Videos" / "fpv-freestyle-drone-chasing-drone.mp4"
)
WINDOW = "Drone box labeler | SAM 2.1"
SAM_CACHE = Path.home() / "Library" / "Caches" / "apollo-track-drone"
BUNDLED_CHECKPOINT = SCRIPT_DIR / "weights" / "sam2.1_t.pt"
SAM_CHECKPOINT = BUNDLED_CHECKPOINT if BUNDLED_CHECKPOINT.is_file() else SAM_CACHE / "sam2.1_t.pt"
DRAFT_LOCK = ".draft.lock"
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}
TEXT = (239, 237, 228)
APPROVED = (119, 231, 152)
PREVIEW = (65, 194, 255)


def sha256_file(path):
    digest = hashlib.sha256()
    with path.open("rb") as source:
        while chunk := source.read(1024 * 1024):
            digest.update(chunk)
    return digest


def write_json(path, value):
    fd, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    temporary = Path(name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as stream:
            json.dump(value, stream, indent=2)
            stream.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


@contextmanager
def lock_draft(directory):
    directory.mkdir(parents=True, exist_ok=True)
    if os.name == "nt":
        import msvcrt

        with (directory / DRAFT_LOCK).open("a+b") as lock:
            lock.seek(0)
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError as error:
                raise ValueError(f"Could not lock the draft directory {directory}: {error}") from error
            try:
                yield
            finally:
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_UNLCK, 1)
        return

    import fcntl

    fd = os.open(directory, os.O_RDONLY)
    try:
        try:
            fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as error:
            raise ValueError(f"This draft is already open: {directory}") from error
        yield
    finally:
        os.close(fd)


class Video:
    def __init__(self, capture, path):
        self.capture = capture
        self.path = path
        self.count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        self.fps = capture.get(cv2.CAP_PROP_FPS)
        self.width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        self.height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if min(self.count, self.width, self.height) < 1 or not np.isfinite(self.fps) or self.fps <= 0:
            raise ValueError("Could not read the video's dimensions, frame count, or frame rate")
        self.number = -1
        self.frame = None

    def seek(self, number):
        number = max(0, min(self.count - 1, number))
        if number == self.number:
            return
        if int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) != number:
            if not self.capture.set(cv2.CAP_PROP_POS_FRAMES, number):
                raise ValueError(f"Could not seek to frame {number}")
        ok, frame = self.capture.read()
        if not ok or int(self.capture.get(cv2.CAP_PROP_POS_FRAMES)) != number + 1:
            raise ValueError(f"Could not decode frame {number} at the expected position")
        if frame.shape[:2] != (self.height, self.width):
            raise ValueError(f"Frame {number} has unexpected dimensions")
        self.number, self.frame = number, frame

    def label_name(self, number):
        return f"frame{number}.json"

    def source_identity(self):
        return {"video": str(self.path), "sha256": sha256_file(self.path).hexdigest()}


class ImageSequence:
    def __init__(self, path):
        def frame_order(file):
            parts = re.split(r"([0-9]+)", file.name.casefold())
            return tuple(int(part) if index % 2 else part for index, part in enumerate(parts)), file.name

        self.path = path
        self.files = sorted(
            (file for file in path.iterdir() if not file.name.startswith("._")
             and file.suffix.lower() in IMAGE_SUFFIXES and file.is_file()),
            key=frame_order,
        )
        self.count = len(self.files)
        if not self.files:
            raise ValueError(f"No supported images found in {path}")
        stems = {file.stem.casefold() for file in self.files}
        if len(stems) != self.count:
            raise ValueError(f"Image filenames must have unique stems in {path}")
        if ".source" in stems:
            raise ValueError(f"Rename the image with the reserved filename stem .source in {path}")
        self.number = 0
        self.frame = self.decode(self.files[0])
        self.height, self.width = self.frame.shape[:2]

    @staticmethod
    def decode(file):
        frame = cv2.imdecode(np.fromfile(file, dtype=np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            raise ValueError(f"Could not read image {file}")
        return frame

    def read(self, number):
        file = self.files[number]
        frame = self.decode(file)
        if frame.shape[:2] != (self.height, self.width):
            raise ValueError(f"{file.name} must be {self.width} × {self.height} pixels to match the sequence")
        return frame

    def seek(self, number):
        number = max(0, min(self.count - 1, number))
        if number != self.number:
            self.frame = self.read(number)
            self.number = number

    def label_name(self, number):
        return self.files[number].with_suffix(".json").name

    def source_identity(self):
        digest = hashlib.sha256()
        for file in self.files:
            digest.update(os.fsencode(file.name) + b"\0")
            digest.update(sha256_file(file).digest())
        return {"image_folder": str(self.path), "sha256": digest.hexdigest()}


def load_sam(checkpoint, device):
    os.environ.setdefault("PYTORCH_ENABLE_MPS_FALLBACK", "1")
    try:
        import torch
        from ultralytics.models.sam import SAM2VideoPredictor
        from ultralytics.utils.downloads import attempt_download_asset
    except ImportError as error:
        raise ValueError(f"SAM 2.1 dependencies could not be imported: {error}") from error

    if not checkpoint.is_file() and checkpoint == SAM_CHECKPOINT:
        checkpoint.parent.mkdir(parents=True, exist_ok=True)
        checkpoint = Path(attempt_download_asset(str(checkpoint), release="v8.3.0"))
    if not checkpoint.is_file():
        raise ValueError(f"SAM 2.1 Hiera Tiny weights not found: {checkpoint}")
    if device == "auto":
        if torch.cuda.is_available():
            device = "cuda"
        else:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
    if device == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CUDA is unavailable in this Python environment. Check the NVIDIA driver and CUDA-enabled PyTorch.")
        device = "cuda:0"
        device_name = torch.cuda.get_device_name(0)
    else:
        device_name = device.upper()
    print(f"Loading SAM 2.1 Hiera Tiny on {device_name}", flush=True)
    predictor = SAM2VideoPredictor(overrides={
        "model": str(checkpoint), "imgsz": 1024, "device": device,
        "verbose": False, "save": False,
    })
    predictor.setup_model(verbose=False)
    return predictor


def image_sequence_loader(sequence, first):
    from ultralytics.data.loaders import LoadImagesAndVideos, SourceTypes

    class ImageSequenceLoader(LoadImagesAndVideos):
        def __init__(self):
            self.files = sequence.files
            self.frame = first
            self.nf = self.ni = self.frames = sequence.count
            self.bs = 1
            self.cap = None
            self.fps = 0
            self.mode = "video"  # Keep SAM's temporal state between images.
            self.source_type = SourceTypes()

        def __next__(self):
            if self.frame >= self.frames:
                raise StopIteration
            file = self.files[self.frame]
            image = sequence.read(self.frame)
            self.frame += 1
            return [str(file)], [image], [""]

    return ImageSequenceLoader()


def sam_boxes(predictor, video, first, box):
    from ultralytics.data.build import load_inference_source

    images = isinstance(video, ImageSequence)
    source = image_sequence_loader(video, first) if images else load_inference_source(
        str(video.path), batch=1, vid_stride=1,
    )
    results = None
    try:
        if not images:
            if not source.cap.isOpened() or not source.cap.set(cv2.CAP_PROP_POS_FRAMES, first):
                raise ValueError(f"Could not start SAM at frame {first}")
            source.frame = first  # This loader counts the current frame starting at one.
        x, y, w, h = box
        results = predictor(source=source, stream=True, bboxes=[[x, y, x + w, y + h]])
        for number, result in enumerate(results, start=first):
            if images:
                aligned = number < video.count and Path(result.path) == video.files[number]
            else:
                aligned = int(source.cap.get(cv2.CAP_PROP_POS_FRAMES)) == number + 1
            if not aligned:
                raise ValueError(f"SAM decoded an unexpected frame at {number}")
            if number == first:
                continue  # Preserve the user's drawn box as the label for this frame.
            masks = result.masks
            detected = (0, 0, 0, 0)
            if masks is not None and len(masks):
                pixels = masks.data[0].cpu().numpy().astype(np.uint8)
                detected = cv2.boundingRect(pixels)
            yield number, detected
    finally:
        if results is not None:
            results.close()
        source.close()


class Draft:
    def __init__(self, directory, video):
        self.directory = directory
        self.width, self.height = video.width, video.height
        self.label_names = [video.label_name(number) for number in range(video.count)]
        metadata = {**video.source_identity(), "size": [self.width, self.height], "frame_count": video.count}
        source_file = directory / ".source.json"
        if source_file.exists():
            previous = json.loads(source_file.read_text())
            keys = ("sha256", "size", "frame_count")
            if not isinstance(previous, dict) or any(previous.get(k) != metadata[k] for k in keys):
                raise ValueError(f"Draft belongs to a different source: {directory}")
        elif any(path.name != DRAFT_LOCK and not path.name.startswith("._") for path in directory.iterdir()):
            raise ValueError(f"Choose an empty draft directory: {directory}")
        else:
            write_json(source_file, metadata)

        self.boxes = {}
        frame_numbers = {name: number for number, name in enumerate(self.label_names)}
        pattern = "*.json" if isinstance(video, ImageSequence) else "frame*.json"
        for path in directory.glob(pattern):
            if path == source_file or path.name.startswith("._"):
                continue
            if path.name not in frame_numbers:
                raise ValueError(f"Unexpected frame label: {path}")
            try:
                annotation = json.loads(path.read_text())
                cx, cy, w, h = annotation["object_0"]["bbox"]
                box = (round((cx - w / 2) * self.width), round((cy - h / 2) * self.height),
                       round(w * self.width), round(h * self.height))
                if (set(annotation) != {"object_0"} or annotation["object_0"]["class"] != "drone"
                        or not self.inside(box)):
                    raise ValueError("Expected one drone box inside the image")
            except (KeyError, TypeError, ValueError, OverflowError) as error:
                raise ValueError(f"Invalid draft label {path}: {error}") from error
            self.boxes[frame_numbers[path.name]] = box

    def inside(self, box):
        x, y, w, h = box
        return min(x, y) >= 0 and min(w, h) >= 2 and x + w <= self.width and y + h <= self.height

    def save(self, number, box):
        x, y, w, h = box
        normalized = [(x + w / 2) / self.width, (y + h / 2) / self.height,
                      w / self.width, h / self.height]
        write_json(self.directory / self.label_names[number], {"object_0": {"class": "drone", "bbox": normalized}})
        self.boxes[number] = box

    def clear(self, number):
        (self.directory / self.label_names[number]).unlink(missing_ok=True)
        self.boxes.pop(number, None)


class Labeler:
    def __init__(self, video, draft, batch, predictor):
        self.video = video
        self.draft = draft
        self.batch = batch
        self.predictor = predictor
        self.pending = {}
        self.track = None
        self.track_frame = None
        self.tracking = False
        self.track_start = None
        self.anchor = self.cursor = None
        self.status = "Draw a box around the drone to start."
        scale = min(2, 1120 / video.width, 680 / video.height)
        self.width = max(2, round(video.width * scale))
        self.height = max(2, round(video.height * scale))
        self.panel_width = max(self.width, 720)
        self.image_left = (self.panel_width - self.width) // 2

    def discard_from(self, number):
        self.pending = {frame: box for frame, box in self.pending.items() if frame < number}

    def pause(self, status):
        self.tracking = False
        self.status = status

    def reset_track(self):
        if self.track is not None:
            self.track.close()
        self.track = None
        self.track_frame = None

    def pixel(self, x, y):
        return (min(self.video.width, max(0, round((x - self.image_left) * self.video.width / self.width))),
                min(self.video.height, max(0, round(y * self.video.height / self.height))))

    def drawn_box(self):
        x1, y1 = self.anchor
        x2, y2 = self.cursor
        return min(x1, x2), min(y1, y2), abs(x2 - x1), abs(y2 - y1)

    def mouse(self, event, x, y, _flags, _data):
        if event == cv2.EVENT_LBUTTONDOWN:
            self.anchor = self.cursor = None
            if self.height <= y < self.height + 24:
                self.pause("Drag a box on this frame to start tracking here.")
                self.video.seek(round(x / (self.panel_width - 1) * (self.video.count - 1)))
            elif self.image_left <= x < self.image_left + self.width and 0 <= y < self.height:
                self.pause("Drag around the drone, then press Space to track.")
                self.anchor = self.cursor = self.pixel(x, y)
        elif self.anchor is not None and event in (cv2.EVENT_MOUSEMOVE, cv2.EVENT_LBUTTONUP):
            if event == cv2.EVENT_MOUSEMOVE and not (_flags & cv2.EVENT_FLAG_LBUTTON):
                self.anchor = self.cursor = None
                return
            self.cursor = self.pixel(x, y)
            if event == cv2.EVENT_LBUTTONUP:
                box = self.drawn_box()
                self.anchor = self.cursor = None
                if self.draft.inside(box):
                    self.reset_track()
                    self.discard_from(self.video.number)
                    self.pending[self.video.number] = box
                    self.status = "Box drawn. Space to track or S to save through this frame."

    def box_at(self, number):
        return self.pending.get(number) or self.draft.boxes.get(number)

    def toggle_tracking(self):
        if self.tracking:
            self.pause("Paused. Review the amber boxes, then press S to save through this frame.")
            return
        box = self.box_at(self.video.number)
        if box is None:
            self.status = "Draw a box on this frame first."
            return
        if self.video.number == self.video.count - 1:
            self.status = "End of sequence. S saves through this frame."
            return
        if self.track_frame != self.video.number:
            self.reset_track()
            self.track = sam_boxes(self.predictor, self.video, self.video.number, box)
            self.track_frame = self.video.number
        self.discard_from(self.video.number + 1)
        self.track_start = self.video.number
        self.tracking = True
        self.status = "SAM 2.1 tracking forward. Space to pause."

    def advance(self):
        next_frame = self.video.number + 1
        if next_frame in self.draft.boxes:
            self.pause("Stopped before a saved box. Save this segment, then step to the saved frame.")
            return
        try:
            prediction = next(self.track, None)
            if prediction is None:
                raise ValueError("SAM's video decoder ended early")
            predicted_frame, box = prediction
            if predicted_frame != next_frame:
                raise ValueError(f"SAM returned frame {predicted_frame}; expected frame {next_frame}")
            self.video.seek(next_frame)
        except (OSError, ValueError, RuntimeError, cv2.error) as error:
            print(f"Tracking stopped at frame {next_frame}: {error}", flush=True)
            self.reset_track()
            self.pause("SAM stopped. Press S to save the boxes you have reviewed.")
            return
        self.track_frame = next_frame
        if not self.draft.inside(box):
            self.reset_track()
            self.pause("SAM lost the drone. Redraw here, or skip to where it reappears.")
            return
        x, y, w, h = box
        if x == 0 or y == 0 or x + w == self.video.width or y + h == self.video.height:
            self.reset_track()
            self.pause("Box reached the edge. Inspect this frame before continuing.")
            return
        self.pending[self.video.number] = box
        reached_end = self.video.number == self.video.count - 1
        reached_batch = self.batch and self.video.number - self.track_start >= self.batch
        if reached_end:
            self.reset_track()
        if reached_end or reached_batch:
            self.pause("Review the amber boxes. S saves through this frame. Space tracks farther.")

    def save_through_current(self):
        self.pause("Review paused.")
        numbers = sorted(frame for frame in self.pending if frame <= self.video.number)
        for number in numbers:
            self.draft.save(number, self.pending[number])
            del self.pending[number]
        discarded = len(self.pending)
        self.pending.clear()
        self.status = f"Saved {len(numbers)} through frame {self.video.number}."
        if discarded:
            self.status += f" Discarded {discarded} later preview box(es)."

    def navigate(self, offset):
        self.pause("Review the box here, or redraw to replace it.")
        self.video.seek(self.video.number + offset)

    def key(self, key):
        if key in (27, ord("q")):
            return False
        if self.anchor is not None:
            return True
        if key == ord(" "):
            self.toggle_tracking()
        elif key == ord("s"):
            self.save_through_current()
        elif key == ord("x"):
            self.pause("Box removed on this frame. Step forward or redraw.")
            self.reset_track()
            self.discard_from(self.video.number)
            self.draft.clear(self.video.number)
        elif key in (ord("a"), ord("d"), ord("["), ord("]")):
            self.navigate({ord("a"): -1, ord("d"): 1, ord("["): -15, ord("]"): 15}[key])
        return True

    def render(self):
        canvas = np.full((self.height + 105, self.panel_width, 3), (35, 30, 26), np.uint8)
        interpolation = cv2.INTER_NEAREST if self.width >= self.video.width else cv2.INTER_AREA
        canvas[:self.height, self.image_left:self.image_left + self.width] = cv2.resize(
            self.video.frame, (self.width, self.height), interpolation=interpolation)

        box = self.drawn_box() if self.anchor is not None else self.box_at(self.video.number)
        if box is not None:
            x, y, w, h = box
            sx, sy = self.width / self.video.width, self.height / self.video.height
            p1 = (self.image_left + round(x * sx), round(y * sy))
            p2 = (self.image_left + min(self.width - 1, round((x + w) * sx)),
                  min(self.height - 1, round((y + h) * sy)))
            saved = self.anchor is None and self.video.number not in self.pending
            cv2.rectangle(canvas, p1, p2, APPROVED if saved else PREVIEW, 1)

        scale = (self.panel_width - 1) / max(1, self.video.count - 1)
        bar = canvas[self.height:self.height + 24]
        bar[:] = (62, 56, 51)
        for number in self.draft.boxes:
            bar[8:16, round(number * scale)] = APPROVED
        for number in self.pending:
            bar[8:16, round(number * scale)] = PREVIEW
        cv2.line(bar, (round(self.video.number * scale), 2), (round(self.video.number * scale), 21), TEXT, 1)

        if isinstance(self.video, ImageSequence):
            position = self.video.files[self.video.number].name
        else:
            position = f"{self.video.number / self.video.fps:.2f}s"
        info = (f"Frame {self.video.number} / {self.video.count - 1}     {position}"
                f"     {len(self.draft.boxes)} saved     {len(self.pending)} pending")
        keys = "Space Track / Pause    A/D Step    [/] Jump    S Approve through here    X Clear    Q Quit"
        for offset, message, color in ((45, info, TEXT), (69, self.status, PREVIEW), (94, keys, TEXT)):
            cv2.putText(canvas, message, (10, self.height + offset), cv2.FONT_HERSHEY_SIMPLEX,
                        0.49, color, 1, cv2.LINE_AA)
        return canvas

    def run(self):
        if sys.platform.startswith("linux") and not (os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY")):
            raise ValueError("Open the labeler from a graphical Linux desktop so it can display the annotation window.")
        cv2.namedWindow(WINDOW, cv2.WINDOW_AUTOSIZE)
        try:
            cv2.imshow(WINDOW, self.render())
            cv2.setMouseCallback(WINDOW, self.mouse)
            ui_framework = getattr(cv2, "currentUIFramework", None)
            cocoa = ui_framework() == "COCOA" if ui_framework else sys.platform == "darwin"
            while cocoa or cv2.getWindowProperty(WINDOW, cv2.WND_PROP_VISIBLE) >= 1:
                cv2.imshow(WINDOW, self.render())
                raw_key = cv2.waitKey(40)
                key = raw_key & 0xff if raw_key >= 0 else -1
                if ord("A") <= key <= ord("Z"):
                    key += ord("a") - ord("A")
                if not self.key(key):
                    break
                if self.tracking:
                    self.advance()
        finally:
            self.reset_track()
            cv2.destroyAllWindows()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path, nargs="?", default=DEFAULT_VIDEO, help="Video file or image folder")
    parser.add_argument("--output", type=Path, help="Draft directory (defaults under work/drone_labels/)")
    parser.add_argument("--start-frame", type=int, help="Zero-based position (default: last saved frame or 0)")
    parser.add_argument("--batch", type=int, default=0, help="Frames per tracking run; 0 tracks continuously (default)")
    parser.add_argument("--checkpoint", type=Path, default=SAM_CHECKPOINT, help="Path to sam2.1_t.pt")
    parser.add_argument("--device", choices=("auto", "cuda", "mps", "cpu"), default="auto", help="SAM inference device")
    args = parser.parse_args()
    source_path = args.source.expanduser().resolve()
    images = source_path.is_dir()
    if not images and not source_path.is_file():
        parser.error(f"Source not found: {source_path}")
    if args.batch < 0:
        parser.error("--batch must be zero or greater")
    draft_root = SCRIPT_DIR / "drone_labels"
    default_output = draft_root / "image_sequences" / source_path.name if images else draft_root / source_path.stem
    output = args.output or default_output
    output = output.expanduser().resolve()

    capture = None
    try:
        if images:
            video = ImageSequence(source_path)
        else:
            capture = cv2.VideoCapture(str(source_path))
            if not capture.isOpened():
                raise ValueError(f"Could not open video: {source_path}")
            video = Video(capture, source_path)
        if args.start_frame is not None and not 0 <= args.start_frame < video.count:
            raise ValueError(f"--start-frame must be between 0 and {video.count - 1}")
        with lock_draft(output):
            draft = Draft(output, video)
            start = args.start_frame if args.start_frame is not None else max(draft.boxes, default=0)
            video.seek(start)
            print(f"Draft labels: {output}", flush=True)
            predictor = load_sam(args.checkpoint.expanduser(), args.device)
            labeler = Labeler(video, draft, args.batch, predictor)
            labeler.run()
            if labeler.pending:
                print(f"Discarded {len(labeler.pending)} unsaved preview box(es).")
    except (OSError, ValueError, RuntimeError, cv2.error) as error:
        parser.exit(1, f"{error}\n")
    finally:
        if capture is not None:
            capture.release()


if __name__ == "__main__":
    main()
