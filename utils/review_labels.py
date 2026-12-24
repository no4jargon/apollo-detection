"""Serve the held-out test images and edit their annotations locally."""

import argparse
from contextlib import contextmanager
from dataclasses import dataclass
import fcntl
import hashlib
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import math
from pathlib import Path, PurePosixPath
import re
import shutil
from tempfile import NamedTemporaryFile
from urllib.parse import urlsplit
import webbrowser


IMAGE_TYPES = {".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".png": "image/png"}
FRAME_NAME = re.compile(r"frame(0|[1-9][0-9]*)")
ASSETS = {
    "/": ("index.html", "text/html"),
    "/app.js": ("app.js", "text/javascript"),
    "/style.css": ("style.css", "text/css"),
}


@dataclass(frozen=True)
class Frame:
    image: PurePosixPath
    label: PurePosixPath
    number: int

    @property
    def key(self):
        return self.image.as_posix()


def frame_from_path(value):
    path = PurePosixPath(value)
    number = FRAME_NAME.fullmatch(path.stem)
    if (
        path.parts[:2] != ("test", "images")
        or len(path.parts) != 5
        or path.as_posix() != value
        or ".." in path.parts
        or "\\" in value
        or path.suffix.lower() not in IMAGE_TYPES
        or number is None
    ):
        raise ValueError(f"Expected test/images/<dataset>/<sequence>/frameN.<ext>, got {value!r}")
    return Frame(path, PurePosixPath(*path.parts[2:]).with_suffix(".json"), int(number[1]))


def natural_key(value):
    return tuple(
        int(part) if index % 2 else part.casefold()
        for index, part in enumerate(re.split(r"(\d+)", value))
    )


def validate_objects(objects, classes=None):
    if not isinstance(objects, list):
        raise ValueError("Expected a list of boxes")
    for index, box in enumerate(objects):
        if not isinstance(box, dict) or set(box) != {"class", "bbox"}:
            raise ValueError(f"Box {index + 1} needs a class and coordinates")
        name, coordinates = box["class"], box["bbox"]
        if not isinstance(name, str) or not name or (classes is not None and name not in classes):
            raise ValueError(f"Invalid class for box {index + 1}")
        if (
            not isinstance(coordinates, list)
            or len(coordinates) != 4
            or any(type(value) not in (int, float) or abs(value) > 2 or not math.isfinite(value)
                   for value in coordinates)
        ):
            raise ValueError(f"Expected normalized center coordinates for box {index + 1}")
        cx, cy, width, height = coordinates
        if (
            width <= 0 or height <= 0
            or min(cx - width / 2, cy - height / 2) < -1e-5
            or max(cx + width / 2, cy + height / 2) > 1 + 1e-5
        ):
            raise ValueError(f"Box {index + 1} has zero area or extends outside the image")


def read_annotation(raw):
    if raw is None:
        return {"objects": [], "status": "missing"}
    try:
        data = json.loads(raw)
        if not isinstance(data, dict) or set(data) != {f"object_{index}" for index in range(len(data))}:
            raise ValueError("Expected consecutive object_N keys")
        objects = [data[f"object_{index}"] for index in range(len(data))]
        validate_objects(objects)
    except (ValueError, RecursionError) as error:
        return {"objects": [], "status": "invalid", "error": str(error)}
    return {"objects": objects, "status": "positive" if objects else "negative"}


def read_optional(path):
    try:
        return path.read_bytes()
    except FileNotFoundError:
        return None


def revision(data):
    return "missing" if data is None else hashlib.sha256(data).hexdigest()


def json_bytes(data):
    return (json.dumps(data, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def replace_file(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False) as temporary:
        pending = Path(temporary.name)
        try:
            temporary.write(data)
            temporary.close()
            pending.replace(path)
        finally:
            pending.unlink(missing_ok=True)


class StaleAnnotation(ValueError):
    pass


class ReviewStore:
    def __init__(self, data_root, metadata_root):
        self.root = Path(data_root).resolve()
        self.labels = self.root / "test" / "bounding_box_classes"
        if not self.labels.is_dir() or self.labels.resolve() != self.labels:
            raise ValueError(f"Expected a local test label directory at {self.labels}")
        self.metadata = Path(metadata_root).resolve() / "review"
        if self.metadata.is_relative_to(self.root):
            raise ValueError("Keep review metadata outside the dataset root")
        classes = (self.root / "classes.txt").read_text(encoding="utf-8").splitlines()
        self.classes = list(dict.fromkeys(name.strip() for name in classes if name.strip()))
        if not self.classes:
            raise ValueError("classes.txt is empty")
        frames = [
            frame_from_path(line)
            for line in (self.root / "test.txt").read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
        if not frames or len({frame.label for frame in frames}) != len(frames):
            raise ValueError("test.txt must list each held-out frame exactly once")
        for frame in frames:
            if not self.image_path(frame).is_file():
                raise ValueError(f"Missing test image {frame.key}")
        self.frames = sorted(
            frames, key=lambda frame: (natural_key(frame.label.parts[0]),
                                      natural_key(frame.label.parts[1]), frame.number, frame.key),
        )

    @contextmanager
    def write_lock(self):
        self.metadata.mkdir(parents=True, exist_ok=True)
        with (self.metadata / "write.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            yield

    def image_path(self, frame):
        return self.root / frame.image

    def label_path(self, frame):
        path = self.labels / frame.label
        if path.resolve() != path:
            raise ValueError(f"Test annotation has a symlink in its path: {frame.label}")
        return path

    def reviewed(self, frame, current_revision=None):
        mark = read_optional(self.metadata / "reviewed" / frame.label)
        if mark is None:
            return False
        if current_revision is None:
            current_revision = revision(read_optional(self.label_path(frame)))
        return mark == current_revision.encode("ascii")

    def catalog(self):
        return {
            "classes": self.classes,
            "frames": [
                {
                    "path": frame.key,
                    "dataset": frame.label.parts[0],
                    "sequence": frame.label.parts[1],
                    "number": frame.number,
                    "reviewed": self.reviewed(frame),
                }
                for frame in self.frames
            ],
        }

    def detail(self, frame):
        raw = read_optional(self.label_path(frame))
        current_revision = revision(raw)
        return {
            **read_annotation(raw),
            "revision": current_revision,
            "reviewed": self.reviewed(frame, current_revision),
        }

    def update(self, frame, payload):
        if (
            not isinstance(payload, dict)
            or payload.get("path") != frame.key
            or not isinstance(payload.get("revision"), str)
            or type(payload.get("review")) is not bool
            or not set(payload) <= {"path", "revision", "objects", "review"}
            or ("objects" not in payload and not payload["review"])
        ):
            raise ValueError("Invalid save request")
        if "objects" in payload:
            validate_objects(payload["objects"])

        with self.write_lock():
            path = self.label_path(frame)
            old = read_optional(path)
            if payload["revision"] != revision(old):
                raise StaleAnnotation("This label changed on disk. Reload the frame before saving.")
            previous = read_annotation(old)
            if "objects" in payload:
                objects = payload["objects"]
                existing_classes = {box["class"] for box in previous["objects"]}
                validate_objects(objects, existing_classes | set(self.classes))
                if previous["status"] in {"missing", "invalid"} or objects != previous["objects"]:
                    original = self.metadata / "originals" / frame.label
                    missing = original.with_suffix(".missing")
                    if not original.exists() and not missing.exists():
                        replace_file(missing if old is None else original, b"" if old is None else old)
                    data = {f"object_{index}": box for index, box in enumerate(objects)}
                    old = json_bytes(data)
                    replace_file(path, old)
            elif previous["status"] == "invalid":
                raise ValueError("Correct this label before marking it reviewed")
            if payload["review"]:
                replace_file(self.metadata / "reviewed" / frame.label, revision(old).encode("ascii"))
            return self.detail(frame)


class ReviewHandler(BaseHTTPRequestHandler):
    def end_headers(self):
        self.send_header("Cache-Control", "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Referrer-Policy", "no-referrer")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'",
        )
        super().end_headers()

    def respond(self, status, content_type, data):
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def respond_json(self, status, data):
        self.respond(status, "application/json; charset=utf-8", json_bytes(data))

    def frame_at(self, route, kind):
        match = re.fullmatch(rf"/api/{kind}/(\d{{1,9}})", route)
        if match:
            index = int(match[1])
            if index < len(self.server.store.frames):
                return self.server.store.frames[index]
        return None

    def do_GET(self):
        if self.headers.get("Host") != self.server.authority:
            self.respond_json(HTTPStatus.FORBIDDEN, {"error": "Use the localhost reviewer URL"})
            return
        route = urlsplit(self.path).path
        store = self.server.store
        try:
            if route in ASSETS:
                filename, mime = ASSETS[route]
                data = (Path(__file__).with_name("label_review") / filename).read_bytes()
                self.respond(HTTPStatus.OK, f"{mime}; charset=utf-8", data)
            elif route == "/api/catalog":
                self.respond_json(HTTPStatus.OK, store.catalog())
            elif (frame := self.frame_at(route, "frames")) is not None:
                self.respond_json(HTTPStatus.OK, store.detail(frame))
            elif (frame := self.frame_at(route, "images")) is not None:
                with store.image_path(frame).open("rb") as image:
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", IMAGE_TYPES[frame.image.suffix.lower()])
                    self.send_header("Content-Length", str(store.image_path(frame).stat().st_size))
                    self.end_headers()
                    shutil.copyfileobj(image, self.wfile)
            else:
                self.respond_json(HTTPStatus.NOT_FOUND, {"error": "Frame or resource not found"})
        except FileNotFoundError:
            self.respond_json(HTTPStatus.NOT_FOUND, {"error": "Image or resource is missing on disk"})
        except (ConnectionError, TimeoutError):
            return
        except (OSError, ValueError) as error:
            self.respond_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})

    def do_POST(self):
        if (
            self.headers.get("Host") != self.server.authority
            or self.headers.get("Origin") != f"http://{self.server.authority}"
        ):
            self.respond_json(HTTPStatus.FORBIDDEN, {"error": "Open the reviewer from its localhost URL"})
            return
        route = urlsplit(self.path).path
        frame = self.frame_at(route, "frames")
        if frame is None:
            self.respond_json(HTTPStatus.NOT_FOUND, {"error": "Frame not found"})
            return
        if self.headers.get_content_type() != "application/json":
            self.respond_json(HTTPStatus.UNSUPPORTED_MEDIA_TYPE, {"error": "Use a JSON save request"})
            return
        try:
            length = int(self.headers.get("Content-Length", ""))
            if not 0 < length <= 1_000_000:
                raise ValueError("Invalid save request length")
            data = self.server.store.update(frame, json.loads(self.rfile.read(length)))
            self.respond_json(HTTPStatus.OK, data)
        except StaleAnnotation as error:
            self.respond_json(HTTPStatus.CONFLICT, {"error": str(error)})
        except (ValueError, RecursionError) as error:
            self.respond_json(HTTPStatus.BAD_REQUEST, {"error": str(error)})
        except OSError as error:
            self.respond_json(HTTPStatus.INTERNAL_SERVER_ERROR, {"error": str(error)})

    def log_request(self, code="-", size="-"):
        if str(code).startswith("5"):
            super().log_request(code, size)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, default=Path("data031226"))
    parser.add_argument("--metadata-root", type=Path)
    parser.add_argument("--port", type=int, default=8765)
    parser.add_argument("--no-open", action="store_true", help="Print the URL without opening a browser")
    args = parser.parse_args()
    root = args.data_root.resolve()
    try:
        store = ReviewStore(root, args.metadata_root or root.with_name(f"{root.name}_metadata"))
        server = ThreadingHTTPServer(("127.0.0.1", args.port), ReviewHandler)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    with server:
        server.store = store
        server.authority = f"127.0.0.1:{server.server_port}"
        url = f"http://{server.authority}"
        print(f"Review {len(store.frames):,} held-out images at {url}", flush=True)
        if not args.no_open:
            webbrowser.open(url)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
