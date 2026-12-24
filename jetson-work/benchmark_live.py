"""Time standalone Apollo detections from a live ROS 2 camera topic."""

import argparse
from collections import deque
import json
from pathlib import Path
from threading import Condition, Thread
from time import perf_counter

import cv2
import numpy as np
from PIL import Image
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import QoSHistoryPolicy, QoSProfile, QoSReliabilityPolicy
from sensor_msgs.msg import Image as CameraImage

from tensorrt_engine import TensorRTEngine


class LatestImage:
    def __init__(self):
        self.changed = Condition()
        self.number = 0
        self.frame = None

    def receive(self, message):
        arrival = perf_counter()
        with self.changed:
            self.number += 1
            self.frame = (self.number, arrival, message)
            self.changed.notify()

    def after(self, number, deadline):
        with self.changed:
            if self.changed.wait_for(lambda: self.number > number, max(0, deadline - perf_counter())):
                return self.frame
            return None


def image_from_message(message):
    encoding = message.encoding.lower()
    channels = {"rgb8": 3, "bgr8": 3, "mono8": 1, "8uc1": 1}.get(encoding)
    if channels is None:
        raise ValueError(f"Unsupported camera image encoding {message.encoding}")
    width_bytes = channels * message.width
    pixels = np.frombuffer(message.data, dtype=np.uint8, count=message.step * message.height)
    pixels = pixels.reshape(message.height, message.step)[:, :width_bytes]
    if channels == 3:
        pixels = pixels.reshape(message.height, message.width, 3)
        if encoding == "bgr8":
            pixels = pixels[:, :, ::-1]
    return Image.fromarray(pixels)


def resize_for_letterbox(image, height, width):
    """Match the RGB/grayscale inference resize in dataloader.py."""
    source_w, source_h = image.size
    scale = min(height / source_h, width / source_w)
    resized_w = max(1, min(width, round(scale * source_w)))
    resized_h = max(1, min(height, round(scale * source_h)))
    left, top = (width - resized_w) // 2, (height - resized_h) // 2
    if image.size != (resized_w, resized_h):
        image = image.resize((resized_w, resized_h), getattr(Image, "Resampling", Image).BILINEAR)
    geometry = (source_w, source_h, resized_w / source_w, resized_h / source_h, left, top)
    return np.asarray(image), geometry


def write_letterbox(pixels, geometry, output):
    """Normalize and pad directly in the destination float32 array."""
    height, width = pixels.shape[-2:]
    left, top = geometry[-2:]
    if output.shape[-2:] != (height, width):
        output.fill(np.float32(114 / 255))
    content = output[..., top:top + height, left:left + width]
    np.divide(pixels, np.float32(255), out=content, dtype=np.float32)


def boxes_in_source(candidates, geometry):
    """Mirror the deployment score floor, class-aware NMS, and source clipping."""
    rows = candidates[0]
    sizes = rows[:, 2:4] - rows[:, :2]
    valid = np.isfinite(rows).all(axis=1) & (rows[:, 4] >= 0.6) & (sizes > 0).all(axis=1)
    rows = rows[valid].astype(np.float32)
    order = np.argsort(-rows[:, 4], kind="stable")
    area = np.prod(rows[:, 2:4] - rows[:, :2], axis=1)
    keep = []
    while len(order) and len(keep) < 10:
        first, rest = order[0], order[1:]
        keep.append(first)
        top_left = np.maximum(rows[first, :2], rows[rest, :2])
        bottom_right = np.minimum(rows[first, 2:4], rows[rest, 2:4])
        overlap = np.prod(np.maximum(bottom_right - top_left, 0), axis=1)
        iou = overlap / (area[first] + area[rest] - overlap)
        order = rest[(rows[first, 5] != rows[rest, 5]) | (iou <= 0.65)]
    source = rows[keep]
    width, height, scale_x, scale_y, left, top = geometry
    source[:, 0:4:2] = np.clip((source[:, 0:4:2] - left) / scale_x, 0, width)
    source[:, 1:4:2] = np.clip((source[:, 1:4:2] - top) / scale_y, 0, height)
    return source[((source[:, 2:4] - source[:, :2]) > 0).all(axis=1)]


class DetectorInput:
    def __init__(self, shape):
        batch, self.channels, self.height, self.width = shape
        if batch != 1 or self.channels not in (3, 4):
            raise ValueError(f"Expected an Apollo batch-one RGB or temporal input, got {shape}")
        self.tensor = np.empty(shape, dtype=np.float32)
        self.grayscale = deque(maxlen=2)
        self.heatmaps = deque(maxlen=2)
        if self.channels == 4:
            # The next input needs only the two latest normalized gray planes.
            self.gray_planes = np.empty((3, self.height, self.width), dtype=np.float32)
            self.gray_index = 0
        self.last_size = self.last_timestamp = self.last_interval = None

    def prepare(self, message):
        source = image_from_message(message)
        temporal = self.channels == 4
        mode = "L" if temporal else "RGB"
        if source.mode != mode:
            source = source.convert(mode)
        pixels, geometry = resize_for_letterbox(source, self.height, self.width)
        if not temporal:
            write_letterbox(pixels.transpose(2, 0, 1), geometry, self.tensor[0])
            return self.tensor, geometry

        stamp = message.header.stamp
        timestamp = stamp.sec + stamp.nanosec / 1e9 if stamp.sec or stamp.nanosec else None
        interval = timestamp - self.last_timestamp if timestamp is not None and self.last_timestamp is not None else None
        gap = interval is not None and (interval <= 0 or (self.last_interval is not None and interval > 3 * self.last_interval))
        if self.last_size != source.size or gap:
            self.grayscale.clear()
            self.heatmaps.clear()
            interval = None
        newest = self.gray_planes[self.gray_index]
        write_letterbox(pixels, geometry, newest)
        self.gray_index = (self.gray_index + 1) % len(self.gray_planes)
        history = (*self.grayscale, newest)
        for destination, gray in zip(self.tensor[0, :3], (history[0],) * (3 - len(history)) + history):
            destination[:] = gray
        if self.heatmaps:
            weighted = sum(weight * heatmap for weight, heatmap in zip((0.75, 0.25), self.heatmaps))
            cv2.resize(np.asarray(weighted, dtype=np.float32), (self.width, self.height),
                       dst=self.tensor[0, 3], interpolation=cv2.INTER_LINEAR)
        else:
            self.tensor[0, 3].fill(0)
        self.grayscale.append(newest)
        self.last_size, self.last_timestamp, self.last_interval = source.size, timestamp, interval
        return self.tensor, geometry

    def update(self, heatmap):
        if self.channels == 4:
            self.heatmaps.appendleft(heatmap[0, 0].copy())


def measure(engine, feed, warmup, seconds):
    inputs = DetectorInput(engine.input_shape)
    frame = feed.after(0, perf_counter() + 8)
    if frame is None:
        raise RuntimeError("The camera topic did not deliver a frame within eight seconds")
    start = perf_counter() + warmup
    deadline = start + seconds
    stages = {name: [] for name in ("callback_to_boxes", "queue", "preprocess", "engine_and_transfers", "postprocess")}
    skipped = boxes_total = 0
    prior_number = frame[0] - 1
    while frame is not None and perf_counter() < deadline:
        number, received, image = frame
        begin = perf_counter()
        tensor, geometry = inputs.prepare(image)
        prepared = perf_counter()
        outputs = engine(tensor)
        inferred = perf_counter()
        boxes = boxes_in_source(outputs["candidates"], geometry)
        inputs.update(outputs["heatmap"])
        end = perf_counter()
        if begin >= start:
            boxes_total += len(boxes)
            skipped += number - prior_number - 1
            for name, duration in zip(stages, (end - received, begin - received, prepared - begin, inferred - prepared, end - inferred)):
                stages[name].append(1000 * duration)
        prior_number = number
        frame = feed.after(number, deadline)

    count = len(stages["callback_to_boxes"])
    if not count:
        raise RuntimeError("No frames were processed during the timing window")
    duration = perf_counter() - start
    return {
        "input_nchw": engine.input_shape,
        "source_size": inputs.last_size or geometry[:2],
        "warmup_s": warmup,
        "elapsed_s": duration,
        "frames": count,
        "skipped_subscriber_frames": skipped,
        "boxes_detected": boxes_total,
        "fps": count / duration,
        "ms": {name: dict(zip(("p50", "p95"), np.percentile(values, (50, 95)).tolist())) for name, values in stages.items()},
    }


def spin(node):
    try:
        rclpy.spin(node)
    except ExternalShutdownException:
        pass


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("engine", type=Path)
    parser.add_argument("--topic", default="/camera/image_color")
    parser.add_argument("--warmup", type=float, default=2)
    parser.add_argument("--seconds", type=float, default=30)
    args = parser.parse_args()
    if not np.isfinite((args.warmup, args.seconds)).all() or args.warmup < 0 or args.seconds <= 0:
        parser.error("Warm-up must be nonnegative and timing duration must be positive")
    cv2.setNumThreads(1)
    with TensorRTEngine(args.engine) as engine:
        rclpy.init(args=[])
        node = rclpy.create_node("apollo_live_benchmark", enable_rosout=False, start_parameter_services=False)
        feed = LatestImage()
        qos = QoSProfile(depth=1, history=QoSHistoryPolicy.KEEP_LAST, reliability=QoSReliabilityPolicy.BEST_EFFORT)
        node.create_subscription(CameraImage, args.topic, feed.receive, qos)
        thread = Thread(target=spin, args=(node,), daemon=True)
        thread.start()
        try:
            results = measure(engine, feed, args.warmup, args.seconds)
            print(json.dumps({"model": args.engine.stem, "topic": args.topic, **results}, indent=2), flush=True)
        finally:
            rclpy.try_shutdown()
            thread.join()
            node.destroy_node()


if __name__ == "__main__":
    main()
