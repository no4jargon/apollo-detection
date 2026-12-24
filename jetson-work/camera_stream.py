"""Serve a live ROS 2 image topic over a loopback-only MJPEG stream."""

import argparse
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Condition, Thread
from time import monotonic

import cv2
import numpy as np
import rclpy
from rclpy.executors import ExternalShutdownException
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import Image


PREVIEW_WIDTH = 640
FRAME_INTERVAL = 0.2
FRESH_FRAME_SECONDS = 2.0
STARTUP_SECONDS = 20.0


class CameraFrames:
    def __init__(self):
        self.changed = Condition()
        self.number = 0
        self.received_at = 0.0
        self.jpeg = None
        self.closed = False

    def on_image(self, message):
        now = monotonic()
        if now - self.received_at < FRAME_INTERVAL:
            return

        encoding = message.encoding.lower()
        channels = {"rgb8": 3, "bgr8": 3, "mono8": 1, "8uc1": 1}.get(encoding)
        if channels is None or not message.width or not message.height:
            return
        row_width = message.width * channels
        buffer_size = message.height * message.step
        if message.step < row_width or len(message.data) < buffer_size:
            return

        pixels = np.frombuffer(message.data, dtype=np.uint8, count=buffer_size)
        pixels = pixels.reshape(message.height, message.step)[:, :row_width]
        if channels == 3:
            pixels = pixels.reshape(message.height, message.width, channels)
        if message.width > PREVIEW_WIDTH:
            height = max(1, round(message.height * PREVIEW_WIDTH / message.width))
            pixels = cv2.resize(pixels, (PREVIEW_WIDTH, height), interpolation=cv2.INTER_AREA)
        if encoding == "rgb8":
            pixels = cv2.cvtColor(pixels, cv2.COLOR_RGB2BGR)
        ok, jpeg = cv2.imencode(".jpg", pixels, [cv2.IMWRITE_JPEG_QUALITY, 75])
        if ok:
            with self.changed:
                self.number += 1
                self.received_at = now
                self.jpeg = jpeg.tobytes()
                self.changed.notify_all()

    def close(self):
        with self.changed:
            self.closed = True
            self.changed.notify_all()


def preview_handler(frames, token):
    base_path = f"/{token}/"

    class PreviewHandler(BaseHTTPRequestHandler):
        def do_GET(self):
            if self.path == base_path + "stream.mjpg":
                self.send_stream()
            else:
                self.send_error(404)

        def send_stream(self):
            self.connection.settimeout(4)
            try:
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store")
                self.send_header("Referrer-Policy", "no-referrer")
                self.end_headers()

                last_number = 0
                while True:
                    with frames.changed:
                        updated = frames.changed.wait_for(
                            lambda: frames.closed or frames.number != last_number,
                            timeout=FRESH_FRAME_SECONDS,
                        )
                        if not updated or frames.closed:
                            return
                        last_number, jpeg = frames.number, frames.jpeg
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpeg)).encode("ascii") + b"\r\n\r\n" + jpeg + b"\r\n"
                    )
            except (ConnectionError, TimeoutError):
                return

        def log_message(self, *args):
            pass

    return PreviewHandler


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--token", required=True)
    parser.add_argument("--topic", required=True)
    args = parser.parse_args()

    cv2.setNumThreads(1)
    rclpy.init(args=[])
    node = rclpy.create_node("jetson_camera_preview")
    frames = CameraFrames()
    node.create_subscription(Image, args.topic, frames.on_image, qos_profile_sensor_data)
    try:
        with ThreadingHTTPServer(("127.0.0.1", args.port), preview_handler(frames, args.token)) as server:
            server_thread = Thread(target=server.serve_forever, daemon=True)
            server_thread.start()
            try:
                deadline = monotonic() + STARTUP_SECONDS
                while rclpy.ok() and not frames.number:
                    rclpy.spin_once(node, timeout_sec=0.25)
                    if not frames.number and monotonic() >= deadline:
                        print(
                            f"No supported camera frames arrived on {args.topic} in {STARTUP_SECONDS:g} seconds.",
                            file=sys.stderr,
                        )
                        return 1
                if rclpy.ok():
                    print("JETSON_PREVIEW_READY", flush=True)
                    rclpy.spin(node)
            finally:
                frames.close()
                server.shutdown()
                server_thread.join()
    except (ExternalShutdownException, KeyboardInterrupt):
        pass
    except OSError as error:
        print(f"Could not serve the Jetson stream on port {args.port}. {error}", file=sys.stderr)
        return 1
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
