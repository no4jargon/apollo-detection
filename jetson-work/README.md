# Jetson work

For the single-frame Run 7 grayscale cascade, use the [336 × 336 three-crop test package](gray-run7-cascade/README.md). Its benchmark reports source-frame boxes, held-out label matches, and throughput at one through three in-flight frames.

For the two-frame 1920 × 1216 CamFlow and HRNet speed benchmark, use the [native TensorRT stack](airtrack-trt/README.md). It includes the three ONNX models, GPU preprocessing and decoding, and a one-command test of serial and overlapping inference on Orin.

Connect the powered Jetson to the Mac by USB-C. From the Apollo project root, run the launcher in Terminal.

```bash
./jetson-work/live-stream.sh
```

Enter the Jetson account password if SSH prompts for it. The launcher opens the live camera directly in your browser as soon as it receives a frame. Keep Terminal open while watching. Press **Ctrl+C** in that Terminal to stop the stream and close the SSH tunnel.

The launcher uses `<jetson-user>@192.168.55.1` (`JETSON_USER` defaults to `jetson`), ROS 2 Humble, and `/camera/image_color`. The preview is capped at about 5 FPS and 640 pixels wide. Both ends of the SSH tunnel bind to loopback, so the preview is accessible from this Mac.

Use `JETSON_HOST`, `JETSON_USER`, or `JETSON_CAMERA_TOPIC` to choose another verified board, account, or camera topic. Use `JETSON_LOCAL_PORT` or `JETSON_REMOTE_PORT` if port `8765` is in use. Set `JETSON_OPEN_BROWSER=0` to print the stream URL without opening it.

The Mac’s SSH configuration supplies authentication. If a different Jetson or a reflash changes the host key, verify the new fingerprint on the Jetson before trusting it on the Mac.

Keep Jetson connection helpers, device workflows, and setup notes in this folder. Apollo’s existing TensorRT benchmark runner lives in [utils/benchmark_jetson.py](../utils/benchmark_jetson.py).

## Live detection benchmark

`benchmark_live.py` reads the camera topic and times the path from ROS receipt to detection boxes. It keeps the newest frame when processing falls behind. Run it on the Jetson with ROS 2 Humble loaded and a batch-one Apollo ConvNeXt–YOLOX TensorRT engine. Copy `benchmark_live.py` and `tensorrt_engine.py` into the same directory on the Jetson.

```bash
source /opt/ros/humble/setup.bash
python3 ~/apollo-benchmark/live-camera/benchmark_live.py \
  ~/apollo-benchmark/results/run-yno31ql0/apollo-run7--768x480.engine \
  --topic /camera/image_color --warmup 2 --seconds 30
```

The Dec 9 comparison and stage timings are in [live-OCZp5dfr.json](benchmarks/live-OCZp5dfr.json).
