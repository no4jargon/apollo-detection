# Run 7 grayscale cascade on Jetson

This package benchmarks one 1920 × 1216 frame through final source-coordinate boxes. The default runs the converted Run 7 epoch-1 heatmap at 768 × 480 and its box head on a single batch of three 336 × 336 grayscale tensors. The checkpoint weights are embedded in the fixed-shape ONNX files. The launcher builds the two selected TensorRT engines on the connected Jetson with FP16 enabled.

## Run the benchmark

Extract the archive and open its directory. Give the testing agent this instruction:

> Follow AGENTS.md. Run the default benchmark on the connected Jetson. Ask me for the SSH alias if needed. Return gray_run7_benchmark.txt and its raw-results archive.

From a workstation with a configured Jetson SSH connection, run:

```bash
./run-on-jetson.sh <ssh-alias>
```

In a shell already on the Jetson, run `./run-on-jetson.sh`. The target is JetPack 6 and TensorRT 10 on Orin (SM 87). It needs CUDA and TensorRT development tools including nvcc and trtexec, CMake, a C++17 compiler, Python 3, and standard Linux utilities. The native inference and report path runs without pip installs. Build logs show elapsed time while TensorRT selects kernels. After the first build, the launcher reuses matching engines on that board. Each run gets its own results directory. The SSH launcher also brings the report and archive back to the workstation.

To measure the larger detector tensor under the same board settings, run the same command with `GRAY_CROP_MODE=fit` in front. The same 324 × 324 native windows then become 480 × 480 content centered in 768 × 480. Each invocation runs one selected mode. For an individual 1920 × 1216 image on the board after the default build:

```bash
./build/gray_frame /path/to/image.png --engines engines --out /tmp/frame-boxes.json
```

Use a grayscale PNG for exact input parity. The result includes each selected peak, the source rectangle of its crop, and final class, confidence and XYXY box in original pixels. The report's timing workload starts from an already decoded 8-bit grayscale image in host memory and ends with detections back on the host.

## Image and box coordinates

1. Fit the grayscale frame into the training canvas using bilinear resampling. The content is 758 × 480, with five columns of value 114 on each side. The tensor is one grayscale plane scaled to [0, 1].
2. Take up to three local maxima from the 192 × 120 nonbird probability map. Ignore the padded columns, map heatmap cell centers through the inverse resize, and require centers to be more than 128 original pixels apart. Ties use row-major order. A constant heatmap gives zero proposals.
3. A 128 × 128 window on the heatmap model's input canvas covers a rounded 324 × 324 source window. Read those pixels directly from the 1920 × 1216 frame. At an image edge the window shifts inward to keep its full size. Pad each side by six pixels to give the box engine its stride-compatible 336 × 336 input. Missing proposals occupy masked batch slots.
4. Run the same trained detector weights on the three crops in one batch. Its size-specific decoding grid emits 50 ranked candidates per crop. Remove padding, clip boxes to crop content, add the native crop origin, apply confidence ≥ 0.50, and merge same-class duplicates across all crops at IoU > 0.65. Class 0 is bird and class 1 is nonbird.

The 336 × 336 box input has 69.4% fewer pixels per crop than 768 × 480. The heatmap workload stays the same in both modes. Independent frames can overlap across upload, heatmap, crop detection and download streams.

## What the engineer returns

The plain-text report shows end-to-end completed frames/s and host and GPU p50/p95/p99 latency at one, two and three in-flight frames. It includes per-stage GPU timings, build and engine details, board power/clock/thermal readings where available, smoke comparisons, and class-aware held-out detection counts. The speed sweep repeats one predecoded frame for 100 timed submissions after 10 warmups at each concurrency. A separate quality run processes 12 distinct labeled frames. The raw archive includes inputs' identities, peaks and crops, final boxes, label matches, logs, and per-frame timing samples. Different-slot throughput and single-frame latency answer different questions.

## CPU reference

The bundled FP32 reference ran on the same 12 Apollo test frames from three ARD-MAV recordings, with one labeled drone per frame. A separate AOT helicopter frame is a smoke input. At the packaged thresholds and same-class matching IoU ≥ 0.50:

| Crop input | Labeled centers inside a proposed crop | Matched objects | False positives | Missed |
| --- | ---: | ---: | ---: | ---: |
| 336 × 336 (default) | 7 / 12 | 7 / 12 | 9 | 5 |
| 768 × 480 (fit) | 7 / 12 | 7 / 12 | 17 | 5 |

This small fixture set checks reproducibility and geometry. Jetson FP16 results and timing come from the on-board report. The optional CPU script `python3 prepare/reference.py fixtures/aot/frame1.png` requires NumPy, Pillow and ONNX Runtime. The graph hashes and PyTorch parity checks are in `models/graph-verification.json`, and per-frame CPU outputs and source labels are in `fixtures/manifest.json`.
