# Apollo airborne detection benchmark for Jetson

The archive contains a native C++/CUDA runner, trained fixed-shape ONNX models, a labeled AOT pair, local FP32 reference predictions and the shared ARD-MAV quality check. `scenario.json` identifies the model paths, stage shapes and TensorRT build profiles.

## Run

Hand the archive to the engineer's agent with this instruction:

> Extract this archive, follow AGENTS.md, use my connected Jetson, and return the measured text report and evidence archive. Ask me for the SSH connection if needed.

Directly on the Jetson, run `./run-on-jetson.sh`. From a workstation with Bash, Python 3, tar, SSH and SCP, run `./run-on-jetson.sh user@jetson`. A workstation using Windows can run it in WSL. Both paths build on the actual Jetson and run the same harness. No checkpoint download or Python ML packages are required on the board.

The target is an Orin Nano Super with Jetson Linux 36.4.7, CUDA 12.6 and TensorRT 10.3. The board needs the JetPack development tools including nvcc, TensorRT headers/libraries and trtexec, CMake 3.18+, a C++17 compiler, Python 3.9+, sha256sum, tar and flock. Device telemetry uses the board's tegrastats, power tools and system counters where accessible. Allow room for temporary model builds and runner caches. Keep the same power and isolation settings across runs. The script does not require sudo.

## Timing and correctness

Each timed job takes two predecoded grayscale frames of 1920 × 1216 and returns detections in current-frame coordinates. CamFlow estimates motion using the bottom-center 1728 × 730 region and warps the full previous frame. All detection stages run on the GPU at FP16-enabled builder settings, with FP32 input/output bindings. The confidence threshold is 0.35 and cross-crop box suppression uses IoU 0.50. All cascades select three peaks, require 128 native pixels of separation, keep crops within the image and evaluate a fixed batch of three paired 512 × 512 crops. The native detector variant applies its learned offsets and sizes directly to the full-frame probability grid.

The half-resolution variant area-averages each 2 × 2 group in both aligned/full-resolution channels into one pixel. W32 sees 960 × 608. One stride-eight output cell then spans 16 native pixels, with center (16c + 8, 16r + 8). The detector receives the native pixel windows from both full frames. In the GeRNet variant 64 zero rows are padded internally for the feature pyramid; the returned grid is trimmed to the original native extent. DLA-60 names the Deep Layer Aggregation network running on the GPU. The package loads its published checkpoint directly.

The smoke check uses both input orders and checks reference agreement and multi-slot consistency. The timed sweep repeats the original AOT train3 helicopter pair with 10 warmups and 100 measured pairs at each slot setting. Each pair produces one frame result. Initialization and image decoding are reported separately. The held-out accuracy check runs outside the speed sweep on 12 adjacent exported pairs across 3 complete ARD-MAV recordings assigned to Apollo's test split. Original images are 1920 × 1080; 68 black rows on the top and bottom preserve native object size. Source-frame gaps and bounding boxes are recorded in the manifest. The local reference under sample/cpu-heldout.json is FP32 on CPU. It provides a reproducible comparison for this small sample.

## Files to return

The result folder contains `airtrack_trt_benchmark.txt`, raw pair outputs and timing series, build configuration and logs, accuracy and smoke JSON, telemetry and kernel counter snapshots. The text report follows the engineer's original six sections and adds the shared held-out results. For an inaccessible counter or missing metric the report records its availability. After an interruption, recover the specific run as described in AGENTS.md.

## Model sources

The alignment model comes from [CamFlow](https://github.com/lhaippp/CamFlow-Code). The detector weights come from the [AOT winning solution at the pinned revision](https://github.com/pdima/airborne_tracking_winning_solution/tree/3ca2f45193a98918122c75ff7fbfe7bb0aa07f88/data/models). Included notices are under licenses/. Two fixed CamFlow shape values are folded into ONNX constants for the TensorRT 10.3 parser. The local check found bit-identical FP32 outputs. Each scenario carries only the models it needs.
