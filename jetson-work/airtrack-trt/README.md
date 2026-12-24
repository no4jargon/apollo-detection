# Apollo paired-frame TensorRT benchmark for Jetson Orin

This package measures how fast one Jetson can take **two 1920 × 1216 images** and return boxes for the current image. It contains three trained ONNX graphs, a native C++/CUDA runner, a labeled sample pair and a benchmark. Engines are built locally for the installed GPU and TensorRT version. Inference uses TensorRT directly through `enqueueV3`.

## Run on the board

The target is **Jetson Orin Nano Super, Jetson Linux 36.4.7, CUDA 12.6, TensorRT 10.3**. Use a JetPack development installation with `nvcc`, `trtexec`, TensorRT runtime/plugin headers and libraries, a C++17 compiler, CMake 3.18 or newer, Python 3 and the standard Linux command-line tools. The archive supplies the image decoder and JSON headers. The host side only needs Python's standard library for the benchmark.

```sh
tar -xzf Apollo-AirTrack-Jetson-TensorRT.tar.gz
cd airtrack-trt
./test-jetson.sh
```

To benchmark your own camera pair, supply the earlier image first. PNG and JPEG are supported. Color images are converted to grayscale during file loading. Fixed-shape engines require exactly 1920 × 1216, in width × height order.

```sh
./test-jetson.sh /path/to/previous.png /path/to/current.png
```

The script verifies the model hashes, compiles the executable, builds the three FP16-enabled engines, then checks the labeled example. The speed test uses 10 warm-up pairs and 100 measured pairs at each of 1, 2 and 3 in-flight slots. Repeated runs reuse matching engines. Device information, logs, per-stage timings and predictions are saved under `results/jetson-*/`. **Return the whole run directory to the model team.** The comparison is in `speed/summary.json`. Run under the power mode and cooling conditions you expect to use in service.

## Read the speed numbers

- **Completed pairs/s** counts completed current-frame results over steady processing wall time, including pipeline fill and drain. A pair produces one result. A single pair benefits from the GPU kernels and three-crop batch. Overlapping different pairs targets sustained throughput.
- **Host p50/p95/p99 latency** measures submission of already-decoded images through collection of that pair's boxes. A deeper queue can improve throughput and increase p95 latency. Use the slot setting that meets the application's latency budget.
- **GPU stage timings** split uploads, alignment and warp, W32, peak selection and crop packing, W48, box decoding and output transfer. CUDA events include time spent competing for GPU resources. Stages from different pairs can overlap. File decode and initialization are reported separately. Live camera acquisition, network transport and disk I/O are outside the processing timing.

For a single result after building, run:

```sh
./build/airtrack_pair sample/frame0.png sample/frame1.png --out boxes.json
```

The JSON contains ranked peak positions, native 512 × 512 windows, final boxes, confidence and the fitted affine. Box and crop coordinates use the current image's top-left origin and exclusive right/bottom edges. For a timed workload with different pairs, append `--pair PREVIOUS CURRENT` for each additional pair. `--repeat N` repeats the entire list. The CLI preloads each distinct source image once and writes one observation per distinct list position. For a camera process, reuse the persistent `Pipeline` in `src/runtime.hpp` and call `submit` and `finish` with decoded grayscale buffers.

## GPU work per pair

| Stage | Actual computation |
| --- | --- |
| CamFlow | From each frame, take the central 90% of the width and bottom 60% of the height. The native region is **1728 × 730**, with top-left **(96, 486)** and exclusive bottom-right **(1824, 1216)**. Prepare CamFlow's normalized 576 × 320 input. The trained backward branch returns a 40 × 64 grid of displacements in native pixels. A robust GPU affine fit maps current coordinates into the previous image. |
| HRNet-W32 | Warp the **whole** previous frame to current coordinates and stack it with the untouched current grayscale frame. The input is **1 × 2 × 1216 × 1920**. The probability grid is **1 × 1 × 152 × 240**. |
| Proposals | On the learned stride-8 grid, choose the top three distinct local maxima within the valid warp overlap. Separate peaks by at least 128 native pixels. Shift edge windows inward to retain 512 × 512 pixels. When fewer than three valid windows exist, zero-fill the unused batch slots and discard their outputs. |
| HRNet-W48 | Gather corresponding windows from both frames directly into one **3 × 2 × 512 × 512** tensor. W48 evaluates the three proposals in a single inference. Its graph only retains probability, center offsets and box sizes. |
| Boxes | Decode 3 × 3 probability maxima using the learned sizes and offsets. Apply score-ordered IoU suppression at 0.50 across all crops and return up to 128 boxes. The default score threshold is 0.35. |

Each network owns one persistent TensorRT execution context and stream. CUDA events enforce each pair's dependencies and protect shared buffers. The next pair's CamFlow can overlap the current pair's W32 or W48 subject to available GPU resources. All images, sampled flow, affines, heatmaps and crop batches stay in device memory between stages. Pinned host staging handles input transfer and the compact result. A persistent process avoids engine reloads and hot-path GPU allocation.

## Build and validation details

- `./build.sh` builds plans serially and caches them against model hashes, build flags and device/software details. Defaults are compute capability 8.7, 1024 MiB builder workspace and optimization level 3. `WORKSPACE_MIB`, `BUILDER_OPT_LEVEL`, `CUDACXX`, `TRTEXEC`, `ENGINE_DIR` and `BUILD_JOBS` can be overridden. Build logs are recorded alongside each engine. FP16 is enabled for internal kernels. Bindings use contiguous FP32 tensors.
- `python3 benchmark.py --smoke` checks the bundled AOT forward/reverse pairs for valid geometry, a forward detection near the labeled helicopter and consistency across serial and overlapping execution. `python3 benchmark.py --warmup 10 --repeat 100` runs only the speed sweep.
- Pre-handoff checks cross-compiled the native host sources for AArch64 Linux and compiled the eight CUDA kernels to Orin `sm_87` PTX. CPU checks exercised the affine, peaks and box math. In a reference replay on the bundled pair, the three peaks were near (580, 628), (1732, 1212) and (260, 1212), with a helicopter detection near **[549, 613, 601, 651]** scoring **0.947**. These sample coordinates allow for FP16 variation. Jetson engine generation, FP16 output and FPS are verified by running the supplied commands on the board.

The alignment graph uses the released [CamFlow code](https://github.com/lhaippp/CamFlow-Code/tree/2579e6ab2ae5cb0e93604630e40326a85b68be9e) and [motion weights](https://huggingface.co/datasets/Lhaippp/CamFlow-ICCV25). The HRNet graphs use the pretrained W32 and W48 checkpoints from [the AOT winning solution](https://github.com/pdima/airborne_tracking_winning_solution/tree/3ca2f45193a98918122c75ff7fbfe7bb0aa07f88). Source notices are in `licenses/` and the vendored headers. The sample consists of two consecutive AOT train3 frames, center-cropped at native pixel scale.
