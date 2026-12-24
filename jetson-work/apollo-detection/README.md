# Apollo Onboard Detection & Tracking Module (`ahuti-jetson`)

Decoupled C++17 / CUDA / TensorRT 10.3 perception module implementing the locked two-stage pipeline:
1. **Pre-Launch Acquisition (`PRE_LAUNCH_ACQUIRE`, Stage 1)**: Run 9 **HRNet-W32 v2 (`latest.pt @166,680`, `1920 × 1216`)** + **HRNet-W48 (`best.pt @146,875`, `3 × 512 × 512`)** with IMU `3×3` rotation homography warp in CUDA (`< 0.5 ms` est., no CamFlow). Highlights all recognized boxes and marks **green** only the highest-confidence `non-bird` box persistent across `>= 2` consecutive pairs with switch hysteresis.
2. **Pad Handoff (`PAD_HANDOFF_VERIFY` → `LOCK_READY`)**: On explicit operator `LOCK`, Stage 1 pauses while remaining resident in RAM and Mode-2 `b1` runs `~10` fast `336 × 336` passes on the launcher. Failed verification or `UNLOCK` switches back to Stage 1 immediately.
3. **In-Flight Tracking (`LOCKED_MEASURED` / `LOCKED_COASTING` / `SATURATED_TERMINAL`)**: `LAUNCH_COMMITTED` releases Stage-1 TensorRT contexts/buffers (`release_run9()`) for 8 GB LPDDR5 headroom and shuts off the optional pre-launch preview. Mode-2 `b1` runs on the dynamic `S ∈ {324..1216}` crop ladder (`16.9%–63.3%` of `1920` H width) with class-agnostic Mahalanobis ray-Kalman association; `LOCKED_COASTING` engages Mode-2 `b3` 3-crop search before `LOST` (`~1.25 s`).

## Bundled Verified Models (`models/`)

| Model | Source Checkpoint | ONNX Input → Output | SHA-256 Prefix |
| --- | --- | --- | --- |
| `run9-w32-pair-1920x1216.onnx` | `w32-v2/checkpoints/latest.pt` (`step 166,680`) | `[1,2,1216,1920]` → `heatmap_probs [1,2,152,240]` | `9e91880e4199` |
| `run9-w48-three-pairs-512.onnx` | `w48/best.pt` (`step 146,875`) | `[3,2,512,512]` → `objectness/offset/size/class_probs [3,*,64,64]` | `3826e64f0c19` |
| `gray-boxes-b1-small.onnx` | Mode-2 `best_checkpoint.pt` (`epoch 13`) | `[1,1,336,336]` → `candidates [1,50,6]` | `2315e1ea1b5b` |
| `gray-boxes-b3-small.onnx` | Mode-2 `best_checkpoint.pt` (`epoch 13`) | `[3,1,336,336]` → `candidates [3,50,6]` | `34f5c9c8b64e` |

## Local Build & Tests (macOS / CPU)

```bash
cmake -S jetson-work/apollo-detection -B jetson-work/apollo-detection/build
cmake --build jetson-work/apollo-detection/build -j
ctest --test-dir jetson-work/apollo-detection/build --output-on-failure
```

## Standalone Jetson Orin Nano Super Build (`SM 87`, TensorRT 10.3)

On the Jetson (with JetPack 6.1 / TensorRT 10.3 and the exported `.tar.gz` copied over):

```bash
tar -xzf apollo-detection-w32v2-latest-w48best-jetson.tar.gz
cd apollo-detection
cmake -S . -B build -DAPOLLO_ENABLE_CUDA_TRT=ON
cmake --build build -j4
ctest --test-dir build --output-on-failure

# Build all 4 FP16 TensorRT engines (Stage 1 W32 v2 + W48 best + Mode-2 b1/b3):
./scripts/build_engines.sh
# Or build Stage-1 engines only (skip Mode-2 b1/b3):
# STAGE1_ONLY=1 ./scripts/build_engines.sh
# Note: if trtexec on W32 hits a Jetson watchdog reset at opt level 1, pass:
# W32_SAFE_MODE=1 ./scripts/build_engines.sh

# Benchmark latency, memory, and power:
python3 scripts/benchmark_suite.py --engine-dir engines --build-dir build --config configs/default_ahuti.json --sample-dir sample --out results/jetson_benchmark.json
```

See [docs/PLAN2_ROS2_INTEGRATION.md](docs/PLAN2_ROS2_INTEGRATION.md) for Plan 2 ROS 2 Humble node wiring, or run `./scripts/deploy_to_jetson.sh <user>@<ahuti-jetson-ip>` directly from the repo on Mac to sync, compile, build engines, and benchmark over SSH.
