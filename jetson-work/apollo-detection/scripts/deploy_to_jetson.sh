#!/usr/bin/env bash
set -euo pipefail

# Stage verified ONNX models + C++/CUDA detection module, rsync to ahuti-jetson,
# compile with CUDA/TensorRT 10.3, build FP16 engines, run ctest + benchmarks,
# and pull jetson_benchmark.json back locally.

if [[ $# -lt 1 ]]; then
    echo "Usage: $0 <ssh-user@ahuti-jetson-ip> [remote_dir]" >&2
    exit 1
fi

SSH_TARGET="$1"
REMOTE_DIR="${2:-~/apollo-detection}"

if [[ "$SSH_TARGET" == *"192.168.55.1"* && "${ALLOW_LEGACY_JETSON:-0}" != "1" ]]; then
    echo "ERROR: Refusing to deploy ahuti-jetson artifacts to legacy 192.168.55.1. Set ALLOW_LEGACY_JETSON=1 to override." >&2
    exit 1
fi

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
MODULE_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
REPO_ROOT="$(cd "$MODULE_DIR/../.." && pwd)"

RUN9_ONNX_DIR="$REPO_ROOT/experiments/run9-checkpoints/onnx"
MODE2_ONNX_DIR="$REPO_ROOT/experiments/gray1-crop336-convnext-tiny-yolox-mode2/onnx"
SAMPLE_DIR="$REPO_ROOT/jetson-work/airtrack-trt/sample"

mkdir -p "$MODULE_DIR/models" "$MODULE_DIR/sample"
cp -f "$RUN9_ONNX_DIR/run9-w32-pair-1920x1216.onnx" "$MODULE_DIR/models/"
cp -f "$RUN9_ONNX_DIR/run9-w48-three-pairs-512.onnx" "$MODULE_DIR/models/"
cp -f "$MODE2_ONNX_DIR/gray-boxes-b1-small.onnx" "$MODULE_DIR/models/"
cp -f "$MODE2_ONNX_DIR/gray-boxes-b3-small.onnx" "$MODULE_DIR/models/"
cp -f "$SAMPLE_DIR/frame0.png" "$SAMPLE_DIR/frame1.png" "$MODULE_DIR/sample/"

echo "[1/4] Syncing apollo-detection package + verified ONNX models to $SSH_TARGET:$REMOTE_DIR"
rsync -az --delete \
    --exclude 'build/' \
    --exclude 'engines/' \
    --exclude 'results/' \
    --exclude 'logs/' \
    "$MODULE_DIR/" "${SSH_TARGET}:${REMOTE_DIR}/"

echo "[2/4] Compiling CUDA + TensorRT targets and running core tests on $SSH_TARGET"
ssh "$SSH_TARGET" "cd $REMOTE_DIR && cmake -S . -B build -DAPOLLO_ENABLE_CUDA_TRT=ON && cmake --build build -j4 && ctest --test-dir build --output-on-failure"

echo "[3/4] Building FP16 TensorRT 10.3 engines (slots=1, watchdog-safe tactics)"
ssh "$SSH_TARGET" "cd $REMOTE_DIR && ./scripts/build_engines.sh"

echo "[4/4] Running slots=1 latency, RAM, and power/OC3 benchmark suite"
ssh "$SSH_TARGET" "cd $REMOTE_DIR && python3 scripts/benchmark_suite.py --engine-dir engines --build-dir build --config configs/default_ahuti.json --sample-dir sample --out results/jetson_benchmark.json"

mkdir -p "$MODULE_DIR/results"
rsync -az "${SSH_TARGET}:${REMOTE_DIR}/results/jetson_benchmark.json" "$MODULE_DIR/results/jetson_benchmark.json"
echo "Saved on-board benchmark report to $MODULE_DIR/results/jetson_benchmark.json"
