#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "$0")"
if [[ "$(uname -s)" != Linux ]]; then
    echo "Build this package on the target Jetson with its installed CUDA and TensorRT development tools." >&2
    exit 1
fi
builder="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
nvcc="${CUDACXX:-/usr/local/cuda/bin/nvcc}"
[[ -x "$builder" ]] || builder="$(command -v trtexec || true)"
[[ -x "$nvcc" ]] || nvcc="$(command -v nvcc || true)"
if [[ -z "$builder" || -z "$nvcc" ]]; then
    echo "TensorRT trtexec and the CUDA nvcc compiler are required. Set TRTEXEC or CUDACXX if installed elsewhere." >&2
    exit 1
fi
(cd models && sha256sum --check --quiet SHA256SUMS)
sm="${CUDA_ARCH:-87}"
memory="${WORKSPACE_MIB:-1024}"
opt="${BUILDER_OPT_LEVEL:-3}"
engine_dir="${ENGINE_DIR:-engines}"
mkdir -p "$engine_dir"
# Build plans serially to keep build-time memory demand bounded.
exec 9>"$engine_dir/.build.lock"
flock 9
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES="$sm" -DCMAKE_CUDA_COMPILER="$nvcc"
cmake --build build --parallel "${BUILD_JOBS:-2}"

{
    uname -a
    if [[ -r /etc/nv_tegra_release ]]; then cat /etc/nv_tegra_release; fi
    if [[ -r /proc/device-tree/model ]]; then tr -d '\000' </proc/device-tree/model; echo; fi
    dpkg-query -W -f='${Package} ${Version}\n' 'libnvinfer*' 'nvidia-l4t-core' 2>/dev/null || true
    "$nvcc" --version
    sha256sum "$builder"
    echo "compute=$sm precision=fp16 workspace_mib=$memory builder_optimization=$opt"
} >"$engine_dir/build-environment.txt"
tmpdir="$(mktemp -d "$engine_dir/.building.XXXXXXXX")"
trap 'rm -rf -- "$tmpdir"' EXIT
for graph in camflow-backward-576x320 w32-pair-1920x1216 w48-three-pairs-512; do
    stem="$engine_dir/$graph"
    fingerprint="$( { sha256sum "models/$graph.onnx"; cat "$engine_dir/build-environment.txt"; } | sha256sum | cut -d ' ' -f 1 )"
    if [[ -s "$stem.engine" && -f "$stem.key" && "$(<"$stem.key")" == "$fingerprint" ]]; then
        echo "Reusing $stem.engine"
        continue
    fi
    echo "Building $stem.engine"
    "$builder" --onnx="models/$graph.onnx" --saveEngine="$tmpdir/$graph.engine" --fp16 --skipInference \
        --memPoolSize="workspace:$memory" --builderOptimizationLevel="$opt" \
        --timingCacheFile="$engine_dir/$graph.$fingerprint.timing" 2>&1 | tee "$stem.build.log"
    [[ -s "$tmpdir/$graph.engine" ]]
    mv "$tmpdir/$graph.engine" "$stem.engine"
    echo "$fingerprint" > "$tmpdir/$graph.key"
    mv "$tmpdir/$graph.key" "$stem.key"
done
echo "Built build/airtrack_pair and three engines in $engine_dir."
