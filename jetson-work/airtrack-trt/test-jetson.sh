#!/usr/bin/env bash
set -euo pipefail
if [[ $# -ne 0 && $# -ne 2 ]]; then
    echo "Usage: ./test-jetson.sh [PREVIOUS.png CURRENT.png]" >&2
    exit 2
fi
inputs=()
if [[ $# -eq 2 ]]; then inputs=("$(realpath -- "$1")" "$(realpath -- "$2")"); fi
cd -- "$(dirname -- "$0")"
mkdir -p results
report_dir="$(mktemp -d "results/jetson-$(date +%Y%m%d-%H%M%S)-XXXXXX")"
echo "Saving build, smoke and speed results in $report_dir"
exec > >(tee "$report_dir/session.log") 2>&1
{
    date -Iseconds
    uname -a
    if [[ -r /etc/nv_tegra_release ]]; then cat /etc/nv_tegra_release; fi
    if [[ -r /proc/device-tree/model ]]; then tr -d '\000' </proc/device-tree/model; echo; fi
    if command -v nvpmodel >/dev/null; then nvpmodel -q || true; fi
    free -h || true
} >"$report_dir/device.txt"
./build.sh
engine_dir="${ENGINE_DIR:-engines}"
python3 benchmark.py --smoke --engines "$engine_dir" --out "$report_dir/smoke"
python3 benchmark.py "${inputs[@]}" --engines "$engine_dir" --out "$report_dir/speed" \
    --warmup "${WARMUP:-10}" --repeat "${REPEATS:-100}"
echo "Benchmark summary: $report_dir/speed/summary.json"
