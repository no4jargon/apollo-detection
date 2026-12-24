#!/usr/bin/env bash
set -euo pipefail

# Build FP16 TensorRT 10.3 engines on Jetson Orin Nano Super (SM 87) with safe
# tactic flags to prevent JetPack 6.1 BCCPLEXWDT hardware watchdog resets.

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "$SCRIPT_DIR/.." && pwd)"
ONNX_DIR="${ONNX_DIR:-$ROOT_DIR/models}"
ENGINE_DIR="${ENGINE_DIR:-$ROOT_DIR/engines}"
TRTEXEC="${TRTEXEC:-/usr/src/tensorrt/bin/trtexec}"
W32_SAFE_MODE="${W32_SAFE_MODE:-0}"
STAGE1_ONLY="${STAGE1_ONLY:-0}"

if ! command -v "$TRTEXEC" >/dev/null 2>&1; then
    if command -v trtexec >/dev/null 2>&1; then
        TRTEXEC="$(command -v trtexec)"
    else
        echo "ERROR: trtexec not found at $TRTEXEC or in PATH" >&2
        exit 1
    fi
fi

mkdir -p "$ENGINE_DIR"

verify_sha() {
    local file="$1"
    local expected="$2"
    if [[ ! -f "$file" ]]; then
        echo "ERROR: missing ONNX model: $file" >&2
        exit 1
    fi
    local actual
    actual="$(sha256sum "$file" | awk '{print $1}')"
    if [[ "$actual" != "$expected" ]]; then
        echo "ERROR: SHA-256 mismatch for $file: $actual != $expected" >&2
        exit 1
    fi
    echo "[OK] $(basename "$file") sha256=${actual:0:12}..."
}

W32_ONNX="$ONNX_DIR/run9-w32-pair-1920x1216.onnx"
W48_ONNX="$ONNX_DIR/run9-w48-three-pairs-512.onnx"
B1_ONNX="$ONNX_DIR/gray-boxes-b1-small.onnx"
B3_ONNX="$ONNX_DIR/gray-boxes-b3-small.onnx"

W32_SHA="9e91880e41997f8b3113890ce7e1f864bdd46f1460fe852b0c51836d9020979f"
W48_SHA="3826e64f0c190ccd2612b5e72db3f131d22d63fefc3c9f2a3de95895de412deb"
B1_SHA="2315e1ea1b5bbce2f741936857ab237e4a96aa8abcb816fa53f450f5952b70a0"
B3_SHA="34f5c9c8b64e701ab0bce6bff353af1d0b688648468cb9c86dc5336a7c32064d"

verify_sha "$W32_ONNX" "$W32_SHA"
verify_sha "$W48_ONNX" "$W48_SHA"
if [[ "$STAGE1_ONLY" != "1" ]]; then
    verify_sha "$B1_ONNX" "$B1_SHA"
    verify_sha "$B3_ONNX" "$B3_SHA"
fi

TRT_VER="$("$TRTEXEC" --version 2>&1 | head -n 1 | tr -s ' ')"
SAFE_TACTICS="--builderOptimizationLevel=0 --tacticSources=+CUBLAS,+CUBLAS_LT,-CUDNN,-EDGE_MASK_CONVOLUTIONS,-JIT_CONVOLUTIONS"

build_one() {
    local onnx="$1"
    local engine="$2"
    local sha="$3"
    local extra_flags="$4"
    local meta="${engine}.meta"
    local log="${engine}.build.log"
    local sig="${sha}|${TRT_VER}|${extra_flags}"

    if [[ -f "$engine" && -f "$meta" && "$(cat "$meta")" == "$sig" ]]; then
        echo "[SKIP] $(basename "$engine") already built for current SHA/TRT/flags"
        return 0
    fi

    echo "[BUILD] $(basename "$onnx") -> $(basename "$engine")"
    local t0
    t0="$(date +%s)"
    # shellcheck disable=SC2086
    "$TRTEXEC" --onnx="$onnx" --saveEngine="$engine" --fp16 --memPoolSize=workspace:1024MiB $extra_flags >"$log" 2>&1
    local t1
    t1="$(date +%s)"
    printf '%s\n' "$sig" >"$meta"
    local bytes
    bytes="$(stat -c%s "$engine" 2>/dev/null || wc -c <"$engine")"
    echo "[DONE] $(basename "$engine") bytes=${bytes} elapsed_s=$((t1 - t0))"
}

if [[ "$W32_SAFE_MODE" == "1" ]]; then
    W32_FLAGS="$SAFE_TACTICS"
else
    W32_FLAGS="--builderOptimizationLevel=1"
fi

build_one "$W32_ONNX" "$ENGINE_DIR/run9-w32-pair-1920x1216.engine" "$W32_SHA" "$W32_FLAGS"
build_one "$W48_ONNX" "$ENGINE_DIR/run9-w48-three-pairs-512.engine" "$W48_SHA" "$SAFE_TACTICS"
if [[ "$STAGE1_ONLY" != "1" ]]; then
    build_one "$B1_ONNX"  "$ENGINE_DIR/gray-boxes-b1-small.engine" "$B1_SHA" "$SAFE_TACTICS"
    build_one "$B3_ONNX"  "$ENGINE_DIR/gray-boxes-b3-small.engine" "$B3_SHA" "$SAFE_TACTICS"
    echo "All 4 TensorRT FP16 engines ready in $ENGINE_DIR"
else
    echo "Stage-1 TensorRT FP16 engines (W32 v2 + W48 best) ready in $ENGINE_DIR"
fi
