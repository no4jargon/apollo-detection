#!/bin/bash
# Run 9 GPU container: verify data, precompute all CamFlow warps on 4xH200 GPUs,
# verify isolated 10-step DDP smoke, prime W48 step-0 proposal pool, and run
# 25-epoch training in the foreground (tracked by `jl run`, resumable on spot reclaim).
set -Eeuo pipefail
cd /home/run9-jarvis
export PATH=/root/miniconda3/envs/py3.10/bin:$PATH

export APOLLO_W32_CKPT=/home/frame-alignment/stage2-hrnet/upstream/120_hrnet32_all_2220.pth
export APOLLO_W48_CKPT=/home/.cache/apollo-airtrack/130_hrnet48_all_2220.pth
export CAMFLOW_REPO=/home/frame-alignment/camflow-source
export CAMFLOW_CKPT=/home/frame-alignment/camflow-weights/ckpt.pth
export CAMFLOW_BASIS=/home/frame-alignment/camflow-weights/basis_24.pt
export APOLLO_TRAINABLE=/home/run9-jarvis/trainable
export APOLLO_PAIRS=/home/run9-jarvis/manifests/run9-pairs.jsonl
export APOLLO_SPLIT=/home/run9-jarvis/manifests/run9-split.json
export APOLLO_AUDIT=/home/run9-jarvis/staging/geometry-audit.json
export APOLLO_MANIFEST=/home/run9-jarvis/data/train.jsonl
export APOLLO_OUT=/home/run9-jarvis/outputs

echo "=== 0. environment ==="
nvidia-smi --query-gpu=index,name,memory.total --format=csv,noheader
python -c "import torch, timm, cv2; print('torch', torch.__version__, 'cuda', torch.cuda.device_count(), 'timm', timm.__version__, 'cv2', cv2.__version__)"

echo "=== 1. data verification ==="
N_IMG=$(find trainable/images -type f | wc -l)
N_BOX=$(find trainable/bounding_box_classes -type f | wc -l)
N_HM=$(find trainable/heatmap -type f | wc -l)
echo "images=$N_IMG boxes=$N_BOX heatmaps=$N_HM (expect 101115 each)"
[[ "$N_IMG" == "101115" && "$N_BOX" == "101115" && "$N_HM" == "101115" ]] \
  || { echo "DATA COUNT MISMATCH"; exit 1; }
wc -l manifests/run9-pairs.jsonl data/train.jsonl
python -c "import json; json.load(open('staging/geometry-audit.json')); json.load(open('staging/label-check-report.json')); print('audit+label reports load ok')"

echo "=== 2. 4-GPU CamFlow warp precompute (resumable; skips if complete) ==="
python -m train.precompute_warps \
  --pairs manifests/run9-pairs.jsonl \
  --trainable trainable \
  --out outputs/warp-cache.jsonl \
  --gpus 0,1,2,3 --io-workers 12 --batch-size 32

echo "=== 3. isolated 10-step DDP smoke (plan 3+1) ==="
rm -rf outputs/smoke-check
python -m train.launch --plan 3+1 --max-steps 10 --workers 4 --fresh \
  --pairs manifests/run9-pairs.jsonl --trainable trainable \
  --out outputs/smoke-check --warp-cache outputs/warp-cache.jsonl
python - <<'PY'
import json
res = json.load(open("outputs/smoke-check/launch-result.json"))
print("smoke launch-result:", res)
assert res["exit_codes"] == {"w32": 0, "w48": 0}, res
for m in ("w32", "w48"):
    lines = [json.loads(l) for l in open(f"outputs/smoke-check/metrics-{m}.jsonl") if l.strip()]
    assert len(lines) >= 10, (m, len(lines))
    last = lines[-1]
    rate = last["step"] / last["elapsed_s"]
    print(f"{m}: {len(lines)} steps, final loss {last.get('loss'):.5f}, "
          f"{rate:.2f} steps/s (x{'3' if m=='w32' else '16'} = "
          f"{rate*(3 if m=='w32' else 16):.1f} samples/s)")
PY
rm -rf outputs/smoke-check

echo "=== 4. prime W48 step-0 proposal pool (if absent) ==="
if [[ ! -s outputs/proposals-0.jsonl ]]; then
  CUDA_VISIBLE_DEVICES=3 python -m train.trainers \
    --model w48 --out outputs --pairs manifests/run9-pairs.jsonl \
    --trainable trainable --warp-cache outputs/warp-cache.jsonl \
    --prime-pool-only
else
  echo "outputs/proposals-0.jsonl already exists; keeping"
fi

echo "=== 5. foreground 25-epoch training (3+1, resumable) ==="
exec python -m train.launch --plan 3+1 \
  --pairs manifests/run9-pairs.jsonl --trainable trainable --out outputs \
  --epochs 25 --workers 8 \
  --w32-save-every 5000 --w48-save-every 1500 \
  --w32-eval-every 10000 --w48-eval-every 3125 \
  --mine-every 6250 --warp-cache outputs/warp-cache.jsonl --max-hours 12
