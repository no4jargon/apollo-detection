#!/usr/bin/env bash
# Run 9 data pipeline (M2a -> M2d) on the IN2 CPU VM.
#
# Stages: geometry audit -> repair (only deviating rows; 0 expected under the
# fixed 1920x1216 canvas) -> label/heatmap checks (all manifest frames) ->
# fresh splits and pair index. Synthetic triplets (old stage 3) are DROPPED:
# singletons remain single-image sequences (user decision, Dec 11). Every
# stage appends to staging/logs/ and leaves a receipt; the repair stage is
# guarded by a marker because it rewrites images/boxes from the archives and
# is not idempotent.
#
# Usage on the VM:  bash prep/run_pipeline.sh [--force-repair]
set -Eeuo pipefail

cd "$HOME/run9-jarvis"
source "$HOME/venv/bin/activate"
export GOOGLE_APPLICATION_CREDENTIALS="$HOME/.gc-adc.json"

TRAIN=/mnt/disk-12942/run9/trainable
RAW=/mnt/disk-12942/run9/apollo-aot/raw
ST=/mnt/disk-12942/run9/staging
MAN=/mnt/disk-12942/run9/manifests
CORES=${CORES:-4}
SHARDS=${SHARDS:-4}
FORCE_REPAIR=0
[[ "${1:-}" == "--force-repair" ]] && FORCE_REPAIR=1

mkdir -p "$ST/logs" "$MAN"
ts() { date -u +%FT%TZ; }
stage() { echo "[$(ts)] ===== $* ====="; }

stage "0/4 environment"
df -h /mnt/disk-12942 | tail -1
nproc
python -c "import numpy, PIL, cv2; print('numpy', numpy.__version__, 'cv2', cv2.__version__)"

if [[ ! -f data/train.jsonl ]]; then
  echo "missing data/train.jsonl" >&2; exit 1
fi
if [[ ! -d "$TRAIN/images" ]]; then
  echo "missing trainable tree: $TRAIN/images" >&2; exit 1
fi
if [[ ! -d "$RAW" ]]; then
  echo "missing raw archives: $RAW" >&2; exit 1
fi

stage "1/4 geometry audit (all rows)"
python prep/audit.py --manifest data/train.jsonl --trainable-root "$TRAIN" \
  --out "$ST/geometry-audit.json" --workers "$CORES" --pad-sample 2000 \
  2>&1 | tee "$ST/logs/audit.log"

if [[ -f "$ST/repair-receipt.done" && "$FORCE_REPAIR" != "1" ]]; then
  stage "2/4 repair already marked done; skipping (use --force-repair to redo)"
else
  AFFECTED=$(python - "$ST" <<'PY'
import json, sys
doc = json.load(open(sys.argv[1] + "/geometry-audit.json"))
print(doc["summary"]["totals"]["affected"])
PY
)
  if [[ "$AFFECTED" == "0" ]]; then
    stage "2/4 repair: 0 affected rows (fixed canvas already matches); skipping"
    : > "$ST/repair-receipt.jsonl"
    python - "$ST" <<'PY'
import json, sys
with open(sys.argv[1] + "/repair-receipt.summary.json", "w") as f:
    json.dump({"repaired": 0, "reason": "fixed canvas already matches"},
              f, indent=2)
PY
    touch "$ST/repair-receipt.done"
  else
    stage "2/4 repair $AFFECTED affected rows in $SHARDS shards"
    pids=()
    for s in $(seq 0 $((SHARDS - 1))); do
      python prep/repair.py --manifest data/train.jsonl \
        --audit "$ST/geometry-audit.json" --archive-root "$RAW" \
        --trainable-root "$TRAIN" --out "$ST/repair-receipt.$s.jsonl" \
        --shard "$s" --shards "$SHARDS" \
        > "$ST/logs/repair.$s.log" 2>&1 &
      pids+=($!)
    done
    fail=0
    for p in "${pids[@]}"; do wait "$p" || fail=1; done
    if [[ "$fail" != "0" ]]; then
      echo "repair shard failed; tail of logs:" >&2
      tail -n 20 "$ST"/logs/repair.*.log >&2 || true
      exit 1
    fi
    cat "$ST"/repair-receipt.*.jsonl > "$ST/repair-receipt.jsonl"
    python - "$ST" <<'PY'
import glob, json, os, sys
from collections import Counter
st = sys.argv[1]
rows = []
for path in sorted(glob.glob(os.path.join(st, "repair-receipt.*.jsonl"))):
    with open(path) as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
paths = [r["path"] for r in rows]
dupes = [p for p, n in Counter(paths).items() if n > 1]
summary = {
    "repaired": len(rows),
    "unique_paths": len(set(paths)),
    "duplicate_paths": dupes[:10],
    "by_dataset": dict(Counter(p.split("/")[1] for p in paths)),
    "archive_sourced": sum(1 for r in rows if "::" in r["source_member"]),
    "fallback": sum(1 for r in rows if r["source_member"] == "fallback:content-crop"),
}
with open(os.path.join(st, "repair-receipt.summary.json"), "w") as f:
    json.dump(summary, f, indent=2)
print(json.dumps(summary, indent=2))
if dupes:
    raise SystemExit("duplicate repair paths")
PY
    touch "$ST/repair-receipt.done"
  fi
fi

stage "3/4 label + heatmap checks (all manifest frames)"
python prep/labels.py --manifest data/train.jsonl --trainable-root "$TRAIN" \
  --archive-root "$RAW" \
  --out "$ST/label-check-report.json" --heatmap-all --workers "$CORES" \
  2>&1 | tee "$ST/logs/labels.log"

stage "4/4 fresh splits + pair index (no synthetic triplets)"
python prep/splits.py --manifest data/train.jsonl \
  --out-split "$MAN/run9-split.json" --out-pairs "$MAN/run9-pairs.jsonl" \
  --out-report "$MAN/split-report.md" \
  --label-check "$ST/label-check-report.json" \
  2>&1 | tee "$ST/logs/splits.log"

stage "verification"
python - "$ST" "$MAN" <<'PY'
import json, os, sys
from collections import Counter
st, man = sys.argv[1], sys.argv[2]
report = json.load(open(os.path.join(st, "label-check-report.json")))
hm = report["heatmap_box_consistency"]
print("heatmap manifest:", {k: hm["manifest_frames"][k] for k in ("checked", "passed", "failed")})
if hm.get("synthetic_frames"):
    print("heatmap synthetic:", {k: hm["synthetic_frames"][k] for k in ("checked", "passed", "failed")})
split = json.load(open(os.path.join(man, "run9-split.json")))
print("frames by split:", dict(Counter(r["split"] for r in split["frames"])))
pairs = [json.loads(l) for l in open(os.path.join(man, "run9-pairs.jsonl")) if l.strip()]
print("pairs:", len(pairs),
      "identity:", sum(1 for p in pairs if p["identity"]),
      "synthetic:", sum(1 for p in pairs if p["synthetic"]),
      "by split:", dict(Counter(p["split"] for p in pairs)))
short = [p for p in pairs if p.get("prev_status") == "unknown" or p.get("curr_status") == "unknown"]
print("unknown-involving pairs:", len(short))
PY

stage "pipeline complete"
