# Run 9 — Apollo Detection: Engineer Onboarding & Run Book

Last updated: 2026-12-11 (live during the Run 9 GPU phase).
Purpose: get another ML engineer up to speed — where everything lives, what the
training is, the schedule, and every model input/output decision taken so far.

Run 9 trains two detection stages on the eight-source AOT release, on a 4×H200
spot container (IN2). A full-fidelity audit/verification of the release data is
DONE (all checks green). Training is launching on **4×H200 spot** with a
**3 GPUs (W32) + 1 GPU (W48)** split, target **≥ 25 epochs per model**.

---

## 1. Machines and locations

### Local Mac (authoring + code of record)
- Project root: `<repo-root>/`
  - `RUN_9_TRAINING_PLAN.md` — the plan (amended, see §6).
  - `RUN_9_READINESS_PLAN.md`, `MODEL_TRAINING.md` (run ledger), `budget.md`.
  - `run9-jarvis/` — all Run 9 code and local test artifacts:
    - `prep/` data pipeline modules (`audit.py`, `repair.py`, `labels.py`,
      `splits.py`, `io.py`, `run_pipeline.sh`, `visual_proof.py`;
      `triplets.py` is dead code, module dropped).
    - `train/` M3 training package (`config.py`, `datasets.py`, `targets.py`,
      `w32_model.py`, `w48_model.py`, `camflow_align.py`, `hrnet_base.py`,
      `trainers.py`, `launch.py`, `eval.py`, `smoke.py`).
    - `data/train.jsonl` — pinned 101,115-row manifest (canonical rows).
    - `manifests/` is on the VM/container, not committed locally (see below);
      local test copies live in `outputs/`.
    - `tests/agent-e/review*` — human-review contact sheets.

### GCS (source of truth for the release)
- `gs://apollobirdnonbirdproject/apollo-aot/trainable/` — the published
  trainable tree (images / bounding_box_classes / heatmap), ~112 GB.
- `gs://apollobirdnonbirdproject/apollo-aot/source-inventory/…` — per-archive
  annotation audits used by the zero-box trace.
- Credentials: ADC at `/path/to/gcloud-adc.json`
  (`GOOGLE_APPLICATION_CREDENTIALS`).

### CPU prep VM (JarvisLabs, IN2) — data guardian
- `jl` machine id **606299**, SSH `ubuntu@<cpu-vm-ip>`, venv `/home/ubuntu/venv`.
- Code: `/home/ubuntu/run9-jarvis/`.
- 1 TB data disk mounted at `/mnt/disk-12942`:
  - `run9/trainable/` — the full verified tree (303,345 files: 101,115 each of
    images, box JSONs, stride-4 heatmaps).
  - `run9/apollo-aot/raw/` — all eight source archives (78.6 GB, MD5-verified).
  - `run9/manifests/` — `run9-split.json`, `run9-pairs.jsonl`, `split-report.md`.
  - `run9/staging/` — `geometry-audit.json`, `label-check-report.json`,
    `repair-receipt.*`, pipeline logs, `review/` proof PNGs.
  - `run9/checkpoints/`, `run9/out/`, `run9/code/` (reserved/spare copies).
- Pause this VM once the GPU container has its copy (stops CPU billing; the
  disk keeps billing ₹12.96/h while it exists — it is the safety copy).

### GPU training container (JarvisLabs, IN2) — where training happens
- `jl` machine id **606638**, SSH `root@<gpu-host-ip>`, 4×H200 (141 GB each),
  112 vCPU, 300 GB volume at `/home`, **spot** (can be reclaimed → instance
  pauses; `/home` survives; resume and re-launch, see §5).
- Layout (mirrors the local `run9-jarvis`):
  - `/home/run9-jarvis/trainable/` — training tree (rsynced from the VM).
  - `/home/run9-jarvis/manifests/`, `staging/`, `data/` — pairs, splits, audit,
    label report, manifest.
  - `/home/run9-jarvis/prep/`, `train/` — code.
  - `/home/run9-jarvis/outputs/` — **all training outputs**:
    - `checkpoints/{w32,w48}/{latest.pt,best.pt}`
    - `warp-cache.jsonl` — 80,381 precomputed CamFlow 2×3 affines (`36 MB`)
    - `proposals-0.jsonl`, `proposals-*.jsonl` — W32 proposal pools mined for W48
    - `metrics-{w32,w48}.jsonl` — per-step loss lines
    - `logs/w32-*.log`, `logs/w48-*.log` — torchrun group logs
    - `launch-plan.json`, `launch-status.json`, `launch-result.json`
  - `/home/frame-alignment/` — CamFlow bundle + W32 init:
    - `stage2-hrnet/upstream/120_hrnet32_all_2220.pth` (SHA-256 `ae526607…`),
    - `camflow-source/` (official CamFlow repo), `camflow-weights/ckpt.pth`,
      `camflow-weights/basis_24.pt`.
  - `/home/.cache/apollo-airtrack/130_hrnet48_all_2220.pth` (SHA-256 `afa06563…`).
  - `/home/pull-data.sh`, `/home/rsync.log`, `/home/pip-install.log` — setup.
- Env for training (paths differ from Mac defaults, so set explicitly):
  `APOLLO_W32_CKPT`, `APOLLO_W48_CKPT`, `CAMFLOW_CKPT`, `CAMFLOW_BASIS`,
  `APOLLO_TRAINABLE`, `APOLLO_PAIRS`, `APOLLO_SPLIT`, `APOLLO_AUDIT`,
  `APOLLO_MANIFEST`, `APOLLO_OUT` (all shown in §5 launch command).

### JarvisLabs account
- **User is topping up async** under the `$250` all-in cap (H200 spot
  ₹868.32/h for the 4-GPU node). Spot reclaim = pause, not loss.
- `jl` CLI on the Mac (configure via `jl setup`).

---

## 2. Data, geometry, splits, labels — the verified release state

Pipeline (`prep/run_pipeline.sh` on the CPU VM; run id `r_72d19d1c`, exit 0):

1. **Geometry audit** — 101,115 rows, **0 affected, 0 errors**; 1,657/2,000
   pad-probed rows padded (letterbox bars). No repair needed; `repair.py` only
   rebuilds rows deviating from the canvas (0 today).
2. **Label/heatmap checks** — **101,115/101,115 heatmaps pass** peak-vs-box
   (peak within 1.5 stride-4 cells of every labeled center; zero-box frames
   have max ≤ 1e-3 maps). Zero-box trace: 2,166 rows → **596 confirmed-empty
   (full)**, **1,415 limited-negative**, **155 unknown (excluded)**.
3. **Splits/pairs** — fresh whole-recording split (seed 20261211, published
   split ignored), stratified by recording size; no recording crosses splits.
   Recordings 16,588 train / 2,073 val / 2,073 test; frames 80,141 / 9,590 /
   11,384. Pairs = frames = **101,115** (20,734 identity self-pairs); no
   synthetic frames exist.

Status semantics per frame/pair (from `label-check-report.json`, merged by
`splits.py` into `prev_status`/`curr_status`):
- `annotated` — normal supervision.
- `confirmed_empty` — source annotation proves empty → **negative supervision**
  (heatmap target all zero, both classes).
- `limited_negative` — non-bird-only source → negative for non-bird, but the
  **bird channel is masked** at training (we cannot assert no bird).
- `unknown` — trace inconclusive → **pair excluded from training**.

---

## 3. Nature of the training (models, inputs, outputs)

Both models are HRNet variants from the released AOT checkpoints, fine-tuned
with fresh heads. CamFlow (frozen, CPU) aligns the previous frame to the
current frame; everything runs on the fixed canvas with padding masked.

### Stage 1 — W32 proposal model (full-frame heatmap)
- **Init:** `120_hrnet32_all_2220.pth` — all 1,846 checkpoint tensors transfer
  bit-exact; HRNet-W32 backbone + `fc_comb` **fine-tuned** with the fresh 2-class
  heatmap head, while the unused upstream heads (`fc_cls`, `fc_size`,
  `fc_offset`, `fc_distance`, `fc_tracking`, `fc_mask`, `fc_horizon`) are
  frozen and kept out of DDP.
- **Input:** `[B, 2, H, W]` — a full-resolution **grayscale pair**
  (channel 0 = previous frame warped into current coordinates by frozen
  CamFlow; channel 1 = current frame), values in [0,1], internally padded to a
  multiple of 32. Batch = **1 pair per rank** (DDP world = 3 in the 3+1 plan).
- **CamFlow alignment:** fits an affine on the **content rectangle only**
  (letterbox bars excluded), ROI = bottom 60%, central 90% of the frame;
  outputs the warped previous + a validity mask; fully frozen.
- **Output:** stride-8 **two-class center heatmap logits**
  `[B, 2, ceil(H/8), ceil(W/8)]` for classes `bird`, `non-bird`
  (fresh 1×1 conv over the 512-ch fuse, bias init −2.19). On the fixed
  1920×1216 canvas this is `[1, 2, 152, 240]`.
- **Target:** gaussian center heatmaps per class (reproduces
  `tasks/heatmaps.py`, `diameter_scale=3.0`), built from the corrected box
  JSONs.
- **Loss:** focal loss (weight 1.0), masked by `[2, H8, W8]` combining the
  content masks of both frames (border_mask; constant letterbox bars excluded)
  and the CamFlow warp-validity mask; `limited_negative` current frames mask
  the bird channel; `unknown` pairs skipped.
- **Decode:** at inference/selection, top-3 peaks ≥ 128 px apart, windows
  shifted inside the frame → W48 crop proposals.

### Stage 2 — W48 crop detector (512×512 paired crops)
- **Init:** `130_hrnet48_all_2220.pth` — 1,844/1,846 tensors transfer
  bit-exact; the upstream 7-class `fc_cls` head is **replaced** by a fresh
  trainable 2-class classifier (the other missing tensors are that head).
  Frozen: `fc_distance`, `fc_tracking`, `fc_horizon`.
- **Input:** `[B, 2, 512, 512]` — identical windows from the aligned previous
  and current frames (grayscale, [0,1]); letterbox bars and warp-invalid pixels
  are masked in `window_mask`.
- **Crop mixture (50/25/25) per 8-crop microbatch:** 4 object-centered crops
  (box centers, ±128 px jitter), 2 W32-proposal crops (top-2 W32 peaks,
  **false positives included**, mined across 1,024 annotated/confirmed-empty
  pairs at step 0 and refreshed with DataLoader worker reload every 6,250 steps),
  2 random crops from fully-annotated frames.
- **Outputs (all at stride 8 → 64×64):**
  - `objectness` — sigmoid center probability (upstream `fc_mask`),
  - `offset` — center offset within the cell (upstream `fc_offset`),
  - `size` — log2 box width/height in native pixels (upstream `fc_size`),
  - `class_logits` — 2-channel bird/non-bird logits (fresh head).
- **Losses:** focal on objectness (1.0), L1 offset (1.0), size (0.1),
  cross-entropy class (1.0), scaled by `1/accum` (`0.5` per microbatch).
- **Microbatching:** 8 crops/microbatch × 2 accumulation steps = 16 crops per
  optimizer step per rank (1 rank in 3+1).

### Shared training config (snapshot stored in every checkpoint)
- SGD `lr=0.012`, momentum 0.9, weight decay 1e-4, grad clip 10.0,
  1,000 warmup steps; AMP FP16 on CUDA; `seed=20261211`.
- Epoch = **100,000 samples per model** (`epoch_pairs`/`epoch_crops`).
- Steps per epoch (3+1): W32 = ceil(100k / (1×1×3)) ≈ 33,334; W48 =
  ceil(100k / (8×2×1)) = 6,250.
- Determinism: every `__getitem__` is a pure function of (seed, index);
  `MicrobatchSampler` maps step → global batch index, so **resuming at step k
  replays exactly the same batches as an uninterrupted run** (no RNG state is
  carried).

### Evaluation and checkpoint selection
- Periodic eval (`eval_every_steps`): **256 stratified validation pairs** across
  all 8 datasets and distinct sequences (`stratified_select`); W32 selects
  `best.pt` by **center-in-crop coverage of the top-3 windows** (`proposal_top3_center_coverage`, while also reporting whole-box coverage); W48 selects
  `best.pt` by end-to-end validation AP50 (with recall fallback), loading the
  latest W32 checkpoint at each eval tick.
- Final held-out evaluation: top-three proposal coverage, end-to-end AP50,
  recall, false positives per scoreable frame, bird/non-bird confusion counts,
  real-sequence breakdown (no synthetics exist in Run 9).
- Checkpoints: `latest.pt` every `save_every_steps` (model + optimizer +
  scheduler + step + config snapshot + best metric); `best.pt` on eval
  improvement. SIGTERM (incl. `launch.py` deadline/stop) saves `latest.pt` at
  the next step boundary, then exits. Resume is the default (`--fresh` to
  ignore).

---

## 4. Schedule and the live run

- **Prep & precompute (done):** transfer/verify (all eight archives), geometry
  audit, heatmap checks, splits/pairs — all green; CPU VM `606299` paused.
  All 80,381 non-identity CamFlow affines precomputed across the 4×H200 GPUs
  into `outputs/warp-cache.jsonl` (332.5s, 241.8 pairs/s; GPU-vs-CPU parity
  verified `<= 2.47e-4` linear / `<= 0.228 px` trans; exact `original_size`
  content rectangles with 0/80,381 mismatches). DataLoader workers read
  the cache read-only (`aligner=None`), avoiding fork+OpenMP deadlocks.
- **Clean runs `r_b89646fe`, `r_fdac293e` & spot auto-resume → live `r_7e34d3ab` (`606845`, `--max-hours 12`):**
  - `r_b89646fe` (`2.18h`, `w32` `0 → 70,279`, `w48` `0 → 39,212`) hit `w32@40,000` (`84.02%` center cov / `79.00%` whole-box) and `w48@28,125` (`49.45%` AP50).
  - Resumed as `r_fdac293e` after Option A switch (`w32/best.pt` → `proposal_top3_center_coverage`), pushing W48 to **`50.19%` AP50 / `61.42%` recall / `61.98%` precision (`0.645` FP/fr, `0` class confusions)** at step `50,000`, and saving `w32@110,000` / `w48@61,500` right before `606638` was spot-reclaimed (~`03:16 IST`).
  - Auto-resumed when 4×H200 spot capacity reopened (`04:10 IST`) onto **`606845`**, reinstalled `timm`/`cv2`, and relaunched `r_7e34d3ab` (`Resumed w32 from step 110000` at `9.51 steps/s`; `Resumed w48 from step 61500` at `6.27 steps/s`).
- **Measured live rates (`workers=8`, `r_7e34d3ab`):** W48 `6.27 steps/s` (~`4.2h` left to finish Epoch 25); W32 `9.51 steps/s` (~`12h` cap → ~`15.6` epochs total).
- **Cadence:** W32 `--w32-save-every 5000` / `--w32-eval-every 10000`; W48
  `--w48-save-every 1500` / `--w48-eval-every 3125` (0.5 epoch) / `--mine-every
  6250` (1.0 epoch via in-place `proposals-latest.txt` worker reload), `--workers 8`, `--epochs 25`, `--max-hours 12`, plan `3+1`.
- **Final:** reload best checkpoint, held-out evaluation, verify + export
  checkpoints, pause the GPU container, update `MODEL_TRAINING.md` and
  `budget.md`.

### The exact launch (on the container, tracked as `jl run r_7e34d3ab`)
```bash
cd /home/run9-jarvis
APOLLO_W32_CKPT=/home/frame-alignment/stage2-hrnet/upstream/120_hrnet32_all_2220.pth \
APOLLO_W48_CKPT=/home/.cache/apollo-airtrack/130_hrnet48_all_2220.pth \
CAMFLOW_REPO=/home/frame-alignment/camflow-source \
CAMFLOW_CKPT=/home/frame-alignment/camflow-weights/ckpt.pth \
CAMFLOW_BASIS=/home/frame-alignment/camflow-weights/basis_24.pt \
python -m train.launch --plan 3+1 \
  --pairs /home/run9-jarvis/manifests/run9-pairs.jsonl \
  --trainable /home/run9-jarvis/trainable \
  --out /home/run9-jarvis/outputs \
  --epochs 25 --workers 8 \
  --w32-save-every 5000 --w48-save-every 1500 \
  --w32-eval-every 10000 --w48-eval-every 3125 \
  --mine-every 6250 --warp-cache /home/run9-jarvis/outputs/warp-cache.jsonl \
  --max-hours 12
```
(Or simply re-run `bash /home/run9-jarvis/gpu_start.sh`, which automatically
skips precompute if `warp-cache.jsonl` is complete, skips priming if
`proposals-0.jsonl` exists, and resumes without `--fresh`.)

### Monitoring
- `cat /home/run9-jarvis/outputs/launch-status.json` — per-model step, loss,
  lr, steps/s, alive/exit, deadline (refreshed every 10 s).
- `tail -f /home/run9-jarvis/outputs/metrics-w32.jsonl` (and `-w48`) — the
  authoritative per-step loss lines.
- `tail -f /home/run9-jarvis/outputs/logs/w32-*.log` — torchrun group output.
- From the Mac: `jl run logs <run_id> --tail 50`, `jl run status <run_id>`,
  `jl exec 606638 -- nvidia-smi`, `jl get 606638 --json` (cost so far).
- Throughput reality-check: W32 steps/s × 3 = pairs/s; W48 steps/s × 16 =
  crops/s.

### Spot-reclaim / failure recovery
1. `jl get 606638 --json` → if `Paused`, the reclaim happened (home volume and
   checkpoints are safe).
2. `jl resume 606638 --spot --yes` (spot again) or resume on-demand if the
   pool is empty; `jl resume` may return a new machine id — use it.
3. Re-install the two apt/pip extras if the container reset them
   (`pip install timm opencv-python-headless`).
4. Re-run the launch command above **without `--fresh`** — both trainers
   resume from `latest.pt` at the recorded step.

---

## 5. Decision log — model inputs & outputs (as agreed before/during Run 9)

Geometry / data decisions:
1. **Fixed 1920×1216 letterbox canvas (user decision, Dec 11).** Content is
   fitted with `scale = min(1920/w, 1216/h)`, aspect preserved, centered,
   **upscaling allowed**; black bars are part of the stored frame. This is
   exactly the release geometry, so the audit *verifies* it (0/101,115 rows
   deviating) and repair only touches deviating rows. Supersedes the earlier
   `min(1, 1920/source_width)` native-size rule.
2. **Padding is masked everywhere it matters:** training content masks
   (`targets.exact_content_rect` + `rect_mask` from `data/train.jsonl`'s
   `original_size`, with dark-edge `border_mask` fallback; `combined_content_mask`
   + `warp_previous` bounds), CamFlow motion fitting (`prepare_roi_patch` /
   `align_pair` using exact `content_rect`), peak selection and scoring.
3. **No synthetic triplets (user decision, Dec 11).** The singleton→3-frame
   synthesis was dropped as too naive. Singletons stay single-image sequences
   and contribute exactly one **identity self-pair** (same rule as the first
   frame of any recording). Pairs = frames = 101,115; `synthetic` is always
   `false`.
4. **Published splits ignored.** Fresh whole-recording splits, seeded
   20261211, stratified by recording size; a recording never crosses splits.
5. **Two classes only:** `bird` and `non-bird`. Only the exact source class
   string "bird" maps to `bird`; every other identified object is `non-bird`
   (per `source-class-map.json`).
6. **Supervision statuses** per frame (annotated / confirmed_empty /
   limited_negative / unknown) with the training rules in §2. Confirmed-empty
   frames are true negatives; limited-negative masks the bird channel;
   unknown pairs are excluded.
7. **Box JSON schema** (real release): normalized to the stored canvas,
   `{"dataset","sequence","frame","image_width","image_height",
   "original_width","original_height","boxes":[{"x_center","y_center",
   "x_width","y_width","class"}]}`; empties are `boxes: []`.
8. **Heatmaps:** stored maps are float16 `(1, H/4, W/4)` stride-4 (peak within
   1.5 cells of box centers; zero-box frames must be ≤1e-3). Regenerated maps
   are float32; readers accept both. W32 training targets are rebuilt from box
   JSONs at stride 8, never read from stored heatmaps.

Model I/O decisions:
9. **W32 input is the full-res grayscale pair** (aligned prev, current) —
   fixed canvas size 1920×1216 per pair, batch 1/rank; no resizing, no crops.
10. **CamFlow alignment:** All 80,381 non-identity affines are precomputed once on
    the 4×H200 GPUs into `outputs/warp-cache.jsonl` (fitted on the content rect's
    bottom 60% / central 90% ROI); DataLoader workers read the cache read-only
    and warp on-the-fly (`aligner=None` in workers).
11. **W32 head:** fresh trainable stride-8 2-channel (bird, non-bird) center
    heatmap; upstream segmentation heads frozen and kept out of DDP.
12. **W32 loss:** focal on the 2-class heatmap with per-class
    `[2, H8, W8]` masks (borders + warp validity + limited-negative bird
    masking).
13. **W32 decode:** top-3 valid peaks, ≥128 px separation, edge windows
    shifted inside the frame → up to 3 paired 512×512 crops for W48.
14. **W48 input:** paired 512×512 windows, `[B, 2, 512, 512]` (aligned prev +
    current, grayscale).
15. **W48 mixture 50/25/25:** 4 object-centered (128 px jitter) / 2
    W32-proposal (FPs included, loaded from W32's best/latest at W48 start) /
    2 random per 8-crop microbatch; proposal slots fall back to random until
    the pool exists.
16. **W48 heads:** keep upstream `fc_mask` (objectness), `fc_offset`, `fc_size`;
    **replace** `fc_cls` with a 2-class bird/non-bird head; freeze
    `fc_distance`, `fc_tracking`, `fc_horizon`.
17. **W48 boxes** are decoded from objectness×offset×size in current-frame
    coordinates; class from `class_logits` at the decoded cell.
18. **Epoch = 100,000 samples/model** (recorded config value); step counts are
    ceil-divisions, so the last step of an epoch wraps deterministically.
19. **Checkpoint selection:** W32 by center-in-crop coverage of top-3 windows (switched after Epoch 2; whole-box also logged); W48 by end-to-end validation AP50; `best.pt` + `latest.pt` per model; every checkpoint embeds the full config snapshot.
20. **Resume semantics:** model/optimizer/scheduler/step restore from
    `latest.pt`; deterministic batch replay (no RNG carried); `--fresh` to
    restart.
21. **GPU split:** 3+1 (W32 on 3 ranks, W48 on 1) chosen over 2+2; per-model
    torchrun groups on distinct ports (29500/29501) and `CUDA_VISIBLE_DEVICES`
    slices; `launch.py` handles the deadline, SIGTERM propagation and status.

---

## 6. Budget snapshot (₹, billing currency)

- $250 all-in cap ≈ ₹21,250 (≈₹85/USD). Live resumed `r_7e34d3ab` on `606845` (`--max-hours 12` → `≤₹10,420` from resume) sits atop `~₹5,527` GPU accrued + `~₹1,748` GCS + `~₹350` prep/disk (`~₹7,625` so far) → worst-case ceiling `~₹18,045 ≈ $212` under `$250`. Active 5-min spot watcher + chart updater running.
- GPU: 4×H200 spot = ₹868.32/h (reclaim auto-resumed on `--spot --yes` only).
- CPU VM ₹8.04/h (pause after data sync) + data disk ₹12.96/h (keep as the
  safety copy until checkpoints are verified).
- GCS egress already paid (transfer done); prep spend to date ≈ ₹135.
- Track in `budget.md`; record the final numbers in `MODEL_TRAINING.md` with
  split, weights, throughput, epochs, checkpoints, metrics and eval split.

## 7. One-line checklist for a new engineer

Data ✓ verified on VM disk → code + weights ✓ on the GPU container →
rsync data ✓ (watch `/home/rsync.log`) → DDP smoke → `train.launch` 25 epochs
3+1 (cmd in §4) → watch `launch-status.json` + `metrics-*.jsonl` →
checkpoints every ~6 min, eval every ~23 min → final eval → pause GPU,
update the ledger.
