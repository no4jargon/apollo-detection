# Engineering Lessons Learned (Runs 1–9, Mode-2 & Jetson Orin Nano)

Key architectural findings, verified wins, and pitfalls uncovered across nine training campaigns and on-board NVIDIA Jetson Orin Nano Super benchmarking.

---

## 1. What Worked

- **Loss & corruption engineering for tiny targets (Run 1):** Combining NWD/blend box regression, Gaussian foreground heatmaps, and 55% simulated image corruptions achieved **87.84% clean AP50** and **66.63% mean corrupted AP50** on 8–16 px `AVID-C` targets.
- **DINOv3 `ConvNeXt-Tiny` (P2–P4) + YOLOX (Run 6 & Mode-2):** Converged quickly (`51.93%` val AP50 at epoch 26 in Run 6) and exported cleanly to ONNX/TensorRT FP16. Applied as a dynamic `336×336` single-frame crop detector/tracker (`Mode-2 Run 7`), it reached **71.34% AP50** (`79.70%` sky / `56.18%` busy) on `4,096` deterministic test crops and **77.85% unbroken 1.0s causal lock survival** across 40 multi-frame test sequences (`79.93%` sky, median bearing error `0.063%` of `1920` horizontal FOV). See [`MODE2_RUN7_REPORT.md`](../reports/mode2-run7/MODE2_RUN7_REPORT.md).
- **Full-resolution `1920×1216` two-stage cascade (Run 9):** Replacing downsized full-frame detection with full-res `HRNet-W32` center proposals (`1920×1216` aligned pair → `240×152` stride-8 heatmap) feeding `3 × 512×512` `HRNet-W48` paired crops (`50%` jittered positives / `25%` W32 proposals incl. FPs / `25%` random) broke through the tiny-object bottleneck:
  - **Run 9 v1 (`11,384`-pair held-out `test` at `score >= 0.40`):** **62.38% AP50**, **69.57% recall**, **81.44% precision**, **0.207 FP/frame**, and **87.31% Top-3 `@512` proposal center coverage** (`72.04%` sky box AP50 vs. `49.76%` busy box AP50). See [`RUN_9_REPORT.md`](../reports/run9-v1/RUN_9_REPORT.md).
  - **Run 9 W32 v2 (`seed=20261217`, `1,000`-pair random `test` sample):** **94.02% Top-3 `@512`** (`+7.12` pts over v1) and **91.29% Top-3 `@324`** (`+10.52` pts), lifting `<0.83%` H-FOV (`<16 px`) busy recall from `61.48%` → **`86.07%`** and `bird` coverage from `55.91%` → **`85.04%`**. See [`W32_V2_RANDOM_TEST_REPORT.md`](../reports/run9-w32-v2/W32_V2_RANDOM_TEST_REPORT.md).
- **Motion alignment ROI discipline:** Restricting frozen `CamFlow` affine fitting to the **bottom 60% / central 90%** avoided textureless sky instability (`37.39 ms` on Orin Nano Super), while on-board deployment replaces visual flow with **IMU `3×3` rotation homography** (`< 0.5 ms` CUDA, immune to rotor/foreground clutter).
- **Whole-recording stratified splits & annular sky/busy slicing:** Grouping frames strictly by recording eliminated sequence leakage, and annular ring classification (`2.9%–7.9%` of 1D horizontal content width around each box) surfaced the exact gap between open-sky and cluttered backgrounds.

---

## 2. Pitfalls, Bugs & Fixes

1. **Resolution bottleneck on tiny targets:** Downsampling full frames to `768×480` crushed source-resolution 8–16 px recall (`2.21%` in Run 6, `1.47%` in Run 7), even when input-res metrics looked acceptable (`51.93%` AP50). *Fix:* Move to native/full-canvas `1920×1216` proposal heatmaps + `512×512` (Stage 1) and dynamic `324..1216` → `336×336` (Mode-2) crops.
2. **Early overfitting with long schedules:** Run 6 peaked at epoch 26 (`51.93%`) and decayed to `46.99%` by epoch 200; Run 7 peaked at epoch 1 (`51.25%`) and decayed to `48.22%` by epoch 50.
3. **Train/val/test split leakage hazards:**
   - Run 2 (`v1`) overlapped the Dec 5 test holdout (`527` train + `282` val frames).
   - A temporary Run 8 split (`exclude_tiny_box_sequences: 2.5`) leaked `1,828` Run 7 training frames into validation (unsafe for warm-starting).
   - *Fix:* Run 9 ignores publisher `split` columns completely (`seed=20261211`), stratifies whole recordings, and caches `run9-split.json` / `run9-pairs.jsonl`. Note residual `UB-SOD` similarity caveat (clip IDs unavailable from publisher).
4. **Small-box `<0.01` filter mistake (Runs 6–7):** Filtering boxes with `(w+h)/2 < 0.01` removed `111,565` training boxes and hurt tiny-object supervision. *Fix:* Rolled back locally Dec 9; Run 9 keeps all boxes unfiltered.
5. **Naive synthetic singleton → 3-frame triplet generation (M2b, dropped Dec 11):** `run9-jarvis/prep/triplets.py` panned crops and shifted/inpainted patches on singletons, causing visual ghosting and crashing on `236 / 2,046` (`11.5%`) edge-near singletons. *Fix:* Dropped M2b; singletons remain single-frame sequences contributing one identity self-pair (`synthetic: false`).
6. **Run 9 v1 training & data bugs caught and fixed in v2:**
   - *Dual-denominator `focal_heatmap_loss` bug:* Normalizing negatives by `n_neg` (~30k–60k) instead of `n_pos` inflated background heatmaps (`W32@10k` `p95=0.5403`); fixed to `(pos + neg) / n_pos` all-reduced across DDP ranks (`run9-jarvis/train/targets.py`) + `-4.6` heatmap head bias.
   - *Mid-training `DataLoader` `fork()` deadlock:* Re-forking workers at `mine_every_steps=6250` deadlocked DDP; fixed via persistent workers polling `proposals-latest.txt` atomically (`mtime_ns`).
   - *BatchNorm train/eval skew & FP16 underflow:* `batch_pairs=1` skewed BatchNorm statistics between `train` and `eval`, and FP16 caused gradient spikes (`loss > 100`). *Fix (W32 v2):* `SyncBatchNorm=True`, `batch_pairs=4` per rank (`effective 12`), and `torch.bfloat16` (`GradScaler` disabled), reducing spikes `>50` to **0 across Epochs 10–20**.
   - *Mislabeled `AOD-4` zero-box frames & editorial shot cuts:* Spike forensics revealed unannotated aircraft/birds inside `AOD-4` `"confirmed_empty"` frames and residual spikes across editorial jump cuts. *Fix (W32 v2):* Excluded all `596` `AOD-4` zero-box frames across all splits (`run9-jarvis/prep/clean_aod4_empties.py`), split `640` editorial cuts offline (`run9-jarvis/prep/split_shot_cuts.py`), and added `20,000` verified COCO `backgrounds/` negatives (`run9-jarvis/prep/ingest_backgrounds.py`).
7. **Target edge hardware constraints (Jetson Orin Nano Super):**
   - **8 GB shared LPDDR5** (not dedicated VRAM): release Stage-1 TensorRT contexts (`release_run9()`) on `LAUNCH_COMMITTED` before Mode-2 in-flight tracking.
   - **Single in-flight slot (`slots = 1`):** 2–3 in-flight slots add SM contention at 99% GR3D, increasing latency `2×–3×` without FPS gain (`3.45 pairs/s` @ `slots=1` for full AirTrack).
   - **TensorRT 10.3 `BCCPLEXWDT` watchdog & parser limits:** CamFlow required constant-folding static `OneHot` outputs; W48 (`run9-w48-three-pairs-512`) and Mode-2 (`gray-boxes-b{1,3}-small`) require `--builderOptimizationLevel=0` with `--tacticSources=+CUBLAS,+CUBLAS_LT,-CUDNN,-EDGE_MASK_CONVOLUTIONS,-JIT_CONVOLUTIONS` (encoded in `jetson-work/apollo-detection/scripts/build_engines.sh`) to prevent board resets during tactic profiling.
   - **Power supply headroom:** Board runs near `22 W` (`VDD_IN`) in `MAXN_SUPER`, requiring a `>= 5.1 V` (`>= 5–6 A`) rail to avoid `OC3` throttling.
