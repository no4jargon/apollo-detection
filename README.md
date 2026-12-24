# Apollo Detection

Civilian computer-vision pipeline for airborne object detection, tagging, localization, and tracking (`bird` vs. `non-bird`), targeting onboard deployment on **NVIDIA Jetson Orin Nano Super** (8 GB shared LPDDR5, JetPack 6.1 / TensorRT 10.3 FP16).

---

## Demo Videos (Held-Out Test Set)

Click either inline preview to watch or download the full **1080p H.264 MP4** (`57 s`, 6 sky + busy-background sequences):

### Stage 1 — Pre-Launch Acquisition Model (`Run 9 · HRNet-W32 + HRNet-W48`, `~3–4 Hz`)

[![Stage 1 Pre-Launch Acquisition Demo — click for full 1080p MP4](docs/media/stage1-prelaunch-preview.webp)](https://github.com/no4jargon/apollo-detection/releases/download/demo-videos/Stage1-PreLaunch-Run9-W32-W48-1080p.mp4)

7-panel held-out test view showing CamFlow-aligned grayscale pairs, full-frame `1920×1216` W32 heatmap + top-3 `512×512` proposals, W48 detections vs. ground truth, each proposal crop, and target zoom ([Full 1080p MP4 · 22.1 MB](https://github.com/no4jargon/apollo-detection/releases/download/demo-videos/Stage1-PreLaunch-Run9-W32-W48-1080p.mp4) · [Run 9 Report](docs/reports/run9-v1/RUN_9_REPORT.md)).

### Stage 2 — Post-Lock Tracking Model (`Mode-2 Run 7 · 336×336 ConvNeXt-Tiny + YOLOX`, `30–60 Hz`)

[![Stage 2 Post-Lock Tracking Demo — click for full 1080p MP4](docs/media/stage2-postlock-preview.webp)](https://github.com/no4jargon/apollo-detection/releases/download/demo-videos/Stage2-PostLock-Mode2-Run7-Tracker-1080p.mp4)

Causal target-locked tracker showing `LOCKED` / `COASTING` / `LOST` state transitions, dynamic `324×324` moving crop + $3\sigma$ gate, `336×336` YOLOX confidence heatmap, and live horizontal bearing timeline ([Full 1080p MP4 · 11.0 MB](https://github.com/no4jargon/apollo-detection/releases/download/demo-videos/Stage2-PostLock-Mode2-Run7-Tracker-1080p.mp4) · [Mode-2 Report](docs/reports/mode2-run7/MODE2_RUN7_REPORT.md)).

---

## Repository Map

| Directory / File | Role |
| --- | --- |
| [`models/`](models/), [`tasks/`](tasks/), [`configs/`](configs/) | Core YOLO26-P2 & DINOv3 `ConvNeXt-Tiny + YOLOX` architectures, box/class + stride-4 heatmap tasks, and Runs 1–8 YAML recipes |
| [`train.py`](train.py), [`dataloader.py`](dataloader.py), [`run.py`](run.py), [`utils/`](utils/) | Runs 1–8 trainer (Schedule-Free AdamW, DDP, resume), interactive sample viewer, split utilities, browser test-label reviewer, JarvisLabs CLI helper, ONNX export, and multi-backbone Jetson sweep |
| [`run9-jarvis/`](run9-jarvis/) | **Run 9** two-stage `1920×1216` paired AOT pipeline: data audit/cleanup/split (`prep/`), frozen `CamFlow` warp precompute + concurrent DDP `HRNet-W32` proposal / `HRNet-W48` crop trainers, evaluation, and ONNX export (`train/`) |
| [`mode2_crop/`](mode2_crop/) | **Mode-2** single-frame `336×336` (`324×324` content + 6 px pad) dynamic-scale grayscale `ConvNeXt-Tiny + YOLOX` crop detector and ONNX exporter |
| [`jetson-work/`](jetson-work/) | Target board runtime: decoupled C++17 / CUDA / TensorRT 10.3 module ([`apollo-detection/`](jetson-work/apollo-detection/README.md)), systems ICD ([`tracking-systems-handoff.md`](jetson-work/tracking-systems-handoff.md)), and Jetson benchmarks |
| [`work/`](work/) | SAM 2.1 Tiny interactive video/sequence bounding-box labeler ([`Apollo-Drone-Labeler/`](work/Apollo-Drone-Labeler/README.md)) and motion-residual/parallax visualizers |
| [`docs/`](docs/README.md) | Consolidated dataset EDA, 25-dataset ranking, lessons learned, core pipeline guide, and Run 9 / Mode-2 evaluation reports + charts |
| [`tests/`](tests/) | Unit tests for dataset splits, tasks, encoders, temporal feedback, native/moving crops, label review, and ONNX/motion pipelines (69 Python tests + C++ core tests) |
| [`MODEL_TRAINING.md`](MODEL_TRAINING.md) | Full chronological training ledger across Runs 1–9 and deployment trials |

---

## Training Evolution & Headline Results

| Campaign | Architecture & Inputs | Dataset / Evaluation Scope | Key Verified Result |
| --- | --- | --- | --- |
| **Run 1** (`blend-heatmap-corrupt55`) | Large `YOLO26-P2` (`320×256` RGB, 55% simulated corruptions, `airborne`) | Reserved `AVID-C` benchmark (ep 6/12) | **87.84%** clean AP50, **66.63%** mean corrupted AP50 on 8–16 px targets |
| **Run 2–3** (`v1-50`, `v1-train-only-100`) | `YOLO26-P2` (`640×512` RGB, `bird`/`nonbird`) | `v2` zero-overlap split (`67k` train / `10.4k` val) | **28.77%** val AP50 / **10.05%** test AP50 on Dec 5 holdout (`v1-train-only-100`) |
| **Run 6** (`rgb-768x480-convnext-tiny-yolox`) | DINOv3 `ConvNeXt-Tiny` P2–P4 + YOLOX + nonbird heatmap (`768×480` RGB, 20% native crop) | `38,410` train / `5,603` val (ep 26/200) | **51.93%** val AP50 overall; **2.21%** source-res 8–16 px recall50 (motivated Run 9 full-res cascade) |
| **Run 7** (`gray3-heatmap-768x480-convnext-tiny-yolox`) | Same as Run 6 with 4-ch `[gray(t-2..t), 75/25 prior]` | Same `38,410` / `5,603` split (ep 1/50) | **51.25%** val AP50; **19.55 FPS** live ROS end-to-end on Orin Nano Super |
| **Run 9 v1** (`apollo-aot-paired-v1`) | Frozen `CamFlow` + `HRNet-W32` (`1920×1216` pair → `240×152` heatmap) + `HRNet-W48` (`3 × 512×512` crops) | Whole-recording 8-source split (`80,141` train / `9,590` val / **`11,384` held-out test**) | **`62.38%` test AP50** (`69.57%` recall, **`81.44%` precision**, `0.207` FP/fr @ `score >= 0.40`; `72.04%` sky / `49.76%` busy box AP50 @ `0.35`) |
| **Run 9 W32 v2** (`w32-v2-run1`) | `SyncBatchNorm`, `BF16`, `batch_pairs=4/rank`; cleaned `AOD-4` empties, 640 shot-cut splits, `+20k` COCO `backgrounds/` | Seeded random Stage-1 sample (`seed=20261217`, **`1,000` test pairs / `1,321` GT** from `11,337` v2 `test`) | **`94.02%` Top-3 `@512`** (`v2_latest @166.7k`) & **`91.29%` Top-3 `@324`** (`+7.1` / `+10.5` pts vs `v1_best`); `<0.83%` H-FOV busy jumped `61.48%` → **`86.07%`** *(full v2 W32+W48 eval pending)* |
| **Mode-2 Run 7** (`gray1-crop336-convnext-tiny-yolox-mode2`) | Single-frame `336×336` grayscale `ConvNeXt-Tiny + YOLOX` (`324×324` content + dynamic `324..1216` looming scale) | `4,096` deterministic test crops + **40 multi-frame test sequences (`9,342` frames)** | **`71.34%` test crop AP50** (`79.70%` sky / `56.18%` busy); **`77.85%` 1.0s causal lock survival** (`0.063%` H-FOV median bearing error) |

---

## EDA, Dataset Provenance & Evaluation Reports

Start in [`docs/README.md`](docs/README.md) for the full documentation index:

- **Dataset EDA & Ranking:** [`docs/eda/DATASET_SURVEY_AND_RANKING.md`](docs/eda/DATASET_SURVEY_AND_RANKING.md) & interactive [`docs/eda/dataset-ranking.html`](docs/eda/dataset-ranking.html)
- **Engineering Lessons Learned:** [`docs/eda/LESSONS_LEARNED.md`](docs/eda/LESSONS_LEARNED.md)
- **Run 9 Data Provenance, Split & Cleanup:** [`run9-jarvis/DATASET_PROVENANCE.md`](run9-jarvis/DATASET_PROVENANCE.md), [`run9-jarvis/MISLABEL_FINDINGS.md`](run9-jarvis/MISLABEL_FINDINGS.md), [`docs/eda/RUN9_SPLIT_REPORT.md`](docs/eda/RUN9_SPLIT_REPORT.md)
- **Evaluation Reports & Charts:**
  - [`docs/reports/run9-v1/RUN_9_REPORT.md`](docs/reports/run9-v1/RUN_9_REPORT.md) (Run 9 v1 training curves, `val` vs. held-out `test`, sky vs. busy, sequence table)
  - [`docs/reports/run9-w32-v2/W32_V2_RANDOM_TEST_REPORT.md`](docs/reports/run9-w32-v2/W32_V2_RANDOM_TEST_REPORT.md) (W32 v2 vs. v1 seeded random `test` evaluation, spike forensics, and data-cleanup audits)
  - [`docs/reports/mode2-run7/MODE2_RUN7_REPORT.md`](docs/reports/mode2-run7/MODE2_RUN7_REPORT.md) (Mode-2 `336×336` training curves, causal target-locked tracking, and bearing jitter analysis)

---

## Quickstart

### 1. Core Python Environment & Unit Tests (Runs 1–8)
Requires Python 3.12 and [`uv`](https://docs.astral.sh/uv/):

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests
uv run --locked python dataloader.py
uv run --locked python train.py --config configs/avid-smoke.yml \
  --experiment experiments/avid-smoke --datasets avid --device cpu
```

See [`docs/guides/CORE_PIPELINE.md`](docs/guides/CORE_PIPELINE.md) for the full CLI guide (`dataloader.py --view`, `run.py`, `utils/make_splits.py`, `utils/review_labels.py`, `utils/export_onnx.py`) and [`JARVIS.md`](JARVIS.md) for cloud GPU runs via `utils/jarvis.py`.

### 2. Run 9 Paired AOT Pipeline (`run9-jarvis/`)
See [`RUN_9_ONBOARDING.md`](RUN_9_ONBOARDING.md) and [`run9-jarvis/MODULES.md`](run9-jarvis/MODULES.md) for full architecture and on-disk contracts. Key scripts:
- **Data prep & v2 cleanup (`run9-jarvis/prep/`):** `audit.py`, `repair.py`, `labels.py`, `splits.py`, `build_attributes.py`, `clean_aod4_empties.py`, `split_shot_cuts.py`, `ingest_backgrounds.py`
- **Training & evaluation (`run9-jarvis/train/`):**
  - `precompute_warps.py` — GPU precomputation of CamFlow bottom-60%/central-90% affines (`warp-cache.jsonl`)
  - `launch.py` / `trainers.py` — Concurrent DDP launcher (`--plan 3+1` or standalone `--model w32`)
  - `eval_holdout_test.py` — Single-pass held-out `test` evaluation at `0.40` & `0.35` thresholds
  - `eval_w32_v2_random_test.py` — Seeded Stage-1 `test` comparison (`seed=20261217`)
  - `export_run9_onnx.py` — Fixed-shape ONNX export (`opset 17`, ORT parity check)
- Override asset locations via environment variables: `APOLLO_W32_CKPT`, `APOLLO_W48_CKPT`, `CAMFLOW_REPO`, `CAMFLOW_CKPT`, `CAMFLOW_BASIS`, `APOLLO_TRAINABLE`, `APOLLO_PAIRS`, `APOLLO_OUT`.

### 3. Mode-2 `336×336` Crop Detector (`mode2_crop/`)
- Train: `python -m mode2_crop.train_mode2 --help`
- Export `gray-boxes-b1-small.onnx` & `gray-boxes-b3-small.onnx`: `python -m mode2_crop.export_mode2_onnx --help`

### 4. Jetson Orin Nano Super Runtime (`jetson-work/apollo-detection/`)
Decoupled C++17 / CUDA / TensorRT 10.3 perception module implementing `PRE_LAUNCH_ACQUIRE` (Run 9 W32+W48 with IMU `3×3` warp) → `PAD_HANDOFF_VERIFY` → `LOCKED_MEASURED` / `LOCKED_COASTING` (Mode-2 dynamic crop ladder + ray Kalman filter). See [`jetson-work/tracking-systems-handoff.md`](jetson-work/tracking-systems-handoff.md) and [`jetson-work/apollo-detection/README.md`](jetson-work/apollo-detection/README.md).

```sh
# Local CPU build & unit tests
cmake -S jetson-work/apollo-detection -B jetson-work/apollo-detection/build
cmake --build jetson-work/apollo-detection/build -j
ctest --test-dir jetson-work/apollo-detection/build --output-on-failure

# On Jetson Orin Nano Super (JetPack 6.1 / TRT 10.3)
cmake -S . -B build -DAPOLLO_ENABLE_CUDA_TRT=ON && cmake --build build -j4
./scripts/build_engines.sh
```

### 5. Labeling & QA Tools
- **Browser Test Label Reviewer:** `python3 -m utils.review_labels --data-root data031226`
- **SAM 2.1 Video / Sequence Labeler:** [`work/Apollo-Drone-Labeler/README.md`](work/Apollo-Drone-Labeler/README.md)

---

## Artifacts Outside Git

Raw datasets, training checkpoints (`.pt`, `.pth`, `.safetensors`), ONNX graphs (`.onnx`), TensorRT engines (`.engine`), deployment tarballs (`.tar.gz`), and showcase videos (`.mp4`) are excluded via [`.gitignore`](.gitignore). Checksums and verification receipts for exported models live in [`MODEL_TRAINING.md`](MODEL_TRAINING.md), [`jetson-work/apollo-detection/PACKAGE_MANIFEST.json`](jetson-work/apollo-detection/PACKAGE_MANIFEST.json), and each Jetson package's `SHA256SUMS`.
