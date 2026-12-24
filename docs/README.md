# Apollo Detection Documentation Index

Consolidated EDA, dataset provenance, lessons learned, pipeline guides, and evaluation reports for the Apollo Detection project (civilian airborne object detection, tagging, localization, and tracking).

---

## 1. Exploratory Data Analysis & Dataset Provenance

| Document | Contents |
| --- | --- |
| [Dataset Survey & 25-Dataset Ranking](eda/DATASET_SURVEY_AND_RANKING.md) | Dec 4 Focus Report (25 datasets ranked & tagged, 98,164-image export, sub-1% size audit), Nov 28 26-dataset inventory audit, glossary, source caveats, and Run 9 corpus evolution |
| [Interactive Dataset Ranking UI](eda/dataset-ranking.html) | Browser-based drag-and-drop dataset ranking and notes tool |
| [Lessons Learned (Runs 1–9 & Mode-2)](eda/LESSONS_LEARNED.md) | What worked vs. pitfalls across resolution, loss normalization, DDP, split leakage, dataset bugs, and Jetson TensorRT 10.3 constraints |
| [Run 9 Dataset Provenance](../run9-jarvis/DATASET_PROVENANCE.md) | Schema, `1920×1216` letterbox geometry, two-class mapping, annular sky/busy measurement algorithm, and v2 disk sync (`121,115` rows) |
| [AOD-4 Mislabel Findings](../run9-jarvis/MISLABEL_FINDINGS.md) | Forensics and multi-split exclusion of 596 mislabeled `AOD-4` zero-box frames across `train`/`val`/`test` |
| [Run 9 Split Report](eda/RUN9_SPLIT_REPORT.md) | Whole-recording stratified split (`seed=20261211`) and pair-index breakdown across all 8 sources |
| [Run 9 Corpus Summary JSON](eda/run9_all_datasets.json) | Machine-readable per-dataset frame, box, class, sequence, negative, and sky/busy counts |
| [Run 9 Provenance Spec JSON](eda/run9_dataset_provenance.json) | Machine-readable processing provenance and stage metadata |
| [Synthetic Multimodal Concept](eda/SYNTHETIC_MULTIMODAL_DATA.md) | RGB → depth/segmentation → Blender → IR-Synth thermal simulation research note |

---

## 2. Evaluation Reports & Figures

| Report | Scope & Headline Metrics |
| --- | --- |
| [Run 9 v1 Evaluation Report](reports/run9-v1/RUN_9_REPORT.md) | Full `val` (`9,590` pairs: `58.49%` AP50) & held-out `test` (`11,384` pairs @ `0.35`: **`62.38%` AP50**, `69.81%` recall, `79.62%` precision, `87.29%` Top-3 `@512` center cov), loss curves, and sky/busy sequence breakdown |
| [Run 9 v1 W32 Efficacy — Held-Out Test](reports/run9-v1/w32-test-sky-busy-efficacy.md) | Annular sky vs. busy & angular-size W32 proposal coverage across `11,384` `test` pairs (`91.04%` sky vs. `82.09%` busy Top-3 `@512`) |
| [Run 9 v1 W32 Efficacy — Val](reports/run9-v1/w32-val-sky-busy-efficacy.md) | Full `val` (`9,590` pairs) comparison of `w32/best.pt @160k` vs. `w32_ep5 @166.7k` |
| [Run 9 W32 v2 Random Test Report](reports/run9-w32-v2/W32_V2_RANDOM_TEST_REPORT.md) | Seeded `1,000`-pair `test` evaluation (`seed=20261217`): **`94.02%` Top-3 `@512`** / **`91.29%` Top-3 `@324`** (`v2_latest`) vs. `86.90%` / `80.77%` (`v1_best`), plus spike forensics & v2 data-cleanup audit visuals |
| [Mode-2 Run 7 Evaluation Report](reports/mode2-run7/MODE2_RUN7_REPORT.md) | `336×336` single-frame crop detector (`71.34%` test AP50) + causal target-locked tracking across 40 `test` sequences (**`77.85%` 1.0s survival**, `0.063%` H-FOV median bearing error) |

---

## 3. Architecture, Training & Deployment Guides

| Guide | Audience & Purpose |
| --- | --- |
| [Root README](../README.md) | Repository map, training evolution summary (Runs 1–9 & Mode-2), and quickstart commands |
| [Model Training Ledger](../MODEL_TRAINING.md) | Authoritative chronological record of Runs 1–9, checkpoints, configs, and metrics |
| [Core Pipeline Guide (Runs 1–8)](guides/CORE_PIPELINE.md) | Full CLI walkthrough for `train.py`, `dataloader.py`, `run.py`, label reviewer, ONNX export, and multi-backbone Jetson sweep |
| [JarvisLabs Training Guide](../JARVIS.md) | Mac-to-JarvisLabs sync, remote `torchrun` launch, and experiment fetch workflows (`utils/jarvis.py`) |
| [Run 9 Onboarding & Run Book](../RUN_9_ONBOARDING.md) | Run 9 architecture (`CamFlow` + `HRNet-W32` + `HRNet-W48`), supervision statuses, and multi-GPU DDP operations |
| [Run 9 Modules Contract](../run9-jarvis/MODULES.md) | Module specs (`M2a`–`M2d` data prep & `M3` training/eval) and on-disk JSON/JSONL schemas |
| [Run 9 Training Plan](../RUN_9_TRAINING_PLAN.md) & [Readiness Plan](../RUN_9_READINESS_PLAN.md) | Initial compute sizing, acceptance criteria, and evaluation definitions |
| [Jetson Work Index](../jetson-work/README.md) | Board tooling, live ROS stream preview, and legacy cascade benchmarks |
| [Systems Engineering ICD (`ahuti-jetson`)](../jetson-work/tracking-systems-handoff.md) | Complete onboard interface spec: two-stage relay (`PRE_LAUNCH_ACQUIRE` → `PAD_HANDOFF_VERIFY` → `MODE-2`), IMU `3×3` homography warp, dynamic crop ladder, telemetry fields, and TRT 10.3 build rules |
| [Apollo Detection C++ Module](../jetson-work/apollo-detection/README.md) & [ROS 2 Integration](../jetson-work/apollo-detection/docs/PLAN2_ROS2_INTEGRATION.md) | Decoupled C++17 / CUDA / TensorRT 10.3 engine build, test, and ROS 2 Humble node wiring |
| [Apollo Drone Labeler](../work/Apollo-Drone-Labeler/README.md) | SAM 2.1 Tiny interactive video/sequence bounding-box annotation tool |
