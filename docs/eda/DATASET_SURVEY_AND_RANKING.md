# Dataset Survey, Ranking & Corpus Provenance

Apollo Detection is a civilian computer-vision project focused on airborne object detection, tagging, localization, and tracking (`bird` vs. `non-bird`). This document consolidates the dataset exploratory data analysis (EDA), inventory audit, 25-dataset focus ranking, source caveats, and the evolution of the corpus into the Run 9 v2 training release.

---

## 1. Apollo Dataset Focus Report (December 4, 2026)

### Selection Process
We ranked 25 dataset snapshots and tagged their range, viewpoints, backgrounds, and object classes, then chose the top ten to build a balanced optical corpus across those conditions. An interactive browser version of the ranking tool is preserved in [`dataset-ranking.html`](dataset-ranking.html).

At the December 4 optical export milestone:
- **Nine shortlisted datasets** contributed **66,131 images** and **300,621 boxes**.
- **AVID baseline** added **32,033 images** and **35,945 boxes**.
- **Total Dec 4 export:** **98,164 images** and **336,566 boxes** across seven classes.

### Use Cases Covered
- **Range and blur:** `DUT-Anti-UAV` and `MIDGARD` cover short range and motion blur; `LRDD_v1` and `UB-SOD` add distant ground-to-sky and airport views.
- **Background and viewpoint:** The shortlist covers building backgrounds, challenging urban clutter, and aerial viewpoints; `ARD-MAV` adds drone-to-drone footage.
- **Object and scene variety:** `MMFW-UAV` adds thin fixed-wing silhouettes; `AOD-4` covers birds, airplanes, helicopters, and drones; `Cranfield-Synthetic` adds crowded synthetic sky scenes.

### Bounding-Box Size Coverage
- The Dec 4 shortlist spans seven measured size bands, from boxes below `4 px` to boxes `>= 128 px` (measured as `sqrt(box_width * box_height)` in exported pixels).
- Boxes below **1% of horizontal image width** accounted for **47.95%** of shortlisted annotations and **42.83%** of the full export with AVID.
- `Cranfield-Synthetic` contributed **96.6%** of those sub-1% boxes; the other nine exported datasets had **4.37%** below that threshold (after an earlier sequence prune removed 5,209 images).

### 25-Dataset Ranking and Tags

Shading/Rank 1–10 marks the top-ten shortlist. Image counts reflect the active Dec 4 optical export across the nine ingested shortlisted datasets (`USC-MCL-Drone` was pending export at that snapshot).

| Rank | Dataset | Review tags | Dec 4 Export Images |
| ---: | --- | --- | ---: |
| 1 | `DUT-Anti-UAV` | Short-range footage | 8,498 |
| 2 | `MIDGARD` | Short range, visible motion blur | 8,775 |
| 3 | `MMFW-UAV` | Thin silhouettes, fixed-wing aircraft | 2,054 |
| 4 | `USC-MCL-Drone` | Building backgrounds, clear short- and medium-range footage | — |
| 5 | `DroneDetectionData-training` | Short and medium range, synthetic examples | 504 |
| 6 | `ARD-MAV` | Challenging urban backgrounds, drone-to-drone footage | 800 |
| 7 | `AOD-4` | Varied imagery, birds, airplanes, helicopters, drones | 22,516 |
| 8 | `LRDD_v1` | Ground-to-sky viewpoint, medium and long range | 4,130 |
| 9 | `Cranfield-Synthetic` | Crowded sky scenes with many small objects | 12,491 |
| 10 | `UB-SOD` | Airport scenes, long range | 6,363 |
| 11 | `UAVSwarm` | Very small UAV formations, some larger examples | — |
| 12 | `LRDD_v3` | Urban scenes, medium and long range, flat-looking imagery | — |
| 13 | `Anti-UAV-RGBT` | Thermal, building backgrounds, long range, strong zoom and blur | — |
| 14 | `AOT-sample` | Long range, monochrome | — |
| 15 | `NPS-Drones` | Drone-to-drone viewpoint, long range | — |
| 16 | `Pawelczyk-DroneDetection` | Mostly short range | — |
| 17 | `Svanstrom-DroneDetection` | Thermal | — |
| 18 | `TriCross-D2D-sample` | Dirty camera, medium and long range, urban | — |
| 19 | `UAV-CB` | Busy backgrounds, short and medium range | — |
| 20 | `VTUAV-probe` | Top-down view, urban, monochrome | — |
| 21 | `FBD-SV-2024` | Flying bird video dataset | — |
| 22 | `FRED-probe` | Night or evening conditions, long range | — |
| 23 | `DroneVehicle` | Downward-looking viewpoint | — |
| 24 | `vigil-public-data` | Label-quality concerns | — |
| 25 | `MM-AntiUAV` | Thermal | — |

---

## 2. 26-Dataset Inventory Audit & Qualitative Survey (November 28, 2026)

### Catalog & Archive Verification
- Verified 26 dataset ZIP indexes totaling **20.83 GB** and **85,856** indexed sample records on disk.
- Datastore Parquet metadata across 10 of the 26 datasets totaled **469,464** frame rows and **475,263** object rows; counts for the remaining 16 come from publisher documentation.
- Spot-check corrections against raw manifests:
  - `Anti-UAV-RGBT`: **5,453** indexed RGB + 5,453 IR files (sensor timing sync unverified).
  - `FBD-SV-2024`: **900** indexed sample records and **174** MP4 files in local sample ZIP (publisher README reports 483 clips / 28,694 frames in full release).
  - `Svanstrom-DroneDetection`: **22** indexed sample records; bundled source ZIP separately contains **650** video files and **90** audio files.

### Qualitative Observations & Sequential Media Audit
- Objects smaller than roughly **10 px** were difficult to identify by eye in still frames, whereas motion across consecutive frames (`ARD-MAV`) made airborne targets far clearer — motivating temporal pair alignment and motion-residual exploration (see [`../../work/apollo-motion/`](../../work/apollo-motion/foreground_difference.py)).
- Label quality problems were observed in `UAVSwarm` and `vigil-public-data`; `DCSkycam-Helicopter` focuses on helicopters only; `DroneDetectionData-training` mixes synthetic and real campus imagery.
- Across all 26 local dataset READMEs and bundled publisher docs, **5 datasets** explicitly documented sequential media (3 video, 2 ordered frame sequences), while frame ordering remained inconclusive from local documentation alone for the remaining 21.

### 26-Dataset Glossary

| Dataset | Name / Meaning | Source / Paper |
| --- | --- | --- |
| `Anti-UAV-RGBT` | Aerial object tracking in RGB and thermal infrared | [arXiv:2101.08466](https://arxiv.org/abs/2101.08466) |
| `AOD-4` | Airborne Object Detection · four object classes | [PMC11372627](https://pmc.ncbi.nlm.nih.gov/articles/PMC11372627/) |
| `AOT-sample` | Amazon Airborne Object Tracking · local sample | [Amazon Science](https://www.amazon.science/blog/new-workshop-dataset-will-help-promote-safety-in-the-skies) |
| `ARD-MAV` | Micro Aerial Vehicle dataset | [Authors’ paper (PDF)](https://shiyuzhao.westlake.edu.cn/2024_GuoHanqing_TASE.pdf) |
| `Cranfield-Synthetic` | Cranfield University synthetic drone detection dataset | [arXiv:2411.09077](https://arxiv.org/abs/2411.09077) |
| `DCSkycam-Helicopter` | DCSkyCam helicopter imagery · Washington, D.C. | [HuggingFace](https://huggingface.co/datasets/dcskycam/full-scene/blob/main/README.md) |
| `DroneDetectionData-training` | Drone Detection Data · local training subset | Local release |
| `DroneVehicle` | Road vehicles photographed from aerial platforms | [arXiv:2003.02437](https://arxiv.org/abs/2003.02437) |
| `DUT-Anti-UAV` | Dalian University of Technology aerial object detection dataset | [arXiv:2205.10851](https://arxiv.org/abs/2205.10851) |
| `FBD-SV-2024` | Flying bird video dataset (2024) | [Scientific Data](https://www.nature.com/articles/s41597-025-04872-6) |
| `FRED-probe` | Florence RGB-Event Drone Dataset · local probe | [ACM DOI](https://doi.org/10.1145/3746027.3758271) |
| `LRDD_v1` | Long-Range Drone Detection Dataset · version 1 | [arXiv:2508.03331](https://arxiv.org/abs/2508.03331) |
| `LRDD_v3` | Long-Range Drone Detection Dataset · version 3 | [arXiv:2605.25942](https://arxiv.org/abs/2605.25942) |
| `MIDGARD` | CTU aerial dataset | [CTU MRS project page](https://mrs.fel.cvut.cz/midgard) |
| `MM-AntiUAV` | Multimodal aerial object tracking benchmark | [GitHub](https://github.com/wangyf2001/MM-AntiUAV#readme) |
| `MMFW-UAV` | Multi-sensor and Multi-view Fixed-Wing UAV | [Scientific Data](https://www.nature.com/articles/s41597-025-04482-2) |
| `NPS-Drones` | Drone-to-drone imagery | [CVPR 2021 (PDF)](https://openaccess.thecvf.com/content/CVPR2021/papers/Ashraf_Dogfight_Detecting_Drones_From_Drones_Videos_CVPR_2021_paper.pdf#page=6) |
| `Pawelczyk-DroneDetection` | Drone detection dataset | [IEEE Access](https://doi.org/10.1109/ACCESS.2020.3026192) |
| `Svanstrom-DroneDetection` | Multi-sensor drone detection dataset | [arXiv:2111.01888](https://arxiv.org/abs/2111.01888) |
| `TriCross-D2D-sample` | Drone-to-drone · cross-scene, cross-view, cross-weather | [MDPI Drones](https://www.mdpi.com/2504-446X/10/6/459) |
| `UAV-CB` | UAV Complex Background | [arXiv:2603.17492](https://arxiv.org/abs/2603.17492) |
| `UAVSwarm` | Unmanned Aerial Vehicle Swarm | [MDPI Remote Sensing](https://www.mdpi.com/2072-4292/14/11/2601) |
| `UB-SOD` | UAV and Bird Small Object Detection | [Scientific Reports](https://www.nature.com/articles/s41598-026-80751-3) |
| `USC-MCL-Drone` | USC Media Communications Lab Drone Dataset | [USC MCL page](https://mcl.usc.edu/mcl-drone-dataset/) |
| `vigil-public-data` | Vigil Autonomy Public Trajectory Dataset | [HuggingFace](https://huggingface.co/datasets/vigilautonomy/vigil-public-data/blob/main/README.md) |
| `VTUAV-probe` | Visible–Thermal UAV Tracking · local probe | [CVPR 2022](https://openaccess.thecvf.com/content/CVPR2022/html/Zhang_Visible-Thermal_UAV_Tracking_A_Large-Scale_Benchmark_and_New_Baseline_CVPR_2022_paper.html) |

---

## 3. Source Provenance Caveats & Run 9 Corpus Evolution

### Key Source Notes (from Metadata Exports)
- **`UB-SOD` (7,118 JPEGs, `UAV` & `Bird`):** Longest edge capped at 1280 px in local export (`5,072` resized, `2,046` byte-copied). Clip IDs and timestamps are unavailable, and matching airport views were observed across the publisher's train and test splits (zero exact-hash duplicates, but visually similar frames can land across singleton splits). [Figshare CC BY 4.0](https://doi.org/10.6084/m9.figshare.33733090.v1)
- **`Cranfield-Synthetic` (40 m & 160 m bundles):** `1920×1080` renders with boxes derived from 8-connected stencil components (blue = `Bird`, grayscale = `Drone`; 1-px components dropped; touching same-class silhouettes share a box). [HuggingFace CC BY 4.0](https://huggingface.co/datasets/mazqtpopx/cranfield-synthetic-drone-detection)

### Evolution into Run 9 v1 & v2 (8-Source Trainable Corpus)
For Run 9 (`apollo-aot-paired-v1` and `w32-v2-run1`), training converged on **8 curated real-imagery sources** standardized onto a `1920×1216` letterbox canvas with two classes (`bird` vs. `non-bird`), completely ignoring publisher `split` folders and deriving deterministic whole-recording splits (`seed=20261211`):

1. **Run 9 v1 Release (`101,115` frames / `129,078` boxes / `20,734` recordings):**
   - `AOD-4` (22,516 fr), `LRDD_v1` (19,875 fr), `ARD-MAV` (18,000 fr), `MMFW-UAV` Wide-only (12,081 fr; 5,846 `._*` AppleDouble entries skipped), `DUT-Anti-UAV` (10,000 fr), `MIDGARD` (8,775 fr; 1 zero-byte PNG skipped), `UB-SOD` (7,118 fr), `DroneDetectionData-training` (2,750 fr).
   - Split: `80,141` train / `9,590` val / `11,384` test frames.
   - Annular background classification (`prep/build_attributes.py`): **50.85%** `sky` (`65,642` boxes) vs. **49.15%** `busy` (`63,436` boxes).
2. **Run 9 v2 Data Cleanup (`121,115` total manifest rows; `99,505` train / `9,519` val / `11,337` test eligible pairs):**
   - **Removed all 596 mislabeled `AOD-4` zero-box frames** uniformly across splits (`478` train, `71` val, `47` test) after spike forensics showed unannotated aircraft/birds inside zero-box `AOD-4` frames.
   - **Split 640 editorial shot cuts** across 76 sequences offline into `__shotNNN` sub-scenes (`16,962` files moved, `79,702` CamFlow warps remapped, `0` cross-split leaks).
   - **Ingested 20,000 verified true-negative MS COCO 2017 `backgrounds/` frames** (`train`-only, filtered by box/caption metadata and gated against Run 9 v1 `w32 < 0.45` & `w48 < 0.30`).

See [`../../run9-jarvis/DATASET_PROVENANCE.md`](../../run9-jarvis/DATASET_PROVENANCE.md), [`../../run9-jarvis/MISLABEL_FINDINGS.md`](../../run9-jarvis/MISLABEL_FINDINGS.md), [`RUN9_SPLIT_REPORT.md`](RUN9_SPLIT_REPORT.md), [`run9_all_datasets.json`](run9_all_datasets.json), and [`run9_dataset_provenance.json`](run9_dataset_provenance.json) for exact per-dataset counts and schemas.
