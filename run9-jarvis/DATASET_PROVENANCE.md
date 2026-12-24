# Apollo Trainable Cloud Dataset — Processing Provenance & Schema Reference

- **Canonical Storage Location (JarvisLabs `IN2` / Noida):** Persistent 1 TB block disk **`12942` (`apollotrainabledatasets`)**, mounted at `/mnt/disk-12942/run9/`
- **Dataset Root:** `/mnt/disk-12942/run9/trainable/` (**`484,460` v2 modality files** = `4 × 121,115` frames across **8** source datasets + verified MS COCO 2017 `backgrounds/`, synced Dec 14 from v1's `404,460` files = `4 × 101,115`, plus `trainable/manifests/`)
- **Raw Source Archives (MD5-verified, 78.64 GB):** `/mnt/disk-12942/run9/apollo-aot/raw/` (with per-archive extraction & annotation audits in `/mnt/disk-12942/run9/apollo-aot/source-inventory/`)
- **Run 9 Splits, Pairs & Audit Reports:** `/mnt/disk-12942/run9/manifests/` and `/mnt/disk-12942/run9/staging/`
- **Former GCS Staging Bucket:** `gs://apollobirdnonbirdproject` (project `apollobird`) — used solely for initial Dec 11 conversion staging and emptied on Dec 12, 2026 after 100% transfer and MD5/count verification onto disk `12942`.

---

## 1. Parallel Directory Layout

Every frame `<frame>` in sequence `<sequence>` of source `<dataset>` has **four strictly parallel files** under `trainable/`:

```text
trainable/
├── images/<dataset>/<sequence>/<frame>.<jpg|png>          # 101,115 files (71,590 .jpg, 29,525 .png)
├── bounding_box_classes/<dataset>/<sequence>/<frame>.json # 101,115 files (normalized 2-class boxes)
├── heatmap/<dataset>/<sequence>/<frame>.npy               # 101,115 files ((1, 304, 480) float16 stride-4)
├── attributes/<dataset>/<sequence>/<frame>.json           # 101,115 files (sky/busy background, status, split)
├── DATASET_PROVENANCE.md                                  # This document
└── manifests/
    ├── train.jsonl                                        # 101,115-row master manifest (with attributes path)
    ├── train.pre-attributes.jsonl                         # Original 101,115-row manifest snapshot
    ├── all_datasets.json                                  # Corpus-wide & per-dataset rollups
    ├── dataset-provenance.json                            # Machine-readable processing provenance spec
    ├── sequence-backgrounds.json                          # Per-sequence sky vs. busy background rollups
    └── <DATASET>.{json,jsonl}                             # Per-dataset manifest & summary files
```

---

## 2. Source Datasets & Ingestion Filtering (Stage M1)

Built from 8 raw public airborne-object archives (`/mnt/disk-12942/run9/apollo-aot/raw/`):

| Dataset | Frames | Sequences | Total Boxes | `bird` | `non-bird` | Zero-Box Frames | Sky Boxes | Busy Boxes | Source Ingestion & Filtering Notes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| `AOD-4` | 22,516 | 3,428 | 31,595 | 7,897 | 23,698 | 596 | 23,774 (`75.2%`) | 7,821 (`24.8%`) | PASCAL VOC XMLs parsed across `train`/`valid`/`test`. Grouped by regex into `date_*` (23), `yt_*` (81), `V_DRONE_*` (94), `V_HELICOPTER_*` (61), `V_AIRPLANE_*` (30), and `single_<sha1>` stills (3,139). Some source JPEGs include Roboflow rotation black corner wedges. |
| `ARD-MAV` | 18,000 | 60 | 18,011 | 0 | 18,011 | 6 | 2,181 (`12.1%`) | 15,830 (`87.9%`) | 60 drone-to-drone videos (`phantom02`..`phantom86`), 300 frames decoded per clip, saved as `.jpg`. |
| `DUT-Anti-UAV` | 10,000 | 10,000 | 10,108 | 0 | 10,108 | 3 | 5,486 (`54.3%`) | 4,622 (`45.7%`) | Detection `train`/`val`/`test` stills + PASCAL VOC XMLs; each image assigned a deterministic `single_<sha1>` singleton sequence. |
| `DroneDetectionData-training` | 2,750 | 9 | 5,768 | 0 | 5,768 | 412 | 1,854 (`32.1%`) | 3,914 (`67.9%`) | 9 sequences (`campus`, `city`, `lake`, `meadow`, `fixed-wing__curved-flight`, `fixed-wing__straight-flight`, plus 3 zero-box negative clips `container`, `disorder`, `lanterns`). Saved as `.png`. |
| `LRDD_v1` | 19,875 | 93 | 22,332 | 0 | 22,332 | 1,148 | 11,518 (`51.6%`) | 10,814 (`48.4%`) | Long-range ground-to-sky recordings split at non-contiguous frame index gaps into 93 contiguous `<video>__<start>-<end>` sub-sequences (includes 27 zero-box gap sub-sequences in `DRONE_24`/`DRONE_25`). |
| `MIDGARD` | 8,775 | 14 | 11,141 | 0 | 11,141 | 1 | 850 (`7.6%`) | 10,291 (`92.4%`) | 14 indoor/outdoor recordings saved as `.png`. **1 corrupted zero-byte PNG excluded** (`errors: 1`). |
| `MMFW-UAV` | 12,081 | 12 | 12,081 | 0 | 12,081 | 0 | 6,882 (`57.0%`) | 5,199 (`43.0%`) | **Wide optical camera (`Wide_Imgs`) only** across UAVs A, A_, B, D and viewpoints `Bottom_Up`, `Horizontal`, `Top_Down` (zoom/thermal sensors excluded). **5,846 macOS `._*` AppleDouble resource-fork entries skipped** (`errors: 5846`). |
| `UB-SOD` | 7,118 | 7,118 | 18,042 | 7,995 | 10,047 | 0 | 13,097 (`72.6%`) | 4,945 (`27.4%`) | Airport low-altitude surveillance stills (`UAV` and `Bird`), each stored as a `single_<sha1>` singleton sequence. |
| **Total** | **101,115** | **20,734** | **129,078** | **15,892** | **113,186** | **2,166** | **65,642 (`50.9%`)** | **63,436 (`49.1%`)** | **0 corruptions in published tree** |

---

## 3. Exact Degree of Processing Applied to Each Modality

### 3.1 `images/` — Fixed `1920×1216` Single-Axis Letterbox Canvas (Stage M1 + M2a Audit)
- **Transform:** Every source frame of native dimensions `(orig_w, orig_h)` was scaled with:
  `scale = min(1920 / orig_w, 1216 / orig_h)` *(aspect ratio preserved; **no `min(1, ·)` cap**, so smaller source images such as `550×412` `DUT-Anti-UAV` or `1024×1024` `AOD-4` were upscaled to touch `1920` width or `1216` height)*.
- **Padding:** Resized content `(nw, nh)` was centered on a black `(0, 0, 0)` `1920×1216` RGB canvas at integer offset `pad_left = (1920 - nw) // 2`, `pad_top = (1216 - nh) // 2`. JPEGs were encoded at `quality=95`; PNGs were encoded losslessly (`compress_level=3`).
- **Verification (`staging/geometry-audit.json`):** Audited across all `101,115` stored images — **`0` geometry deviations, `0` decode errors**.
- **Important Engineer Rule:** Because black letterbox bars are baked into stored pixels, models, loss functions, and motion estimators (such as CamFlow) **must** restrict operations to the valid content rectangle `[pad_left, pad_top, pad_left + nw, pad_top + nh]` computed from `original_width`, `original_height` (`train/targets.py:exact_content_rect`).

### 3.2 `bounding_box_classes/` — Two-Class Normalized Box JSONs (Stage M1 + M2c Audit)
- **Coordinate System:** Every box was mapped from native source pixels `(x1, y1, x2, y2)` into the `1920×1216` letterboxed canvas (`x' = x * scale + pad_left`, `y' = y * scale + pad_top`), clipped to `[0, 1920] × [0, 1216]`, and normalized to `[0, 1]` as `{"x_center", "y_center", "x_width", "y_width", "class"}` rounded to 8 decimal places.
  - To recover native source-pixel coordinates: `src_x = (norm_x * 1920 - pad_left) / (nw / orig_w)`, `src_y = (norm_y * 1216 - pad_top) / (nh / orig_h)`.
- **Strict Two-Class Mapping:** Only the exact case-insensitive source label `"bird"` maps to `"bird"` (`15,892` boxes, present in `AOD-4` and `UB-SOD`). Every other labeled airborne object (`drone`, `UAV`, `airplane`, `helicopter`, `Fixed_Wing_UAV`, `MAV`, etc.) maps to `"non-bird"` (`113,186` boxes).
- **Unfiltered Small Boxes:** Unlike earlier Apollo laptop exports (Runs 6–7, which briefly had a `<0.01` width filter before rollback), **zero small boxes were filtered** from this cloud dataset.
- **Zero-Box Provenance (`staging/label-check-report.json`):** All `2,166` frames with `"boxes": []` were traced back to raw archive annotations and tagged with `supervision_status` (stored in `attributes/` and `manifests/run9-pairs.jsonl`):
  - `confirmed_empty` (**`596`** frames, `AOD-4`): raw two-class source explicitly annotates zero objects → valid negative supervision for **both** `bird` and `non-bird`.
  - `limited_negative` (**`1,415`** frames, non-bird-only datasets `DroneDetectionData-training` & `LRDD_v1`): source confirms no drone/UAV, but birds were never annotated by the publisher → negative for `non-bird` only (**mask the `bird` channel during loss computation**).
  - `unknown` (**`155`** frames, missing/unmapped source XML/txt): inconclusive negative status → **exclude from training and evaluation**.

### 3.3 `heatmap/` — Stride-4 Float16 Center Heatmaps (Stage M1 + M2c Audit)
- **Format:** NumPy `.npy` array of shape `(1, 304, 480)` and dtype `float16` (`1/4` spatial resolution of `1920×1216`, values in `[0, 1]`).
- **Formula:** Class-agnostic max-combined 2D Gaussian over all boxes (`bird` and `non-bird` combined), evaluated at stride-4 cell centers `((c + 0.5) * 4, (r + 0.5) * 4)` in `1920×1216` canvas pixels with `sigma = sqrt(bw_px * bh_px) * 3.0 / sqrt(8 * ln 2)` and shifted by the nearest cell's squared distance so every box peak attains `1.000` regardless of sub-cell offset.
- **Verification:** `101,115 / 101,115` heatmaps verified in `staging/label-check-report.json` (every labeled box has a peak within `1.5` stride-4 cells; zero-box frames have `max <= 1e-3`). Note: Run 9's W32 trainer rebuilds two-class stride-8 `(2, 152, 240)` targets dynamically from `bounding_box_classes/` rather than reading `heatmap/`.

### 3.4 `attributes/` — Per-Box & Per-Sequence Sky vs. Busy Background Attributes
- **Schema (`attributes/<dataset>/<sequence>/<frame>.json`):**
  Mirrors `bounding_box_classes/<dataset>/<sequence>/<frame>.json` 1-to-1, carrying `supervision_status`, `run9_split`, sequence-level background rollups (`sequence_background`, `sequence_subtype`, `sequence_sky_box_fraction`), frame-level `frame_background`, `sky_boxes`, `busy_boxes`, and an index-aligned `boxes` array where `boxes[i]` adds `"box_index": i`, `"background": "sky" | "busy"`, and `"busy_score"` in `[0.0, 2.0]`.
- **Annular Measurement Algorithm (`prep/build_attributes.py` & `train/eval.py`):**
  1. Decodes the image at `1/4` canvas scale (`480×304` BGR) and crops strictly to the `original_size` content rectangle (excluding black letterbox bars and connected pure-black `<10` corner rotation wedges touching the content border).
  2. Masks out **all** ground-truth boxes in the frame plus an inner safety margin of `max(0.625% of 1D horizontal content width, 0.18 × max(box_w, box_h))` so wings, rotors, and motion blur never contaminate background statistics.
  3. Extracts an **annular background ring** around each box out to `2.9%–7.9% of 1D horizontal content width` (`14–38 px` at `480w`).
  4. Combines luma-normalized Sobel edge density (`grad_p50`, `grad_p80`, `edge_frac`), `3×3` Gaussian high-pass roughness (`fine_p80`, with relief for bright cool cumulus clouds), vegetation chromaticity (`G > B + 10`, `G > R + 4`, `B - R < 12`), dark/non-blue ground/indoor surface penalties relative to upper-quarter frame sky luminance, and a 10-row thick-horizon edge-band crossing check into `busy_score ∈ [0, 2]`.
  5. **Decision Rule:**
     - **Box level:** `busy_score < 0.48` → `"sky"` (`65,642` boxes, `50.85%`); `busy_score >= 0.48` → `"busy"` (`63,436` boxes, `49.15%`). Every one of the `129,078` boxes is labeled one or the other.
     - **Sequence level (`sequence_background`):** `"no_boxes"` if the sequence has `0` total boxes (`88` sequences, `1,401` frames); `"sky"` if `sky_boxes >= busy_boxes` (`13,612` sequences, `47,632` frames); `"busy"` otherwise (`7,034` sequences, `52,082` frames).
     - **Sequence subtype (`sequence_subtype`):** `"predominantly_sky"` (`>= 80%` sky boxes: `12,559` seqs), `"mixed_sky_and_busy"` (`20%–80%` sky boxes: `1,440` seqs), `"predominantly_busy"` (`<= 20%` sky boxes: `6,647` seqs), `"no_boxes"` (`88` seqs).

---

## 4. Splits, Temporal Pairing & Caveats for Future Engineers (Stage M2d)

1. **Ignore Publisher `split`:** The legacy `"split"` field in `train.jsonl` reflects raw archive folders (`train`/`val`/`test`) which leak multi-view or same-recording frames across splits. Always use **`run9_split`** (from `/mnt/disk-12942/run9/manifests/run9-split.json`, `seed=20261211`), which assigns **whole recordings** stratified by dataset and recording length (`singleton` = 1 frame, `small` = 2–63 frames, `large` >= 64 frames) into **80% train (`80,141` frames / `16,588` seqs), 10% val (`9,590` frames / `2,073` seqs), and 10% test (`11,384` frames / `2,073` seqs)**.
2. **No Synthetic Frames Exist:** An early experimental module (`prep/triplets.py`, M2b) that panned/inpainted singletons into 3-frame synthetic clips caused ghosting and edge-crop errors and was **permanently dropped and cleaned (0 `*_syn*` files exist)**. All `20,734` singletons remain single-frame sequences paired via **identity self-pairs** (`prev == curr`, `identity: true`, `synthetic: false` in `manifests/run9-pairs.jsonl`, `101,115` total pairs).
3. **Frame Ordering Caveat (`AOD-4`):** Within a sequence, temporal frame order is **natural integer sort on frame names** (used by `prep/splits.py` to build `run9-pairs.jsonl`). For `277` `AOD-4` sequences, raw manifest line order in `train.jsonl` is hash-sorted rather than temporal — always use `run9-pairs.jsonl` or natural frame-index sorting for temporal models.
4. **`UB-SOD` Residual Similarity Caveat:** `UB-SOD` provides 7,118 ungrouped stills without clip IDs or timestamps (0 exact-hash duplicates, but visually similar airport angles can appear across `single_*` stills).

---

## 5. Run 9 v2 Disk `12942` Synchronization (Dec 14, 2026)

Synchronized onto `/mnt/disk-12942/run9/` via [sync_v2_to_disk12942.py](prep/sync_v2_to_disk12942.py) (`r_940812ad` transfer + `r_185abd62` sync/verification, `0` missing files, `0` missing warps):

- **`20,000` Verified MS COCO 2017 `backgrounds/` Frames (`train`-only):** Added `20,000` `.jpg` images, `20,000` empty box JSONs, `20,000` `(1, 304, 480)` zero `.npy` heatmaps, and `20,000` `attributes/` JSONs (`supervision_status = "confirmed_empty"`, `run9_split = "train"`, `frame_background = "no_boxes"`), plus `trainable/manifests/backgrounds.jsonl`.
- **`AOD-4` Zero-Box Exclusions (`596` total across all splits):** Marked `478` `train`, `71` `val`, and `47` `test` `AOD-4` zero-box frames `supervision_status = "unknown"` across `trainable/manifests/train.jsonl`, `attributes/`, and `manifests/run9-pairs.jsonl`, converting `39` adjacent pairs (`33` `train` + `3` `val` + `3` `test`) to self-identity. Remaining `AOD-4` `confirmed_empty` across all splits: **`0`**.
- **Offline CamFlow Shot-Cut Splits:** Applied `640` shot cuts across `76` sequences (`16,962` parallel 4-file triplets moved into `<seq>__shotNNN`, JSON `"sequence"` updated, `79,702` cached CamFlow warps synced in `outputs/warp-cache.jsonl`, `0` missing warps).
- **Verified Disk `12942` Totals:** `trainable/manifests/train.jsonl` = **`121,115` rows** (`train.v1.jsonl`, `run9-pairs.v1.jsonl`, and `run9-split.v1.json` preserved as backups); `484,460` files verified present (`0` missing); `manifests/run9-pairs.jsonl` eligible counts = **`99,505` `train`**, **`9,519` `val`**, **`11,337` `test`**.
