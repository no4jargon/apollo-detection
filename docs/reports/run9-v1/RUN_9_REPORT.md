# Apollo Run 9 — Training Losses, Val vs. Held-Out Test Metrics, Sky vs. Busy Efficacy & Video Showcase

**Model:** `apollo-aot-paired-v1` (Frozen CamFlow bottom-center alignment -> `W32` HRNet-W32 full-frame `1920×1216` proposal heatmap @ `step 160,000` [`best.pt`, Epoch 5 paused at `166,670`] -> Top-3 `512×512` windows [`26.67%` of `1920` horizontal width × `42.11%` of `1216` vertical height] -> `W48` HRNet-W48 paired-crop detector @ `step 146,875` [`best.pt`, 25-epoch run ending at `156,250`]).
**Evaluation protocol:** Whole-recording split (`seed=20261211`, zero sequence leakage); `score >= 0.35`, `NMS IoU 0.50`, extended match `IoU >= 0.50` (`min_match_area=100`).

---

## 1. Training Loss Schedules & Validation Progression

![Run 9 Losses and Learning Rate](fig1_run9_losses_and_lr.png)

- **W32 Full-Frame Heatmap (`1..166,670` steps across 3 DDP H200s, `focal_heatmap_loss`):** Converged cleanly after replacing dual-denominator normalization (`w32/best.pt` selected at `step 160,000`, `84.25%` 256-pair center coverage). Epoch 5 final steps (`166,670`) over-sharpened `sky` confidence at the cost of `busy` tiny targets, making `step 160,000` the superior operating checkpoint.
- **W48 Paired Crop Detector (`1..156,250` steps, 16 crops/step, SGD cosine lr `0.012 → 1.2e-6`):** Total loss dropped smoothly from `6.58` (`step 1`) to `~0.67` (`step 156,250`), with classification CE converging below `0.01`. Peak stratified 256-pair `val` AP50 was **`66.66%`** at `step 146,875` (`w48/best.pt`).

![Run 9 Val vs Test Generalization](fig2_run9_val_vs_test_overview.png)

---

## 2. Full `val` (`9,590` pairs) vs. Held-Out `test` (`11,384` pairs)

| Metric (`W32@160k + W48@146.9k`, `1920×1216`, `score >= 0.35`) | Full `val` (`9,590` pairs, `12,981` GT) | Held-Out `test` (`11,384` pairs, `14,882` GT) |
| --- | ---: | ---: |
| **W32 Top-3 Center Coverage `@512` (`26.67%W × 42.11%H`)** | 86.47% | **87.29%** |
| **W32 Top-3 Whole-Box Coverage `@512`** | 81.40% | **81.29%** |
| **End-to-End AP50 (`IoU >= 0.50`)** | 58.49% | **62.38%** |
| **Recall (`score >= 0.35`)** | 66.76% | **69.81%** (`10,389` TP / `4,493` FN) |
| **Precision (`score >= 0.35`)** | 73.66% | **79.62%** (`2,659` FP) |
| **False Positives / Frame** | 0.323 | **0.234** |
| **Class Swaps (`bird` ↔ `non-bird`)** | 19 + 19 = 38 | **1 + 48** |

---

## 3. Sky vs. Busy Background Efficacy on Held-Out `test`

![Run 9 Sky vs Busy Test Breakdown](fig3_run9_test_sky_vs_busy.png)

### A. W32 Heatmap Proposal Coverage (`test` Per-Box Annular Sky vs. Busy)

| Box BG | GT Boxes | Top-1 `@512` | Top-3 `@512` | Top-5 `@512` | Top-10 `@512` | Top-3 `@324` (`16.88%W`) | `p_target` p50 | `p_max_bg` p50 | Uncontested Top-1 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **`sky`** | 8,638 | 74.18% | **91.04%** | 94.89% | 98.54% | 86.21% | 0.172 | 0.035 | 75.26% |
| **`busy`** | 6,244 | 54.20% | **82.09%** | 91.37% | 97.71% | 73.83% | 0.059 | 0.048 | 51.52% |

- **Confirmed-empty `test` frames (47):** max peak `p50 = 0.038`, `>= 0.35`: `2.13%`.

### B. End-to-End W48 Detection on Held-Out `test` (`by_background` & `by_box_background`)

| Granularity & Slice | Frames / GT | AP50 | Recall | Precision | FP / Frame | Top-3 Center Cov |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Frame `sky`** | 7,203 fr / 8,293 GT | **69.65%** | 74.67% | 80.28% | 0.211 | 89.30% |
| **Frame `busy`** | 4,132 fr / 6,589 GT | **55.49%** | 63.70% | 78.77% | 0.274 | 84.75% |
| **Frame `no_boxes`** | 49 fr / 0 GT | — | — | — | 0.143 | — |
| **Box `sky` (annular)** | 8,638 GT | **72.04%** | 77.74% | 84.53% | — | 91.04% |
| **Box `busy` (annular)** | 6,244 GT | **49.76%** | 58.84% | 71.98% | — | 82.09% |

### C. Major Multi-Frame Held-Out `test` Sequences (`>= 120` frames)

| Sequence | BG | Frames | GT | Top-3 Center Cov | AP50 | Recall | Precision | FP/Frame |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MMFW-UAV/Fixed-wing-UAV-B__Bottom_Up__Wide_Imgs` | sky | 1636 | 1636 | 100.00% | **99.98%** | 100.00% | 97.03% | 0.031 |
| `LRDD_v1/DRONE_020_-_Trim__000000-001371` | sky | 1372 | 1383 | 79.46% | **41.00%** | 47.00% | 73.28% | 0.173 |
| `DroneDetectionData-training/campus` | busy | 800 | 2368 | 85.39% | **77.83%** | 79.56% | 91.41% | 0.221 |
| `MIDGARD/countryside-natural__south-fisheye` | busy | 762 | 1478 | 88.63% | **10.92%** | 22.60% | 35.57% | 0.794 |
| `LRDD_v1/DRONE_25__000969-001513` | sky | 545 | 386 | 97.93% | **96.82%** | 97.41% | 91.48% | 0.064 |
| `AOD-4/yt_9XNkOEdAvbo` | sky | 480 | 480 | 95.83% | **47.93%** | 56.88% | 42.33% | 0.775 |
| `AOD-4/yt_XHnupCDM2A` | sky | 331 | 363 | 90.63% | **43.90%** | 52.62% | 49.87% | 0.580 |
| `ARD-MAV/phantom13` | busy | 300 | 300 | 100.00% | **100.00%** | 100.00% | 87.46% | 0.143 |
| `ARD-MAV/phantom16` | sky | 300 | 300 | 100.00% | **100.00%** | 100.00% | 91.74% | 0.090 |
| `ARD-MAV/phantom36` | busy | 300 | 300 | 68.67% | **56.87%** | 57.33% | 85.57% | 0.097 |
| `ARD-MAV/phantom60` | sky | 300 | 300 | 100.00% | **98.91%** | 99.67% | 99.67% | 0.003 |
| `ARD-MAV/phantom66` | busy | 300 | 300 | 76.00% | **68.16%** | 68.00% | 96.23% | 0.027 |
| `ARD-MAV/phantom77` | busy | 300 | 300 | 64.33% | **62.37%** | 62.33% | 94.92% | 0.033 |
| `AOD-4/date_20190925_222534_1_1` | busy | 245 | 245 | 99.18% | **86.99%** | 88.16% | 94.32% | 0.053 |
| `AOD-4/date_20190925_183946_1_4` | busy | 244 | 244 | 92.62% | **86.12%** | 86.07% | 99.06% | 0.008 |
| `AOD-4/date_20190925_101846_1_1` | sky | 199 | 199 | 99.50% | **96.93%** | 97.49% | 95.57% | 0.045 |
| `LRDD_v1/DRONE_014_-_Trim__000384-000543` | busy | 160 | 160 | 100.00% | **84.72%** | 91.88% | 78.61% | 0.250 |
| `AOD-4/yt_wto6hvycqU8` | sky | 128 | 128 | 100.00% | **66.48%** | 78.91% | 78.91% | 0.211 |

---

## 4. Video Visualization of Heatmap & Bounding-Box Inference (`test` Set)

- **MP4 Video:** [Stage1-PreLaunch-Run9-W32-W48-1080p.mp4](https://github.com/no4jargon/apollo-detection/releases/download/demo-videos/Stage1-PreLaunch-Run9-W32-W48-1080p.mp4) (`run9-test-heatmap-bbox-sky-vs-busy-7panel.mp4`, `1080p`, `12 fps`, H.264 `yuv420p`, `6` chaptered `90`-frame held-out `test` clips: `3 SKY` + `3 BUSY`) · [Inline Preview](../../media/stage1-prelaunch-preview.webp)
- Each frame shows: (1) CamFlow aligned overlay, (2) W32 stride-8 objectness heatmap + top-3 `512×512` windows (`26.67% horizW × 42.11% vertH`), (3) full-frame W48 detections vs GT, (4–6) all three W48 `512×512` proposal crops (`#1`, `#2`, `#3`, color-matched to Panel 2), and (7) square zoomed target detail.

![Run 9 Test Set 6-Clip Contact Sheet](contact_sheet_run9_test.png)
