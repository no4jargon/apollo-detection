# Mode-2 Run 7 (`336×336` Crop Detector) — Losses, Causal Target-Locked Test Tracking, Sky vs. Busy & Video Showcase

**Model:** `gray1-crop336-convnext-tiny-yolox-mode2` (`best_checkpoint.pt` / `gray-boxes-b1-small.onnx`, selected **Epoch 13 of 35**, `step 8,125`).
**Input / Crop Geometry:** `1 × 336 × 336` single-frame grayscale (`324 × 324` content = `16.88%` of `1920` horizontal width × `26.64%` of `1216` vertical height + `6 px` `114`-padded border), scaling dynamically up to `1216 × 1216` on looming close targets.
**ONNX Parity Verified (`b1` vs PyTorch CUDA FP32):** startup 16 crops `max_score_delta = 5.960e-07`, `max_box_delta_px = 1.373e-04`; live test-crop audit (32 crops) `max_score_delta = 7.153e-07`.

---

## 1. Training Losses & 35-Epoch Validation Curves

![Mode-2 Losses and Validation AP50](fig1_mode2_losses_and_val_curves.png)

| Validation Metric (`4,096`-crop `val` suite: `1,536` native + `1,024` looming + `1,536` empty) | Selected Epoch 13 (`step 8,125`) | Final Epoch 35 (`step 21,875`) |
| --- | ---: | ---: |
| **Overall `bbox/AP50`** | **63.29%** | 61.64% |
| **Native `324×324` AP50 (`16.88%W × 26.64%H`)** | **69.00%** | 67.59% |
| **Looming Multi-Scale AP50 (`S in [360, 1216]`)** | **58.68%** | 56.98% |
| **`sky` Crop AP50** | **75.15%** | 74.04% |
| **`busy` Crop AP50** | **52.93%** | 51.33% |
| **Tiny (`< 0.83%` of `1920` horizW / `16 px`) AP50** | 24.34% | 25.90% |
| **Recall / Precision (`score >= 0.50`)** | **64.55% / 78.47%** | 65.19% / 77.61% |
| **Recall / Precision (`score >= 0.20`)** | **67.21% / 71.41%** | 66.29% / 75.04% |
| **Empty-Crop FP Rate (`@0.50` / `@0.20`)** | 5.40% / 10.61% | 5.76% / 7.73% |
| **Median Center Err (`% horizW` / `% vertH`)** | **0.0894% / 0.0999%** | 0.0883% / 0.1009% |

---

## 2. Held-Out `test` Causal Target-Locked Tracking (`40` Multi-Frame Sequences, `9,342` Frames)

**Causal Protocol (Zero Future/GT Leakage):** Only the primary target box on launch frame $t_0$ initializes $(x_0, y_0, w_0, h_0)$ with $v_0 = 0$; GT is strictly hidden from $t > t_0$ onward. Hysteresis thresholds: `score >= 0.25` inside dynamic $3\sigma$ Kalman gate -> `LOCKED`; up to `15` frames (`1.0 s`) coasting with `0.85` velocity damping -> `COASTING`; `> 15` consecutive misses -> `LOST`.

![Mode-2 Sky vs Busy Causal Tracking](fig2_mode2_test_sky_vs_busy_tracking.png)

| Tracking Mode & Sequence Background | Unbroken Lock Survival (`1.0s` / `15f`) | Coast Sensitivity (`5f` / `30f`) | `LOCKED` Frame Share | In-Track Recall | In-Track Precision | In-Crop AP50 | Dropout Bridged (`<=1% horizW`) | Hijacks |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Image-Plane Kalman · Overall (40 seqs)** | **77.85%** | 61.21% / 84.54% | 55.89% | 57.07% | 86.69% | 76.80% | 24.08% | 540 |
| **Image-Plane Kalman · `sky` (27 seqs)** | **79.93%** | 60.62% / 86.95% | 52.64% | 64.24% | 81.50% | 84.45% | 15.74% | 0 |
| **Image-Plane Kalman · `busy` (10 seqs)** | **65.60%** | 63.32% / 73.41% | 61.91% | 48.00% | 94.18% | 67.31% | 54.97% | 540 |
| **Ego-Compensated (IMU Proxy) · Overall** | **72.96%** | 56.68% / 79.10% | 44.16% | 44.39% | 88.32% | 63.00% | 17.12% | 542 |
| **Ego-Compensated (IMU Proxy) · `sky`** | **76.56%** | 58.29% / 82.28% | 35.97% | 49.09% | 91.15% | 67.63% | 10.37% | 0 |
| **Ego-Compensated (IMU Proxy) · `busy`** | **55.13%** | 52.18% / 64.25% | 58.31% | 38.45% | 85.55% | 58.63% | 21.72% | 542 |

---

## 3. Bearing Accuracy, Coasting Snap-Back Jitter & Perturbed Singleton Check

![Mode-2 Bearing Jitter and Singletons](fig3_mode2_bearing_error_jitter_and_singletons.png)

- **Bearing Error (`% of 1920 horizW` / `% of 1216 vertH`):** Across active `Image-Plane Kalman` frames, median bearing error is **`0.063%` horizW / `0.077%` vertH** on `sky` (`p90 = 3.14%` horizW) and **`0.064%` horizW / `0.083%` vertH** on `busy` (`p90 = 48.32%` horizW skewed high by `533` multi-drone distractor switches on `campus`).
- **Why Active-Frame Kalman Jitter (`1.651%`) Exceeds Consecutive Hit-Only Jitter (`0.862%`):** Consecutive raw-hit RMS only measures frames where `b1` fired back-to-back (`0.378% horizW` on continuous `busy` locks; `1.084% horizW` on `sky`), whereas active-frame Kalman RMS includes prediction drift during `COASTING` dropouts and re-acquisition snap jumps when `b1` locks back on (`kal_jitter_rms_x`: `0.422%` on `busy`, `2.092%` on `sky`). On continuous flights without `COASTING` drops (`phantom13/16/36/60/66`, `DRONE_25`), median Kalman bearing accuracy stays at `0.020%–0.111% horizW` (`0.4–2.1 px`).
- **Why Pure Image-Plane Outperformed CamFlow Ego-Compensation Here:** Visual affine alignment in bottom-60% ROIs drifted on uniform sky (`AOD-4/yt_9XNkOEdAvbo`: `29.6% -> 3.3%` survival) and foreground rotor clutter (`MIDGARD`, `phantom13`), making pure image-plane Kalman stronger (`79.9%` `sky` / `65.6%` `busy` vs `76.6%` / `55.1%`). On the real aircraft, hardware gyro IMU rates avoid visual-flow failures.
- **Held-Out Singleton Perturbed Handoff Check (`2,042` stills with ±`5.0% horizW` / ±`96 px` initial lock jitter):** Overall AP50 **`56.43%`**, `recall@0.25 = 56.48%`, `precision@0.25 = 87.98%` (`sky`: `52.65%` AP50 / `53.31%` recall; `busy`: `66.22%` AP50 / `66.00%` recall; `11` confirmed-empty `no_boxes` crops had `9.09%` FP `@0.50`).

### Major Multi-Frame Held-Out `test` Sequences (`>= 120` frames, Image-Plane Kalman)

| Sequence | BG | Frames | Connected GT (`>t0`) | Survival (`1.0s`) | `LOCKED` % | Target Recall | Hijacks | Median Err X (`% horizW`) |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `MMFW-UAV/Fixed-wing-UAV-B__Bottom_Up__Wide_Imgs` | sky | 1636 | 328 | **20.98%** | 20.31% | 97.87% | 0 | 0.022% |
| `LRDD_v1/DRONE_020_-_Trim__000000-001371` | sky | 1372 | 1368 | **31.51%** | 87.16% | 56.07% | 0 | 0.045% |
| `DroneDetectionData-training/campus` | busy | 800 | 799 | **100.00%** | 97.75% | 20.15% | 533 | 35.141% |
| `MIDGARD/countryside-natural__south-fisheye` | busy | 762 | 388 | **3.42%** | 1.31% | 0.26% | 7 | 9.503% |
| `LRDD_v1/DRONE_25__000969-001513` | sky | 545 | 375 | **77.36%** | 73.62% | 98.67% | 0 | 0.111% |
| `AOD-4/yt_9XNkOEdAvbo` | sky | 480 | 479 | **29.65%** | 23.80% | 23.38% | 0 | 2.531% |
| `AOD-4/yt_XHnupCDM2A` | sky | 331 | 59 | **21.52%** | 16.06% | 16.95% | 0 | 4.578% |
| `ARD-MAV/phantom13` | busy | 300 | 299 | **100.00%** | 100.00% | 100.00% | 0 | 0.059% |
| `ARD-MAV/phantom16` | sky | 300 | 299 | **100.00%** | 100.00% | 100.00% | 0 | 0.050% |
| `ARD-MAV/phantom36` | busy | 300 | 299 | **100.00%** | 100.00% | 99.67% | 0 | 0.024% |
| `ARD-MAV/phantom60` | sky | 300 | 299 | **100.00%** | 100.00% | 100.00% | 0 | 0.020% |
| `ARD-MAV/phantom66` | busy | 300 | 299 | **100.00%** | 95.65% | 92.64% | 0 | 0.029% |
| `ARD-MAV/phantom77` | busy | 300 | 299 | **36.12%** | 80.60% | 78.93% | 0 | 0.037% |
| `AOD-4/date_20190925_222534_1_1` | busy | 245 | 231 | **8.20%** | 5.33% | 5.63% | 0 | 0.332% |
| `AOD-4/date_20190925_183946_1_4` | busy | 244 | 243 | **8.23%** | 1.23% | 0.82% | 0 | 1.544% |
| `AOD-4/date_20190925_101846_1_1` | sky | 199 | 58 | **27.27%** | 20.71% | 67.24% | 0 | 0.221% |
| `LRDD_v1/DRONE_014_-_Trim__000384-000543` | busy | 160 | 159 | **100.00%** | 100.00% | 88.05% | 0 | 0.053% |
| `AOD-4/yt_wto6hvycqU8` | sky | 128 | 96 | **44.09%** | 11.02% | 10.42% | 0 | 5.623% |


---

## 4. Video Visualization of Causal Crop Inference, YOLOX Heatmap & Smoothed Bearing

- **MP4 Video:** [Stage2-PostLock-Mode2-Run7-Tracker-1080p.mp4](https://github.com/no4jargon/apollo-detection/releases/download/demo-videos/Stage2-PostLock-Mode2-Run7-Tracker-1080p.mp4) (`mode2-run7-test-locked-tracker-sky-vs-busy.mp4`, `1080p`, `12 fps`, H.264 `yuv420p`, `6` chaptered `90`-frame held-out `test` clips: `3 SKY` + `3 BUSY`) · [Inline Preview](../../media/stage2-postlock-preview.webp)
- Each frame displays: (left) full `1920×1216` view with causal moving `324×324` (`16.88% horizW × 26.64% vertH`) or looming search window colored by `LOCKED`/`COASTING`/`LOST`, $3\sigma$ gate circle, raw `b1` boxes, and smoothed bearing crosshair; (top-right) exact `336×336` `b1` input + multi-scale YOLOX spatial confidence heatmap; (bottom) live bearing `% horizW` trajectory with shaded `COASTING` dropout intervals.

![Mode-2 Run 7 Test Set 6-Clip Contact Sheet](contact_sheet_mode2_test.png)
