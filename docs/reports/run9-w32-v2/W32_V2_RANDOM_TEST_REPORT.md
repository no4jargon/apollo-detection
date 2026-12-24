# Run 9 W32 v2 (`w32-v2-run1`) — Held-Out Random Test Report

**Evaluation scope:** Fixed-seed random sample (`seed=20261217`, zero cherry-picking) drawn from the isolated v2 `test` holdout (`11,337` eligible pairs across `2,146` sequences). This evaluates **W32 Stage-1 proposal generation only** and is a seeded random test sample rather than a full `11,337`-pair `test` pass or end-to-end W32+W48 `AP50` evaluation.

> **Headline result (`seed=20261217`, `1,000` random test pairs / `1,321` GT boxes):**
> - **Top-3 `512×512` (`26.67%` of `1920` H width × `42.11%` of `1216` V height) center coverage:** `86.90%` (`v1_best`) -> **`93.72%` (`v2_best`, `+6.82` pts)** and **`94.02%` (`v2_latest`, `+7.12` pts)**; missed GT frames dropped from `124` (`12.69%`) -> `58` (`5.94%`) / `54` (`5.53%`).
> - **Mode-2 tight-crop (`324×324` = `16.88%` H width × `26.64%` V height) Top-3 coverage:** `80.77%` -> **`89.70%` (`v2_best`, `+8.93` pts)** and **`91.29%` (`v2_latest`, `+10.52` pts)**.
> - **Sub-`0.83%` H width (`<16 px`) & `bird` recovery:** Sky `<0.83%` H W `77.53% -> 97.75%` (`+20.22` pts); Busy `<0.83%` H W `61.48% -> 85.25%` (`v2_best`) / `86.07%` (`v2_latest`, `+24.59` pts); `bird` Top-3 `@512` `55.91% -> 80.31%` / `85.04%` (`+29.13` pts).
> - **Regression noted:** `MIDGARD` (`busy` fisheye ground clutter, `n=133` GT) fell on Top-3 `@512` (`87.97%` `v1_best` -> `75.94%` `v2_best` / `72.93%` `v2_latest`).

---

## 1. Test Split Snapshot, Checkpoints & Evaluation Protocol

Evaluated on JarvisLabs `614660` (`1× NVIDIA A30`, `IN2`, `r_3fbc6446`, `794.09 s`, **paused** after verified `11/11` SHA-256 download; `jl status` confirms `0` running instances and `0` running VMs):

- **Isolated v2 `test` pool (`manifests/run9-pairs.jsonl`):** `11,337` eligible pairs (`11,156` `annotated`, `181` `limited_negative`, `0` remaining `AOD-4` `confirmed_empty`; `2,146` sequences = `97` multi-frame + `2,049` stills).
- **Exact inference parity settings:** `1920×1216` canvas, **strict IEEE FP32** (`allow_tf32=False`), `W32Proposal().eval()`, `WarpCache` CamFlow alignment (`1,255` hits / `0` misses), greedy NMS separation `128 px` (`6.67%` of `1920` H width), crop boxes `512×512` (`26.67%` H W × `42.11%` V H) and `324×324` (`16.88%` H W × `26.64%` V H).

| Model Label | Training Run & Step | Selection Basis | Verified Size (B) | SHA-256 Prefix | Checkpoint |
| --- | --- | --- | --- | --- | --- |
| **`v2_best`** | `w32-v2-run1`, step `63,000` (Ep `7.56`) | Highest `500`-pair `val` subset (`89.55%` Top-3 `@512`) | `237,518,537` | `0a519099faa5` | `best.pt` *(external artifact)* |
| **`v2_latest`** | `w32-v2-run1`, step `166,680` (Ep `20.0`) | Final cosine-decay step (`lr -> 1.2e-6`) | `237,675,699` | `3812860f03c8` | `latest.pt` *(external artifact)* |
| **`v1_best`** | Run 9 W32 v1, step `160,000` (Ep `4.80`) | Prior v1 `best.pt` baseline | `237,518,665` | `207eb07fce25` | `w32/best.pt` *(external artifact)* |

---

## 2. Slice A — Uniform Random `1,000`-Pair Evaluation (`seed=20261217`)

Sampled uniformly without replacement from `11,337` eligible `test` pairs: `977` `annotated` frames (`1,321` GT boxes: `794` `sky`, `527` `busy`; `127` `bird`, `1,194` `non-bird`) + `23` `limited_negative` frames.

![Slice A summary vs v1](./fig1_w32_v2_vs_v1_random_test.png)

### 2.1 Overall Proposal Coverage, Localization & Heatmap Calibration

| Metric (`n = 1,321` GT boxes / `977` GT frames) | `v1_best` (`@160k`) | `v2_best` (`@63k`) | `v2_latest` (`@166.7k`) | Delta (`v2_best` vs `v1`) | Delta (`v2_latest` vs `v1`) |
| --- | --- | --- | --- | --- | --- |
| Top-1 `@512` Center Coverage | `66.69%` | **`76.31%`** | `76.08%` | `+9.62` pts | `+9.39` pts |
| Top-2 `@512` Center Coverage | `80.09%` | **`89.17%`** | `88.80%` | `+9.08` pts | `+8.71` pts |
| Top-3 `@512` Center Coverage | `86.90%` | `93.72%` | **`94.02%`** | **`+6.82` pts** | **`+7.12` pts** |
| Top-3 `@512` Whole-Box Coverage | `80.85%` | `88.19%` | **`88.27%`** | `+7.34` pts | `+7.42` pts |
| Top-5 `@512` Center Coverage | `93.72%` | **`97.58%`** | `96.44%` | `+3.86` pts | `+2.72` pts |
| Top-10 `@512` Center Coverage | `98.33%` | **`99.62%`** | `97.96%` | `+1.29` pts | `-0.37` pts |
| Top-1 `@324` (`16.88%` H W) Center Coverage | `60.64%` | `71.01%` | **`71.84%`** | `+10.37` pts | `+11.20` pts |
| Top-3 `@324` (`16.88%` H W) Center Coverage | `80.77%` | `89.70%` | **`91.29%`** | **`+8.93` pts** | **`+10.52` pts** |
| Frames w/ All GT Centers Covered (`@512`) | `87.31%` | `94.06%` | **`94.47%`** | `+6.75` pts | `+7.16` pts |
| Annotated Frames Missed (`top3_512 == False`) | `124 / 977` (`12.69%`) | `58 / 977` (`5.94%`) | **`54 / 977` (`5.53%`)** | `-53.2%` misses | `-56.5%` misses |
| Peak Within `1.67%` / `3.33%` H Width (`32` / `64` px) | `66.46%` / `72.60%` | `78.50%` / `84.71%` | **`78.73%` / `85.24%`** | `+12.0` / `+12.1` pts | `+12.3` / `+12.6` pts |
| Median Nearest-Peak Dist (`%` of `1920` H Width) | `0.47%` (`9.02 px`) | `0.30%` (`5.81 px`) | **`0.29%` (`5.62 px`)** | `-35.6%` error | `-37.7%` error |
| P90 Nearest-Peak Dist (`%` of `1920` H Width) | `19.53%` (`374.89 px`) | `9.68%` (`185.86 px`) | **`7.08%` (`135.95 px`)** | `-50.4%` tail err | `-63.7%` tail err |
| `p_target` Median (`p25` / `p75`) | `0.1125` (`0.031`/`0.608`) | `0.9392` (`0.682`/`0.987`) | **`0.9950` (`0.943`/`1.000`)** | `+0.827` | `+0.883` |
| `p_max_bg` Median / P90 | **`0.0384`** / **`0.2863`** | `0.1872` / `0.8980` | `0.0830` / `0.9767` | `+0.149` | `+0.045` |
| Uncontested Top-1 Rate (`p_tgt >= p_max_bg`) | `63.82%` | `83.72%` | **`84.56%`** | `+19.90` pts | `+20.74` pts |
| Clutter Crowding Gap (`Top-10 - Top-3 @512`) | `11.43%` | `5.90%` | **`3.94%`** | `-5.53` pts | `-7.49` pts |
| Top-3 `@512` Proposal Precision | `49.44%` | **`57.18%`** | `55.24%` | `+7.74` pts | `+5.80` pts |

### 2.2 Sky vs. Busy Background, Angular Size (`% of 1920` H Width) & Class Breakdown

| Slice / Sub-group (`n` GT) | `v1_best` Top-1 / Top-3 `@512` | `v2_best` Top-1 / Top-3 `@512` (`@324`) | `v2_latest` Top-1 / Top-3 `@512` (`@324`) |
| --- | --- | --- | --- |
| Box `sky` (`794`) | `75.44%` / `90.30%` | `82.24%` / `97.36%` (`93.58%`) | **`82.37%` / `97.86%` (`95.47%`)** |
| Box `busy` (`527`) | `53.51%` / `81.78%` | **`67.36%`** / **`88.24%`** (`83.87%`) | `66.60%` / **`88.24%`** (`85.01%`) |
| `sky` `<0.83%` H W (`89`) | `47.19%` / `77.53%` | **`71.91%` / `97.75%`** (`82.02%`) | `68.54%` / **`97.75%`** (`94.38%`) |
| `sky` `0.83–1.67%` H W (`147`) | `74.15%` / `95.92%` | `76.87%` / `97.28%` (`94.56%`) | **`78.91%` / `97.96%`** (`96.60%`) |
| `sky` `1.67–3.33%` H W (`156`) | `69.23%` / `87.18%` | **`71.15%` / `97.44%`** (`94.87%`) | **`71.15%` / `97.44%`** (`94.23%`) |
| `sky` `>=3.33%` H W (`402`) | `84.58%` / `92.29%` | `90.80%` / `97.26%` (`95.27%`) | **`91.04%` / `98.01%`** (`95.77%`) |
| `busy` `<0.83%` H W (`122`) | `27.05%` / `61.48%` | `59.02%` / `85.25%` (`80.33%`) | **`61.48%` / `86.07%`** (`81.97%`) |
| `busy` `0.83–1.67%` H W (`87`) | `40.23%` / `79.31%` | `58.62%` / `88.51%` (`80.46%`) | `57.47%` / **`93.10%`** (`87.36%`) |
| `busy` `1.67–3.33%` H W (`86`) | `53.49%` / `82.56%` | **`55.81%` / `83.72%`** (`80.23%`) | `53.49%` / `80.23%` (`77.91%`) |
| `busy` `>=3.33%` H W (`232`) | `72.41%` / **`93.10%`** | **`79.31%`** / `91.38%` (`88.36%`) | `77.59%` / `90.52%` (`88.36%`) |
| Class `bird` (`127`) | `37.01%` / `55.91%` | `47.24%` / `80.31%` | `46.46%` / **`85.04%`** |
| Class `non-bird` (`1,194`) | `69.85%` / `90.20%` | **`79.40%` / `95.14%`** | `79.23%` / `94.97%` |

### 2.3 Per-Dataset Coverage + `limited_negative` Calibration

| Dataset (`n` GT: `sky`/`busy`) | `v1_best` Top-3 `@512` | `v2_best` Top-3 `@512` (`@324`) | `v2_latest` Top-3 `@512` (`@324`) |
| --- | --- | --- | --- |
| `MMFW-UAV` (`133`: `132`/`1`) | `100.00%` | **`100.00%`** (`100.00%`) | **`100.00%`** (`100.00%`) |
| `LRDD_v1` (`178`: `147`/`31`) | `89.89%` | **`98.88%`** (`91.57%`) | `98.31%` (**`96.63%`**) |
| `ARD-MAV` (`151`: `56`/`95`) | `82.78%` | **`98.01%`** (`96.03%`) | **`98.01%`** (**`96.69%`**) |
| `DUT-Anti-UAV` (`88`: `48`/`40`) | `90.91%` | `96.59%` (`94.32%`) | **`97.73%`** (**`96.59%`**) |
| `AOD-4` (`297`: `220`/`77`) | `82.49%` | `95.29%` (`91.25%`) | **`96.30%`** (`91.25%`) |
| `UB-SOD` (`149`: `110`/`39`) | `81.21%` | `91.95%` (`85.91%`) | **`94.63%`** (**`89.93%`**) |
| `DroneDetectionData-training` (`192`: `70`/`122`) | `86.98%` | `91.15%` (`88.02%`) | **`91.67%`** (**`90.10%`**) |
| `MIDGARD` (`133`: `11`/`122`) | **`87.97%`** | `75.94%` (`69.92%`) | `72.93%` (`69.17%`) |

- `limited_negative` (`23` frames in Slice A): `v1_best` (`p50=0.0433`, `max=0.3753`, `0% >= 0.50`), `v2_best` (`p50=0.1023`, `max=0.4324`, `0% >= 0.50`), `v2_latest` (`p50=0.0331`, `max=0.5865`, `4.35% >= 0.50`).

---

## 3. Slice B (`24` Stills), Failure Gallery & Comparison Plate

Across the `24` stratified random test stills (`12` `DUT-Anti-UAV`, `8` `UB-SOD`, `4` `AOD-4`; `33` GT boxes), both `v2_best` and `v2_latest` scored **`100.00%` Top-3 `@512` and `@324`** (`v1_best` `93.94%` / `90.91%`), raising `p_target p50` from `0.0469 -> 0.8897 / 0.9899`.

![First 12 unmodified random test stills](./w32_v2_random_stills_grid_12.png)

![Head-to-head v1 vs v2 comparison plate](./w32_v2_random_v2_vs_v1_plate.png)

![W32 v2 Top-3 @512 failure gallery](./w32_v2_random_failure_gallery.png)

On `top_misses_primary` (`12` worst-scoring misses of `v2_best` sorted by `min_p_target`), `9/12` (`DDD/campus` `n=8`, `MIDGARD` `n=1`) have `top3_any_512 == True` (capturing primary/secondary targets cleanly while a static streetlamp/pole glint near `(572, 628)` displaced Proposal `#3` off the third sub-`0.5%` H width drone); single-target failures occur primarily on low-contrast sub-`0.8%` H width urban sky (`LRDD_v1/DRONE_020`) and busy `MIDGARD` fisheye frames.

---

## 4. Slice C — 8 Random Multi-Frame Sequences (`<= 60` Frames Each)

Pooled across `434` contiguous frames (`497` GT boxes): `v2_best` reached **`97.59%` Top-3 `@512`** (`91.55%` `@324`, `83.70%` Top-1), `v2_latest` reached `96.78%` Top-3 `@512` (**`93.36%` `@324`**, **`87.93%` Top-1**), vs. `v1_best` `91.95%` (`77.87%` `@324`, `78.67%` Top-1).

![Slice C per-sequence chart](./fig2_w32_v2_random_sequences.png)

| # | Sequence (`bg` \| `win` \| `med dim % H W`) | `v1_best` Top-3 / Streak | `v2_best` Top-3 / Streak | `v2_latest` Top-3 / Streak | Median `p_tgt` (`v1 -> v2_b / v2_l`) |
| --- | --- | --- | --- | --- | --- |
| 1 | `AOD-4/yt_XHnupCDM2A__shot018` (`sky` \| `33f` \| `45.83%`) | `83.78%` / `2f` | **`97.30%`** / **`1f`** | **`97.30%`** / **`1f`** | `0.130 -> 0.981 / 0.996` |
| 2 | `AOD-4/yt_9XNkOEdAvbo__shot021` (`sky` \| `60f` \| `48.61%`) | `95.00%` / `2f` | **`100.00%`** / **`0f`** | **`100.00%`** / **`0f`** | `0.759 -> 1.000 / 1.000` |
| 3 | `ARD-MAV/phantom66` (`busy` \| `60f` \| `0.57%`) | `56.67%` / **`26f`** | **`96.67%`** / **`1f`** | **`96.67%`** (`95.00%` T1) / **`1f`** | `0.007 -> 0.059 / 0.092` |
| 4 | `ARD-MAV/phantom13` (`busy` \| `60f` \| `3.91%`) | `100.00%` / `0f` | **`100.00%`** / `0f` | **`100.00%`** / `0f` | `0.425 -> 0.996 / 1.000` |
| 5 | `LRDD_v1/DRONE_013_000229` (`busy` \| `41f` \| `11.97%`) | `100.00%` / `0f` | **`100.00%`** / `0f` | **`100.00%`** / `0f` | `0.011 -> 0.896 / 0.976` |
| 6 | `LRDD_v1/DRONE_014_000384` (`busy` \| `60f` \| `1.91%`) | `100.00%` / `0f` | **`100.00%`** / `0f` | **`100.00%`** / `0f` | `0.220 -> 0.926 / 0.998` |
| 7 | `MIDGARD/countryside-natural` (`busy` \| `60f` \| `8.44%`) | **`95.80%`** / `2f` | `92.44%` / `3f` | `89.08%` / `2f` | `0.245 -> 0.809 / 0.979` |
| 8 | `MMFW-UAV/Fixed-wing-UAV-B` (`sky` \| `60f` \| `4.61%`) | `100.00%` / `0f` | **`100.00%`** / `0f` | **`100.00%`** / `0f` | `0.979 -> 0.998 / 1.000` |

![Slice C contact sheet](./w32_v2_random_sequences_contact_sheet.png)

**Video deliverable (external):** `w32_v2_random_sequences_showcase.mp4` (`1920×1080`, `12.0 fps`, `578` frames = `48.17 s`, H.264, `14,308,952` B, SHA-256 `e6cefb25eebbd887`, stored outside git). Machine-readable results: `random-test-eval.json` *(external artifact)*.

### v2 Data Cleanup & v1 Spike Forensics Visuals

- [W32 v1 Top-8 Loss Spike Forensics](./w32_spike_forensics_top8.png) — Diagnosed `batch_pairs=1` BatchNorm skew, FP16 underflow, shot-cut residuals, and `AOD-4` mislabeled zero-box frames.
- [AOD-4 Val/Test Zero-Box Mislabel Audit](./aod4_val_test_empty_mislabel_audit.png) — Flagged unannotated airborne objects across `AOD-4` empty frames (596 excluded uniformly across splits; see [`MISLABEL_FINDINGS.md`](../../../run9-jarvis/MISLABEL_FINDINGS.md)).
- [Editorial Shot-Cut Split Audit](./shot_cut_audit_detected_16.png) — 640 editorial cuts across 76 sequences split offline into `__shotNNN` sub-scenes.

---

## 5. Checkpoint Recommendation & Jetson Note

- **`v2_best @63k` vs. `v2_latest @166.7k`:** Run full `9,519`-pair v2 `val` end-to-end **W32 + W48** (`AP50`, precision, `FP/frame`) on both checkpoints before choosing the ONNX/TensorRT export candidate (`v2_latest` improves `@324` coverage, `p_target`, `p_max_bg`, and `phantom66` Top-1, whereas `v2_best` preserves `99.62%` `Top-10` recall, `0/23` `>=0.50` limited-negatives, and milder `MIDGARD` regression).
- **Jetson Orin Nano Super:** Unchanged `W32Proposal` graph architecture preserves the Dec 10 TensorRT FP16 stage reference (`120.16 ms` median in `jetson-airtrack-trt`); v2 ONNX export (`float16` / TRT parity) remains pending final checkpoint selection.
