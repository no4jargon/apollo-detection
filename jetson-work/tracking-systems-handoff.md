# Perception & Visual Target Tracker — Systems Engineering ICD (`ahuti-jetson`)

Updated December 12, 2026 (IST). This document defines the interface, coordinate conventions, hardware constraints, and runtime handoff between the Apollo onboard visual tracking pipeline on `ahuti-jetson` (**NVIDIA Jetson Orin Nano Super**, 8 GB shared LPDDR5, JetPack 6 / L4T R36.4.7, TensorRT 10.3.0.30 FP16) and the vehicle Systems / Guidance & Control (G&C) stack.

---

## 1. Pipeline Architecture & Two-Stage Relay

The perception unit processes native **`1920 × 1216` 8-bit grayscale** (`GRAY8` or `NV12` Y-plane) frames in C++17/CUDA/TensorRT (`slots = 1`, persistent device buffers; implemented as decoupled library `apollo_detection_core` + `apollo_detection_trt` under [`jetson-work/apollo-detection/`](apollo-detection/README.md), ready for Plan 1 GStreamer/UDP standalone service and Plan 2 ROS 2 Humble node) across two sequential phases:

```text
[AIMING ON LAUNCHER]                      [PAD HANDOFF GATE]                    [IN FLIGHT: LAUNCH_COMMITTED -> Terminal]
 PRE_LAUNCH_ACQUIRE           LOCK        PAD_HANDOFF_VERIFY -> LOCK_READY        MODE-2 HYBRID TRACKER
 Run 9 (W32 + W48, no CamFlow) ───▶       Run 9 paused (stays in RAM)            LAUNCH_COMMITTED frees Run 9 TRT contexts
 IMU 3×3 warp + >=0.40 filter             Mode-2 b1 (~10 frames, >=0.50)          + shuts off optional pre-launch preview
 ~4.0 Hz (~252.5 ms/pair est.)            Auto-fallback/UNLOCK -> Run 9           b1 @ 30 Hz (LOCKED_MEASURED) /
 Highlights all; >=2-pair non-bird        -> assert lock_ready = true             b3 @ ~23.9 Hz (LOCKED_COASTING)
 highest-confidence -> GREEN                                                      Crop ladder S: 16.9%->63.3% of 1920 H width
```

1. **Pre-Launch Operator Aiming & Acquisition (`PRE_LAUNCH_ACQUIRE`, panning launcher, `~50 m` range):**
   - Uses **Run 9 (`HRNet-W32` full-frame `1920 × 1216` 2-class proposal + `HRNet-W48` `512 × 512` paired crop detector, runtime default `score >= 0.40`, `NMS IoU 0.50`)** to detect small (`~15–35 px`, **0.8%–1.8% of `1920` horizontal FOV** / **1.2%–2.9% of `1216` vertical FOV**) airborne targets anywhere in the frame.
   - **No `CamFlow` engine is run:** inter-frame alignment of `previous` into `current` uses the IMU-derived `3×3` backward rotation homography directly in CUDA (`< 0.5 ms` est., saving the verified `37.39 ms` `CamFlow` stage and eliminating dependence on ground/horizon texture in the lower 60% of the frame), with a dev-only identity-warp flag (`dev_identity_warp_fallback`) for bench testing without IMU.
   - **HUD & Primary Green Selection:** Emits all recognized `bird` and `non-bird` boxes in HUD metadata; only **`non-bird`** detections matched across **`>= 2` consecutive Run 9 pairs** (mapped through $H_{\text{prev}\leftarrow\text{curr}}^{-1}$ during aiming pans, with `0.08` confidence switch hysteresis) are eligible to turn **green** (`is_primary_green = true`).
2. **Pad Handoff Verification (`PAD_HANDOFF_VERIFY` → `LOCK_READY`, explicit operator `LOCK`):**
   - When the operator presses **`LOCK`** on the green primary target, its `1920 × 1216` bounding box `(cx₀, cy₀, w₀, h₀)` at `t_capture_ns` initializes the 3D IMU-stabilized ray Kalman filter, and **Run 9 pauses while remaining resident in RAM** for instant fallback.
   - **Mode-2 (`gray-boxes-b1-small`, `336 × 336`, default `score >= 0.50`)** immediately runs `~10` fast crop passes (`>= 7` hits required) on the launcher to verify continuity and converge initial angular rate before asserting `lock_ready = true` (`LOCK_READY`).
   - If pad verification fails, target is lost on the pad, or the operator sends **`UNLOCK`**, Perception resets the tracker/green streak and switches immediately back to `PRE_LAUNCH_ACQUIRE` (Run 9).
3. **In-Flight Tracking (`MODE 2` Hybrid `b1` / `b3`, `LAUNCH_COMMITTED` through terminal approach):**
   - On **`LAUNCH_COMMITTED`**, Perception immediately **releases Run 9 TensorRT engines/contexts/device buffers (`release_run9()`)** to maximize 8 GB unified LPDDR5 headroom and **shuts off the optional pre-launch preview stream**.
   - Runs **only** the single-frame Mode-2 crop detector (`ConvNeXt-Tiny + YOLOX`, `336 × 336` tensor = `324 × 324` content + `6 px` pad of value `114`, Epoch 13 `gray1-crop336-convnext-tiny-yolox-mode2`): **`b1` (`1×1×336×336`, `~14–16 ms` est. → `30 Hz` camera-locked)** during `LOCKED_MEASURED`, switching automatically to **`b3` (`3×1×336×336`, `~41.8 ms` verified stage sum → `~23.9 Hz`)** with 3 overlapping/widened/velocity-lead crops during `LOCKED_COASTING` — **no full-frame heatmap pass or Run 9 reload occurs in flight**.

---

## 2. IMU `3×3` Alignment & Dynamic Crop Scaling Geometry

### A. IMU `3×3` Backward Frame Warp (Run 9 Pad Stage)
Given calibrated camera intrinsics `K` and backward camera-frame rotation from current frame $t_k$ to previous frame $t_{k-1}$,
$$\Delta R_{\text{prev}\leftarrow\text{curr}} = R_{\text{NED}\leftarrow\text{cam}}(t_{k-1})^T\, R_{\text{NED}\leftarrow\text{cam}}(t_k), \qquad H_{\text{prev}\leftarrow\text{curr}} = K\,\Delta R_{\text{prev}\leftarrow\text{curr}}\,K^{-1}$$
Each pixel $(x, y)$ in `current` samples `previous` at homogeneous coordinates $(p_x, p_y) = \big((h_0 x + h_1 y + h_2)/w,\; (h_3 x + h_4 y + h_5)/w\big)$ with $w = h_6 x + h_7 y + h_8$.

### B. Mode-2 Dynamic Crop Scaling (Handling `50 m → 1 m` Looming)
To prevent a fixed `324 × 324` native window (**16.9% of `1920` horizontal FOV × 26.6% of `1216` vertical FOV**) from clipping the target as range closes, Mode 2 selects a square source window `S × S` on `1920 × 1216` from smoothed box span $b_{\text{smooth}} = \max(w_{\text{smooth}}, h_{\text{smooth}})$ and position uncertainty $\sigma_{\text{pos\_px}}$:
$$S_{\text{raw}} = \operatorname{clamp}\!\big(3.5 \cdot b_{\text{smooth}} + 2\,\sigma_{\text{pos\_px}},\; 324,\; 1216\big)$$
`S_raw` snaps (with `±10%` hysteresis) to an 8-rung precomputed bilinear resize ladder:
`S ∈ {324, 400, 480, 576, 704, 864, 1024, 1216}` pixels (**16.9% up to 63.3% of `1920` width**; **26.6% up to 100.0% of `1216` height**), downsampled to `324 × 324` (`+ 6 px` pad → `336 × 336`) and mapped back via:
$$x_{\text{src}} = \text{left} + \operatorname{clamp}(x_{\text{model}} - 6,\; 0,\; 324) \cdot \frac{S}{324}, \qquad y_{\text{src}} = \text{top} + \operatorname{clamp}(y_{\text{model}} - 6,\; 0,\; 324) \cdot \frac{S}{324}$$

---

## 3. What Perception Needs From Systems / Avionics

1. **Time-Synced High-Rate Attitude & Gyro Stream (`≥ 200 Hz`):**
   - Orientation quaternion $q_{\text{NED}\leftarrow\text{body}}(t)$ and body angular rates $\boldsymbol{\omega}_{\text{body}}(t) = [p, q, r]^T$ (`rad/s`, FRD body frame: `+X` forward, `+Y` right, `+Z` down) — **or** pre-integrated `3×3` inter-frame camera rotation $\Delta R_{\text{cam}(t_{k-1})\leftarrow\text{cam}(t_k)}$.
2. **Shared Monotonic Clock & Zero-Queue Camera Delivery (`≤ 2 ms` sync accuracy):**
   - `1920 × 1216` 8-bit grayscale/luma frames at `30 FPS` configured as **newest-frame-only** (`max-buffers=1, drop=true`; no multi-frame ring buffer delay).
   - Each frame must carry `t_capture_ns` stamped at **camera exposure midpoint** on the **same monotonic clock** as the IMU stream (plus a one-time calibrated fixed camera-to-IMU offset $\delta t_{\text{cam-imu}}$).
3. **Camera ISP & Mechanical Mounting:**
   - **Fast shutter cap:** Clamp outdoor shutter exposure to **`≤ 1.0 ms` (`1/1000 s`)** (allow gain/ISO to float) so `100°–300°/s` launch pitch transients do not smear `~15–25 px` (`0.8%–1.3%` horizontal FOV) targets at `50 m`.
   - **Calibration & boresight:** Provide rigid `3×3` rotation $R_{\text{body}\leftarrow\text{cam}}$ (camera optical `+X` right, `+Y` down, `+Z` forward → body FRD) and calibrated `1920 × 1216` intrinsics `(fx, fy, cx, cy, dist_coeffs)`.
   - **Vertical FOV pitch margin:** Verify that upward camera tilt (boresight pitch) + half of the vertical FOV (`1216` axis) exceeds `(target_elevation + max_launch_nose_down_pitch)` so takeoff acceleration does not push the target above the top frame border.
4. **Lifecycle Control Commands & Transport Boundary (Systems → Perception):**
   - `cmd ∈ {IDLE, START_ACQUIRE, LOCK, UNLOCK, LAUNCH_COMMITTED, RESET}`.
   - Hold launch (`LAUNCH_COMMITTED`) until Perception asserts `lock_ready == true`; send `UNLOCK` while on the launcher to abort lock and resume Run 9 scanning.
   - **IPC / Architecture:** Plan 1 uses a thin standalone service (`apollo_service`: GStreamer/NVMM newest-frame camera ingest + compact binary UDP for IMU/commands/telemetry + JSON UDP HUD metadata + optional pre-launch MJPEG/BMP preview); Plan 2 links the same `apollo_detection_core` + `apollo_detection_trt` libraries directly into a thin ROS 2 Humble `rclcpp::Node` ([`docs/PLAN2_ROS2_INTEGRATION.md`](apollo-detection/docs/PLAN2_ROS2_INTEGRATION.md)).
5. **Power Rail & Compute Headroom on `ahuti-jetson` (Verified Hardware Requirement):**
   - In the verified December 11 on-board TensorRT FP16 run (`MAXN_SUPER` + `jetson_clocks`), `ahuti-jetson` drew **`21.79–22.30 W` on `VDD_IN` (`4.936 V` rail)** and tripped **`+7,238` `OC3` average-power throttling events** over `8.3 s` even while all 13 `ahuti-*`, `mavlink-router`, and `nvargus` services were stopped.
   - Systems must ensure the `5 V` BEC supply maintains **`≥ 5.1 V` (`≥ 5–6 A` continuous)** under full CSI ISP + flight-stack + GPU load so rail droop or `OC3` throttling does not spike latency in flight.

---

## 4. What Perception Feeds Back to Systems / G&C (`24–30 Hz` In Flight)

One fixed-size telemetry packet is emitted per processed frame, referenced strictly to **`t_capture_ns`** (exposure time, **not** inference completion time):

| Field | Type / Units | Coordinate Frame & Meaning |
| --- | --- | --- |
| `t_capture_ns` | `uint64` (`ns`) | Monotonic exposure-midpoint timestamp of the frame (align against delayed IMU state buffer). |
| `state` | `uint8` enum | `0=IDLE`, `1=PRE_LAUNCH_ACQUIRE`, `2=LOCKED_MEASURED`, `3=LOCKED_COASTING`, `4=SATURATED_TERMINAL`, `5=LOST`, `6=PAD_HANDOFF_VERIFY`, `7=LOCK_READY`. |
| `lock_ready` | `bool` | `true` only after target is confirmed on pad **and** Mode-2 fast tracker velocity has converged. |
| `los_body_unit[3]` | `float[3]` | Undistorted, boresight-corrected 3D unit bearing vector in **body FRD frame** at `t_capture_ns`. |
| `azimuth_rad`, `elevation_rad` | `float` (`rad`) | Body-frame horizontal (`+right`) and spherical vertical (`+up`) bearing angles from `los_body_unit`. |
| `inertial_los_rate_ned[3]` *(or 2D az/el rates)* | `float` (`rad/s`) | **IMU-derotated inertial Line-of-Sight angular rate** ($\dot{\boldsymbol{\lambda}}_{\text{inertial}}$, vehicle rotation $\boldsymbol{\omega}_{\text{IMU}}$ removed). |
| `apparent_fov_frac[2]` | `float[2]` (`0..1`) | Smoothed box width / `1920` (horizontal FOV fraction) and height / `1216` (vertical FOV fraction). |
| `looming_rate_inv_s` | `float` (`1/s`) | Fractional optical expansion rate $\dot{s}/s \approx 1/\text{TTC}$ (use once `apparent_fov_frac[0] > 0.04`). |
| `sigma_los_rad[2]` | `float[2]` (`rad`) | `1σ` bearing uncertainty (`az, el`) from Kalman covariance $P$; grows automatically while coasting. |
| `confidence` | `float` (`0..1`) | Latest smoothed target confidence (`0` if `LOST`). |
| `missed_frames` | `uint16` | `0` on active detector hit (`LOCKED_MEASURED`); increments during `LOCKED_COASTING`. |

### HUD Metadata, Logging & Mandatory G&C State Handling Rules
- **Metadata-First HUD & Pre-Launch Preview:** Each processed frame emits a compact JSON `HudFrameMetadata` packet containing all recognized boxes, classes, scores, `primary_green` selection (`true` on at most one `non-bird` during aiming, or the locked target in flight), active Mode-2 crop box, and `state`. An optional pre-launch HTTP preview stream renders green (`primary_green`) / yellow (`non-bird`) / blue (`bird`) overlays on the launcher and **shuts off automatically on `LAUNCH_COMMITTED`**.
- **On-Board Logging Policy:** Perception writes a **lightweight JSONL telemetry log only** (timestamps, boxes, crop rung `S`, Kalman state, per-stage `ms`); **image pixels are never written to disk**.
- **`LOCKED_MEASURED` (`2`):** Normal closed-loop `Mode-2 b1` tracking (`score >= 0.50`, **class-agnostic association once locked** via Mahalanobis kinematic ray gate `<= 16.0` + `<= 2.5×` smoothed box-size continuity so temporary blur/looming class flips never drop lock); fuse `los_body_unit` and `inertial_los_rate_ned` with `sigma_los_rad`.
- **`LOCKED_COASTING` (`3`):** Entered after consecutive misses (`2` default); switches automatically to **`Mode-2 b3`** (`3` crops: nominal rung `S`, widened rung `idx+2`, and velocity-lead shifted rung `idx+1`) while propagating the ray via IMU $\Delta R$ + Kalman rate (**no grayscale NCC template correlation in v1**). Continue steering, weighted by growing `sigma_los_rad`.
- **`SATURATED_TERMINAL` (`4`):** Target spans **`> 55%–65%` (`60%` default) of horizontal (`1920`) or vertical (`1216`) FOV** or clips opposite borders. Perception **freezes vision innovations** so clipped box edges cannot inject false LOS-rate spikes — G&C must switch immediately to terminal inertial/IMU hold.
- **`LOST` (`5`):** Coasting exceeded max timeout (`~1.0–1.5 s`, default `1.25 s`) or target exited FOV; remains `LOST` in flight until `RESET` (no Run 9 reload); bearing values are invalid.

---

## 5. Verified vs. Projected `ahuti-jetson` Benchmarks, Held-Out Accuracies & Build Rules

| Component / Mode | Precision & Shape | Latency (p50) | Rate | Evidence Status |
| --- | --- | --- | --- | --- |
| Run 9 full AirTrack (`CamFlow + W32 + 3×W48`) | FP16, `1920×1216` pair + `3×2×512×512` | **`289.89 ms`** (`37.39 + 120.16 + 131.22 ms`) | **`3.45 Hz`** | **Verified** on Orin Nano Super (Dec 10, `airtrack-trt`, 1 slot) |
| Run 9 pad mode **without `CamFlow`** (`IMU 3×3 + W32 + 3×W48`) | FP16, `1920×1216` pair + `3×2×512×512` | **`~252.5 ms`** | **`~4.0 Hz`** | **Estimate** (subtracts verified `37.39 ms` CamFlow stage; pending `ahuti-jetson` Run 9 2-class build) |
| Run 7 full 2-pass (`gray-heatmap + gray-boxes-b3-small`) | FP16, `1×1×480×768` + `3×1×336×336` | **`82.66 ms`** (`40.15 + 41.32 + 0.91 ms` CUDA) | **`12.09 Hz`** | **Verified** on `ahuti-jetson` (Dec 11, 1 slot, `1,603 MiB` RAM) |
| **Mode-2 coasting (`b3`)** (`gray-boxes-b3-small` 3-crop only) | FP16, `3×1×336×336` (`26.75 MiB` plan, `63.87 MiB` act) | **`~41.8 ms`** (`41.32 ms` TRT + `~0.45 ms` CUDA) | **`~23.9 Hz`** | **Verified stage sum** from Dec 11 `ahuti-jetson` run |
| **Mode-2 normal (`b1`)** (`gray-boxes-b1-small` 1-crop dynamic scale) | FP16, `1×1×336×336` | **`~14–16 ms`** | **`30 Hz` camera-locked** (`~60 Hz` peak) | **Estimate** from 8-SM 99%-GR3D batch scaling (pending `trtexec` check on `ahuti-jetson`) |

### Verified ONNX Models & Held-Out `test`-Split Accuracy (`r_0e8a57ec`, Dec 12)
- **Run 9 ONNX (`experiments/run9-checkpoints/onnx/`):** [`run9-w32-pair-1920x1216.onnx`](../experiments/run9-checkpoints/onnx/run9-w32-pair-1920x1216.onnx) (`[1,2,1216,1920] → [1,2,152,240]`, ORT max abs diff `2.98e-7`) and [`run9-w48-three-pairs-512.onnx`](../experiments/run9-checkpoints/onnx/run9-w48-three-pairs-512.onnx) (`[3,2,512,512] → {objectness, offset, size, class_probs}`, ORT max abs diff `<= 1.81e-5`); verified in [`graph-verification.json`](../experiments/run9-checkpoints/onnx/graph-verification.json). *(2-class heads differ from the Dec 10 public AOT graphs in `airtrack-trt/`.)*
  - **Frozen `11,384`-pair `test` holdout (`score >= 0.40`, `IoU >= 0.50`):** `62.38%` AP50, `69.57%` recall, `81.44%` precision, `0.207` FP/frame, `87.31%` W32 Top-3 `@512` center coverage (`69.62%` `sky` vs. `55.51%` `busy` frame AP50; [`run9-test-eval.json`](../experiments/run9-checkpoints/test-eval/run9-test-eval.json)).
- **Mode-2 ONNX (`experiments/gray1-crop336-convnext-tiny-yolox-mode2/onnx/`):** [`gray-boxes-b1-small.onnx`](../experiments/gray1-crop336-convnext-tiny-yolox-mode2/onnx/gray-boxes-b1-small.onnx) (`[1,1,336,336] → [1,50,6]`) and [`gray-boxes-b3-small.onnx`](../experiments/gray1-crop336-convnext-tiny-yolox-mode2/onnx/gray-boxes-b3-small.onnx) (`[3,1,336,336] → [3,50,6]`, PyTorch parity `<= 4.35e-8`).
  - **Deterministic `4,096`-crop `test` suite (`score >= 0.50`):** `71.34%` overall AP50 (`78.94%` native `324×324`, `66.65%` looming, `79.70%` `sky`, `56.18%` `busy`), `69.65%` recall, `82.86%` precision, `4.98%` empty-crop FP rate, median center error `0.0591%` of `1920` H width / `0.0887%` of `1216` V height ([`mode2-test-eval.json`](../experiments/gray1-crop336-convnext-tiny-yolox-mode2/mode2-test-eval.json)).

**Mandatory `ahuti-jetson` Deployment Settings (JetPack 6.1 / TRT 10.3.0.30):**
- Always run **`slots = 1`** (2–3 in-flight slots add SM contention at `99%` GR3D, increasing latency `2×–3×` with zero FPS gain).
- Build `run9-w48-three-pairs-512.engine`, `gray-boxes-b1-small.engine`, and `gray-boxes-b3-small.engine` with **`--builderOptimizationLevel=0`** and `--tacticSources=+CUBLAS,+CUBLAS_LT,-CUDNN,-EDGE_MASK_CONVOLUTIONS,-JIT_CONVOLUTIONS` (automated in [`scripts/build_engines.sh`](apollo-detection/scripts/build_engines.sh) and [`scripts/deploy_to_jetson.sh`](apollo-detection/scripts/deploy_to_jetson.sh)) to avoid the JetPack 6.1 / TRT 10.3 `BCCPLEXWDT` hardware watchdog reset during tactic profiling.
