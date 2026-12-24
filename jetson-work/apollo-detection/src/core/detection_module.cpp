#include "apollo/detection_module.hpp"

#include <chrono>
#include <cstring>
#include <stdexcept>

namespace apollo {
namespace {

constexpr Mat3 kIdentity3{1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0};

float elapsed_ms(
    std::chrono::steady_clock::time_point t0,
    std::chrono::steady_clock::time_point t1) {
    return std::chrono::duration<float, std::milli>(t1 - t0).count();
}

}  // namespace

DetectionModule::DetectionModule(
    RuntimeConfig cfg,
    std::unique_ptr<IInferenceBackend> backend)
    : cfg_(std::move(cfg)),
      backend_(std::move(backend)),
      camera_(cfg_.camera),
      imu_(2048),
      green_selector_(cfg_.green_selector),
      tracker_(camera_, cfg_.tracker),
      logger_(cfg_.telemetry_log_path, cfg_.enable_telemetry_log) {
    cfg_.validate();
    if (!backend_) {
        throw std::invalid_argument("DetectionModule requires a non-null IInferenceBackend");
    }
    prev_gray_.resize(static_cast<size_t>(cfg_.camera.width) * cfg_.camera.height);
}

void DetectionModule::set_telemetry_callback(TelemetryCallback cb) {
    std::lock_guard<std::mutex> lock(mutex_);
    telemetry_cb_ = std::move(cb);
}

void DetectionModule::set_preview_toggle_callback(PreviewToggleCallback cb) {
    std::lock_guard<std::mutex> lock(mutex_);
    preview_toggle_cb_ = std::move(cb);
}

State DetectionModule::state() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return state_;
}

bool DetectionModule::run9_loaded() const {
    return backend_->run9_loaded();
}

bool DetectionModule::preview_active() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return preview_active_;
}

void DetectionModule::push_imu(const ImuSample& sample) {
    imu_.push(sample);
}

void DetectionModule::transition_to(State next, const char* /*reason*/) {
    state_ = next;
}

void DetectionModule::fallback_to_acquire(const char* reason) {
    tracker_.reset();
    green_selector_.reset();
    lock_ready_ = false;
    has_latest_green_ = false;
    has_prev_ = false;
    has_prev_imu_ = false;
    pad_frames_seen_ = 0;
    pad_frames_hit_ = 0;
    consecutive_misses_ = 0;
    if (backend_->run9_loaded()) {
        transition_to(State::PRE_LAUNCH_ACQUIRE, reason);
    } else {
        transition_to(State::LOST, reason);
    }
}

void DetectionModule::copy_prev_frame(const GrayFrameView& frame) {
    const int w = frame.width;
    const int h = frame.height;
    if (frame.stride_bytes == w) {
        std::memcpy(prev_gray_.data(), frame.data, static_cast<size_t>(w) * h);
    } else {
        for (int r = 0; r < h; ++r) {
            std::memcpy(
                prev_gray_.data() + static_cast<size_t>(r) * w,
                frame.data + static_cast<size_t>(r) * frame.stride_bytes,
                static_cast<size_t>(w));
        }
    }
    prev_t_ns_ = frame.t_capture_ns;
    prev_frame_id_ = frame.frame_id;
    has_prev_ = true;
}

void DetectionModule::handle_command(CommandType cmd) {
    PreviewToggleCallback toggle_cb;
    bool notify_preview = false;
    bool preview_target = false;

    {
        std::lock_guard<std::mutex> lock(mutex_);
        switch (cmd) {
            case CommandType::IDLE:
                break;

            case CommandType::START_ACQUIRE:
                if (state_ == State::IDLE || state_ == State::LOST) {
                    if (backend_->run9_loaded()) {
                        tracker_.reset();
                        green_selector_.reset();
                        lock_ready_ = false;
                        has_latest_green_ = false;
                        has_prev_ = false;
                        pad_frames_seen_ = 0;
                        pad_frames_hit_ = 0;
                        consecutive_misses_ = 0;
                        transition_to(State::PRE_LAUNCH_ACQUIRE, "START_ACQUIRE");
                        if (cfg_.enable_prelaunch_preview && !preview_active_) {
                            preview_active_ = true;
                            notify_preview = true;
                            preview_target = true;
                            toggle_cb = preview_toggle_cb_;
                        }
                    }
                }
                break;

            case CommandType::LOCK:
                if (state_ == State::PRE_LAUNCH_ACQUIRE && has_latest_green_) {
                    Mat3 r_ned_body = kIdentity3;
                    ImuSample imu_now{};
                    const uint64_t query_t = static_cast<uint64_t>(
                        static_cast<int64_t>(prev_t_ns_) + cfg_.camera.cam_imu_offset_ns);
                    if (imu_.query(query_t, imu_now)) {
                        r_ned_body = CameraModel::quat_to_mat3(imu_now.q_ned_body);
                    }
                    tracker_.initialize(latest_green_, prev_t_ns_, r_ned_body);
                    lock_ready_ = false;
                    pad_frames_seen_ = 0;
                    pad_frames_hit_ = 0;
                    consecutive_misses_ = 0;
                    transition_to(State::PAD_HANDOFF_VERIFY, "OPERATOR_LOCK");
                }
                break;

            case CommandType::UNLOCK:
                if (state_ == State::PAD_HANDOFF_VERIFY || state_ == State::LOCK_READY) {
                    fallback_to_acquire("OPERATOR_UNLOCK");
                }
                break;

            case CommandType::LAUNCH_COMMITTED:
                if (state_ == State::LOCK_READY ||
                    (state_ == State::PAD_HANDOFF_VERIFY && lock_ready_)) {
                    backend_->release_run9();
                    consecutive_misses_ = 0;
                    transition_to(State::LOCKED_MEASURED, "LAUNCH_COMMITTED");
                    if (preview_active_) {
                        preview_active_ = false;
                        notify_preview = true;
                        preview_target = false;
                        toggle_cb = preview_toggle_cb_;
                    }
                }
                break;

            case CommandType::RESET:
                tracker_.reset();
                green_selector_.reset();
                lock_ready_ = false;
                has_latest_green_ = false;
                has_prev_ = false;
                has_prev_imu_ = false;
                pad_frames_seen_ = 0;
                pad_frames_hit_ = 0;
                consecutive_misses_ = 0;
                transition_to(State::IDLE, "RESET");
                if (preview_active_) {
                    preview_active_ = false;
                    notify_preview = true;
                    preview_target = false;
                    toggle_cb = preview_toggle_cb_;
                }
                break;
        }
    }

    if (notify_preview && toggle_cb) {
        toggle_cb(preview_target);
    }
}

TelemetryPacket DetectionModule::process_frame(const GrayFrameView& frame) {
    const auto t_start = std::chrono::steady_clock::now();
    if (!frame.data || frame.width != cfg_.camera.width || frame.height != cfg_.camera.height) {
        throw std::invalid_argument("DetectionModule received invalid or wrongly sized GrayFrameView");
    }

    TelemetryPacket pkt{};
    pkt.t_capture_ns = frame.t_capture_ns;
    pkt.frame_id = frame.frame_id;
    pkt.hud.t_capture_ns = frame.t_capture_ns;
    pkt.hud.frame_id = frame.frame_id;

    TelemetryCallback cb_copy;

    {
        std::lock_guard<std::mutex> lock(mutex_);

        const int64_t t_imu_signed =
            static_cast<int64_t>(frame.t_capture_ns) + cfg_.camera.cam_imu_offset_ns;
        const uint64_t t_imu = t_imu_signed > 0 ? static_cast<uint64_t>(t_imu_signed) : 0ULL;

        ImuSample curr_imu{};
        const bool have_curr_imu = imu_.query(t_imu, curr_imu);
        const Mat3 r_ned_body = have_curr_imu
            ? CameraModel::quat_to_mat3(curr_imu.q_ned_body)
            : kIdentity3;
        const Vec3 omega_body = have_curr_imu ? curr_imu.omega_body_rad_s : Vec3{0.0, 0.0, 0.0};

        if (state_ == State::PRE_LAUNCH_ACQUIRE) {
            if (!has_prev_) {
                copy_prev_frame(frame);
                prev_imu_ = curr_imu;
                has_prev_imu_ = have_curr_imu;
            } else if (!have_curr_imu && !cfg_.dev_identity_warp_fallback) {
                copy_prev_frame(frame);
                prev_imu_ = curr_imu;
                has_prev_imu_ = false;
            } else {
                Mat3 h_prev_from_curr = kIdentity3;
                if (have_curr_imu && has_prev_imu_) {
                    const Mat3 dR = camera_.compute_delta_r_cam_prev_from_curr(
                        prev_imu_.q_ned_body, curr_imu.q_ned_body);
                    h_prev_from_curr = camera_.compute_homography_prev_from_curr(dR);
                }
                GrayFrameView prev_view{
                    prev_gray_.data(),
                    cfg_.camera.width,
                    cfg_.camera.height,
                    cfg_.camera.width,
                    prev_t_ns_,
                    prev_frame_id_,
                    PixelFormat::GRAY8
                };
                std::vector<BoundingBox> boxes;
                BackendTiming bt{};
                if (backend_->run9_pair(
                        prev_view,
                        frame,
                        h_prev_from_curr,
                        cfg_.thresholds.run9_score_threshold,
                        cfg_.thresholds.run9_nms_iou,
                        boxes,
                        bt)) {
                    const int green_idx = green_selector_.update(boxes, h_prev_from_curr);
                    pkt.hud.primary_green_index = green_idx;
                    if (green_idx >= 0) {
                        latest_green_ = boxes[green_idx];
                        has_latest_green_ = true;
                        pkt.confidence = latest_green_.score;
                        const Vec3 ray_body = camera_.cam_to_body(
                            camera_.pixel_to_cam_unit(latest_green_.cx(), latest_green_.cy()));
                        pkt.los_body_unit = {
                            static_cast<float>(ray_body[0]),
                            static_cast<float>(ray_body[1]),
                            static_cast<float>(ray_body[2])
                        };
                        CameraModel::body_unit_to_az_el(ray_body, pkt.azimuth_rad, pkt.elevation_rad);
                        pkt.apparent_fov_frac = {
                            latest_green_.width() / static_cast<float>(cfg_.camera.width),
                            latest_green_.height() / static_cast<float>(cfg_.camera.height)
                        };
                    } else {
                        has_latest_green_ = false;
                    }
                    pkt.hud.boxes = std::move(boxes);
                    pkt.timings.preprocess_warp_ms = bt.preprocess_warp_ms;
                    pkt.timings.w32_ms = bt.w32_ms;
                    pkt.timings.w48_ms = bt.w48_ms;
                }
                copy_prev_frame(frame);
                prev_imu_ = curr_imu;
                has_prev_imu_ = have_curr_imu;
            }
        } else if (state_ == State::PAD_HANDOFF_VERIFY ||
                   state_ == State::LOCK_READY ||
                   state_ == State::LOCKED_MEASURED ||
                   state_ == State::LOCKED_COASTING) {
            const auto t_trk0 = std::chrono::steady_clock::now();
            double u_pred = 0.0, v_pred = 0.0, sigma_px = 16.0;
            bool in_fov = false;
            tracker_.predict(frame.t_capture_ns, r_ned_body, u_pred, v_pred, sigma_px, in_fov);

            std::vector<BoundingBox> candidates;
            BackendTiming bt{};
            bool ran_infer = false;

            if (state_ == State::LOCKED_COASTING) {
                const auto crops = tracker_.select_b3_crops(u_pred, v_pred, sigma_px);
                pkt.active_crop = crops[0];
                pkt.mode2_batch_used = 3;
                ran_infer = backend_->mode2_b3(
                    frame,
                    crops,
                    cfg_.thresholds.mode2_score_threshold,
                    cfg_.thresholds.mode2_nms_iou,
                    candidates,
                    bt);
            } else {
                const CropWindow crop = tracker_.select_b1_crop(u_pred, v_pred, sigma_px);
                pkt.active_crop = crop;
                pkt.mode2_batch_used = 1;
                ran_infer = backend_->mode2_b1(
                    frame,
                    crop,
                    cfg_.thresholds.mode2_score_threshold,
                    cfg_.thresholds.mode2_nms_iou,
                    candidates,
                    bt);
            }

            if (ran_infer) {
                const TrackerStepResult step =
                    tracker_.update(candidates, frame.t_capture_ns, r_ned_body, omega_body);
                pkt.los_body_unit = step.los_body_unit;
                pkt.azimuth_rad = step.azimuth_rad;
                pkt.elevation_rad = step.elevation_rad;
                pkt.inertial_los_rate_ned = step.inertial_los_rate_ned;
                pkt.apparent_fov_frac = step.apparent_fov_frac;
                pkt.looming_rate_inv_s = step.looming_rate_inv_s;
                pkt.sigma_los_rad = step.sigma_los_rad;
                pkt.confidence = step.confidence;
                pkt.hud.active_crop = pkt.active_crop;

                if (step.matched) {
                    pkt.hud.boxes.push_back(step.matched_box);
                    pkt.hud.primary_green_index = 0;
                    consecutive_misses_ = 0;
                } else {
                    ++consecutive_misses_;
                }

                if (state_ == State::PAD_HANDOFF_VERIFY) {
                    ++pad_frames_seen_;
                    if (step.matched) {
                        ++pad_frames_hit_;
                    }
                    if (pad_frames_seen_ >= cfg_.tracker.pad_verify_frames) {
                        if (pad_frames_hit_ >= cfg_.tracker.pad_verify_min_hits) {
                            lock_ready_ = true;
                            transition_to(State::LOCK_READY, "PAD_VERIFY_OK");
                        } else {
                            // Failed pad handoff verification -> auto-return to Run 9
                            fallback_to_acquire("PAD_VERIFY_FAILED");
                        }
                    }
                } else if (state_ == State::LOCK_READY) {
                    if (!step.matched && consecutive_misses_ >= cfg_.tracker.coast_trigger_misses) {
                        // Target lost while still on pad -> fallback to Run 9
                        fallback_to_acquire("PAD_LOST_TARGET");
                    }
                } else {
                    // In-flight transitions
                    if (step.saturated) {
                        transition_to(State::SATURATED_TERMINAL, "FOV_SATURATED");
                    } else if (step.matched) {
                        transition_to(State::LOCKED_MEASURED, "MATCHED");
                    } else if (state_ == State::LOCKED_MEASURED &&
                               consecutive_misses_ >= cfg_.tracker.coast_trigger_misses) {
                        coast_start_ns_ = frame.t_capture_ns;
                        transition_to(State::LOCKED_COASTING, "COAST_START");
                    } else if (state_ == State::LOCKED_COASTING) {
                        const double coast_elapsed_s =
                            (frame.t_capture_ns > coast_start_ns_)
                                ? static_cast<double>(frame.t_capture_ns - coast_start_ns_) * 1e-9
                                : 0.0;
                        if (coast_elapsed_s >= cfg_.tracker.lost_timeout_s || step.out_of_fov) {
                            transition_to(State::LOST, "COAST_TIMEOUT_OR_FOV_EXIT");
                        }
                    }
                }
            }
            pkt.timings.mode2_ms = bt.mode2_ms;
            pkt.timings.preprocess_warp_ms = bt.preprocess_warp_ms;
            pkt.timings.tracker_ms = elapsed_ms(t_trk0, std::chrono::steady_clock::now());
        } else if (state_ == State::SATURATED_TERMINAL) {
            // Vision frozen in SATURATED_TERMINAL; only update inertial propagation
            double u_tmp = 0.0, v_tmp = 0.0, s_tmp = 0.0;
            bool in_fov = false;
            tracker_.predict(frame.t_capture_ns, r_ned_body, u_tmp, v_tmp, s_tmp, in_fov);
            const TrackerStepResult frozen =
                tracker_.update({}, frame.t_capture_ns, r_ned_body, omega_body);
            pkt.los_body_unit = frozen.los_body_unit;
            pkt.azimuth_rad = frozen.azimuth_rad;
            pkt.elevation_rad = frozen.elevation_rad;
            pkt.inertial_los_rate_ned = frozen.inertial_los_rate_ned;
            pkt.apparent_fov_frac = frozen.apparent_fov_frac;
            pkt.looming_rate_inv_s = frozen.looming_rate_inv_s;
            pkt.sigma_los_rad = frozen.sigma_los_rad;
            pkt.confidence = frozen.confidence;
        }

        pkt.state = state_;
        pkt.lock_ready = lock_ready_;
        pkt.run9_resident = backend_->run9_loaded();
        pkt.missed_frames = consecutive_misses_;
        pkt.hud.state = state_;
        pkt.hud.lock_ready = lock_ready_;
        pkt.timings.total_ms = elapsed_ms(t_start, std::chrono::steady_clock::now());

        logger_.log_packet(pkt);
        cb_copy = telemetry_cb_;
    }

    if (cb_copy) {
        cb_copy(pkt);
    }
    return pkt;
}

}  // namespace apollo
