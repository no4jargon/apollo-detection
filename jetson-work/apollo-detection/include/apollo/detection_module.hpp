#pragma once

#include "apollo/camera_model.hpp"
#include "apollo/config.hpp"
#include "apollo/green_selector.hpp"
#include "apollo/imu_buffer.hpp"
#include "apollo/inference_backend.hpp"
#include "apollo/ray_kalman.hpp"
#include "apollo/telemetry_logger.hpp"
#include "apollo/types.hpp"

#include <functional>
#include <memory>
#include <mutex>
#include <vector>

namespace apollo {

using TelemetryCallback = std::function<void(const TelemetryPacket&)>;
using PreviewToggleCallback = std::function<void(bool enabled)>;

// Decoupled C++ core perception & visual target tracker.
// Plan 1 standalone service and Plan 2 ROS 2 Humble node both wrap this class.
class DetectionModule {
public:
    DetectionModule(
        RuntimeConfig cfg,
        std::unique_ptr<IInferenceBackend> backend);

    void push_imu(const ImuSample& sample);
    void handle_command(CommandType cmd);
    TelemetryPacket process_frame(const GrayFrameView& frame);

    void set_telemetry_callback(TelemetryCallback cb);
    void set_preview_toggle_callback(PreviewToggleCallback cb);

    State state() const;
    bool run9_loaded() const;
    bool preview_active() const;
    const RuntimeConfig& config() const { return cfg_; }

private:
    void copy_prev_frame(const GrayFrameView& frame);
    void transition_to(State next, const char* reason);
    void fallback_to_acquire(const char* reason);

    RuntimeConfig cfg_;
    std::unique_ptr<IInferenceBackend> backend_;
    CameraModel camera_;
    ImuBuffer imu_;
    GreenSelector green_selector_;
    RayKalmanTracker tracker_;
    TelemetryLogger logger_;

    mutable std::mutex mutex_;
    State state_ = State::IDLE;
    bool lock_ready_ = false;
    bool preview_active_ = false;

    // Previous grayscale frame retained for Run 9 pairing.
    std::vector<uint8_t> prev_gray_;
    bool has_prev_ = false;
    uint64_t prev_t_ns_ = 0;
    uint64_t prev_frame_id_ = 0;
    ImuSample prev_imu_{};
    bool has_prev_imu_ = false;

    // Latest Run 9 primary green candidate for explicit operator LOCK.
    BoundingBox latest_green_{};
    bool has_latest_green_ = false;

    // Pad verification & coasting counters.
    int pad_frames_seen_ = 0;
    int pad_frames_hit_ = 0;
    uint16_t consecutive_misses_ = 0;
    uint64_t coast_start_ns_ = 0;

    TelemetryCallback telemetry_cb_;
    PreviewToggleCallback preview_toggle_cb_;
};

}  // namespace apollo
