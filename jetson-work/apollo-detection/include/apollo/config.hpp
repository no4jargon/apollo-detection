#pragma once

#include <array>
#include <string>
#include <vector>

namespace apollo {

struct CameraIntrinsicsConfig {
    int width = 1920;
    int height = 1216;
    double fx = 1400.0;
    double fy = 1400.0;
    double cx = 960.0;
    double cy = 608.0;
    // OpenCV plumb-bob [k1, k2, p1, p2, k3]
    std::array<double, 5> dist_coeffs{0.0, 0.0, 0.0, 0.0, 0.0};
    // Row-major 3x3 rotation mapping camera optical (+X right, +Y down, +Z forward) to body FRD (+X fwd, +Y right, +Z down).
    std::array<double, 9> r_body_cam{
        0.0, 0.0, 1.0,
        1.0, 0.0, 0.0,
        0.0, 1.0, 0.0
    };
    int64_t cam_imu_offset_ns = 0;
};

struct ThresholdConfig {
    float run9_score_threshold = 0.40f;
    float run9_nms_iou = 0.50f;
    float mode2_score_threshold = 0.50f;
    float mode2_nms_iou = 0.65f;
};

struct GreenSelectorConfig {
    int min_consecutive_pairs = 2;
    float switch_hysteresis = 0.08f;
    float match_max_dist_px = 48.0f;
    int max_miss_pairs = 0;
};

struct TrackerConfig {
    std::vector<int> crop_ladder{324, 400, 480, 576, 704, 864, 1024, 1216};
    float crop_scale_factor = 3.5f;
    float crop_hysteresis_frac = 0.10f;

    int pad_verify_frames = 10;
    int pad_verify_min_hits = 7;

    int coast_trigger_misses = 2;
    float lost_timeout_s = 1.25f;

    float saturation_fov_frac = 0.60f;
    float looming_min_fov_frac = 0.04f;

    float gate_mahalanobis_sq = 16.0f;
    float max_size_ratio = 2.5f;

    double process_noise_ray_rad_s = 0.08;
    double process_noise_rate_rad_s2 = 0.6;
    double meas_noise_px = 4.0;
};

struct RuntimeConfig {
    CameraIntrinsicsConfig camera{};
    ThresholdConfig thresholds{};
    GreenSelectorConfig green_selector{};
    TrackerConfig tracker{};

    std::string engine_dir = "engines";
    std::string telemetry_log_path = "logs/apollo_telemetry.jsonl";
    bool enable_telemetry_log = true;
    bool dev_identity_warp_fallback = false;
    bool enable_prelaunch_preview = false;
    int prelaunch_preview_port = 8770;
    std::string gstreamer_pipeline;

    static RuntimeConfig from_json_file(const std::string& path);
    static RuntimeConfig from_json_string(const std::string& text);
    void validate() const;
};

}  // namespace apollo
