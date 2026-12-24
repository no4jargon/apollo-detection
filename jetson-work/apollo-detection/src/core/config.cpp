#include "apollo/config.hpp"

#include "json.hpp"

#include <algorithm>
#include <fstream>
#include <sstream>
#include <stdexcept>

namespace apollo {
namespace {

RuntimeConfig parse_json(const nlohmann::json& j) {
    RuntimeConfig cfg{};
    if (j.contains("camera")) {
        const auto& c = j.at("camera");
        if (c.contains("width")) cfg.camera.width = c.at("width").get<int>();
        if (c.contains("height")) cfg.camera.height = c.at("height").get<int>();
        if (c.contains("fx")) cfg.camera.fx = c.at("fx").get<double>();
        if (c.contains("fy")) cfg.camera.fy = c.at("fy").get<double>();
        if (c.contains("cx")) cfg.camera.cx = c.at("cx").get<double>();
        if (c.contains("cy")) cfg.camera.cy = c.at("cy").get<double>();
        if (c.contains("dist_coeffs")) {
            cfg.camera.dist_coeffs = c.at("dist_coeffs").get<std::array<double, 5>>();
        }
        if (c.contains("r_body_cam")) {
            cfg.camera.r_body_cam = c.at("r_body_cam").get<std::array<double, 9>>();
        }
        if (c.contains("cam_imu_offset_ns")) {
            cfg.camera.cam_imu_offset_ns = c.at("cam_imu_offset_ns").get<int64_t>();
        }
    }
    if (j.contains("thresholds")) {
        const auto& t = j.at("thresholds");
        if (t.contains("run9_score_threshold")) cfg.thresholds.run9_score_threshold = t.at("run9_score_threshold").get<float>();
        if (t.contains("run9_nms_iou")) cfg.thresholds.run9_nms_iou = t.at("run9_nms_iou").get<float>();
        if (t.contains("mode2_score_threshold")) cfg.thresholds.mode2_score_threshold = t.at("mode2_score_threshold").get<float>();
        if (t.contains("mode2_nms_iou")) cfg.thresholds.mode2_nms_iou = t.at("mode2_nms_iou").get<float>();
    }
    if (j.contains("green_selector")) {
        const auto& g = j.at("green_selector");
        if (g.contains("min_consecutive_pairs")) cfg.green_selector.min_consecutive_pairs = g.at("min_consecutive_pairs").get<int>();
        if (g.contains("switch_hysteresis")) cfg.green_selector.switch_hysteresis = g.at("switch_hysteresis").get<float>();
        if (g.contains("match_max_dist_px")) cfg.green_selector.match_max_dist_px = g.at("match_max_dist_px").get<float>();
        if (g.contains("max_miss_pairs")) cfg.green_selector.max_miss_pairs = g.at("max_miss_pairs").get<int>();
    }
    if (j.contains("tracker")) {
        const auto& k = j.at("tracker");
        if (k.contains("crop_ladder")) cfg.tracker.crop_ladder = k.at("crop_ladder").get<std::vector<int>>();
        if (k.contains("crop_scale_factor")) cfg.tracker.crop_scale_factor = k.at("crop_scale_factor").get<float>();
        if (k.contains("crop_hysteresis_frac")) cfg.tracker.crop_hysteresis_frac = k.at("crop_hysteresis_frac").get<float>();
        if (k.contains("pad_verify_frames")) cfg.tracker.pad_verify_frames = k.at("pad_verify_frames").get<int>();
        if (k.contains("pad_verify_min_hits")) cfg.tracker.pad_verify_min_hits = k.at("pad_verify_min_hits").get<int>();
        if (k.contains("coast_trigger_misses")) cfg.tracker.coast_trigger_misses = k.at("coast_trigger_misses").get<int>();
        if (k.contains("lost_timeout_s")) cfg.tracker.lost_timeout_s = k.at("lost_timeout_s").get<float>();
        if (k.contains("saturation_fov_frac")) cfg.tracker.saturation_fov_frac = k.at("saturation_fov_frac").get<float>();
        if (k.contains("looming_min_fov_frac")) cfg.tracker.looming_min_fov_frac = k.at("looming_min_fov_frac").get<float>();
        if (k.contains("gate_mahalanobis_sq")) cfg.tracker.gate_mahalanobis_sq = k.at("gate_mahalanobis_sq").get<float>();
        if (k.contains("max_size_ratio")) cfg.tracker.max_size_ratio = k.at("max_size_ratio").get<float>();
        if (k.contains("process_noise_ray_rad_s")) cfg.tracker.process_noise_ray_rad_s = k.at("process_noise_ray_rad_s").get<double>();
        if (k.contains("process_noise_rate_rad_s2")) cfg.tracker.process_noise_rate_rad_s2 = k.at("process_noise_rate_rad_s2").get<double>();
        if (k.contains("meas_noise_px")) cfg.tracker.meas_noise_px = k.at("meas_noise_px").get<double>();
    }
    if (j.contains("engine_dir")) cfg.engine_dir = j.at("engine_dir").get<std::string>();
    if (j.contains("telemetry_log_path")) cfg.telemetry_log_path = j.at("telemetry_log_path").get<std::string>();
    if (j.contains("enable_telemetry_log")) cfg.enable_telemetry_log = j.at("enable_telemetry_log").get<bool>();
    if (j.contains("dev_identity_warp_fallback")) cfg.dev_identity_warp_fallback = j.at("dev_identity_warp_fallback").get<bool>();
    if (j.contains("enable_prelaunch_preview")) cfg.enable_prelaunch_preview = j.at("enable_prelaunch_preview").get<bool>();
    if (j.contains("prelaunch_preview_port")) cfg.prelaunch_preview_port = j.at("prelaunch_preview_port").get<int>();
    if (j.contains("gstreamer_pipeline")) cfg.gstreamer_pipeline = j.at("gstreamer_pipeline").get<std::string>();

    cfg.validate();
    return cfg;
}

}  // namespace

RuntimeConfig RuntimeConfig::from_json_file(const std::string& path) {
    std::ifstream f(path);
    if (!f) {
        throw std::runtime_error("Cannot open config file: " + path);
    }
    std::ostringstream ss;
    ss << f.rdbuf();
    return from_json_string(ss.str());
}

RuntimeConfig RuntimeConfig::from_json_string(const std::string& text) {
    return parse_json(nlohmann::json::parse(text));
}

void RuntimeConfig::validate() const {
    if (camera.width != 1920 || camera.height != 1216) {
        throw std::invalid_argument("Apollo locked ingest requires native 1920x1216 frames");
    }
    if (camera.fx <= 0.0 || camera.fy <= 0.0) {
        throw std::invalid_argument("Camera focal lengths fx/fy must be positive");
    }
    if (thresholds.run9_score_threshold <= 0.0f || thresholds.run9_score_threshold > 1.0f ||
        thresholds.mode2_score_threshold <= 0.0f || thresholds.mode2_score_threshold > 1.0f) {
        throw std::invalid_argument("Score thresholds must be in (0, 1]");
    }
    if (green_selector.min_consecutive_pairs < 1) {
        throw std::invalid_argument("min_consecutive_pairs must be >= 1");
    }
    if (tracker.crop_ladder.empty() || !std::is_sorted(tracker.crop_ladder.begin(), tracker.crop_ladder.end())) {
        throw std::invalid_argument("crop_ladder must be non-empty and sorted ascending");
    }
    if (tracker.crop_ladder.front() < 324 || tracker.crop_ladder.back() > 1216) {
        throw std::invalid_argument("crop_ladder rungs must stay within [324, 1216]");
    }
    if (tracker.pad_verify_frames < 1 || tracker.pad_verify_min_hits < 1 ||
        tracker.pad_verify_min_hits > tracker.pad_verify_frames) {
        throw std::invalid_argument("Invalid pad verification counts");
    }
    if (tracker.lost_timeout_s <= 0.0f) {
        throw std::invalid_argument("lost_timeout_s must be positive");
    }
}

}  // namespace apollo
