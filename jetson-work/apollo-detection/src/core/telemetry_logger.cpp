#include "apollo/telemetry_logger.hpp"

#include "json.hpp"

#include <filesystem>

namespace apollo {

TelemetryLogger::TelemetryLogger(const std::string& path, bool enabled)
    : enabled_(enabled), path_(path) {
    if (!enabled_ || path_.empty()) {
        return;
    }
    const std::filesystem::path p(path_);
    if (p.has_parent_path()) {
        std::filesystem::create_directories(p.parent_path());
    }
    stream_.open(path_, std::ios::out | std::ios::app);
}

TelemetryLogger::~TelemetryLogger() {
    flush();
}

bool TelemetryLogger::is_open() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return stream_.is_open();
}

void TelemetryLogger::flush() {
    std::lock_guard<std::mutex> lock(mutex_);
    if (stream_.is_open()) {
        stream_.flush();
    }
}

void TelemetryLogger::log_packet(const TelemetryPacket& pkt) {
    if (!enabled_) {
        return;
    }
    std::lock_guard<std::mutex> lock(mutex_);
    if (!stream_.is_open()) {
        return;
    }

    nlohmann::json boxes = nlohmann::json::array();
    for (const auto& b : pkt.hud.boxes) {
        boxes.push_back({
            {"x1", b.x1},
            {"y1", b.y1},
            {"x2", b.x2},
            {"y2", b.y2},
            {"score", b.score},
            {"class_conf", b.class_conf},
            {"class", class_name(b.cls)},
            {"track_id", b.track_id},
            {"primary_green", b.is_primary_green},
        });
    }

    nlohmann::json row = {
        {"t_capture_ns", pkt.t_capture_ns},
        {"frame_id", pkt.frame_id},
        {"state", state_name(pkt.state)},
        {"lock_ready", pkt.lock_ready},
        {"run9_resident", pkt.run9_resident},
        {"los_body_unit", pkt.los_body_unit},
        {"azimuth_rad", pkt.azimuth_rad},
        {"elevation_rad", pkt.elevation_rad},
        {"inertial_los_rate_ned", pkt.inertial_los_rate_ned},
        {"apparent_fov_frac", pkt.apparent_fov_frac},
        {"looming_rate_inv_s", pkt.looming_rate_inv_s},
        {"sigma_los_rad", pkt.sigma_los_rad},
        {"confidence", pkt.confidence},
        {"missed_frames", pkt.missed_frames},
        {"crop", {{"left", pkt.active_crop.left}, {"top", pkt.active_crop.top}, {"side", pkt.active_crop.side}}},
        {"mode2_batch", pkt.mode2_batch_used},
        {"timings_ms", {
            {"preprocess_warp", pkt.timings.preprocess_warp_ms},
            {"w32", pkt.timings.w32_ms},
            {"w48", pkt.timings.w48_ms},
            {"mode2", pkt.timings.mode2_ms},
            {"tracker", pkt.timings.tracker_ms},
            {"total", pkt.timings.total_ms}
        }},
        {"boxes", boxes}
    };
    stream_ << row.dump() << '\n';
    stream_.flush();
}

}  // namespace apollo
