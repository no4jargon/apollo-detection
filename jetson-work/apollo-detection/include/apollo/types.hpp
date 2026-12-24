#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <vector>

namespace apollo {

constexpr int kFrameWidth = 1920;
constexpr int kFrameHeight = 1216;
constexpr int kW48CropSize = 512;
constexpr int kMode2ContentSize = 324;
constexpr int kMode2Pad = 6;
constexpr int kMode2InputSize = 336;
constexpr uint8_t kMode2PadValue = 114;

enum class State : uint8_t {
    IDLE = 0,
    PRE_LAUNCH_ACQUIRE = 1,
    LOCKED_MEASURED = 2,
    LOCKED_COASTING = 3,
    SATURATED_TERMINAL = 4,
    LOST = 5,
    PAD_HANDOFF_VERIFY = 6,
    LOCK_READY = 7,
};

inline const char* state_name(State s) {
    switch (s) {
        case State::IDLE: return "IDLE";
        case State::PRE_LAUNCH_ACQUIRE: return "PRE_LAUNCH_ACQUIRE";
        case State::PAD_HANDOFF_VERIFY: return "PAD_HANDOFF_VERIFY";
        case State::LOCK_READY: return "LOCK_READY";
        case State::LOCKED_MEASURED: return "LOCKED_MEASURED";
        case State::LOCKED_COASTING: return "LOCKED_COASTING";
        case State::SATURATED_TERMINAL: return "SATURATED_TERMINAL";
        case State::LOST: return "LOST";
    }
    return "UNKNOWN";
}

enum class CommandType : uint8_t {
    IDLE = 0,
    START_ACQUIRE = 1,
    LOCK = 2,
    UNLOCK = 3,
    LAUNCH_COMMITTED = 4,
    RESET = 5,
};

inline const char* command_name(CommandType c) {
    switch (c) {
        case CommandType::IDLE: return "IDLE";
        case CommandType::START_ACQUIRE: return "START_ACQUIRE";
        case CommandType::LOCK: return "LOCK";
        case CommandType::UNLOCK: return "UNLOCK";
        case CommandType::LAUNCH_COMMITTED: return "LAUNCH_COMMITTED";
        case CommandType::RESET: return "RESET";
    }
    return "UNKNOWN";
}

enum class PixelFormat : uint8_t {
    GRAY8 = 0,
    NV12_Y = 1,
};

enum class ObjectClass : uint8_t {
    BIRD = 0,
    NON_BIRD = 1,
};

inline const char* class_name(ObjectClass c) {
    return c == ObjectClass::BIRD ? "bird" : "non-bird";
}

struct GrayFrameView {
    const uint8_t* data = nullptr;
    int width = kFrameWidth;
    int height = kFrameHeight;
    int stride_bytes = kFrameWidth;
    uint64_t t_capture_ns = 0;
    uint64_t frame_id = 0;
    PixelFormat format = PixelFormat::GRAY8;
};

struct ImuSample {
    uint64_t t_ns = 0;
    // Unit quaternion (w, x, y, z) rotating body FRD vectors to NED.
    std::array<double, 4> q_ned_body{1.0, 0.0, 0.0, 0.0};
    // Body FRD angular rates [p, q, r] in rad/s.
    std::array<double, 3> omega_body_rad_s{0.0, 0.0, 0.0};
};

struct BoundingBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    float class_conf = 1.0f;
    ObjectClass cls = ObjectClass::NON_BIRD;
    int32_t track_id = -1;
    bool is_primary_green = false;

    float cx() const { return 0.5f * (x1 + x2); }
    float cy() const { return 0.5f * (y1 + y2); }
    float width() const { return x2 - x1; }
    float height() const { return y2 - y1; }
};

struct CropWindow {
    int left = 0;
    int top = 0;
    int side = kMode2ContentSize;
};

struct HudFrameMetadata {
    uint64_t t_capture_ns = 0;
    uint64_t frame_id = 0;
    State state = State::IDLE;
    bool lock_ready = false;
    int primary_green_index = -1;
    CropWindow active_crop{};
    std::vector<BoundingBox> boxes;
};

struct StageTimingsMs {
    float preprocess_warp_ms = 0.0f;
    float w32_ms = 0.0f;
    float w48_ms = 0.0f;
    float mode2_ms = 0.0f;
    float tracker_ms = 0.0f;
    float total_ms = 0.0f;
};

struct TelemetryPacket {
    uint64_t t_capture_ns = 0;
    uint64_t frame_id = 0;
    State state = State::IDLE;
    bool lock_ready = false;
    bool run9_resident = false;
    std::array<float, 3> los_body_unit{0.0f, 0.0f, 0.0f};
    float azimuth_rad = 0.0f;
    float elevation_rad = 0.0f;
    std::array<float, 3> inertial_los_rate_ned{0.0f, 0.0f, 0.0f};
    std::array<float, 2> apparent_fov_frac{0.0f, 0.0f};
    float looming_rate_inv_s = 0.0f;
    std::array<float, 2> sigma_los_rad{0.0f, 0.0f};
    float confidence = 0.0f;
    uint16_t missed_frames = 0;
    CropWindow active_crop{};
    uint8_t mode2_batch_used = 0;
    StageTimingsMs timings{};
    HudFrameMetadata hud{};
};

}  // namespace apollo
