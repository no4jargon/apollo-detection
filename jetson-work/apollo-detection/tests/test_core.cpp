#include "apollo/camera_model.hpp"
#include "apollo/config.hpp"
#include "apollo/detection_module.hpp"
#include "apollo/green_selector.hpp"
#include "apollo/imu_buffer.hpp"
#include "apollo/ray_kalman.hpp"
#include "apollo/telemetry_logger.hpp"
#include "../src/backends/mock_backend.hpp"
#include "../src/service/udp_protocol.hpp"
#include "json.hpp"

#include <cassert>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <string>
#include <vector>

namespace fs = std::filesystem;

namespace {

constexpr double kPi = 3.14159265358979323846;

apollo::RuntimeConfig make_test_cfg(const std::string& log_path) {
    apollo::RuntimeConfig cfg{};
    cfg.enable_telemetry_log = !log_path.empty();
    cfg.telemetry_log_path = log_path;
    cfg.enable_prelaunch_preview = true;
    cfg.dev_identity_warp_fallback = false;
    cfg.validate();
    return cfg;
}

void test_camera_and_imu_homography() {
    apollo::CameraIntrinsicsConfig cam_cfg{};
    apollo::CameraModel cam(cam_cfg);

    // Yaw +20 deg in NED around +Z (down)
    const double a0 = 0.0;
    const double a1 = 20.0 * kPi / 180.0;
    const std::array<double, 4> q0{std::cos(a0 * 0.5), 0.0, 0.0, std::sin(a0 * 0.5)};
    const std::array<double, 4> q1{std::cos(a1 * 0.5), 0.0, 0.0, std::sin(a1 * 0.5)};

    apollo::ImuBuffer imu;
    imu.push({1'000'000ULL, q0, {0.0, 0.0, 0.0}});
    imu.push({2'000'000ULL, q1, {0.0, 0.0, 0.4}});
    apollo::ImuSample mid{};
    assert(imu.query(1'500'000ULL, mid));
    const double expected_w = std::cos((10.0 * kPi / 180.0) * 0.5);
    assert(std::abs(mid.q_ned_body[0] - expected_w) < 1e-6);
    assert(std::abs(mid.omega_body_rad_s[2] - 0.2) < 1e-9);

    // Project a static distant 3D point in NED at t0 and t1, check homography H_prev_from_curr
    const apollo::Vec3 p_ned{1000.0, 120.0, -80.0};
    const apollo::Mat3 r_ned_body_0 = apollo::CameraModel::quat_to_mat3(q0);
    const apollo::Mat3 r_ned_body_1 = apollo::CameraModel::quat_to_mat3(q1);
    const apollo::Vec3 p_cam_0 = cam.body_to_cam(
        apollo::CameraModel::mat3_vec(apollo::CameraModel::mat3_transpose(r_ned_body_0), p_ned));
    const apollo::Vec3 p_cam_1 = cam.body_to_cam(
        apollo::CameraModel::mat3_vec(apollo::CameraModel::mat3_transpose(r_ned_body_1), p_ned));

    double u0 = 0.0, v0 = 0.0, u1 = 0.0, v1 = 0.0;
    assert(cam.cam_ray_to_pixel(p_cam_0, u0, v0));
    assert(cam.cam_ray_to_pixel(p_cam_1, u1, v1));

    const apollo::Mat3 dR = cam.compute_delta_r_cam_prev_from_curr(q0, q1);
    const apollo::Mat3 H = cam.compute_homography_prev_from_curr(dR);
    double mapped_u0 = 0.0, mapped_v0 = 0.0;
    assert(apollo::CameraModel::apply_homography(H, u1, v1, mapped_u0, mapped_v0));
    assert(std::abs(mapped_u0 - u0) < 1e-4);
    assert(std::abs(mapped_v0 - v0) < 1e-4);
    std::printf("PASS: test_camera_and_imu_homography\n");
}

void test_green_selector_rules() {
    apollo::GreenSelectorConfig gcfg{};
    gcfg.min_consecutive_pairs = 2;
    gcfg.switch_hysteresis = 0.08f;
    apollo::GreenSelector sel(gcfg);

    const apollo::Mat3 id{1,0,0, 0,1,0, 0,0,1};
    // Frame 1: bird has 0.99, non-bird A has 0.85, non-bird B has 0.72 -> no green yet (streak=1)
    std::vector<apollo::BoundingBox> f1{
        {100, 100, 130, 130, 0.99f, 0.99f, apollo::ObjectClass::BIRD, -1, false},
        {500, 500, 524, 524, 0.85f, 0.95f, apollo::ObjectClass::NON_BIRD, -1, false},
        {900, 600, 924, 624, 0.72f, 0.92f, apollo::ObjectClass::NON_BIRD, -1, false},
    };
    assert(sel.update(f1, id) == -1);

    // Frame 2: camera panned so previous coords shift right by +20 px -> H_prev_from_curr translates x by -20
    const apollo::Mat3 pan{1,0,-20, 0,1,0, 0,0,1};
    std::vector<apollo::BoundingBox> f2{
        {120, 100, 150, 130, 0.99f, 0.99f, apollo::ObjectClass::BIRD, -1, false},
        {520, 500, 544, 524, 0.84f, 0.95f, apollo::ObjectClass::NON_BIRD, -1, false},
        {920, 600, 944, 624, 0.78f, 0.92f, apollo::ObjectClass::NON_BIRD, -1, false},
    };
    const int g2 = sel.update(f2, pan);
    assert(g2 == 1);
    assert(f2[1].is_primary_green);
    assert(!f2[0].is_primary_green);

    // Frame 3: B rises to 0.88 (+0.04 above A=0.84, below 0.08 hysteresis) -> A stays green
    std::vector<apollo::BoundingBox> f3{
        {520, 500, 544, 524, 0.84f, 0.95f, apollo::ObjectClass::NON_BIRD, -1, false},
        {920, 600, 944, 624, 0.88f, 0.92f, apollo::ObjectClass::NON_BIRD, -1, false},
    };
    const int g3 = sel.update(f3, id);
    assert(g3 == 0 && f3[0].is_primary_green);

    // Frame 4: B jumps to 0.95 (+0.11 >= 0.08 hysteresis) -> B becomes green
    std::vector<apollo::BoundingBox> f4{
        {520, 500, 544, 524, 0.84f, 0.95f, apollo::ObjectClass::NON_BIRD, -1, false},
        {920, 600, 944, 624, 0.95f, 0.96f, apollo::ObjectClass::NON_BIRD, -1, false},
    };
    const int g4 = sel.update(f4, id);
    assert(g4 == 1 && f4[1].is_primary_green);
    std::printf("PASS: test_green_selector_rules\n");
}

void test_state_machine_and_handoff_lifecycle() {
    const fs::path tmp_dir = fs::temp_directory_path() / "apollo_test_sm";
    fs::remove_all(tmp_dir);
    const fs::path log_path = tmp_dir / "telemetry.jsonl";
    auto cfg = make_test_cfg(log_path.string());

    auto mock_raw = std::make_unique<apollo::MockInferenceBackend>();
    auto* mock = mock_raw.get();

    bool mode2_should_hit = false;
    float box_span = 28.0f;

    mock->set_run9_fn([](const apollo::GrayFrameView&, const apollo::GrayFrameView&, const apollo::Mat3&) {
        return std::vector<apollo::BoundingBox>{
            {946.0f, 594.0f, 974.0f, 622.0f, 0.90f, 0.99f, apollo::ObjectClass::NON_BIRD, -1, false},
            {300.0f, 300.0f, 330.0f, 330.0f, 0.96f, 0.98f, apollo::ObjectClass::BIRD, -1, false},
        };
    });
    mock->set_mode2_b1_fn([&](const apollo::GrayFrameView&, const apollo::CropWindow&) {
        if (!mode2_should_hit) return std::vector<apollo::BoundingBox>{};
        return std::vector<apollo::BoundingBox>{
            {960.0f - box_span * 0.5f, 608.0f - box_span * 0.5f,
             960.0f + box_span * 0.5f, 608.0f + box_span * 0.5f,
             0.88f, 1.0f, apollo::ObjectClass::NON_BIRD, -1, false}
        };
    });
    mock->set_mode2_b3_fn([&](const apollo::GrayFrameView&, const std::array<apollo::CropWindow, 3>&) {
        if (!mode2_should_hit) return std::vector<apollo::BoundingBox>{};
        return std::vector<apollo::BoundingBox>{
            {960.0f - box_span * 0.5f, 608.0f - box_span * 0.5f,
             960.0f + box_span * 0.5f, 608.0f + box_span * 0.5f,
             0.84f, 1.0f, apollo::ObjectClass::NON_BIRD, -1, false}
        };
    });

    apollo::DetectionModule mod(cfg, std::move(mock_raw));
    bool preview_cb_state = false;
    mod.set_preview_toggle_callback([&](bool on) { preview_cb_state = on; });

    std::vector<uint8_t> img(1920 * 1216, 128);
    uint64_t t_ns = 1'000'000'000ULL;
    uint64_t fid = 0;
    auto step_frame = [&]() {
        mod.push_imu({t_ns, {1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}});
        apollo::GrayFrameView v{img.data(), 1920, 1216, 1920, t_ns, fid++, apollo::PixelFormat::GRAY8};
        t_ns += 33'333'333ULL;
        return mod.process_frame(v);
    };

    assert(mod.state() == apollo::State::IDLE);
    mod.handle_command(apollo::CommandType::START_ACQUIRE);
    assert(mod.state() == apollo::State::PRE_LAUNCH_ACQUIRE);
    assert(mod.preview_active() && preview_cb_state);

    // 3 frames: frame 0 stores prev, frame 1 has streak=1, frame 2 gets primary_green (index 1, after 0.96 bird at index 0)
    assert(step_frame().hud.primary_green_index == -1);
    assert(step_frame().hud.primary_green_index == -1);
    auto p_green = step_frame();
    assert(p_green.hud.primary_green_index == 1);
    assert(!p_green.hud.boxes[0].is_primary_green);
    assert(p_green.hud.boxes[1].cls == apollo::ObjectClass::NON_BIRD);
    assert(p_green.hud.boxes[1].is_primary_green);

    // Failed pad handoff verify -> auto-return to PRE_LAUNCH_ACQUIRE with Run 9 still resident
    mode2_should_hit = false;
    mod.handle_command(apollo::CommandType::LOCK);
    assert(mod.state() == apollo::State::PAD_HANDOFF_VERIFY);
    for (int i = 0; i < cfg.tracker.pad_verify_frames; ++i) {
        step_frame();
    }
    assert(mod.state() == apollo::State::PRE_LAUNCH_ACQUIRE);
    assert(mod.run9_loaded());

    // Re-acquire green & succeed pad handoff -> test UNLOCK back to Run 9
    assert(step_frame().hud.primary_green_index == -1);
    assert(step_frame().hud.primary_green_index == -1);
    assert(step_frame().hud.primary_green_index == 1);
    mode2_should_hit = true;
    mod.handle_command(apollo::CommandType::LOCK);
    assert(mod.state() == apollo::State::PAD_HANDOFF_VERIFY);
    for (int i = 0; i < cfg.tracker.pad_verify_frames; ++i) {
        step_frame();
    }
    assert(mod.state() == apollo::State::LOCK_READY);
    assert(mod.run9_loaded());
    mod.handle_command(apollo::CommandType::UNLOCK);
    assert(mod.state() == apollo::State::PRE_LAUNCH_ACQUIRE);
    assert(mod.run9_loaded());

    // Re-lock -> LOCK_READY -> LAUNCH_COMMITTED releases Run 9 and turns off preview
    assert(step_frame().hud.primary_green_index == -1);
    assert(step_frame().hud.primary_green_index == -1);
    assert(step_frame().hud.primary_green_index == 1);
    mod.handle_command(apollo::CommandType::LOCK);
    for (int i = 0; i < cfg.tracker.pad_verify_frames; ++i) {
        step_frame();
    }
    assert(mod.state() == apollo::State::LOCK_READY);
    mod.handle_command(apollo::CommandType::LAUNCH_COMMITTED);
    assert(mod.state() == apollo::State::LOCKED_MEASURED);
    assert(!mod.run9_loaded());
    assert(mock->release_count() == 1);
    assert(!mod.preview_active() && !preview_cb_state);

    // Hit in LOCKED_MEASURED uses b1
    auto pm = step_frame();
    assert(pm.state == apollo::State::LOCKED_MEASURED && pm.mode2_batch_used == 1);

    // Misses trigger LOCKED_COASTING which invokes mode2_b3
    mode2_should_hit = false;
    for (int i = 0; i < cfg.tracker.coast_trigger_misses; ++i) {
        step_frame();
    }
    assert(mod.state() == apollo::State::LOCKED_COASTING);
    auto pc = step_frame();
    assert(pc.mode2_batch_used == 3);
    assert(mock->history().back().kind == apollo::MockInferenceRecord::Kind::MODE2_B3);

    // Recover via b3 -> returns to LOCKED_MEASURED
    mode2_should_hit = true;
    auto pr = step_frame();
    assert(pr.state == apollo::State::LOCKED_MEASURED);

    // Progressive realistic looming up to >60% FOV enters SATURATED_TERMINAL and freezes vision updates
    for (float s : {45.0f, 70.0f, 105.0f, 160.0f, 240.0f, 360.0f, 540.0f, 800.0f, 1200.0f}) {
        box_span = s;
        step_frame();
    }
    assert(mod.state() == apollo::State::SATURATED_TERMINAL);
    const auto frozen_los = step_frame().los_body_unit;
    auto ps2 = step_frame();
    assert(ps2.state == apollo::State::SATURATED_TERMINAL);
    assert(std::abs(ps2.los_body_unit[0] - frozen_los[0]) < 1e-4f);

    // Separate flight coasting timeout -> LOST
    mod.handle_command(apollo::CommandType::RESET);
    mock->reload_run9_for_test();
    box_span = 28.0f;
    mod.handle_command(apollo::CommandType::START_ACQUIRE);
    step_frame(); step_frame(); step_frame();
    mod.handle_command(apollo::CommandType::LOCK);
    for (int i = 0; i < cfg.tracker.pad_verify_frames; ++i) step_frame();
    mod.handle_command(apollo::CommandType::LAUNCH_COMMITTED);
    mode2_should_hit = false;
    for (int i = 0; i < 60; ++i) {
        step_frame();
        if (mod.state() == apollo::State::LOST) break;
    }
    assert(mod.state() == apollo::State::LOST);
    assert(!mod.run9_loaded());

    // Verify TelemetryLogger wrote valid JSONL and zero image files
    int json_lines = 0;
    std::ifstream in(log_path);
    std::string line;
    while (std::getline(in, line)) {
        if (line.empty()) continue;
        auto j = nlohmann::json::parse(line);
        assert(j.contains("t_capture_ns") && j.contains("state"));
        ++json_lines;
    }
    assert(json_lines > 20);
    for (const auto& entry : fs::directory_iterator(tmp_dir)) {
        const auto ext = entry.path().extension().string();
        assert(ext != ".png" && ext != ".jpg" && ext != ".bmp");
    }
    fs::remove_all(tmp_dir);
    std::printf("PASS: test_state_machine_and_handoff_lifecycle\n");
}

void test_tracker_class_agnostic_gate_and_ladder() {
    apollo::CameraIntrinsicsConfig cam_cfg{};
    apollo::TrackerConfig tcfg{};
    apollo::CameraModel cam(cam_cfg);
    apollo::RayKalmanTracker trk(cam, tcfg);

    const apollo::Mat3 id{1,0,0, 0,1,0, 0,0,1};
    const apollo::Vec3 zero_w{0.0, 0.0, 0.0};
    trk.initialize({945, 593, 975, 623, 0.90f, 0.99f, apollo::ObjectClass::NON_BIRD, -1, false}, 1'000'000ULL, id);

    // Supply a class-flipped BIRD box right inside the gate + high-score NON_BIRD clutter far away
    std::vector<apollo::BoundingBox> cands{
        {1180, 780, 1210, 810, 0.99f, 0.99f, apollo::ObjectClass::NON_BIRD, -1, false},
        {947, 595, 977, 625, 0.72f, 0.85f, apollo::ObjectClass::BIRD, -1, false},
    };
    auto res = trk.update(cands, 34'333'333ULL, id, zero_w);
    assert(res.matched);
    assert(res.matched_box.cls == apollo::ObjectClass::BIRD);
    assert(std::abs(res.matched_box.cx() - 962.0f) < 1e-3f);

    // Loom target across several steps and verify crop ladder grows cleanly across rungs
    uint64_t t = 67'666'666ULL;
    for (float s : {50.0f, 80.0f, 125.0f, 185.0f, 280.0f, 340.0f}) {
        std::vector<apollo::BoundingBox> loom{
            {960.0f - s * 0.5f, 608.0f - s * 0.5f,
             960.0f + s * 0.5f, 608.0f + s * 0.5f,
             0.88f, 1.0f, apollo::ObjectClass::NON_BIRD, -1, false}
        };
        res = trk.update(loom, t, id, zero_w);
        assert(res.matched);
        t += 33'333'333ULL;
    }
    assert(trk.current_ladder_side() >= 864);

    // Verify b3 crops expand and shift cleanly
    double u_p = 0, v_p = 0, sp = 0;
    bool in_fov = false;
    trk.predict(t, id, u_p, v_p, sp, in_fov);
    auto b3 = trk.select_b3_crops(u_p, v_p, sp);
    assert(b3[1].side >= b3[0].side);
    assert(b3[0].left >= 0 && b3[0].top >= 0);
    std::printf("PASS: test_tracker_class_agnostic_gate_and_ladder\n");
}

void test_udp_binary_roundtrip() {
    apollo::ImuSample s{123456789ULL, {0.9, 0.1, -0.2, 0.3}, {0.01, -0.02, 0.03}};
    auto raw_imu = apollo::encode_imu_udp_packet(s);
    apollo::ImuSample s_out{};
    assert(apollo::decode_imu_udp_packet(raw_imu.data(), raw_imu.size(), s_out));
    assert(s_out.t_ns == s.t_ns && std::abs(s_out.q_ned_body[2] - s.q_ned_body[2]) < 1e-12);

    auto raw_cmd = apollo::encode_command_udp_packet(apollo::CommandType::LAUNCH_COMMITTED);
    apollo::CommandType cmd_out = apollo::CommandType::IDLE;
    assert(apollo::decode_command_udp_packet(raw_cmd.data(), raw_cmd.size(), cmd_out));
    assert(cmd_out == apollo::CommandType::LAUNCH_COMMITTED);

    apollo::TelemetryPacket tp{};
    tp.t_capture_ns = 999ULL;
    tp.state = apollo::State::LOCKED_MEASURED;
    tp.lock_ready = true;
    tp.azimuth_rad = 0.123f;
    tp.confidence = 0.89f;
    auto raw_tp = apollo::encode_telemetry_binary(tp);
    apollo::TelemetryPacket tp_out{};
    assert(apollo::decode_telemetry_binary(raw_tp.data(), raw_tp.size(), tp_out));
    assert(tp_out.t_capture_ns == tp.t_capture_ns && tp_out.state == tp.state && tp_out.lock_ready);
    assert(std::abs(tp_out.azimuth_rad - 0.123f) < 1e-6f);
    std::printf("PASS: test_udp_binary_roundtrip\n");
}

}  // namespace

int main() {
    test_camera_and_imu_homography();
    test_green_selector_rules();
    test_state_machine_and_handoff_lifecycle();
    test_tracker_class_agnostic_gate_and_ladder();
    test_udp_binary_roundtrip();
    std::printf("ALL APOLLO CORE TESTS PASSED\n");
    return 0;
}
