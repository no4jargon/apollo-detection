#include "apollo/detection_module.hpp"
#include "../backends/mock_backend.hpp"
#include "json.hpp"

#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

#include <algorithm>
#include <cmath>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

namespace fs = std::filesystem;

namespace {

apollo::CommandType parse_cmd(const std::string& name) {
    if (name == "START_ACQUIRE") return apollo::CommandType::START_ACQUIRE;
    if (name == "LOCK") return apollo::CommandType::LOCK;
    if (name == "UNLOCK") return apollo::CommandType::UNLOCK;
    if (name == "LAUNCH_COMMITTED") return apollo::CommandType::LAUNCH_COMMITTED;
    if (name == "RESET") return apollo::CommandType::RESET;
    return apollo::CommandType::IDLE;
}

std::unordered_map<int, std::vector<apollo::CommandType>> parse_command_schedule(const std::string& spec) {
    std::unordered_map<int, std::vector<apollo::CommandType>> sched;
    std::stringstream ss(spec);
    std::string item;
    while (std::getline(ss, item, ',')) {
        if (item.empty()) continue;
        const auto pos = item.find(':');
        if (pos == std::string::npos) continue;
        const int frame_idx = std::stoi(item.substr(0, pos));
        sched[frame_idx].push_back(parse_cmd(item.substr(pos + 1)));
    }
    return sched;
}

std::vector<apollo::ImuSample> load_imu_csv(const std::string& path) {
    std::vector<apollo::ImuSample> out;
    std::ifstream f(path);
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#' || line.rfind("t_ns", 0) == 0) continue;
        std::stringstream ss(line);
        std::string tok;
        std::vector<double> vals;
        while (std::getline(ss, tok, ',')) vals.push_back(std::stod(tok));
        if (vals.size() >= 8) {
            apollo::ImuSample s{};
            s.t_ns = static_cast<uint64_t>(vals[0]);
            s.q_ned_body = {vals[1], vals[2], vals[3], vals[4]};
            s.omega_body_rad_s = {vals[5], vals[6], vals[7]};
            out.push_back(s);
        }
    }
    return out;
}

}  // namespace

int main(int argc, char** argv) {
    std::string config_path = "configs/default_ahuti.json";
    std::string frames_dir;
    std::string imu_csv;
    std::string out_jsonl = "logs/replay_telemetry.jsonl";
    std::string cmd_spec = "0:START_ACQUIRE,3:LOCK,15:LAUNCH_COMMITTED";
    std::string mode = "mock";
    int synthetic_frames = 35;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc) config_path = argv[++i];
        else if (arg == "--frames-dir" && i + 1 < argc) frames_dir = argv[++i];
        else if (arg == "--imu-csv" && i + 1 < argc) imu_csv = argv[++i];
        else if (arg == "--out-jsonl" && i + 1 < argc) out_jsonl = argv[++i];
        else if (arg == "--commands" && i + 1 < argc) cmd_spec = argv[++i];
        else if (arg == "--mode" && i + 1 < argc) mode = argv[++i];
        else if (arg == "--synthetic-frames" && i + 1 < argc) synthetic_frames = std::stoi(argv[++i]);
        else if (arg == "--help") {
            std::cout
                << "Usage: apollo_replay --config <json> [--frames-dir <dir> | --synthetic-frames N]\n"
                << "                     [--imu-csv <csv>] [--commands 0:START_ACQUIRE,3:LOCK,...]\n"
                << "                     [--out-jsonl <path>] [--mode mock|trt]\n";
            return 0;
        }
    }

    apollo::RuntimeConfig cfg = apollo::RuntimeConfig::from_json_file(config_path);
    cfg.telemetry_log_path = out_jsonl;
    cfg.enable_telemetry_log = true;

    std::vector<fs::path> image_files;
    if (!frames_dir.empty()) {
        for (const auto& entry : fs::directory_iterator(frames_dir)) {
            if (!entry.is_regular_file()) continue;
            const auto ext = entry.path().extension().string();
            if (ext == ".png" || ext == ".jpg" || ext == ".jpeg") {
                image_files.push_back(entry.path());
            }
        }
        std::sort(image_files.begin(), image_files.end());
    }

    const int n_frames = image_files.empty() ? synthetic_frames : static_cast<int>(image_files.size());
    const auto cmd_sched = parse_command_schedule(cmd_spec);

    std::unique_ptr<apollo::IInferenceBackend> backend;
#ifdef APOLLO_ENABLE_CUDA_TRT
    if (mode == "trt") {
        backend = apollo::create_trt_backend(cfg.engine_dir);
    }
#endif
    if (!backend) {
        auto mock = std::make_unique<apollo::MockInferenceBackend>();
        mock->set_run9_fn([](const apollo::GrayFrameView& /*prev*/, const apollo::GrayFrameView& curr, const apollo::Mat3&) {
            const float dx = static_cast<float>(curr.frame_id) * 1.5f;
            return std::vector<apollo::BoundingBox>{
                {920.0f + dx, 580.0f, 948.0f + dx, 608.0f, 0.92f, 0.99f, apollo::ObjectClass::NON_BIRD, -1, false},
                {400.0f, 300.0f, 430.0f, 330.0f, 0.97f, 0.98f, apollo::ObjectClass::BIRD, -1, false}
            };
        });
        mock->set_mode2_b1_fn([](const apollo::GrayFrameView& curr, const apollo::CropWindow&) {
            const float dx = static_cast<float>(curr.frame_id) * 1.5f;
            const float scale = (curr.frame_id >= 20) ? 28.0f + (curr.frame_id - 20) * 6.0f : 28.0f;
            return std::vector<apollo::BoundingBox>{
                {920.0f + dx, 580.0f, 920.0f + dx + scale, 580.0f + scale,
                 0.89f, 1.0f, apollo::ObjectClass::NON_BIRD, -1, false}
            };
        });
        mock->set_mode2_b3_fn([](const apollo::GrayFrameView& curr, const std::array<apollo::CropWindow, 3>&) {
            const float dx = static_cast<float>(curr.frame_id) * 1.5f;
            return std::vector<apollo::BoundingBox>{
                {920.0f + dx, 580.0f, 956.0f + dx, 616.0f, 0.85f, 1.0f, apollo::ObjectClass::NON_BIRD, -1, false}
            };
        });
        backend = std::move(mock);
    }

    apollo::DetectionModule module(cfg, std::move(backend));

    if (!imu_csv.empty()) {
        for (const auto& s : load_imu_csv(imu_csv)) {
            module.push_imu(s);
        }
    }

    std::vector<uint8_t> synth_buf(static_cast<size_t>(cfg.camera.width) * cfg.camera.height, 140);
    apollo::TelemetryPacket last_pkt{};
    uint64_t t_ns = 1'000'000'000ULL;

    for (int f = 0; f < n_frames; ++f) {
        if (imu_csv.empty()) {
            module.push_imu({t_ns, {1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}});
        }
        auto it = cmd_sched.find(f);
        if (it != cmd_sched.end()) {
            for (const auto cmd : it->second) {
                module.handle_command(cmd);
            }
        }

        const uint8_t* ptr = synth_buf.data();
        stbi_uc* loaded = nullptr;
        if (!image_files.empty()) {
            int iw = 0, ih = 0, ch = 0;
            loaded = stbi_load(image_files[f].c_str(), &iw, &ih, &ch, 1);
            if (!loaded || iw != cfg.camera.width || ih != cfg.camera.height) {
                if (loaded) stbi_image_free(loaded);
                std::cerr << "Invalid image dimensions in " << image_files[f] << '\n';
                return 2;
            }
            ptr = loaded;
        }

        apollo::GrayFrameView view{
            ptr, cfg.camera.width, cfg.camera.height, cfg.camera.width,
            t_ns, static_cast<uint64_t>(f), apollo::PixelFormat::GRAY8
        };
        last_pkt = module.process_frame(view);
        if (loaded) stbi_image_free(loaded);
        t_ns += 33'333'333ULL;
    }

    nlohmann::json summary = {
        {"frames_replayed", n_frames},
        {"final_state", apollo::state_name(last_pkt.state)},
        {"lock_ready", last_pkt.lock_ready},
        {"run9_resident", last_pkt.run9_resident},
        {"telemetry_jsonl", out_jsonl},
    };
    std::cout << summary.dump(2) << '\n';
    return 0;
}
