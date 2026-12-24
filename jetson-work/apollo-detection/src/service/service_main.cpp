#include "apollo/detection_module.hpp"
#include "../backends/mock_backend.hpp"
#include "gstreamer_ingest.hpp"
#include "preview_server.hpp"
#include "udp_protocol.hpp"

#include <atomic>
#include <chrono>
#include <csignal>
#include <cstdio>
#include <iostream>
#include <memory>
#include <string>
#include <thread>
#include <vector>

namespace {
std::atomic<bool> g_stop{false};
void handle_sig(int) { g_stop.store(true); }
}  // namespace

int main(int argc, char** argv) {
    std::string config_path = "configs/default_ahuti.json";
    uint16_t imu_port = 14550;
    uint16_t cmd_port = 14551;
    std::string telem_host = "127.0.0.1";
    uint16_t telem_port = 14552;
    uint16_t hud_port = 14553;
    bool dry_run = false;
    int dry_frames = 30;

    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (arg == "--config" && i + 1 < argc) config_path = argv[++i];
        else if (arg == "--imu-port" && i + 1 < argc) imu_port = static_cast<uint16_t>(std::stoi(argv[++i]));
        else if (arg == "--cmd-port" && i + 1 < argc) cmd_port = static_cast<uint16_t>(std::stoi(argv[++i]));
        else if (arg == "--telem-host" && i + 1 < argc) telem_host = argv[++i];
        else if (arg == "--telem-port" && i + 1 < argc) telem_port = static_cast<uint16_t>(std::stoi(argv[++i]));
        else if (arg == "--hud-port" && i + 1 < argc) hud_port = static_cast<uint16_t>(std::stoi(argv[++i]));
        else if (arg == "--dry-run") dry_run = true;
        else if (arg == "--frames" && i + 1 < argc) dry_frames = std::stoi(argv[++i]);
        else if (arg == "--help") {
            std::cout
                << "Usage: apollo_service --config <json> [--imu-port 14550] [--cmd-port 14551]\n"
                << "                      [--telem-host 127.0.0.1] [--telem-port 14552] [--hud-port 14553]\n"
                << "                      [--dry-run] [--frames N]\n";
            return 0;
        }
    }

    std::signal(SIGINT, handle_sig);
    std::signal(SIGTERM, handle_sig);

    apollo::RuntimeConfig cfg = apollo::RuntimeConfig::from_json_file(config_path);

    std::unique_ptr<apollo::IInferenceBackend> backend;
#ifdef APOLLO_ENABLE_CUDA_TRT
    if (!dry_run) {
        backend = apollo::create_trt_backend(cfg.engine_dir);
    }
#endif
    if (!backend) {
        auto mock = std::make_unique<apollo::MockInferenceBackend>();
        mock->set_run9_fn([](const apollo::GrayFrameView&, const apollo::GrayFrameView&, const apollo::Mat3&) {
            return std::vector<apollo::BoundingBox>{
                {940.0f, 590.0f, 976.0f, 622.0f, 0.91f, 0.99f, apollo::ObjectClass::NON_BIRD, -1, false}
            };
        });
        mock->set_mode2_b1_fn([](const apollo::GrayFrameView&, const apollo::CropWindow& crop) {
            return std::vector<apollo::BoundingBox>{
                {crop.left + 144.0f, crop.top + 144.0f, crop.left + 180.0f, crop.top + 176.0f,
                 0.88f, 1.0f, apollo::ObjectClass::NON_BIRD, -1, false}
            };
        });
        backend = std::move(mock);
    }

    apollo::DetectionModule module(cfg, std::move(backend));

    apollo::UdpEndpoint imu_rx, cmd_rx, telem_tx, hud_tx;
    imu_rx.bind_rx(imu_port);
    cmd_rx.bind_rx(cmd_port);
    telem_tx.open_tx(telem_host, telem_port);
    hud_tx.open_tx(telem_host, hud_port);

    std::unique_ptr<apollo::PreviewServer> preview;
    if (cfg.enable_prelaunch_preview) {
        preview = std::make_unique<apollo::PreviewServer>(cfg.prelaunch_preview_port);
        if (preview->start()) {
            module.set_preview_toggle_callback([&](bool on) { preview->set_enabled(on); });
        }
    }

    module.set_telemetry_callback([&](const apollo::TelemetryPacket& pkt) {
        const auto bin = apollo::encode_telemetry_binary(pkt);
        telem_tx.send_bytes(bin.data(), bin.size());
        const auto hud_json = apollo::encode_hud_json(pkt.hud);
        hud_tx.send_bytes(reinterpret_cast<const uint8_t*>(hud_json.data()), hud_json.size());
    });

    auto poll_udp = [&]() {
        uint8_t buf[256];
        for (;;) {
            const int n = imu_rx.recv_nonblocking(buf, sizeof(buf));
            if (n <= 0) break;
            apollo::ImuSample imu{};
            if (apollo::decode_imu_udp_packet(buf, static_cast<size_t>(n), imu)) {
                module.push_imu(imu);
            }
        }
        for (;;) {
            const int n = cmd_rx.recv_nonblocking(buf, sizeof(buf));
            if (n <= 0) break;
            apollo::CommandType cmd{};
            if (apollo::decode_command_udp_packet(buf, static_cast<size_t>(n), cmd)) {
                module.handle_command(cmd);
            }
        }
    };

    if (dry_run || !apollo::GStreamerIngest::compiled_with_gstreamer()) {
        std::vector<uint8_t> frame_buf(static_cast<size_t>(cfg.camera.width) * cfg.camera.height, 140);
        module.handle_command(apollo::CommandType::START_ACQUIRE);
        uint64_t t_ns = 1'000'000'000ULL;
        for (int f = 0; f < dry_frames && !g_stop.load(); ++f) {
            poll_udp();
            module.push_imu({t_ns, {1.0, 0.0, 0.0, 0.0}, {0.0, 0.0, 0.0}});
            apollo::GrayFrameView view{
                frame_buf.data(), cfg.camera.width, cfg.camera.height, cfg.camera.width,
                t_ns, static_cast<uint64_t>(f), apollo::PixelFormat::GRAY8
            };
            const auto pkt = module.process_frame(view);
            if (preview && preview->enabled()) {
                preview->publish_frame(view, pkt.hud);
            }
            if (f == 3) module.handle_command(apollo::CommandType::LOCK);
            if (f == 15) module.handle_command(apollo::CommandType::LAUNCH_COMMITTED);
            t_ns += 33'333'333ULL;
        }
        std::cout << "apollo_service dry-run completed (" << dry_frames
                  << " frames, final state=" << apollo::state_name(module.state())
                  << ", run9_loaded=" << module.run9_loaded() << ")\n";
    } else {
        apollo::GStreamerIngest gst(cfg.gstreamer_pipeline);
        std::string gst_err;
        if (!gst.start([&](const apollo::GrayFrameView& view) {
                poll_udp();
                const auto pkt = module.process_frame(view);
                if (preview && preview->enabled()) {
                    preview->publish_frame(view, pkt.hud);
                }
            }, gst_err)) {
            std::cerr << "GStreamer error: " << gst_err << '\n';
            return 1;
        }
        while (!g_stop.load()) {
            poll_udp();
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
        }
        gst.stop();
    }

    if (preview) preview->stop();
    return 0;
}
