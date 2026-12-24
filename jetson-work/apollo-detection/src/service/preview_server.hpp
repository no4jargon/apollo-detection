#pragma once

#include "apollo/types.hpp"

#include <atomic>
#include <cstdint>
#include <mutex>
#include <thread>
#include <vector>

namespace apollo {

// Lightweight optional pre-launch MJPEG/multipart BMP preview server.
// Automatically halts frame encoding and disconnects stream when disabled on LAUNCH_COMMITTED.
class PreviewServer {
public:
    explicit PreviewServer(int port = 8770);
    ~PreviewServer();

    bool start();
    void stop();

    void set_enabled(bool enabled);
    bool enabled() const { return enabled_.load(); }

    // Downscale grayscale frame to 640x405 BGR BMP with green/yellow/blue boxes.
    // No-op (zero CPU work) whenever enabled() is false.
    void publish_frame(const GrayFrameView& frame, const HudFrameMetadata& hud);

private:
    void serve_loop();

    int port_;
    int listen_fd_ = -1;
    std::atomic<bool> running_{false};
    std::atomic<bool> enabled_{false};
    std::thread server_thread_;

    mutable std::mutex frame_mutex_;
    uint64_t seq_ = 0;
    std::vector<uint8_t> latest_bmp_;
};

}  // namespace apollo
