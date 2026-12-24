#pragma once

#include "apollo/types.hpp"

#include <atomic>
#include <functional>
#include <string>
#include <thread>

namespace apollo {

// Optional zero-queue GStreamer camera capture (max-buffers=1, drop=true)
// delivering native 1920x1216 GRAY8 or NV12 Y-plane buffers.
class GStreamerIngest {
public:
    using FrameCallback = std::function<void(const GrayFrameView&)>;

    explicit GStreamerIngest(std::string pipeline_desc);
    ~GStreamerIngest();

    bool start(FrameCallback cb, std::string& err_out);
    void stop();
    bool is_running() const { return running_.load(); }
    static bool compiled_with_gstreamer();

private:
    std::string pipeline_desc_;
    std::atomic<bool> running_{false};
    std::thread worker_;
};

}  // namespace apollo
