#pragma once

#include "apollo/types.hpp"

#include <fstream>
#include <mutex>
#include <string>

namespace apollo {

// Lightweight JSONL telemetry logger. Never writes image pixels to disk.
class TelemetryLogger {
public:
    explicit TelemetryLogger(const std::string& path = "", bool enabled = true);
    ~TelemetryLogger();

    void log_packet(const TelemetryPacket& pkt);
    void flush();
    bool is_open() const;

private:
    bool enabled_ = true;
    std::string path_;
    std::ofstream stream_;
    mutable std::mutex mutex_;
};

}  // namespace apollo
