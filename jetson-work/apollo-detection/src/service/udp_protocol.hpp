#pragma once

#include "apollo/types.hpp"

#include <cstdint>
#include <string>
#include <vector>

namespace apollo {

std::vector<uint8_t> encode_imu_udp_packet(const ImuSample& sample);
bool decode_imu_udp_packet(const uint8_t* data, size_t len, ImuSample& out);

std::vector<uint8_t> encode_command_udp_packet(CommandType cmd);
bool decode_command_udp_packet(const uint8_t* data, size_t len, CommandType& out);

// Fixed-size binary G&C telemetry packet matching tracking-systems-handoff.md §4.
std::vector<uint8_t> encode_telemetry_binary(const TelemetryPacket& pkt);
bool decode_telemetry_binary(const uint8_t* data, size_t len, TelemetryPacket& out);

// Compact JSON HUD metadata packet for external GCS / operator display rendering.
std::string encode_hud_json(const HudFrameMetadata& hud);

class UdpEndpoint {
public:
    UdpEndpoint() = default;
    ~UdpEndpoint();

    UdpEndpoint(const UdpEndpoint&) = delete;
    UdpEndpoint& operator=(const UdpEndpoint&) = delete;

    bool bind_rx(uint16_t port);
    bool open_tx(const std::string& host, uint16_t port);

    // Non-blocking receive; returns bytes read, 0 if no packet available, -1 on error.
    int recv_nonblocking(uint8_t* buf, size_t max_len);
    bool send_bytes(const uint8_t* data, size_t len);
    void close();

private:
    int fd_ = -1;
    uint32_t tx_addr_be_ = 0;
    uint16_t tx_port_be_ = 0;
    bool has_tx_ = false;
};

}  // namespace apollo
