#include "udp_protocol.hpp"

#include "json.hpp"

#include <arpa/inet.h>
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <netdb.h>
#include <sys/socket.h>
#include <unistd.h>

namespace apollo {
namespace {

constexpr uint32_t kImuMagic = 0x4150494DU;   // "APIM"
constexpr uint32_t kCmdMagic = 0x4150434DU;   // "APCM"
constexpr uint32_t kTelemMagic = 0x4150544CU; // "APTL"

template <typename T>
void append_le(std::vector<uint8_t>& buf, const T& val) {
    const size_t off = buf.size();
    buf.resize(off + sizeof(T));
    std::memcpy(buf.data() + off, &val, sizeof(T));
}

template <typename T>
bool read_le(const uint8_t* data, size_t len, size_t& offset, T& val) {
    if (offset + sizeof(T) > len) return false;
    std::memcpy(&val, data + offset, sizeof(T));
    offset += sizeof(T);
    return true;
}

}  // namespace

std::vector<uint8_t> encode_imu_udp_packet(const ImuSample& sample) {
    std::vector<uint8_t> out;
    out.reserve(68);
    append_le(out, kImuMagic);
    append_le(out, sample.t_ns);
    for (double q : sample.q_ned_body) append_le(out, q);
    for (double w : sample.omega_body_rad_s) append_le(out, w);
    return out;
}

bool decode_imu_udp_packet(const uint8_t* data, size_t len, ImuSample& out) {
    size_t off = 0;
    uint32_t magic = 0;
    if (!read_le(data, len, off, magic) || magic != kImuMagic) return false;
    if (!read_le(data, len, off, out.t_ns)) return false;
    for (double& q : out.q_ned_body) {
        if (!read_le(data, len, off, q)) return false;
    }
    for (double& w : out.omega_body_rad_s) {
        if (!read_le(data, len, off, w)) return false;
    }
    return true;
}

std::vector<uint8_t> encode_command_udp_packet(CommandType cmd) {
    std::vector<uint8_t> out;
    out.reserve(8);
    append_le(out, kCmdMagic);
    const uint8_t code = static_cast<uint8_t>(cmd);
    const uint8_t pad[3]{0, 0, 0};
    append_le(out, code);
    out.insert(out.end(), pad, pad + 3);
    return out;
}

bool decode_command_udp_packet(const uint8_t* data, size_t len, CommandType& out) {
    size_t off = 0;
    uint32_t magic = 0;
    uint8_t code = 0;
    if (!read_le(data, len, off, magic) || magic != kCmdMagic) return false;
    if (!read_le(data, len, off, code) || code > static_cast<uint8_t>(CommandType::RESET)) return false;
    out = static_cast<CommandType>(code);
    return true;
}

std::vector<uint8_t> encode_telemetry_binary(const TelemetryPacket& pkt) {
    std::vector<uint8_t> out;
    out.reserve(76);
    append_le(out, kTelemMagic);
    append_le(out, pkt.t_capture_ns);
    append_le(out, static_cast<uint8_t>(pkt.state));
    append_le(out, static_cast<uint8_t>(pkt.lock_ready ? 1 : 0));
    append_le(out, pkt.missed_frames);
    for (float v : pkt.los_body_unit) append_le(out, v);
    append_le(out, pkt.azimuth_rad);
    append_le(out, pkt.elevation_rad);
    for (float v : pkt.inertial_los_rate_ned) append_le(out, v);
    for (float v : pkt.apparent_fov_frac) append_le(out, v);
    append_le(out, pkt.looming_rate_inv_s);
    for (float v : pkt.sigma_los_rad) append_le(out, v);
    append_le(out, pkt.confidence);
    return out;
}

bool decode_telemetry_binary(const uint8_t* data, size_t len, TelemetryPacket& out) {
    size_t off = 0;
    uint32_t magic = 0;
    uint8_t state_b = 0;
    uint8_t lock_b = 0;
    if (!read_le(data, len, off, magic) || magic != kTelemMagic) return false;
    if (!read_le(data, len, off, out.t_capture_ns)) return false;
    if (!read_le(data, len, off, state_b) || !read_le(data, len, off, lock_b)) return false;
    if (!read_le(data, len, off, out.missed_frames)) return false;
    out.state = static_cast<State>(state_b);
    out.lock_ready = (lock_b != 0);
    for (float& v : out.los_body_unit) { if (!read_le(data, len, off, v)) return false; }
    if (!read_le(data, len, off, out.azimuth_rad)) return false;
    if (!read_le(data, len, off, out.elevation_rad)) return false;
    for (float& v : out.inertial_los_rate_ned) { if (!read_le(data, len, off, v)) return false; }
    for (float& v : out.apparent_fov_frac) { if (!read_le(data, len, off, v)) return false; }
    if (!read_le(data, len, off, out.looming_rate_inv_s)) return false;
    for (float& v : out.sigma_los_rad) { if (!read_le(data, len, off, v)) return false; }
    if (!read_le(data, len, off, out.confidence)) return false;
    return true;
}

std::string encode_hud_json(const HudFrameMetadata& hud) {
    nlohmann::json boxes = nlohmann::json::array();
    for (const auto& b : hud.boxes) {
        boxes.push_back({
            {"x1", b.x1}, {"y1", b.y1}, {"x2", b.x2}, {"y2", b.y2},
            {"score", b.score}, {"class_conf", b.class_conf},
            {"class", class_name(b.cls)}, {"track_id", b.track_id},
            {"primary_green", b.is_primary_green},
            {"color", b.is_primary_green ? "green" : (b.cls == ObjectClass::NON_BIRD ? "yellow" : "blue")}
        });
    }
    nlohmann::json msg = {
        {"t_capture_ns", hud.t_capture_ns},
        {"frame_id", hud.frame_id},
        {"state", state_name(hud.state)},
        {"lock_ready", hud.lock_ready},
        {"primary_green_index", hud.primary_green_index},
        {"crop", {{"left", hud.active_crop.left}, {"top", hud.active_crop.top}, {"side", hud.active_crop.side}}},
        {"boxes", boxes}
    };
    return msg.dump();
}

UdpEndpoint::~UdpEndpoint() {
    close();
}

bool UdpEndpoint::bind_rx(uint16_t port) {
    close();
    fd_ = ::socket(AF_INET, SOCK_DGRAM, 0);
    if (fd_ < 0) return false;
    const int flags = ::fcntl(fd_, F_GETFL, 0);
    if (flags >= 0) ::fcntl(fd_, F_SETFL, flags | O_NONBLOCK);
    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_ANY);
    addr.sin_port = htons(port);
    if (::bind(fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
        close();
        return false;
    }
    return true;
}

bool UdpEndpoint::open_tx(const std::string& host, uint16_t port) {
    if (fd_ < 0) {
        fd_ = ::socket(AF_INET, SOCK_DGRAM, 0);
        if (fd_ < 0) return false;
    }
    in_addr addr{};
    if (::inet_pton(AF_INET, host.c_str(), &addr) != 1) {
        addrinfo hints{};
        hints.ai_family = AF_INET;
        hints.ai_socktype = SOCK_DGRAM;
        addrinfo* res = nullptr;
        if (::getaddrinfo(host.c_str(), nullptr, &hints, &res) != 0 || !res) {
            return false;
        }
        addr = reinterpret_cast<sockaddr_in*>(res->ai_addr)->sin_addr;
        ::freeaddrinfo(res);
    }
    tx_addr_be_ = addr.s_addr;
    tx_port_be_ = htons(port);
    has_tx_ = true;
    return true;
}

int UdpEndpoint::recv_nonblocking(uint8_t* buf, size_t max_len) {
    if (fd_ < 0) return -1;
    const ssize_t n = ::recv(fd_, buf, max_len, 0);
    if (n < 0) {
        if (errno == EAGAIN || errno == EWOULDBLOCK) return 0;
        return -1;
    }
    return static_cast<int>(n);
}

bool UdpEndpoint::send_bytes(const uint8_t* data, size_t len) {
    if (fd_ < 0 || !has_tx_) return false;
    sockaddr_in dst{};
    dst.sin_family = AF_INET;
    dst.sin_addr.s_addr = tx_addr_be_;
    dst.sin_port = tx_port_be_;
    const ssize_t n = ::sendto(
        fd_, data, len, 0, reinterpret_cast<const sockaddr*>(&dst), sizeof(dst));
    return n == static_cast<ssize_t>(len);
}

void UdpEndpoint::close() {
    if (fd_ >= 0) {
        ::close(fd_);
        fd_ = -1;
    }
    has_tx_ = false;
}

}  // namespace apollo
