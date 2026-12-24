#include "preview_server.hpp"

#include <arpa/inet.h>
#include <algorithm>
#include <chrono>
#include <cstring>
#include <fcntl.h>
#include <sys/socket.h>
#include <unistd.h>

namespace apollo {
namespace {

constexpr int kPreviewW = 640;
constexpr int kPreviewH = 405;

void draw_rect_bgr(
    std::vector<uint8_t>& bgr,
    int w,
    int h,
    int x1,
    int y1,
    int x2,
    int y2,
    uint8_t b,
    uint8_t g,
    uint8_t r,
    int thickness) {
    auto put_px = [&](int x, int y) {
        if (x < 0 || x >= w || y < 0 || y >= h) return;
        const size_t idx = (static_cast<size_t>(h - 1 - y) * w + x) * 3;  // bottom-up BMP
        bgr[idx + 0] = b;
        bgr[idx + 1] = g;
        bgr[idx + 2] = r;
    };
    for (int t = 0; t < thickness; ++t) {
        for (int x = x1; x <= x2; ++x) {
            put_px(x, y1 + t);
            put_px(x, y2 - t);
        }
        for (int y = y1; y <= y2; ++y) {
            put_px(x1 + t, y);
            put_px(x2 - t, y);
        }
    }
}

std::vector<uint8_t> render_preview_bmp(const GrayFrameView& frame, const HudFrameMetadata& hud) {
    const int stride_bytes = ((kPreviewW * 3 + 3) / 4) * 4;
    const uint32_t pixel_bytes = static_cast<uint32_t>(stride_bytes * kPreviewH);
    const uint32_t file_size = 54 + pixel_bytes;

    std::vector<uint8_t> bmp(file_size, 0);
    bmp[0] = 'B';
    bmp[1] = 'M';
    std::memcpy(&bmp[2], &file_size, 4);
    const uint32_t data_off = 54;
    std::memcpy(&bmp[10], &data_off, 4);
    const uint32_t dib_size = 40;
    std::memcpy(&bmp[14], &dib_size, 4);
    const int32_t bw = kPreviewW;
    const int32_t bh = kPreviewH;
    std::memcpy(&bmp[18], &bw, 4);
    std::memcpy(&bmp[22], &bh, 4);
    const uint16_t planes = 1;
    const uint16_t bpp = 24;
    std::memcpy(&bmp[26], &planes, 2);
    std::memcpy(&bmp[28], &bpp, 2);

    std::vector<uint8_t> pixels(pixel_bytes, 0);
    for (int py = 0; py < kPreviewH; ++py) {
        const int sy = std::min(frame.height - 1, py * frame.height / kPreviewH);
        const uint8_t* src_row = frame.data + static_cast<size_t>(sy) * frame.stride_bytes;
        uint8_t* dst_row = pixels.data() + static_cast<size_t>(kPreviewH - 1 - py) * stride_bytes;
        for (int px = 0; px < kPreviewW; ++px) {
            const int sx = std::min(frame.width - 1, px * frame.width / kPreviewW);
            const uint8_t v = src_row[sx];
            dst_row[px * 3 + 0] = v;
            dst_row[px * 3 + 1] = v;
            dst_row[px * 3 + 2] = v;
        }
    }

    const float sx = static_cast<float>(kPreviewW) / static_cast<float>(frame.width);
    const float sy = static_cast<float>(kPreviewH) / static_cast<float>(frame.height);
    for (const auto& b : hud.boxes) {
        const int x1 = std::clamp(static_cast<int>(b.x1 * sx), 0, kPreviewW - 1);
        const int y1 = std::clamp(static_cast<int>(b.y1 * sy), 0, kPreviewH - 1);
        const int x2 = std::clamp(static_cast<int>(b.x2 * sx), 0, kPreviewW - 1);
        const int y2 = std::clamp(static_cast<int>(b.y2 * sy), 0, kPreviewH - 1);
        if (b.is_primary_green) {
            draw_rect_bgr(pixels, kPreviewW, kPreviewH, x1, y1, x2, y2, 40, 240, 40, 2);
        } else if (b.cls == ObjectClass::NON_BIRD) {
            draw_rect_bgr(pixels, kPreviewW, kPreviewH, x1, y1, x2, y2, 0, 215, 255, 1);
        } else {
            draw_rect_bgr(pixels, kPreviewW, kPreviewH, x1, y1, x2, y2, 240, 140, 40, 1);
        }
    }

    std::memcpy(bmp.data() + 54, pixels.data(), pixel_bytes);
    return bmp;
}

}  // namespace

PreviewServer::PreviewServer(int port) : port_(port) {}

PreviewServer::~PreviewServer() {
    stop();
}

bool PreviewServer::start() {
    if (running_.load()) return true;
    listen_fd_ = ::socket(AF_INET, SOCK_STREAM, 0);
    if (listen_fd_ < 0) return false;

    int opt = 1;
    ::setsockopt(listen_fd_, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
    const int flags = ::fcntl(listen_fd_, F_GETFL, 0);
    if (flags >= 0) ::fcntl(listen_fd_, F_SETFL, flags | O_NONBLOCK);

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    addr.sin_port = htons(static_cast<uint16_t>(port_));
    if (::bind(listen_fd_, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0 ||
        ::listen(listen_fd_, 4) != 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
        return false;
    }

    running_.store(true);
    server_thread_ = std::thread(&PreviewServer::serve_loop, this);
    return true;
}

void PreviewServer::stop() {
    running_.store(false);
    enabled_.store(false);
    if (listen_fd_ >= 0) {
        ::close(listen_fd_);
        listen_fd_ = -1;
    }
    if (server_thread_.joinable()) {
        server_thread_.join();
    }
}

void PreviewServer::set_enabled(bool enabled) {
    enabled_.store(enabled);
    if (!enabled) {
        std::lock_guard<std::mutex> lock(frame_mutex_);
        latest_bmp_.clear();
    }
}

void PreviewServer::publish_frame(const GrayFrameView& frame, const HudFrameMetadata& hud) {
    if (!enabled_.load() || !running_.load() || !frame.data) {
        return;
    }
    auto bmp = render_preview_bmp(frame, hud);
    std::lock_guard<std::mutex> lock(frame_mutex_);
    latest_bmp_ = std::move(bmp);
    ++seq_;
}

void PreviewServer::serve_loop() {
    while (running_.load()) {
        sockaddr_in cli{};
        socklen_t clen = sizeof(cli);
        const int client = ::accept(listen_fd_, reinterpret_cast<sockaddr*>(&cli), &clen);
        if (client < 0) {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            continue;
        }
        char req_buf[512];
        (void)::recv(client, req_buf, sizeof(req_buf), 0);

        const char* hdr =
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: multipart/x-mixed-replace; boundary=frame\r\n"
            "Cache-Control: no-store\r\n\r\n";
        if (::send(client, hdr, std::strlen(hdr), 0) <= 0) {
            ::close(client);
            continue;
        }

        uint64_t last_seq = 0;
        while (running_.load() && enabled_.load()) {
            std::vector<uint8_t> bmp_copy;
            {
                std::lock_guard<std::mutex> lock(frame_mutex_);
                if (seq_ != last_seq && !latest_bmp_.empty()) {
                    last_seq = seq_;
                    bmp_copy = latest_bmp_;
                }
            }
            if (!bmp_copy.empty()) {
                const std::string part_hdr =
                    "--frame\r\nContent-Type: image/bmp\r\nContent-Length: " +
                    std::to_string(bmp_copy.size()) + "\r\n\r\n";
                if (::send(client, part_hdr.data(), part_hdr.size(), 0) <= 0 ||
                    ::send(client, bmp_copy.data(), bmp_copy.size(), 0) <= 0 ||
                    ::send(client, "\r\n", 2, 0) <= 0) {
                    break;
                }
            }
            std::this_thread::sleep_for(std::chrono::milliseconds(50));
        }
        ::close(client);
    }
}

}  // namespace apollo
