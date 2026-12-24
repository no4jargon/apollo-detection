#include "gpu_kernels.hpp"

#include <cmath>

namespace apollo {
namespace {

__device__ inline float sample_bilinear_zero(
    const uint8_t* img,
    int stride,
    int width,
    int height,
    float x,
    float y) {
    const int x0 = static_cast<int>(floorf(x));
    const int y0 = static_cast<int>(floorf(y));
    const float fx = x - static_cast<float>(x0);
    const float fy = y - static_cast<float>(y0);

    auto read_px = [&](int px, int py) -> float {
        if (static_cast<unsigned>(px) < static_cast<unsigned>(width) &&
            static_cast<unsigned>(py) < static_cast<unsigned>(height)) {
            return static_cast<float>(img[py * stride + px]);
        }
        return 0.0f;
    };

    const float v00 = read_px(x0, y0);
    const float v10 = read_px(x0 + 1, y0);
    const float v01 = read_px(x0, y0 + 1);
    const float v11 = read_px(x0 + 1, y0 + 1);

    const float top = v00 + fx * (v10 - v00);
    const float bot = v01 + fx * (v11 - v01);
    return top + fy * (bot - top);
}

__global__ void imuWarpPairKernel(
    const uint8_t* prev_dev,
    int prev_stride,
    const uint8_t* curr_dev,
    int curr_stride,
    int width,
    int height,
    const float* h,
    float* pair_out,
    uint8_t* warp_valid_mask) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width || y >= height) return;

    const float fx = static_cast<float>(x);
    const float fy = static_cast<float>(y);
    const float w = h[6] * fx + h[7] * fy + h[8];

    float aligned_val = 0.0f;
    uint8_t valid = 0;
    if (w > 1e-6f) {
        const float px = (h[0] * fx + h[1] * fy + h[2]) / w;
        const float py = (h[3] * fx + h[4] * fy + h[5]) / w;
        if (px >= 0.0f && px <= static_cast<float>(width - 1) &&
            py >= 0.0f && py <= static_cast<float>(height - 1)) {
            aligned_val = sample_bilinear_zero(prev_dev, prev_stride, width, height, px, py);
            valid = 1;
        }
    }

    const int idx = y * width + x;
    pair_out[idx] = aligned_val * (1.0f / 255.0f);
    pair_out[width * height + idx] = static_cast<float>(curr_dev[y * curr_stride + x]) * (1.0f / 255.0f);
    if (warp_valid_mask) {
        warp_valid_mask[idx] = valid;
    }
}

}  // namespace

void launch_imu_warp_pair(
    const uint8_t* prev_dev,
    int prev_stride,
    const uint8_t* curr_dev,
    int curr_stride,
    int width,
    int height,
    const float* h_prev_from_curr_dev,
    float* pair_out,
    uint8_t* warp_valid_mask,
    cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid((width + 31) / 32, (height + 7) / 8);
    imuWarpPairKernel<<<grid, block, 0, stream>>>(
        prev_dev, prev_stride, curr_dev, curr_stride, width, height,
        h_prev_from_curr_dev, pair_out, warp_valid_mask);
}

}  // namespace apollo
