#include "gpu_kernels.hpp"

#include <cmath>

namespace apollo {
namespace {

constexpr int kMode2Threads = 256;

__device__ inline float sample_bilinear_pad(
    const uint8_t* img,
    int stride,
    int frame_w,
    int frame_h,
    int left,
    int top,
    int side,
    float sx,
    float sy) {
    const int x0 = static_cast<int>(floorf(sx));
    const int y0 = static_cast<int>(floorf(sy));
    const float fx = sx - static_cast<float>(x0);
    const float fy = sy - static_cast<float>(y0);

    auto read_px = [&](int px, int py) -> float {
        const int gx = left + px;
        const int gy = top + py;
        if (px >= 0 && px < side && py >= 0 && py < side &&
            gx >= 0 && gx < frame_w && gy >= 0 && gy < frame_h) {
            return static_cast<float>(img[gy * stride + gx]);
        }
        return static_cast<float>(kMode2PadValue);
    };

    const float v00 = read_px(x0, y0);
    const float v10 = read_px(x0 + 1, y0);
    const float v01 = read_px(x0, y0 + 1);
    const float v11 = read_px(x0 + 1, y0 + 1);

    const float top_row = v00 + fx * (v10 - v00);
    const float bot_row = v01 + fx * (v11 - v01);
    return top_row + fy * (bot_row - top_row);
}

__global__ void packMode2Kernel(
    const uint8_t* curr_dev,
    int curr_stride,
    int frame_w,
    int frame_h,
    const CropWindow* crops,
    int batch_size,
    float* out_tensor) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int b = blockIdx.z;
    if (b >= batch_size || x >= kMode2InputSize || y >= kMode2InputSize) return;

    float val = static_cast<float>(kMode2PadValue);
    const int xc = x - kMode2Pad;
    const int yc = y - kMode2Pad;
    if (xc >= 0 && xc < kMode2ContentSize && yc >= 0 && yc < kMode2ContentSize) {
        const CropWindow& c = crops[b];
        if (c.side == kMode2ContentSize) {
            const int gx = c.left + xc;
            const int gy = c.top + yc;
            if (gx >= 0 && gx < frame_w && gy >= 0 && gy < frame_h) {
                val = static_cast<float>(curr_dev[gy * curr_stride + gx]);
            }
        } else {
            const float scale = static_cast<float>(c.side) / static_cast<float>(kMode2ContentSize);
            const float sx = (static_cast<float>(xc) + 0.5f) * scale - 0.5f;
            const float sy = (static_cast<float>(yc) + 0.5f) * scale - 0.5f;
            val = sample_bilinear_pad(
                curr_dev, curr_stride, frame_w, frame_h, c.left, c.top, c.side, sx, sy);
        }
    }

    out_tensor[(b * kMode2InputSize + y) * kMode2InputSize + x] = val * (1.0f / 255.0f);
}

__device__ inline float map_coord(float model_coord, int origin, int side) {
    const float clamped = fminf(static_cast<float>(kMode2ContentSize),
                                fmaxf(0.0f, model_coord - static_cast<float>(kMode2Pad)));
    return static_cast<float>(origin) + clamped * (static_cast<float>(side) / static_cast<float>(kMode2ContentSize));
}

__device__ inline float mode2_iou(const GpuBox& a, const GpuBox& b) {
    const float w = fmaxf(0.0f, fminf(a.x2, b.x2) - fmaxf(a.x1, b.x1));
    const float h = fmaxf(0.0f, fminf(a.y2, b.y2) - fmaxf(a.y1, b.y1));
    const float inter = w * h;
    return inter / fmaxf(1e-6f, (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1) - inter);
}

__global__ void decodeMode2NmsKernel(
    const float* candidates,
    const CropWindow* crops,
    int batch_size,
    int frame_w,
    int frame_h,
    float score_threshold,
    float nms_iou,
    GpuMode2Result* result) {
    __shared__ GpuBox boxes[kMode2MaxBoxes];
    __shared__ float scores[kMode2Threads];
    __shared__ int winners[kMode2Threads];
    __shared__ int selected;

    const int i = threadIdx.x;
    const int total = batch_size * kMode2CandidatesPerCrop;
    float score = -1.0f;

    if (i < total) {
        const int crop = i / kMode2CandidatesPerCrop;
        const float* v = candidates + i * 6;
        const float cx = 0.5f * (v[0] + v[2]);
        const float cy = 0.5f * (v[1] + v[3]);
        if (isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]) && isfinite(v[3]) &&
            isfinite(v[4]) && v[4] >= score_threshold && (v[5] == 0.0f || v[5] == 1.0f) &&
            cx >= kMode2Pad && cx < kMode2Pad + kMode2ContentSize &&
            cy >= kMode2Pad && cy < kMode2Pad + kMode2ContentSize) {
            const CropWindow& c = crops[crop];
            GpuBox b{
                fmaxf(0.0f, map_coord(v[0], c.left, c.side)),
                fmaxf(0.0f, map_coord(v[1], c.top, c.side)),
                fminf(static_cast<float>(frame_w), map_coord(v[2], c.left, c.side)),
                fminf(static_cast<float>(frame_h), map_coord(v[3], c.top, c.side)),
                v[4],
                1.0f,
                static_cast<int>(v[5]),
                crop
            };
            if (b.x2 > b.x1 && b.y2 > b.y1) {
                boxes[i] = b;
                score = b.score;
            }
        }
    }

    if (i == 0) result->count = 0;
    __syncthreads();

    for (int n = 0; n < total; ++n) {
        scores[i] = score;
        winners[i] = i;
        __syncthreads();
        for (int s = kMode2Threads / 2; s > 0; s >>= 1) {
            if (i < s && (scores[i + s] > scores[i] ||
                          (scores[i + s] == scores[i] && winners[i + s] < winners[i]))) {
                scores[i] = scores[i + s];
                winners[i] = winners[i + s];
            }
            __syncthreads();
        }
        if (i == 0) {
            selected = scores[0] < 0.0f ? -1 : winners[0];
            if (selected >= 0) {
                result->boxes[n] = boxes[selected];
                result->count = n + 1;
            }
        }
        __syncthreads();
        if (selected < 0) return;
        if (i == selected || (score >= 0.0f && boxes[i].cls == boxes[selected].cls &&
                              mode2_iou(boxes[i], boxes[selected]) > nms_iou)) {
            score = -1.0f;
        }
        __syncthreads();
    }
}

}  // namespace

void launch_mode2_pack_crops(
    const uint8_t* curr_dev,
    int curr_stride,
    int frame_w,
    int frame_h,
    const CropWindow* crops_dev,
    int batch_size,
    float* model_input_out,
    cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid((kMode2InputSize + 31) / 32, (kMode2InputSize + 7) / 8, batch_size);
    packMode2Kernel<<<grid, block, 0, stream>>>(
        curr_dev, curr_stride, frame_w, frame_h, crops_dev, batch_size, model_input_out);
}

void launch_mode2_decode_nms(
    const float* candidates,
    const CropWindow* crops_dev,
    int batch_size,
    int frame_w,
    int frame_h,
    float score_threshold,
    float nms_iou,
    GpuMode2Result* result_dev,
    cudaStream_t stream) {
    decodeMode2NmsKernel<<<1, kMode2Threads, 0, stream>>>(
        candidates, crops_dev, batch_size, frame_w, frame_h, score_threshold, nms_iou, result_dev);
}

}  // namespace apollo
