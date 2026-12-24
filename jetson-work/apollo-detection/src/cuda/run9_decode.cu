#include "gpu_kernels.hpp"

#include <cmath>

namespace apollo {
namespace {

constexpr int kStride = 8;
constexpr int kCropSize = 512;
constexpr int kHeatW = kFrameWidth / kStride;   // 240
constexpr int kHeatH = kFrameHeight / kStride;  // 152
constexpr int kTileSide = kCropSize / kStride;  // 64
constexpr int kTileCells = kTileSide * kTileSide;  // 4096
constexpr int kSeparation = 128;
constexpr int kThreads = 256;
constexpr int kPeakBlocks = 96;
constexpr int kPeakCapacity = kRun9MaxProposals * kTileCells / 4;

struct Peak {
    float score;
    int cell;
};

__device__ inline bool preferred(Peak a, Peak b) {
    return a.score > b.score || (a.score == b.score && a.cell < b.cell);
}

__device__ inline Peak empty_peak() {
    return {-1.0f, 0x7fffffff};
}

__device__ inline Peak warp_best(Peak best) {
    for (int delta = 16; delta > 0; delta /= 2) {
        Peak other{
            __shfl_down_sync(0xffffffffu, best.score, delta),
            __shfl_down_sync(0xffffffffu, best.cell, delta)};
        if (preferred(other, best)) best = other;
    }
    return best;
}

__device__ inline Peak block_best(Peak best, Peak* warp_results) {
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x / 32;
    best = warp_best(best);
    if (lane == 0) warp_results[warp] = best;
    __syncthreads();
    if (warp == 0) {
        best = warp_best(lane < kThreads / 32 ? warp_results[lane] : empty_peak());
        if (lane == 0) warp_results[0] = best;
    }
    __syncthreads();
    best = warp_results[0];
    __syncthreads();
    return best;
}

__device__ inline bool cell_valid(const uint8_t* warp_valid_mask, int gx, int gy, int width, int height) {
    if (!warp_valid_mask) return true;
    const int px = min(width - 1, gx * kStride + kStride / 2);
    const int py = min(height - 1, gy * kStride + kStride / 2);
    return warp_valid_mask[py * width + px] != 0;
}

__device__ inline GpuProposal make_proposal(int cell, float score, int cls, int width, int height) {
    const int x = (cell % kHeatW) * kStride + kStride / 2;
    const int y = (cell / kHeatW) * kStride + kStride / 2;
    const int left = min(max(x - kCropSize / 2, 0), width - kCropSize);
    const int top = min(max(y - kCropSize / 2, 0), height - kCropSize);
    return {x, y, left, top, score, cls};
}

__device__ inline bool distinct_proposal(const GpuProposal& p, const GpuRun9Result* result) {
    for (int k = 0; k < result->proposals; ++k) {
        const GpuProposal& old = result->regions[k];
        const int dx = old.x - p.x;
        const int dy = old.y - p.y;
        if (dx * dx + dy * dy < kSeparation * kSeparation ||
            (p.left == old.left && p.top == old.top)) {
            return false;
        }
    }
    return true;
}

__device__ inline float cell_max_score(const float* probs_2ch, int cell, int& cls_out) {
    const int plane = kHeatW * kHeatH;
    const float p_bird = probs_2ch[cell];
    const float p_nonbird = probs_2ch[plane + cell];
    cls_out = (p_nonbird >= p_bird) ? 1 : 0;
    return fmaxf(p_bird, p_nonbird);
}

__device__ inline bool is_w32_maximum(
    const float* probs_2ch,
    const uint8_t* warp_valid_mask,
    int cell,
    float score,
    int width,
    int height) {
    const int col = cell % kHeatW;
    const int row = cell / kHeatW;
    for (int y = max(0, row - 1); y <= min(row + 1, kHeatH - 1); ++y) {
        for (int x = max(0, col - 1); x <= min(col + 1, kHeatW - 1); ++x) {
            const int other = y * kHeatW + x;
            int dummy_cls = 0;
            const float s = cell_max_score(probs_2ch, other, dummy_cls);
            if (cell_valid(warp_valid_mask, x, y, width, height) &&
                preferred({s, other}, {score, cell})) {
                return false;
            }
        }
    }
    return true;
}

__global__ void initRun9Result(GpuRun9Result* result) {
    if (threadIdx.x == 0) {
        result->proposals = 0;
        result->count = 0;
    }
}

__global__ void findW32TileWinners(
    const float* probs_2ch,
    const uint8_t* warp_valid_mask,
    int width,
    int height,
    GpuRun9Result* result) {
    __shared__ Peak warp_results[kThreads / 32];
    Peak best = empty_peak();
    const int total_cells = kHeatW * kHeatH;
    for (int cell = blockIdx.x * blockDim.x + threadIdx.x; cell < total_cells;
         cell += gridDim.x * blockDim.x) {
        int cls = 1;
        const float score = cell_max_score(probs_2ch, cell, cls);
        if (!isfinite(score) || score <= 0.0f || !preferred({score, cell}, best)) continue;
        const int gx = cell % kHeatW;
        const int gy = cell / kHeatW;
        if (!cell_valid(warp_valid_mask, gx, gy, width, height)) continue;
        const GpuProposal p = make_proposal(cell, score, cls, width, height);
        if (distinct_proposal(p, result) &&
            is_w32_maximum(probs_2ch, warp_valid_mask, cell, score, width, height)) {
            best = {score, cell};
        }
    }
    best = block_best(best, warp_results);
    if (threadIdx.x == 0) {
        result->boxes[blockIdx.x].score = best.score;
        result->boxes[blockIdx.x].crop = best.cell;
    }
}

__global__ void appendW32Winner(
    const float* probs_2ch,
    int width,
    int height,
    GpuRun9Result* result) {
    __shared__ Peak warp_results[kThreads / 32];
    Peak best = empty_peak();
    if (threadIdx.x < kPeakBlocks) {
        const GpuBox& scratch = result->boxes[threadIdx.x];
        best = {scratch.score, scratch.crop};
    }
    best = block_best(best, warp_results);
    if (threadIdx.x == 0 && best.score > 0.0f && result->proposals < kRun9MaxProposals) {
        int cls = 1;
        cell_max_score(probs_2ch, best.cell, cls);
        result->regions[result->proposals++] = make_proposal(best.cell, best.score, cls, width, height);
    }
}

__global__ void gatherW48Kernel(
    const float* pair_dev,
    int width,
    int height,
    const GpuRun9Result* result,
    float* w48_batch) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int plane = blockIdx.z;
    const int proposal = plane / 2;
    const int channel = plane % 2;
    const int out_idx = (plane * kCropSize + y) * kCropSize + x;
    if (proposal >= result->proposals) {
        w48_batch[out_idx] = 0.0f;
        return;
    }
    const GpuProposal& p = result->regions[proposal];
    w48_batch[out_idx] = pair_dev[(channel * height + p.top + y) * width + p.left + x];
}

__device__ inline bool is_crop_maximum(const float* plane, int cell, float score) {
    const int col = cell % kTileSide;
    const int row = cell / kTileSide;
    for (int y = max(0, row - 1); y <= min(row + 1, kTileSide - 1); ++y) {
        for (int x = max(0, col - 1); x <= min(col + 1, kTileSide - 1); ++x) {
            const int other = y * kTileSide + x;
            if (preferred({plane[other], other}, {score, cell})) return false;
        }
    }
    return true;
}

__device__ inline bool decode_w48_cell(
    int id,
    float confidence,
    const float* offset,
    const float* size,
    const float* class_probs,
    int width,
    int height,
    const GpuRun9Result* result,
    GpuBox& out_box) {
    const int crop = id / kTileCells;
    const int cell = id % kTileCells;
    const int first = crop * 2 * kTileCells + cell;
    const int second = first + kTileCells;

    const float lx = (cell % kTileSide + 0.5f + offset[first]) * kStride;
    const float ly = (cell / kTileSide + 0.5f + offset[second]) * kStride;
    if (!(lx >= 0.0f && lx < static_cast<float>(kCropSize) &&
          ly >= 0.0f && ly < static_cast<float>(kCropSize)) ||
        !isfinite(size[first]) || !isfinite(size[second])) {
        return false;
    }

    const float bw = fminf(512.0f, fmaxf(8.0f, exp2f(size[first])));
    const float bh = fminf(512.0f, fmaxf(8.0f, exp2f(size[second])));
    const float p_bird = class_probs[first];
    const float p_nonbird = class_probs[second];
    const int cls = (p_nonbird >= p_bird) ? 1 : 0;
    const float cls_conf = fmaxf(p_bird, p_nonbird);

    const float cx = lx + result->regions[crop].left;
    const float cy = ly + result->regions[crop].top;
    out_box = {
        fmaxf(0.0f, cx - 0.5f * bw),
        fmaxf(0.0f, cy - 0.5f * bh),
        fminf(static_cast<float>(width), cx + 0.5f * bw),
        fminf(static_cast<float>(height), cy + 0.5f * bh),
        confidence,
        cls_conf,
        cls,
        crop
    };
    return out_box.x2 > out_box.x1 && out_box.y2 > out_box.y1;
}

__device__ inline float box_iou_dev(const GpuBox& a, const GpuBox& b) {
    const float ix = fmaxf(0.0f, fminf(a.x2, b.x2) - fmaxf(a.x1, b.x1));
    const float iy = fmaxf(0.0f, fminf(a.y2, b.y2) - fmaxf(a.y1, b.y1));
    const float inter = ix * iy;
    const float area_a = (a.x2 - a.x1) * (a.y2 - a.y1);
    const float area_b = (b.x2 - b.x1) * (b.y2 - b.y1);
    return inter / fmaxf(1e-6f, area_a + area_b - inter);
}

__global__ void decodeW48Kernel(
    const float* objectness,
    const float* offset,
    const float* size,
    const float* class_probs,
    int width,
    int height,
    float threshold,
    float nms_iou,
    GpuRun9Result* result) {
    __shared__ int candidate_count;
    __shared__ int ids[kPeakCapacity];
    __shared__ Peak warp_results[kThreads / 32];

    if (threadIdx.x == 0) {
        candidate_count = 0;
        result->count = 0;
    }
    __syncthreads();

    const int active_cells = result->proposals * kTileCells;
    for (int id = threadIdx.x; id < active_cells; id += blockDim.x) {
        const float score = objectness[id];
        const int cell = id % kTileCells;
        GpuBox candidate{};
        if (isfinite(score) && score >= threshold &&
            is_crop_maximum(objectness + id - cell, cell, score) &&
            decode_w48_cell(id, score, offset, size, class_probs, width, height, result, candidate)) {
            const int idx = atomicAdd(&candidate_count, 1);
            if (idx < kPeakCapacity) {
                ids[idx] = id;
            }
        }
    }
    __syncthreads();

    const int n_cands = min(candidate_count, kPeakCapacity);
    for (int rank = 0; rank < min(kRun9MaxBoxes, n_cands); ++rank) {
        Peak best = empty_peak();
        for (int j = threadIdx.x; j < n_cands; j += blockDim.x) {
            const int id = ids[j];
            if (id >= 0 && preferred({objectness[id], id}, best)) {
                best = {objectness[id], id};
            }
        }
        best = block_best(best, warp_results);
        if (best.score < 0.0f) break;
        if (threadIdx.x == 0) {
            decode_w48_cell(
                best.cell, best.score, offset, size, class_probs,
                width, height, result, result->boxes[rank]);
            result->count = rank + 1;
        }
        __syncthreads();

        const GpuBox kept = result->boxes[rank];
        for (int j = threadIdx.x; j < n_cands; j += blockDim.x) {
            const int id = ids[j];
            if (id < 0) continue;
            GpuBox candidate{};
            if (id == best.cell ||
                (decode_w48_cell(
                     id, objectness[id], offset, size, class_probs,
                     width, height, result, candidate) &&
                 box_iou_dev(candidate, kept) >= nms_iou)) {
                ids[j] = -1;
            }
        }
        __syncthreads();
    }
}

}  // namespace

void launch_w32_select_peaks(
    const float* heatmap_probs_2ch,
    const uint8_t* warp_valid_mask,
    int width,
    int height,
    GpuRun9Result* result_dev,
    cudaStream_t stream) {
    initRun9Result<<<1, 32, 0, stream>>>(result_dev);
    for (int rank = 0; rank < kRun9MaxProposals; ++rank) {
        findW32TileWinners<<<kPeakBlocks, kThreads, 0, stream>>>(
            heatmap_probs_2ch, warp_valid_mask, width, height, result_dev);
        appendW32Winner<<<1, kThreads, 0, stream>>>(
            heatmap_probs_2ch, width, height, result_dev);
    }
}

void launch_w48_gather_crops(
    const float* pair_dev,
    int width,
    int height,
    const GpuRun9Result* result_dev,
    float* w48_batch_out,
    cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(kCropSize / block.x, kCropSize / block.y, 2 * kRun9MaxProposals);
    gatherW48Kernel<<<grid, block, 0, stream>>>(pair_dev, width, height, result_dev, w48_batch_out);
}

void launch_w48_decode_boxes(
    const float* objectness,
    const float* offset,
    const float* size,
    const float* class_probs,
    int width,
    int height,
    float threshold,
    float nms_iou,
    GpuRun9Result* result_dev,
    cudaStream_t stream) {
    decodeW48Kernel<<<1, kThreads, 0, stream>>>(
        objectness, offset, size, class_probs, width, height, threshold, nms_iou, result_dev);
}

}  // namespace apollo
