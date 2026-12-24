#include "gpu.hpp"
#include "scenario.hpp"

#include <cmath>

namespace apollo {
namespace {

constexpr int width = 1920, height = 1216, stride = 8, cropSize = 512;
constexpr int nativeHeatStride = stride * scenario::scale;
constexpr int heatWidth = width / nativeHeatStride, heatHeight = height / nativeHeatStride;
constexpr int tileSide = cropSize / stride, tileCells = tileSide * tileSide;
constexpr int cropCount = 3, separation = 128;
constexpr int threads = 256, peakBlocks = 96;
static_assert(peakBlocks <= MaxBoxes, "Peak selection reuses the output buffer before decoding");

struct Peak { float score; int cell; };

__device__ inline bool preferred(Peak a, Peak b) {
    return a.score > b.score || (a.score == b.score && a.cell < b.cell);
}

__device__ inline Peak emptyPeak() { return {-1.0f, 0x7fffffff}; }

__device__ inline Peak warpBest(Peak best) {
    for (int delta = 16; delta > 0; delta /= 2) {
        Peak other{__shfl_down_sync(0xffffffffu, best.score, delta),
                   __shfl_down_sync(0xffffffffu, best.cell, delta)};
        if (preferred(other, best)) best = other;
    }
    return best;
}

// All threads participate and receive the same winner. Ties use row-major order.
__device__ inline Peak blockBest(Peak best, Peak* warpResults) {
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    best = warpBest(best);
    if (lane == 0) warpResults[warp] = best;
    __syncthreads();
    if (warp == 0) {
        best = warpBest(lane < threads / 32 ? warpResults[lane] : emptyPeak());
        if (lane == 0) warpResults[0] = best;
    }
    __syncthreads();
    best = warpResults[0];
    __syncthreads();
    return best;
}

__device__ inline bool warpContains(const float* matrix, int x, int y) {
    const float sourceX = matrix[0] * x + matrix[1] * y + matrix[2];
    const float sourceY = matrix[3] * x + matrix[4] * y + matrix[5];
    return sourceX >= 0 && sourceX <= width - 1 && sourceY >= 0 && sourceY <= height - 1;
}

__device__ inline Proposal window(int cell, float score) {
    const int x = (cell % heatWidth) * nativeHeatStride + nativeHeatStride/2;
    const int y = (cell / heatWidth) * nativeHeatStride + nativeHeatStride/2;
    return {x, y, min(max(x - cropSize/2, 0), width - cropSize),
                  min(max(y - cropSize/2, 0), height - cropSize), score};
}

__device__ inline bool distinctWindow(Proposal p, const Result* result) {
    for (int k = 0; k < result->proposals; ++k) {
        Proposal old = result->regions[k];
        int dx = old.x - p.x, dy = old.y - p.y;
        if (dx * dx + dy * dy < separation * separation ||
            (p.left == old.left && p.top == old.top)) return false;
    }
    return true;
}

__device__ inline bool isProposalMaximum(const float* heat, int cell, float score, const float* affine) {
    const int col = cell % heatWidth, row = cell / heatWidth;
    for (int y = max(0, row - 1); y <= min(row + 1, heatHeight - 1); ++y) {
        for (int x = max(0, col - 1); x <= min(col + 1, heatWidth - 1); ++x) {
            const int other = y * heatWidth + x;
            if (preferred({heat[other], other}, {score, cell}) &&
                warpContains(affine, x * nativeHeatStride + nativeHeatStride/2,
                             y * nativeHeatStride + nativeHeatStride/2)) return false;
        }
    }
    return true;
}

__global__ void initResult(const float* affine, Result* result) {
    if (threadIdx.x < 6) result->affine[threadIdx.x] = affine[threadIdx.x];
    if (threadIdx.x == 0) {
        result->proposals = 0;
        result->count = 0;
    }
}

__global__ void findTileWinners(const float* heat, Result* result) {
    __shared__ Peak warpResults[threads / 32];
    Peak best = emptyPeak();
    for (int cell = blockIdx.x * blockDim.x + threadIdx.x; cell < heatWidth * heatHeight;
         cell += gridDim.x * blockDim.x) {
        const float score = heat[cell];
        if (!isfinite(score) || score <= 0 || !preferred({score, cell}, best)) continue;
        const Proposal p = window(cell, score);
        if (warpContains(result->affine, p.x, p.y) && distinctWindow(p, result) &&
            isProposalMaximum(heat, cell, score, result->affine)) best = {score, cell};
    }
    best = blockBest(best, warpResults);
    if (threadIdx.x == 0) {
        // These two fields are scratch only until the W48 results are decoded.
        result->boxes[blockIdx.x].score = best.score;
        result->boxes[blockIdx.x].crop = best.cell;
    }
}

__global__ void appendWinner(Result* result) {
    __shared__ Peak warpResults[threads / 32];
    Peak best = emptyPeak();
    if (threadIdx.x < peakBlocks) {
        const Detection& partial = result->boxes[threadIdx.x];
        best = {partial.score, partial.crop};
    }
    best = blockBest(best, warpResults);
    if (threadIdx.x == 0 && best.score > 0) {
        result->regions[result->proposals++] = window(best.cell, best.score);
    }
}

__global__ void gatherKernel(const float* pair, const Result* result, float* batch) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    const int plane = blockIdx.z, proposal = plane / 2, channel = plane % 2;
    const int output = (plane * cropSize + y) * cropSize + x;
    if (proposal >= result->proposals) {
        batch[output] = 0;
        return;
    }
    const Proposal& p = result->regions[proposal];
    batch[output] = pair[(channel * height + p.top + y) * width + p.left + x];
}

__global__ void areaHalfKernel(const float* pair, float* resized) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= width/2 || y >= height/2) return;
    const int a = (blockIdx.z * height + 2*y) * width + 2*x;
    resized[(blockIdx.z * height/2 + y) * (width/2) + x] =
        .25f * (pair[a] + pair[a+1] + pair[a+width] + pair[a+width+1]);
}

constexpr int outCols = scenario::direct ? width / stride : tileSide;
constexpr int outRows = scenario::direct ? height / stride : tileSide;
constexpr int outCells = outCols * outRows;
constexpr int detectorWidth = outCols * stride, detectorHeight = outRows * stride;

__device__ inline bool isDetectionMaximum(const float* plane, int cell, float score) {
    const int col = cell % outCols, row = cell / outCols;
    for (int y = max(0, row - 1); y <= min(row + 1, outRows - 1); ++y) {
        for (int x = max(0, col - 1); x <= min(col + 1, outCols - 1); ++x) {
            const int other = y * outCols + x;
            if (preferred({plane[other], other}, {score, cell})) return false;
        }
    }
    return true;
}

__device__ inline bool boxForCell(int id, float confidence, const float* offsets, const float* sizes,
                                  const Result* result, Detection& box) {
    const int crop = id / outCells, cell = id % outCells;
    const int first = crop * 2 * outCells + cell, second = first + outCells;
    float x = (cell % outCols + .5f + offsets[first]) * stride;
    float y = (cell / outCols + .5f + offsets[second]) * stride;
    if (!(x >= 0 && x < detectorWidth && y >= 0 && y < detectorHeight) ||
        !isfinite(sizes[first]) || !isfinite(sizes[second])) return false;
    const float halfW = .5f * exp2f(fminf(9.f, fmaxf(3.f, sizes[first])));
    const float halfH = .5f * exp2f(fminf(9.f, fmaxf(3.f, sizes[second])));
    if constexpr (!scenario::direct) {
        x += result->regions[crop].left;
        y += result->regions[crop].top;
    }
    box = {fmaxf(0.f, x - halfW), fmaxf(0.f, y - halfH),
           fminf(float(width), x + halfW), fminf(float(height), y + halfH), confidence,
           scenario::direct ? -1 : crop};
    return true;
}

__device__ inline bool overlaps(const Detection& a, const Detection& b) {
    const float intersection = fmaxf(0.f, fminf(a.x2, b.x2) - fmaxf(a.x1, b.x1)) *
                               fmaxf(0.f, fminf(a.y2, b.y2) - fmaxf(a.y1, b.y1));
    const float area = (a.x2 - a.x1) * (a.y2 - a.y1) + (b.x2 - b.x1) * (b.y2 - b.y1);
    return intersection > 0 && 2.f * intersection >= area - intersection; // IoU >= 0.50
}

// Every disjoint 2x2 tile contributes at most one 3x3 maximum (including score ties).
// Thus this bound contains every candidate, even on an adversarial score map.
constexpr int peakCapacity = (scenario::direct ? 1 : cropCount) * ((outCols+1)/2) * ((outRows+1)/2);
__global__ void decodeKernel(const float* probability, const float* offset, const float* size,
                             float threshold, Result* result) {
    __shared__ int candidateCount;
    __shared__ int ids[peakCapacity];
    __shared__ Peak warpResults[threads / 32];
    if (threadIdx.x == 0) candidateCount = 0;
    __syncthreads();
    const int cells = (scenario::direct ? 1 : result->proposals) * outCells;
    for (int id = threadIdx.x; id < cells; id += blockDim.x) {
        const float score = probability[id];
        const int cell = id % outCells;
        Detection candidate;
        if (isfinite(score) && score >= threshold && isDetectionMaximum(probability + id - cell, cell, score) &&
            boxForCell(id, score, offset, size, result, candidate)) {
            const int index = atomicAdd(&candidateCount, 1);
            ids[index] = id;
        }
    }
    __syncthreads();
    // Greedy global NMS across all three crops; candidates are compared in parallel.
    for (int rank = 0; rank < min(MaxBoxes, candidateCount); ++rank) {
        Peak best = emptyPeak();
        for (int j = threadIdx.x; j < candidateCount; j += blockDim.x) {
            const int id = ids[j];
            if (id >= 0 && preferred({probability[id], id}, best)) best = {probability[id], id};
        }
        best = blockBest(best, warpResults);
        if (best.score < 0) break;
        if (threadIdx.x == 0) {
            boxForCell(best.cell, best.score, offset, size, result, result->boxes[rank]);
            result->count = rank + 1;
        }
        __syncthreads();
        const Detection kept = result->boxes[rank];
        for (int j = threadIdx.x; j < candidateCount; j += blockDim.x) {
            const int id = ids[j];
            if (id < 0) continue;
            Detection candidate;
            if (id == best.cell || (boxForCell(id, probability[id], offset, size, result, candidate) &&
                                    overlaps(candidate, kept))) ids[j] = -1;
        }
        __syncthreads();
    }
}

}  // namespace

void initializeResult(const float* affine, Result* result, cudaStream_t stream) {
    initResult<<<1, 32, 0, stream>>>(affine, result);
}

void selectPeaks(const float* heat, const float* affine, Result* result, cudaStream_t stream) {
    initializeResult(affine, result, stream);
    for (int rank = 0; rank < cropCount; ++rank) {
        findTileWinners<<<peakBlocks, threads, 0, stream>>>(heat, result);
        appendWinner<<<1, threads, 0, stream>>>(result);
    }
}

void resizePairByHalf(const float* pair, float* resized, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid((width/2+31)/32, (height/2+7)/8, 2);
    areaHalfKernel<<<grid, block, 0, stream>>>(pair, resized);
}

void gatherCrops(const float* pair, const Result* result, float* batch, cudaStream_t stream) {
    const dim3 block(32, 8);
    const dim3 grid(cropSize / block.x, cropSize / block.y, 2 * cropCount);
    gatherKernel<<<grid, block, 0, stream>>>(pair, result, batch);
}

void decodeBoxes(const float* probability, const float* offset, const float* size, float threshold,
                 Result* result, cudaStream_t stream) {
    decodeKernel<<<1, threads, 0, stream>>>(probability, offset, size, threshold, result);
}

}  // namespace apollo
