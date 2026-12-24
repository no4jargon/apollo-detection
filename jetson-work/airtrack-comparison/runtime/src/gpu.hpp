#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace apollo {
constexpr int MaxBoxes = 128;
struct Proposal { int x, y, left, top; float score; };
struct Detection { float x1, y1, x2, y2, score; int crop; };
struct Result {
    int proposals, count;
    Proposal regions[3];
    Detection boxes[MaxBoxes];
    float affine[6];
};

void prepMotion(const uint8_t* previous, const uint8_t* current, float* input, cudaStream_t stream);
void fitMotion(const float* samples, float* matrix, cudaStream_t stream);
void warpPair(const uint8_t* previous, const uint8_t* current, const float* matrix, float* pair, cudaStream_t stream);
void resizePairByHalf(const float* pair, float* resized, cudaStream_t stream);
void initializeResult(const float* affine, Result* result, cudaStream_t stream);
void selectPeaks(const float* heat, const float* affine, Result* result, cudaStream_t stream);
void gatherCrops(const float* pair, const Result* result, float* batch, cudaStream_t stream);
void decodeBoxes(const float* probability, const float* offset, const float* size, float threshold, Result* result, cudaStream_t stream);
}
