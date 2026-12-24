#pragma once
#include "geometry.hpp"
#include <cuda_runtime.h>
#include <cstdint>

namespace gray {
void resizeFrame(const uint8_t*, uint8_t* intermediate, float* image,
                 const AxisTap* x, const AxisTap* y, cudaStream_t);
void selectPeaks(const float* heat, Result*, cudaStream_t);
void gatherCrops(const uint8_t*, const Result*, uint8_t* intermediate, float* image,
                 const AxisTap* cropAxis, CropMode, cudaStream_t);
void postprocess(const float* candidates, Result*, CropMode, float threshold, float iou, cudaStream_t);
}
