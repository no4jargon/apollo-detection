#pragma once

#include "apollo/types.hpp"

#ifdef APOLLO_ENABLE_CUDA_TRT
#include <cuda_runtime.h>
#endif

#include <cstdint>

namespace apollo {

constexpr int kRun9MaxProposals = 3;
constexpr int kRun9MaxBoxes = 128;
constexpr int kMode2CandidatesPerCrop = 50;
constexpr int kMode2MaxBoxes = 3 * kMode2CandidatesPerCrop;

struct GpuProposal {
    int x = 0;
    int y = 0;
    int left = 0;
    int top = 0;
    float score = 0.0f;
    int cls = 1;
};

struct GpuBox {
    float x1 = 0.0f;
    float y1 = 0.0f;
    float x2 = 0.0f;
    float y2 = 0.0f;
    float score = 0.0f;
    float class_conf = 1.0f;
    int cls = 1;
    int crop = 0;
};

struct GpuRun9Result {
    int proposals = 0;
    int count = 0;
    GpuProposal regions[kRun9MaxProposals]{};
    GpuBox boxes[kRun9MaxBoxes]{};
};

struct GpuMode2Result {
    int count = 0;
    GpuBox boxes[kMode2MaxBoxes]{};
};

#ifdef APOLLO_ENABLE_CUDA_TRT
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
    cudaStream_t stream);

void launch_w32_select_peaks(
    const float* heatmap_probs_2ch,
    const uint8_t* warp_valid_mask,
    int width,
    int height,
    GpuRun9Result* result_dev,
    cudaStream_t stream);

void launch_w48_gather_crops(
    const float* pair_dev,
    int width,
    int height,
    const GpuRun9Result* result_dev,
    float* w48_batch_out,
    cudaStream_t stream);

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
    cudaStream_t stream);

void launch_mode2_pack_crops(
    const uint8_t* curr_dev,
    int curr_stride,
    int frame_w,
    int frame_h,
    const CropWindow* crops_dev,
    int batch_size,
    float* model_input_out,
    cudaStream_t stream);

void launch_mode2_decode_nms(
    const float* candidates,
    const CropWindow* crops_dev,
    int batch_size,
    int frame_w,
    int frame_h,
    float score_threshold,
    float nms_iou,
    GpuMode2Result* result_dev,
    cudaStream_t stream);
#endif

}  // namespace apollo
