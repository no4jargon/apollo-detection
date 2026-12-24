#pragma once

#include "apollo/camera_model.hpp"
#include "apollo/types.hpp"

#include <array>
#include <vector>

namespace apollo {

struct BackendTiming {
    float preprocess_warp_ms = 0.0f;
    float w32_ms = 0.0f;
    float w48_ms = 0.0f;
    float mode2_ms = 0.0f;
};

class IInferenceBackend {
public:
    virtual ~IInferenceBackend() = default;

    // Run 9 paired full-frame inference (W32 + W48) warping prev into curr using h_prev_from_curr.
    virtual bool run9_pair(
        const GrayFrameView& prev,
        const GrayFrameView& curr,
        const Mat3& h_prev_from_curr,
        float score_threshold,
        float nms_iou,
        std::vector<BoundingBox>& out_boxes,
        BackendTiming& out_timing) = 0;

    // Mode-2 single-crop (`b1`) inference.
    virtual bool mode2_b1(
        const GrayFrameView& curr,
        const CropWindow& crop,
        float score_threshold,
        float nms_iou,
        std::vector<BoundingBox>& out_boxes,
        BackendTiming& out_timing) = 0;

    // Mode-2 three-crop (`b3`) inference for coasting search.
    virtual bool mode2_b3(
        const GrayFrameView& curr,
        const std::array<CropWindow, 3>& crops,
        float score_threshold,
        float nms_iou,
        std::vector<BoundingBox>& out_boxes,
        BackendTiming& out_timing) = 0;

    // Free Run 9 W32+W48 TRT engines/contexts/device buffers upon LAUNCH_COMMITTED.
    virtual void release_run9() = 0;

    // Query whether Run 9 engines/contexts remain resident in memory.
    virtual bool run9_loaded() const = 0;
};

#ifdef APOLLO_ENABLE_CUDA_TRT
std::unique_ptr<IInferenceBackend> create_trt_backend(const std::string& engine_dir);
#endif

}  // namespace apollo
