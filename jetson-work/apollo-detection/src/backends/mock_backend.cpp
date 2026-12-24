#include "mock_backend.hpp"

#include <algorithm>
#include <cmath>

namespace apollo {
namespace {

float box_iou(const BoundingBox& a, const BoundingBox& b) {
    const float ix1 = std::max(a.x1, b.x1);
    const float iy1 = std::max(a.y1, b.y1);
    const float ix2 = std::min(a.x2, b.x2);
    const float iy2 = std::min(a.y2, b.y2);
    const float iw = std::max(0.0f, ix2 - ix1);
    const float ih = std::max(0.0f, iy2 - iy1);
    const float inter = iw * ih;
    if (inter <= 0.0f) return 0.0f;
    const float area_a = std::max(0.0f, a.x2 - a.x1) * std::max(0.0f, a.y2 - a.y1);
    const float area_b = std::max(0.0f, b.x2 - b.x1) * std::max(0.0f, b.y2 - b.y1);
    return inter / std::max(1e-6f, area_a + area_b - inter);
}

}  // namespace

std::vector<BoundingBox> MockInferenceBackend::filter_and_nms(
    std::vector<BoundingBox> raw,
    float score_threshold,
    float nms_iou,
    bool class_aware) {
    raw.erase(
        std::remove_if(raw.begin(), raw.end(), [&](const BoundingBox& b) {
            return b.score < score_threshold || b.x2 <= b.x1 || b.y2 <= b.y1;
        }),
        raw.end());
    std::sort(raw.begin(), raw.end(), [](const BoundingBox& a, const BoundingBox& b) {
        return a.score > b.score;
    });
    std::vector<BoundingBox> kept;
    for (const auto& cand : raw) {
        bool suppressed = false;
        for (const auto& k : kept) {
            if (class_aware && k.cls != cand.cls) continue;
            if (box_iou(k, cand) >= nms_iou) {
                suppressed = true;
                break;
            }
        }
        if (!suppressed) {
            kept.push_back(cand);
        }
    }
    return kept;
}

bool MockInferenceBackend::run9_pair(
    const GrayFrameView& prev,
    const GrayFrameView& curr,
    const Mat3& h_prev_from_curr,
    float score_threshold,
    float nms_iou,
    std::vector<BoundingBox>& out_boxes,
    BackendTiming& out_timing) {
    if (!run9_loaded_) return false;
    history_.push_back({MockInferenceRecord::Kind::RUN9, curr.frame_id, {}});
    out_timing = {0.4f, 120.0f, 131.0f, 0.0f};
    std::vector<BoundingBox> raw = run9_fn_ ? run9_fn_(prev, curr, h_prev_from_curr) : std::vector<BoundingBox>{};
    out_boxes = filter_and_nms(std::move(raw), score_threshold, nms_iou, false);
    return true;
}

bool MockInferenceBackend::mode2_b1(
    const GrayFrameView& curr,
    const CropWindow& crop,
    float score_threshold,
    float nms_iou,
    std::vector<BoundingBox>& out_boxes,
    BackendTiming& out_timing) {
    history_.push_back({MockInferenceRecord::Kind::MODE2_B1, curr.frame_id, crop});
    out_timing = {0.2f, 0.0f, 0.0f, 14.5f};
    std::vector<BoundingBox> raw = mode2_b1_fn_ ? mode2_b1_fn_(curr, crop) : std::vector<BoundingBox>{};
    out_boxes = filter_and_nms(std::move(raw), score_threshold, nms_iou, true);
    return true;
}

bool MockInferenceBackend::mode2_b3(
    const GrayFrameView& curr,
    const std::array<CropWindow, 3>& crops,
    float score_threshold,
    float nms_iou,
    std::vector<BoundingBox>& out_boxes,
    BackendTiming& out_timing) {
    history_.push_back({MockInferenceRecord::Kind::MODE2_B3, curr.frame_id, crops[0]});
    out_timing = {0.45f, 0.0f, 0.0f, 41.3f};
    std::vector<BoundingBox> raw = mode2_b3_fn_ ? mode2_b3_fn_(curr, crops) : std::vector<BoundingBox>{};
    out_boxes = filter_and_nms(std::move(raw), score_threshold, nms_iou, true);
    return true;
}

}  // namespace apollo
