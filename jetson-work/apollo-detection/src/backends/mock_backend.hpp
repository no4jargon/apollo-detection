#pragma once

#include "apollo/inference_backend.hpp"

#include <functional>
#include <vector>

namespace apollo {

struct MockInferenceRecord {
    enum class Kind { RUN9, MODE2_B1, MODE2_B3 };
    Kind kind;
    uint64_t frame_id = 0;
    CropWindow crop{};
};

// Deterministic programmable backend for macOS/Linux unit & integration tests.
class MockInferenceBackend final : public IInferenceBackend {
public:
    using Run9Fn = std::function<std::vector<BoundingBox>(const GrayFrameView& prev, const GrayFrameView& curr, const Mat3& h)>;
    using Mode2B1Fn = std::function<std::vector<BoundingBox>(const GrayFrameView& curr, const CropWindow& crop)>;
    using Mode2B3Fn = std::function<std::vector<BoundingBox>(const GrayFrameView& curr, const std::array<CropWindow, 3>& crops)>;

    void set_run9_fn(Run9Fn fn) { run9_fn_ = std::move(fn); }
    void set_mode2_b1_fn(Mode2B1Fn fn) { mode2_b1_fn_ = std::move(fn); }
    void set_mode2_b3_fn(Mode2B3Fn fn) { mode2_b3_fn_ = std::move(fn); }

    bool run9_pair(
        const GrayFrameView& prev,
        const GrayFrameView& curr,
        const Mat3& h_prev_from_curr,
        float score_threshold,
        float nms_iou,
        std::vector<BoundingBox>& out_boxes,
        BackendTiming& out_timing) override;

    bool mode2_b1(
        const GrayFrameView& curr,
        const CropWindow& crop,
        float score_threshold,
        float nms_iou,
        std::vector<BoundingBox>& out_boxes,
        BackendTiming& out_timing) override;

    bool mode2_b3(
        const GrayFrameView& curr,
        const std::array<CropWindow, 3>& crops,
        float score_threshold,
        float nms_iou,
        std::vector<BoundingBox>& out_boxes,
        BackendTiming& out_timing) override;

    void release_run9() override { run9_loaded_ = false; ++release_count_; }
    bool run9_loaded() const override { return run9_loaded_; }
    void reload_run9_for_test() { run9_loaded_ = true; }

    int release_count() const { return release_count_; }
    const std::vector<MockInferenceRecord>& history() const { return history_; }
    void clear_history() { history_.clear(); }

private:
    static std::vector<BoundingBox> filter_and_nms(
        std::vector<BoundingBox> raw,
        float score_threshold,
        float nms_iou,
        bool class_aware);

    bool run9_loaded_ = true;
    int release_count_ = 0;
    Run9Fn run9_fn_;
    Mode2B1Fn mode2_b1_fn_;
    Mode2B3Fn mode2_b3_fn_;
    std::vector<MockInferenceRecord> history_;
};

}  // namespace apollo
