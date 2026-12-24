#pragma once

#include "apollo/camera_model.hpp"
#include "apollo/config.hpp"
#include "apollo/types.hpp"

#include <vector>

namespace apollo {

// Maintains 2-pair stability and switch hysteresis for highlighting the single
// highest-confidence non-bird detection in green during PRE_LAUNCH_ACQUIRE.
class GreenSelector {
public:
    explicit GreenSelector(const GreenSelectorConfig& cfg = GreenSelectorConfig{});

    void reset();

    // Mutates `boxes` in-place (assigning `track_id` and `is_primary_green`),
    // and returns the index of the primary green box (or -1 if none eligible yet).
    // `h_prev_from_curr` maps current pixels to previous pixels; its inverse
    // predicts where previous detections land in the current frame.
    int update(std::vector<BoundingBox>& boxes, const Mat3& h_prev_from_curr);

private:
    struct TrackSlot {
        int32_t id = 0;
        float cx = 0.0f;
        float cy = 0.0f;
        float score = 0.0f;
        int consecutive_hits = 0;
        int missed_pairs = 0;
    };

    GreenSelectorConfig cfg_{};
    std::vector<TrackSlot> tracks_;
    int32_t next_track_id_ = 1;
    int32_t current_green_id_ = -1;
};

}  // namespace apollo
