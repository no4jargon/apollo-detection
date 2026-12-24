#include "apollo/green_selector.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>

namespace apollo {
namespace {

bool invert_mat3(const Mat3& m, Mat3& inv_out) {
    const double c00 = m[4] * m[8] - m[5] * m[7];
    const double c01 = m[5] * m[6] - m[3] * m[8];
    const double c02 = m[3] * m[7] - m[4] * m[6];
    const double det = m[0] * c00 + m[1] * c01 + m[2] * c02;
    if (std::abs(det) <= 1e-12) return false;
    const double inv_det = 1.0 / det;
    inv_out = {
        c00 * inv_det,
        (m[2] * m[7] - m[1] * m[8]) * inv_det,
        (m[1] * m[5] - m[2] * m[4]) * inv_det,
        c01 * inv_det,
        (m[0] * m[8] - m[2] * m[6]) * inv_det,
        (m[2] * m[3] - m[0] * m[5]) * inv_det,
        c02 * inv_det,
        (m[1] * m[6] - m[0] * m[7]) * inv_det,
        (m[0] * m[4] - m[1] * m[3]) * inv_det
    };
    return true;
}

}  // namespace

GreenSelector::GreenSelector(const GreenSelectorConfig& cfg) : cfg_(cfg) {}

void GreenSelector::reset() {
    tracks_.clear();
    next_track_id_ = 1;
    current_green_id_ = -1;
}

int GreenSelector::update(std::vector<BoundingBox>& boxes, const Mat3& h_prev_from_curr) {
    for (auto& b : boxes) {
        b.is_primary_green = false;
        b.track_id = -1;
    }

    // Map previous tracks into current frame coordinates via H_{curr<-prev} = H_{prev<-curr}^-1.
    Mat3 h_curr_from_prev{1,0,0, 0,1,0, 0,0,1};
    const bool has_inv = invert_mat3(h_prev_from_curr, h_curr_from_prev);

    struct PredictedTrack {
        size_t slot_idx;
        float pred_cx;
        float pred_cy;
    };
    std::vector<PredictedTrack> predicted;
    predicted.reserve(tracks_.size());
    for (size_t i = 0; i < tracks_.size(); ++i) {
        double px = tracks_[i].cx;
        double py = tracks_[i].cy;
        if (has_inv) {
            double wx = px, wy = py;
            if (CameraModel::apply_homography(h_curr_from_prev, px, py, wx, wy)) {
                px = wx;
                py = wy;
            }
        }
        predicted.push_back({i, static_cast<float>(px), static_cast<float>(py)});
    }

    // Collect non-bird indices sorted by descending confidence so highest confidence gets priority.
    std::vector<size_t> nonbird_indices;
    for (size_t i = 0; i < boxes.size(); ++i) {
        if (boxes[i].cls == ObjectClass::NON_BIRD) {
            nonbird_indices.push_back(i);
        }
    }
    std::sort(nonbird_indices.begin(), nonbird_indices.end(), [&](size_t a, size_t b) {
        return boxes[a].score > boxes[b].score;
    });

    std::vector<bool> track_matched(tracks_.size(), false);
    std::vector<TrackSlot> next_tracks;
    std::vector<std::pair<int32_t, size_t>> matched_box_for_track;

    const float max_dist_sq = cfg_.match_max_dist_px * cfg_.match_max_dist_px;
    for (size_t bi : nonbird_indices) {
        const float cx = boxes[bi].cx();
        const float cy = boxes[bi].cy();
        int best_pred = -1;
        float best_d2 = max_dist_sq;
        for (size_t pi = 0; pi < predicted.size(); ++pi) {
            if (track_matched[pi]) continue;
            const float dx = cx - predicted[pi].pred_cx;
            const float dy = cy - predicted[pi].pred_cy;
            const float d2 = dx * dx + dy * dy;
            if (d2 <= best_d2) {
                best_d2 = d2;
                best_pred = static_cast<int>(pi);
            }
        }
        TrackSlot slot{};
        if (best_pred >= 0) {
            track_matched[best_pred] = true;
            const TrackSlot& prev = tracks_[predicted[best_pred].slot_idx];
            slot.id = prev.id;
            slot.consecutive_hits = prev.consecutive_hits + 1;
        } else {
            slot.id = next_track_id_++;
            slot.consecutive_hits = 1;
        }
        slot.cx = cx;
        slot.cy = cy;
        slot.score = boxes[bi].score;
        slot.missed_pairs = 0;
        boxes[bi].track_id = slot.id;
        next_tracks.push_back(slot);
        matched_box_for_track.push_back({slot.id, bi});
    }

    // Keep unmatched tracks only if miss tolerance allows.
    for (size_t i = 0; i < tracks_.size(); ++i) {
        if (!track_matched[i] && tracks_[i].missed_pairs < cfg_.max_miss_pairs) {
            TrackSlot lost = tracks_[i];
            lost.cx = predicted[i].pred_cx;
            lost.cy = predicted[i].pred_cy;
            lost.missed_pairs += 1;
            next_tracks.push_back(lost);
        }
    }
    tracks_ = std::move(next_tracks);

    // Choose single highest-confidence eligible non-bird (streak >= min_consecutive_pairs) with hysteresis.
    int best_eligible_idx = -1;
    float best_eligible_score = -1.0f;
    int current_green_box_idx = -1;
    float current_green_score = -1.0f;

    for (const auto& entry : matched_box_for_track) {
        const int32_t tid = entry.first;
        const size_t bi = entry.second;
        auto it = std::find_if(tracks_.begin(), tracks_.end(), [tid](const TrackSlot& t) { return t.id == tid; });
        if (it == tracks_.end() || it->consecutive_hits < cfg_.min_consecutive_pairs) {
            continue;
        }
        if (tid == current_green_id_) {
            current_green_box_idx = static_cast<int>(bi);
            current_green_score = boxes[bi].score;
        }
        if (boxes[bi].score > best_eligible_score) {
            best_eligible_score = boxes[bi].score;
            best_eligible_idx = static_cast<int>(bi);
        }
    }

    if (best_eligible_idx < 0) {
        current_green_id_ = -1;
        return -1;
    }

    int winner_idx = best_eligible_idx;
    if (current_green_box_idx >= 0 &&
        best_eligible_score < current_green_score + cfg_.switch_hysteresis) {
        winner_idx = current_green_box_idx;
    }

    boxes[winner_idx].is_primary_green = true;
    current_green_id_ = boxes[winner_idx].track_id;
    return winner_idx;
}

}  // namespace apollo
