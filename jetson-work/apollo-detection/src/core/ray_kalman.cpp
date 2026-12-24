#include "apollo/ray_kalman.hpp"

#include <algorithm>
#include <cmath>
#include <limits>

namespace apollo {
namespace {

double dot3(const Vec3& a, const Vec3& b) {
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
}

Vec3 cross3(const Vec3& a, const Vec3& b) {
    return {
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0]
    };
}

void make_tangent_basis(const Vec3& ray, Vec3& e1, Vec3& e2) {
    const Vec3 ref = (std::abs(ray[2]) < 0.9) ? Vec3{0.0, 0.0, 1.0} : Vec3{1.0, 0.0, 0.0};
    e1 = CameraModel::normalize(cross3(ref, ray));
    e2 = CameraModel::normalize(cross3(ray, e1));
}

}  // namespace

RayKalmanTracker::RayKalmanTracker(const CameraModel& camera, const TrackerConfig& cfg)
    : camera_(camera), cfg_(cfg) {
    reset();
}

void RayKalmanTracker::reset() {
    initialized_ = false;
    last_t_ns_ = 0;
    ray_ned_ = {1.0, 0.0, 0.0};
    rate_ned_ = {0.0, 0.0, 0.0};
    p_.fill(0.0);
    w_smooth_ = 20.0f;
    h_smooth_ = 20.0f;
    conf_smooth_ = 0.0f;
    looming_rate_inv_s_ = 0.0f;
    current_side_ = cfg_.crop_ladder.empty() ? kMode2ContentSize : cfg_.crop_ladder.front();
    last_u_pred_ = camera_.config().cx;
    last_v_pred_ = camera_.config().cy;
    last_sigma_px_ = 16.0;
}

void RayKalmanTracker::initialize(
    const BoundingBox& seed_box,
    uint64_t t_capture_ns,
    const Mat3& r_ned_body) {
    reset();
    const Vec3 r_cam = camera_.pixel_to_cam_unit(seed_box.cx(), seed_box.cy());
    const Vec3 r_body = camera_.cam_to_body(r_cam);
    ray_ned_ = CameraModel::normalize(CameraModel::mat3_vec(r_ned_body, r_body));
    rate_ned_ = {0.0, 0.0, 0.0};

    const double f_avg = 0.5 * (camera_.config().fx + camera_.config().fy);
    const double init_pos_rad = 16.0 / std::max(f_avg, 1.0);
    const double init_pos_var = init_pos_rad * init_pos_rad;
    const double init_rate_var = 0.25 * 0.25;

    // Two decoupled 2x2 blocks in p_ indices [0..3] and [4..7]
    p_[0] = init_pos_var;
    p_[3] = init_rate_var;
    p_[4] = init_pos_var;
    p_[7] = init_rate_var;

    w_smooth_ = std::max(4.0f, seed_box.width());
    h_smooth_ = std::max(4.0f, seed_box.height());
    conf_smooth_ = seed_box.score;
    looming_rate_inv_s_ = 0.0f;
    last_t_ns_ = t_capture_ns;
    last_u_pred_ = seed_box.cx();
    last_v_pred_ = seed_box.cy();
    last_sigma_px_ = 16.0;
    current_side_ = pick_ladder_side(std::max(w_smooth_, h_smooth_), last_sigma_px_);
    initialized_ = true;
}

CropWindow RayKalmanTracker::clamp_square(double cx, double cy, int side) const {
    const int fw = camera_.config().width;
    const int fh = camera_.config().height;
    const int s = std::clamp(side, kMode2ContentSize, std::min(fw, fh));
    const int left = std::clamp(static_cast<int>(std::llround(cx - 0.5 * s)), 0, fw - s);
    const int top = std::clamp(static_cast<int>(std::llround(cy - 0.5 * s)), 0, fh - s);
    return {left, top, s};
}

int RayKalmanTracker::pick_ladder_side(float b_smooth, double sigma_px) const {
    const auto& ladder = cfg_.crop_ladder;
    const double s_raw = std::clamp(
        static_cast<double>(cfg_.crop_scale_factor) * b_smooth + 2.0 * sigma_px,
        static_cast<double>(ladder.front()),
        static_cast<double>(ladder.back()));

    // Hysteresis around current rung to prevent oscillation near rung boundaries.
    if (current_side_ >= ladder.front() && current_side_ <= ladder.back()) {
        const double lo = current_side_ * (1.0 - cfg_.crop_hysteresis_frac);
        const double hi = current_side_ * (1.0 + cfg_.crop_hysteresis_frac);
        if (s_raw >= lo && s_raw <= hi) {
            return current_side_;
        }
    }
    for (int rung : ladder) {
        if (static_cast<double>(rung) >= s_raw) {
            return rung;
        }
    }
    return ladder.back();
}

void RayKalmanTracker::predict(
    uint64_t t_capture_ns,
    const Mat3& r_ned_body,
    double& u_pred,
    double& v_pred,
    double& sigma_px_out,
    bool& in_fov_out) {
    if (!initialized_) {
        u_pred = camera_.config().cx;
        v_pred = camera_.config().cy;
        sigma_px_out = 16.0;
        in_fov_out = false;
        return;
    }

    double dt = 0.0;
    if (t_capture_ns > last_t_ns_) {
        dt = std::min(0.25, static_cast<double>(t_capture_ns - last_t_ns_) * 1e-9);
    }

    if (dt > 0.0) {
        ray_ned_ = CameraModel::normalize({
            ray_ned_[0] + dt * rate_ned_[0],
            ray_ned_[1] + dt * rate_ned_[1],
            ray_ned_[2] + dt * rate_ned_[2]
        });
        const double radial = dot3(ray_ned_, rate_ned_);
        for (int i = 0; i < 3; ++i) {
            rate_ned_[i] -= radial * ray_ned_[i];
        }

        const double q_pos = cfg_.process_noise_ray_rad_s * cfg_.process_noise_ray_rad_s * dt;
        const double q_vel = cfg_.process_noise_rate_rad_s2 * cfg_.process_noise_rate_rad_s2 * dt;
        for (int axis = 0; axis < 2; ++axis) {
            const int o = axis * 4;
            const double p00 = p_[o + 0];
            const double p01 = p_[o + 1];
            const double p10 = p_[o + 2];
            const double p11 = p_[o + 3];
            p_[o + 0] = p00 + dt * (p10 + p01) + dt * dt * p11 + q_pos;
            p_[o + 1] = p01 + dt * p11;
            p_[o + 2] = p10 + dt * p11;
            p_[o + 3] = p11 + q_vel;
        }
        last_t_ns_ = t_capture_ns;
    }

    const Mat3 r_body_ned = CameraModel::mat3_transpose(r_ned_body);
    const Vec3 ray_body = CameraModel::mat3_vec(r_body_ned, ray_ned_);
    const Vec3 ray_cam = camera_.body_to_cam(ray_body);
    const bool ok = camera_.cam_ray_to_pixel(ray_cam, u_pred, v_pred);

    const double f_avg = 0.5 * (camera_.config().fx + camera_.config().fy);
    const double max_var = std::max(p_[0], p_[4]);
    sigma_px_out = std::clamp(std::sqrt(std::max(0.0, max_var)) * f_avg, 4.0, 250.0);

    in_fov_out = ok &&
                 u_pred >= -4.0 && u_pred < static_cast<double>(camera_.config().width) + 4.0 &&
                 v_pred >= -4.0 && v_pred < static_cast<double>(camera_.config().height) + 4.0;
    last_u_pred_ = u_pred;
    last_v_pred_ = v_pred;
    last_sigma_px_ = sigma_px_out;
}

CropWindow RayKalmanTracker::select_b1_crop(double u_pred, double v_pred, double sigma_px) const {
    const int side = pick_ladder_side(std::max(w_smooth_, h_smooth_), sigma_px);
    return clamp_square(u_pred, v_pred, side);
}

std::array<CropWindow, 3> RayKalmanTracker::select_b3_crops(
    double u_pred,
    double v_pred,
    double sigma_px) const {
    const auto& ladder = cfg_.crop_ladder;
    const int base_side = pick_ladder_side(std::max(w_smooth_, h_smooth_), sigma_px);
    size_t idx = 0;
    while (idx + 1 < ladder.size() && ladder[idx] < base_side) {
        ++idx;
    }
    const size_t wide_idx = std::min(idx + 2, ladder.size() - 1);
    const size_t lead_idx = std::min(idx + 1, ladder.size() - 1);

    // Compute approximate pixel velocity from inertial rate for Crop 2 lead shift.
    const double f_avg = 0.5 * (camera_.config().fx + camera_.config().fy);
    const double speed_rad = std::sqrt(dot3(rate_ned_, rate_ned_));
    double lead_dx = 0.0;
    double lead_dy = 0.0;
    if (speed_rad > 0.02) {
        const double lead_px = std::clamp(speed_rad * f_avg * 0.15, 32.0, 0.35 * ladder[lead_idx]);
        // Tangent fallback shift in x/y along current offset when projected velocity small
        lead_dx = lead_px;
    } else {
        lead_dx = -0.25 * ladder[lead_idx];
        lead_dy = -0.25 * ladder[lead_idx];
    }

    return {
        clamp_square(u_pred, v_pred, ladder[idx]),
        clamp_square(u_pred, v_pred, ladder[wide_idx]),
        clamp_square(u_pred + lead_dx, v_pred + lead_dy, ladder[lead_idx])
    };
}

TrackerStepResult RayKalmanTracker::update(
    const std::vector<BoundingBox>& candidates,
    uint64_t t_capture_ns,
    const Mat3& r_ned_body,
    const Vec3& /*omega_body_rad_s*/) {
    TrackerStepResult res{};
    if (!initialized_) {
        return res;
    }

    double dt_since_prev = 0.0;
    if (t_capture_ns > last_t_ns_) {
        dt_since_prev = std::min(0.25, static_cast<double>(t_capture_ns - last_t_ns_) * 1e-9);
        double u_tmp = 0.0, v_tmp = 0.0, s_tmp = 0.0;
        bool in_fov = false;
        predict(t_capture_ns, r_ned_body, u_tmp, v_tmp, s_tmp, in_fov);
        res.out_of_fov = !in_fov;
    } else {
        const Mat3 r_body_ned = CameraModel::mat3_transpose(r_ned_body);
        const Vec3 ray_cam = camera_.body_to_cam(CameraModel::mat3_vec(r_body_ned, ray_ned_));
        double u_tmp = 0.0, v_tmp = 0.0;
        const bool ok = camera_.cam_ray_to_pixel(ray_cam, u_tmp, v_tmp);
        res.out_of_fov = !ok ||
                         u_tmp < -4.0 || u_tmp >= static_cast<double>(camera_.config().width) + 4.0 ||
                         v_tmp < -4.0 || v_tmp >= static_cast<double>(camera_.config().height) + 4.0;
    }

    Vec3 e1{}, e2{};
    make_tangent_basis(ray_ned_, e1, e2);
    const double f_avg = 0.5 * (camera_.config().fx + camera_.config().fy);
    const double r_meas = std::pow(cfg_.meas_noise_px / std::max(f_avg, 1.0), 2);
    const double s0 = p_[0] + r_meas;
    const double s1 = p_[4] + r_meas;

    // Class-agnostic association: gate purely on Mahalanobis ray distance + box size continuity.
    int best_idx = -1;
    double best_cost = std::numeric_limits<double>::infinity();
    double best_y0 = 0.0;
    double best_y1 = 0.0;

    for (size_t i = 0; i < candidates.size(); ++i) {
        const auto& b = candidates[i];
        const Vec3 ray_cand_cam = camera_.pixel_to_cam_unit(b.cx(), b.cy());
        const Vec3 ray_cand_ned = CameraModel::normalize(
            CameraModel::mat3_vec(r_ned_body, camera_.cam_to_body(ray_cand_cam)));
        const Vec3 diff{
            ray_cand_ned[0] - ray_ned_[0],
            ray_cand_ned[1] - ray_ned_[1],
            ray_cand_ned[2] - ray_ned_[2]
        };
        const double y0 = dot3(diff, e1);
        const double y1 = dot3(diff, e2);
        const double maha_sq = (y0 * y0) / s0 + (y1 * y1) / s1;
        if (maha_sq > cfg_.gate_mahalanobis_sq) {
            continue;
        }

        const float bw = std::max(b.width(), 12.0f);
        const float bh = std::max(b.height(), 12.0f);
        const float sw = std::max(w_smooth_, 12.0f);
        const float sh = std::max(h_smooth_, 12.0f);
        const float wr = std::max(bw / sw, sw / bw);
        const float hr = std::max(bh / sh, sh / bh);
        if (wr > cfg_.max_size_ratio || hr > cfg_.max_size_ratio) {
            continue;
        }

        const double cost = maha_sq - 2.0 * static_cast<double>(b.score);
        if (cost < best_cost) {
            best_cost = cost;
            best_idx = static_cast<int>(i);
            best_y0 = y0;
            best_y1 = y1;
        }
    }

    const float fw = static_cast<float>(camera_.config().width);
    const float fh = static_cast<float>(camera_.config().height);

    if (best_idx >= 0) {
        const auto& m = candidates[best_idx];
        res.matched = true;
        res.matched_box = m;
        res.matched_box.is_primary_green = true;

        const bool clips_h = (m.x1 <= 2.0f && m.x2 >= fw - 2.0f);
        const bool clips_v = (m.y1 <= 2.0f && m.y2 >= fh - 2.0f);
        const float cand_fov_h = m.width() / fw;
        const float cand_fov_v = m.height() / fh;
        const float smooth_fov_h = w_smooth_ / fw;
        const float smooth_fov_v = h_smooth_ / fh;

        if (clips_h || clips_v ||
            std::max(cand_fov_h, cand_fov_v) >= cfg_.saturation_fov_frac ||
            std::max(smooth_fov_h, smooth_fov_v) >= cfg_.saturation_fov_frac) {
            // SATURATED_TERMINAL: freeze vision innovations so clipped box edges cannot corrupt LOS rate.
            res.saturated = true;
        } else {
            // Kalman update along tangent axes e1, e2
            const double y[2] = {best_y0, best_y1};
            double d_theta[2] = {0.0, 0.0};
            double d_rate[2] = {0.0, 0.0};
            for (int axis = 0; axis < 2; ++axis) {
                const int o = axis * 4;
                const double s = p_[o + 0] + r_meas;
                const double k0 = p_[o + 0] / s;
                const double k1 = p_[o + 2] / s;
                d_theta[axis] = k0 * y[axis];
                d_rate[axis] = k1 * y[axis];
                const double p00 = p_[o + 0];
                const double p01 = p_[o + 1];
                p_[o + 0] = std::max(1e-10, (1.0 - k0) * p00);
                p_[o + 1] = (1.0 - k0) * p01;
                p_[o + 2] = p_[o + 2] - k1 * p00;
                p_[o + 3] = std::max(1e-10, p_[o + 3] - k1 * p01);
            }
            ray_ned_ = CameraModel::normalize({
                ray_ned_[0] + d_theta[0] * e1[0] + d_theta[1] * e2[0],
                ray_ned_[1] + d_theta[0] * e1[1] + d_theta[1] * e2[1],
                ray_ned_[2] + d_theta[0] * e1[2] + d_theta[1] * e2[2]
            });
            for (int i = 0; i < 3; ++i) {
                rate_ned_[i] += d_rate[0] * e1[i] + d_rate[1] * e2[i];
            }
            const double radial = dot3(ray_ned_, rate_ned_);
            for (int i = 0; i < 3; ++i) {
                rate_ned_[i] -= radial * ray_ned_[i];
            }

            const float prev_span = std::max(w_smooth_, h_smooth_);
            w_smooth_ = 0.65f * w_smooth_ + 0.35f * m.width();
            h_smooth_ = 0.65f * h_smooth_ + 0.35f * m.height();
            conf_smooth_ = 0.60f * conf_smooth_ + 0.40f * m.score;

            const float next_span = std::max(w_smooth_, h_smooth_);
            if (dt_since_prev > 1e-4 && (w_smooth_ / fw) > cfg_.looming_min_fov_frac) {
                const float inst_loom = (next_span - prev_span) /
                    (std::max(prev_span, 1.0f) * static_cast<float>(dt_since_prev));
                looming_rate_inv_s_ = 0.7f * looming_rate_inv_s_ + 0.3f * inst_loom;
            }
            current_side_ = pick_ladder_side(next_span, last_sigma_px_);
        }
    } else {
        conf_smooth_ *= 0.90f;
    }

    const Mat3 r_body_ned = CameraModel::mat3_transpose(r_ned_body);
    const Vec3 los_body = CameraModel::normalize(CameraModel::mat3_vec(r_body_ned, ray_ned_));
    res.los_body_unit = {
        static_cast<float>(los_body[0]),
        static_cast<float>(los_body[1]),
        static_cast<float>(los_body[2])
    };
    CameraModel::body_unit_to_az_el(los_body, res.azimuth_rad, res.elevation_rad);
    res.inertial_los_rate_ned = {
        static_cast<float>(rate_ned_[0]),
        static_cast<float>(rate_ned_[1]),
        static_cast<float>(rate_ned_[2])
    };
    res.apparent_fov_frac = {w_smooth_ / fw, h_smooth_ / fh};
    res.looming_rate_inv_s = looming_rate_inv_s_;
    res.sigma_los_rad = {
        static_cast<float>(std::sqrt(std::max(0.0, p_[0]))),
        static_cast<float>(std::sqrt(std::max(0.0, p_[4])))
    };
    res.confidence = conf_smooth_;

    double u_next = last_u_pred_;
    double v_next = last_v_pred_;
    const Vec3 ray_cam = camera_.body_to_cam(los_body);
    camera_.cam_ray_to_pixel(ray_cam, u_next, v_next);
    const double sigma_px = std::clamp(
        std::sqrt(std::max(p_[0], p_[4])) * f_avg, 4.0, 250.0);
    res.next_crop = select_b1_crop(u_next, v_next, sigma_px);
    return res;
}

float RayKalmanTracker::pad_verify_speed_rad_s() const {
    return static_cast<float>(std::sqrt(dot3(rate_ned_, rate_ned_)));
}

}  // namespace apollo
