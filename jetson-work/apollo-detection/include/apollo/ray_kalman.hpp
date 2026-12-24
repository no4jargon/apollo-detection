#pragma once

#include "apollo/camera_model.hpp"
#include "apollo/config.hpp"
#include "apollo/types.hpp"

#include <array>
#include <vector>

namespace apollo {

struct TrackerStepResult {
    bool matched = false;
    bool saturated = false;
    bool out_of_fov = false;
    BoundingBox matched_box{};
    CropWindow next_crop{};
    std::array<float, 3> los_body_unit{0.0f, 0.0f, 0.0f};
    float azimuth_rad = 0.0f;
    float elevation_rad = 0.0f;
    std::array<float, 3> inertial_los_rate_ned{0.0f, 0.0f, 0.0f};
    std::array<float, 2> apparent_fov_frac{0.0f, 0.0f};
    float looming_rate_inv_s = 0.0f;
    std::array<float, 2> sigma_los_rad{0.0f, 0.0f};
    float confidence = 0.0f;
};

// 3D IMU-stabilized ray Kalman filter operating in camera/inertial bearing space
// with dynamic S x S Mode-2 crop ladder and b3 multi-crop coasting search.
class RayKalmanTracker {
public:
    RayKalmanTracker(const CameraModel& camera, const TrackerConfig& cfg);

    void reset();

    // Initialize filter state from a Run 9 bounding box at t_capture_ns.
    void initialize(const BoundingBox& seed_box, uint64_t t_capture_ns, const Mat3& r_ned_body);

    // Propagate inertial ray state to current frame timestamp using current body attitude.
    // Returns predicted pixel (u_pred, v_pred) and current 1-sigma pixel uncertainty.
    void predict(
        uint64_t t_capture_ns,
        const Mat3& r_ned_body,
        double& u_pred,
        double& v_pred,
        double& sigma_px_out,
        bool& in_fov_out);

    // Build 1 crop for normal LOCKED_MEASURED / PAD_HANDOFF_VERIFY (`b1`).
    CropWindow select_b1_crop(double u_pred, double v_pred, double sigma_px) const;

    // Build 3 overlapping/widened crops for LOCKED_COASTING (`b3`).
    std::array<CropWindow, 3> select_b3_crops(double u_pred, double v_pred, double sigma_px) const;

    // Associate detections inside the active crop(s) using class-agnostic
    // Mahalanobis kinematic gate + box size continuity, update Kalman state if matched
    // and not saturated, and output full telemetry bearing / LOS rates.
    TrackerStepResult update(
        const std::vector<BoundingBox>& candidates,
        uint64_t t_capture_ns,
        const Mat3& r_ned_body,
        const Vec3& omega_body_rad_s);

    bool initialized() const { return initialized_; }
    float pad_verify_speed_rad_s() const;
    int current_ladder_side() const { return current_side_; }

private:
    CropWindow clamp_square(double cx, double cy, int side) const;
    int pick_ladder_side(float b_smooth, double sigma_px) const;

    CameraModel camera_;
    TrackerConfig cfg_{};
    bool initialized_ = false;
    uint64_t last_t_ns_ = 0;

    // Inertial unit bearing ray in NED + angular rate in NED (rad/s)
    Vec3 ray_ned_{1.0, 0.0, 0.0};
    Vec3 rate_ned_{0.0, 0.0, 0.0};

    // Diagonal-ish 4-state azimuth/elevation tangent covariance [theta_x, theta_y, w_x, w_y]
    std::array<double, 16> p_{};

    float w_smooth_ = 20.0f;
    float h_smooth_ = 20.0f;
    float conf_smooth_ = 0.0f;
    float looming_rate_inv_s_ = 0.0f;
    int current_side_ = kMode2ContentSize;
    double last_u_pred_ = 960.0;
    double last_v_pred_ = 608.0;
    double last_sigma_px_ = 16.0;
};

}  // namespace apollo
