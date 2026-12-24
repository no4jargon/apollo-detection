#pragma once

#include "apollo/config.hpp"

#include <array>

namespace apollo {

using Mat3 = std::array<double, 9>;
using Vec3 = std::array<double, 3>;

class CameraModel {
public:
    explicit CameraModel(const CameraIntrinsicsConfig& cfg = CameraIntrinsicsConfig{});

    const CameraIntrinsicsConfig& config() const { return cfg_; }

    // Undistort pixel (u, v) and return unit ray in camera optical frame (+X right, +Y down, +Z forward).
    Vec3 pixel_to_cam_unit(double u, double v) const;

    // Project camera optical ray (+Z > 0) back into distorted pixel (u, v). Returns false if behind camera.
    bool cam_ray_to_pixel(const Vec3& ray_cam, double& u_out, double& v_out) const;

    // Transform camera optical vector to body FRD vector and vice versa.
    Vec3 cam_to_body(const Vec3& v_cam) const;
    Vec3 body_to_cam(const Vec3& v_body) const;

    // Compute 3x3 rotation delta_R_cam(prev <- curr) from two NED<-body quaternions (w, x, y, z).
    Mat3 compute_delta_r_cam_prev_from_curr(
        const std::array<double, 4>& q_ned_body_prev,
        const std::array<double, 4>& q_ned_body_curr) const;

    // Compute pixel-space backward homography H = K * dR_prev_from_curr * K^-1
    // mapping current pixel (x, y, 1)^T to previous pixel (px, py, w)^T.
    Mat3 compute_homography_prev_from_curr(const Mat3& delta_r_cam_prev_from_curr) const;

    // Project a pixel through row-major 3x3 homography H. Returns false if w <= 1e-6.
    static bool apply_homography(const Mat3& h, double x, double y, double& out_x, double& out_y);

    // Body FRD unit vector -> azimuth (+right, rad) and spherical elevation (+up, rad).
    static void body_unit_to_az_el(const Vec3& v_body, float& az_rad, float& el_rad);

    // Quaternion (w, x, y, z) -> row-major 3x3 rotation matrix.
    static Mat3 quat_to_mat3(const std::array<double, 4>& q);
    static Mat3 mat3_mul(const Mat3& a, const Mat3& b);
    static Mat3 mat3_transpose(const Mat3& m);
    static Vec3 mat3_vec(const Mat3& m, const Vec3& v);
    static Vec3 normalize(const Vec3& v);

private:
    CameraIntrinsicsConfig cfg_{};
    Mat3 r_body_cam_{};
    Mat3 r_cam_body_{};
    Mat3 k_{};
    Mat3 k_inv_{};
};

}  // namespace apollo
