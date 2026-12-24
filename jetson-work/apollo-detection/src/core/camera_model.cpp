#include "apollo/camera_model.hpp"

#include <algorithm>
#include <cmath>

namespace apollo {

CameraModel::CameraModel(const CameraIntrinsicsConfig& cfg)
    : cfg_(cfg), r_body_cam_(cfg.r_body_cam), r_cam_body_(mat3_transpose(cfg.r_body_cam)) {
    k_ = {
        cfg_.fx, 0.0, cfg_.cx,
        0.0, cfg_.fy, cfg_.cy,
        0.0, 0.0, 1.0
    };
    k_inv_ = {
        1.0 / cfg_.fx, 0.0, -cfg_.cx / cfg_.fx,
        0.0, 1.0 / cfg_.fy, -cfg_.cy / cfg_.fy,
        0.0, 0.0, 1.0
    };
}

Vec3 CameraModel::pixel_to_cam_unit(double u, double v) const {
    const double xd = (u - cfg_.cx) / cfg_.fx;
    const double yd = (v - cfg_.cy) / cfg_.fy;

    double x = xd;
    double y = yd;
    const double k1 = cfg_.dist_coeffs[0];
    const double k2 = cfg_.dist_coeffs[1];
    const double p1 = cfg_.dist_coeffs[2];
    const double p2 = cfg_.dist_coeffs[3];
    const double k3 = cfg_.dist_coeffs[4];

    if (k1 != 0.0 || k2 != 0.0 || p1 != 0.0 || p2 != 0.0 || k3 != 0.0) {
        for (int iter = 0; iter < 5; ++iter) {
            const double r2 = x * x + y * y;
            const double radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
            const double dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
            const double dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
            x = (xd - dx) / radial;
            y = (yd - dy) / radial;
        }
    }
    return normalize({x, y, 1.0});
}

bool CameraModel::cam_ray_to_pixel(const Vec3& ray_cam, double& u_out, double& v_out) const {
    if (ray_cam[2] <= 1e-6) {
        return false;
    }
    const double x = ray_cam[0] / ray_cam[2];
    const double y = ray_cam[1] / ray_cam[2];
    const double r2 = x * x + y * y;
    const double k1 = cfg_.dist_coeffs[0];
    const double k2 = cfg_.dist_coeffs[1];
    const double p1 = cfg_.dist_coeffs[2];
    const double p2 = cfg_.dist_coeffs[3];
    const double k3 = cfg_.dist_coeffs[4];
    const double radial = 1.0 + r2 * (k1 + r2 * (k2 + r2 * k3));
    const double xd = x * radial + 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x);
    const double yd = y * radial + p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y;
    u_out = cfg_.fx * xd + cfg_.cx;
    v_out = cfg_.fy * yd + cfg_.cy;
    return std::isfinite(u_out) && std::isfinite(v_out);
}

Vec3 CameraModel::cam_to_body(const Vec3& v_cam) const {
    return mat3_vec(r_body_cam_, v_cam);
}

Vec3 CameraModel::body_to_cam(const Vec3& v_body) const {
    return mat3_vec(r_cam_body_, v_body);
}

Mat3 CameraModel::compute_delta_r_cam_prev_from_curr(
    const std::array<double, 4>& q_ned_body_prev,
    const std::array<double, 4>& q_ned_body_curr) const {
    const Mat3 r_ned_cam_prev = mat3_mul(quat_to_mat3(q_ned_body_prev), r_body_cam_);
    const Mat3 r_ned_cam_curr = mat3_mul(quat_to_mat3(q_ned_body_curr), r_body_cam_);
    return mat3_mul(mat3_transpose(r_ned_cam_prev), r_ned_cam_curr);
}

Mat3 CameraModel::compute_homography_prev_from_curr(const Mat3& delta_r_cam_prev_from_curr) const {
    return mat3_mul(k_, mat3_mul(delta_r_cam_prev_from_curr, k_inv_));
}

bool CameraModel::apply_homography(const Mat3& h, double x, double y, double& out_x, double& out_y) {
    const double w = h[6] * x + h[7] * y + h[8];
    if (std::abs(w) <= 1e-6) {
        return false;
    }
    out_x = (h[0] * x + h[1] * y + h[2]) / w;
    out_y = (h[3] * x + h[4] * y + h[5]) / w;
    return std::isfinite(out_x) && std::isfinite(out_y);
}

void CameraModel::body_unit_to_az_el(const Vec3& v_body, float& az_rad, float& el_rad) {
    const Vec3 unit = normalize(v_body);
    az_rad = static_cast<float>(std::atan2(unit[1], unit[0]));
    const double neg_z = std::clamp(-unit[2], -1.0, 1.0);
    el_rad = static_cast<float>(std::asin(neg_z));
}

Mat3 CameraModel::quat_to_mat3(const std::array<double, 4>& q_raw) {
    const double norm = std::sqrt(
        q_raw[0] * q_raw[0] + q_raw[1] * q_raw[1] + q_raw[2] * q_raw[2] + q_raw[3] * q_raw[3]);
    const double inv = norm > 1e-12 ? (1.0 / norm) : 1.0;
    const double w = norm > 1e-12 ? q_raw[0] * inv : 1.0;
    const double x = norm > 1e-12 ? q_raw[1] * inv : 0.0;
    const double y = norm > 1e-12 ? q_raw[2] * inv : 0.0;
    const double z = norm > 1e-12 ? q_raw[3] * inv : 0.0;

    return {
        1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w),
        2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w),
        2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)
    };
}

Mat3 CameraModel::mat3_mul(const Mat3& a, const Mat3& b) {
    Mat3 out{};
    for (int r = 0; r < 3; ++r) {
        for (int c = 0; c < 3; ++c) {
            out[r * 3 + c] =
                a[r * 3 + 0] * b[0 * 3 + c] +
                a[r * 3 + 1] * b[1 * 3 + c] +
                a[r * 3 + 2] * b[2 * 3 + c];
        }
    }
    return out;
}

Mat3 CameraModel::mat3_transpose(const Mat3& m) {
    return {
        m[0], m[3], m[6],
        m[1], m[4], m[7],
        m[2], m[5], m[8]
    };
}

Vec3 CameraModel::mat3_vec(const Mat3& m, const Vec3& v) {
    return {
        m[0] * v[0] + m[1] * v[1] + m[2] * v[2],
        m[3] * v[0] + m[4] * v[1] + m[5] * v[2],
        m[6] * v[0] + m[7] * v[1] + m[8] * v[2]
    };
}

Vec3 CameraModel::normalize(const Vec3& v) {
    const double n = std::sqrt(v[0] * v[0] + v[1] * v[1] + v[2] * v[2]);
    if (n <= 1e-12) {
        return {0.0, 0.0, 1.0};
    }
    return {v[0] / n, v[1] / n, v[2] / n};
}

}  // namespace apollo
