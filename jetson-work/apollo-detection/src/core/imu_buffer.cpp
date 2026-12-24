#include "apollo/imu_buffer.hpp"

#include <algorithm>
#include <cmath>

namespace apollo {

ImuBuffer::ImuBuffer(size_t max_samples) : max_samples_(std::max<size_t>(2, max_samples)) {}

void ImuBuffer::push(const ImuSample& sample) {
    std::lock_guard<std::mutex> lock(mutex_);
    if (samples_.empty() || sample.t_ns > samples_.back().t_ns) {
        samples_.push_back(sample);
    } else if (sample.t_ns == samples_.back().t_ns) {
        samples_.back() = sample;
    } else {
        auto it = std::lower_bound(
            samples_.begin(), samples_.end(), sample.t_ns,
            [](const ImuSample& s, uint64_t t) { return s.t_ns < t; });
        if (it != samples_.end() && it->t_ns == sample.t_ns) {
            *it = sample;
        } else {
            samples_.insert(it, sample);
        }
    }
    while (samples_.size() > max_samples_) {
        samples_.pop_front();
    }
}

void ImuBuffer::clear() {
    std::lock_guard<std::mutex> lock(mutex_);
    samples_.clear();
}

size_t ImuBuffer::size() const {
    std::lock_guard<std::mutex> lock(mutex_);
    return samples_.size();
}

std::array<double, 4> ImuBuffer::slerp(
    const std::array<double, 4>& q0_raw,
    const std::array<double, 4>& q1_raw,
    double alpha) {
    auto norm_q = [](const std::array<double, 4>& q) {
        const double n = std::sqrt(q[0]*q[0] + q[1]*q[1] + q[2]*q[2] + q[3]*q[3]);
        if (n <= 1e-12) return std::array<double, 4>{1.0, 0.0, 0.0, 0.0};
        return std::array<double, 4>{q[0]/n, q[1]/n, q[2]/n, q[3]/n};
    };

    const auto q0 = norm_q(q0_raw);
    auto q1 = norm_q(q1_raw);
    double dot = q0[0]*q1[0] + q0[1]*q1[1] + q0[2]*q1[2] + q0[3]*q1[3];
    if (dot < 0.0) {
        dot = -dot;
        for (double& c : q1) c = -c;
    }

    const double t = std::clamp(alpha, 0.0, 1.0);
    if (dot > 0.9995) {
        return norm_q({
            q0[0] + t * (q1[0] - q0[0]),
            q0[1] + t * (q1[1] - q0[1]),
            q0[2] + t * (q1[2] - q0[2]),
            q0[3] + t * (q1[3] - q0[3])
        });
    }

    const double theta_0 = std::acos(std::clamp(dot, -1.0, 1.0));
    const double theta = theta_0 * t;
    const double sin_theta = std::sin(theta);
    const double sin_theta_0 = std::sin(theta_0);
    const double s0 = std::cos(theta) - dot * sin_theta / sin_theta_0;
    const double s1 = sin_theta / sin_theta_0;

    return norm_q({
        s0 * q0[0] + s1 * q1[0],
        s0 * q0[1] + s1 * q1[1],
        s0 * q0[2] + s1 * q1[2],
        s0 * q0[3] + s1 * q1[3]
    });
}

bool ImuBuffer::query(uint64_t t_ns, ImuSample& out, uint64_t max_extrapolation_ns) const {
    std::lock_guard<std::mutex> lock(mutex_);
    if (samples_.empty()) {
        return false;
    }

    if (t_ns <= samples_.front().t_ns) {
        if (samples_.front().t_ns - t_ns > max_extrapolation_ns) return false;
        out = samples_.front();
        out.t_ns = t_ns;
        return true;
    }
    if (t_ns >= samples_.back().t_ns) {
        if (t_ns - samples_.back().t_ns > max_extrapolation_ns) return false;
        out = samples_.back();
        out.t_ns = t_ns;
        return true;
    }

    auto upper = std::lower_bound(
        samples_.begin(), samples_.end(), t_ns,
        [](const ImuSample& s, uint64_t t) { return s.t_ns < t; });
    if (upper->t_ns == t_ns) {
        out = *upper;
        return true;
    }
    const auto& s1 = *upper;
    const auto& s0 = *(upper - 1);
    const double dt = static_cast<double>(s1.t_ns - s0.t_ns);
    const double alpha = dt > 0.0 ? static_cast<double>(t_ns - s0.t_ns) / dt : 0.0;

    out.t_ns = t_ns;
    out.q_ned_body = slerp(s0.q_ned_body, s1.q_ned_body, alpha);
    for (int i = 0; i < 3; ++i) {
        out.omega_body_rad_s[i] =
            s0.omega_body_rad_s[i] + alpha * (s1.omega_body_rad_s[i] - s0.omega_body_rad_s[i]);
    }
    return true;
}

}  // namespace apollo
