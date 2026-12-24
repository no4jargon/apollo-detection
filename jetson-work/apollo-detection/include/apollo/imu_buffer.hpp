#pragma once

#include "apollo/camera_model.hpp"
#include "apollo/types.hpp"

#include <deque>
#include <mutex>

namespace apollo {

class ImuBuffer {
public:
    explicit ImuBuffer(size_t max_samples = 2048);

    void push(const ImuSample& sample);
    void clear();
    size_t size() const;

    // Interpolate attitude & body angular rate at timestamp t_ns (with optional tolerance).
    // Returns false if buffer is empty or t_ns is farther than max_extrapolation_ns from samples.
    bool query(uint64_t t_ns, ImuSample& out, uint64_t max_extrapolation_ns = 50'000'000ULL) const;

    static std::array<double, 4> slerp(
        const std::array<double, 4>& q0,
        const std::array<double, 4>& q1,
        double alpha);

private:
    size_t max_samples_;
    mutable std::mutex mutex_;
    std::deque<ImuSample> samples_;
};

}  // namespace apollo
