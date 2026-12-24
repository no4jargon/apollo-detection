#pragma once
#include "geometry.hpp"
#include <cstdint>
#include <memory>
#include <string>

namespace gray {
struct Timing {
    float upload, resize, heatmap, peaks, pack, detect, post, download, elapsed;
};
class Pipeline {
public:
    Pipeline(const std::string& engineDir, int depth, bool small);
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;
    // The caller may reuse the grayscale input as soon as submit returns.
    void submit(int slot, const uint8_t* image, float threshold, float iou);
    Timing finish(int slot, Result& result);
private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
}
