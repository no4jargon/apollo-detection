#pragma once

#include "gpu.hpp"
#include <memory>
#include <string>

namespace apollo {

struct Timing {
    float upload, align, resize, heatmap, proposals, detect, decode, download, total;
};

// submit() copies the two tightly packed 1920×1216 grayscale inputs before it returns.
// Each slot supports one outstanding pair. Serialize calls to this object on one host thread.
class Pipeline {
public:
    Pipeline(const std::string& engineDir, int slots);
    ~Pipeline();
    Pipeline(const Pipeline&) = delete;
    Pipeline& operator=(const Pipeline&) = delete;

    void submit(int slot, const uint8_t* previous, const uint8_t* current, float threshold);
    Timing finish(int slot, Result& result);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace apollo
