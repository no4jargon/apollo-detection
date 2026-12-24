#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace gray {
constexpr int Width = 1920, Height = 1216;
constexpr int ModelW = 768, ModelH = 480, ContentW = 758, PadX = 5;
constexpr int Stride = 4, GridW = ModelW / Stride, GridH = ModelH / Stride;
constexpr int CropSize = 324, NumCrops = 3, Candidates = 50, MaxBoxes = NumCrops * Candidates;
constexpr int PadValue = 114, MinimumDistance = 128;
constexpr int Precision = 22, MaxTaps = 6;
struct CropMode {
    int width, height, content, padX, padY;
};
inline CropMode cropShape(bool small) {
    return small ? CropMode{336,336,CropSize,6,6} : CropMode{768,480,480,144,0};
}

// uint8 PIL.Image.Resampling.BILINEAR uses a widened triangle for downsampling
// and fixed-point coefficients with an 8-bit intermediate between the two axes.
struct AxisTap { int first, count; int weight[MaxTaps]; };
inline std::vector<AxisTap> coefficients(int input, int output) {
    const double scale = static_cast<double>(input) / output;
    const double support = std::max(scale, 1.);
    std::vector<AxisTap> taps(output);
    for (int i = 0; i < output; ++i) {
        auto& t = taps[i];
        const double center = (i + .5) * scale;
        t.first = std::max(0, int(center - support + .5));
        t.count = std::min(input, int(center + support + .5)) - t.first;
        if (t.count <= 0 || t.count > MaxTaps) throw std::logic_error("Unsupported resize filter");
        std::array<double,MaxTaps> w{};
        double sum = 0.;
        for (int j = 0; j < t.count; ++j) {
            w[j] = std::max(0., 1. - std::abs((j + t.first - center + .5) / support));
            sum += w[j];
        }
        for (int j = 0; j < t.count; ++j) t.weight[j] = int(w[j] / sum * (1 << Precision) + .5);
    }
    return taps;
}

struct Proposal { float x, y, score; int gridX, gridY, left, top; };
struct Box { float x1, y1, x2, y2, score; int cls, crop; };
struct Result {
    int proposals, count;
    Proposal regions[NumCrops];
    Box boxes[MaxBoxes];
};
}
