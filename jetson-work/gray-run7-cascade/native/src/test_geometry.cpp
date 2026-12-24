#include "gpu.hpp"
#include <array>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
using namespace gray;

void check(cudaError_t code) {
    if (code != cudaSuccess) throw std::runtime_error(cudaGetErrorString(code));
}
void expect(bool ok, const std::string& what) {
    if (!ok) throw std::runtime_error("Fixture failure: "+what);
}
template<typename T>
struct Device {
    T* p{};
    size_t n;
    explicit Device(size_t size) : n(size) { check(cudaMalloc(reinterpret_cast<void**>(&p),n*sizeof(T))); }
    ~Device() { cudaFree(p); }
    Device(const Device&) = delete;
    Device& operator=(const Device&) = delete;
    void put(const std::vector<T>& v) {
        expect(v.size()==n,"test buffer size"); check(cudaMemcpy(p,v.data(),n*sizeof(T),cudaMemcpyHostToDevice));
    }
    std::vector<T> get() const {
        std::vector<T> v(n); check(cudaMemcpy(v.data(),p,n*sizeof(T),cudaMemcpyDeviceToHost)); return v;
    }
};
uint64_t byteHash(const std::vector<float>& plane) {
    uint64_t h = 14695981039346656037ull;
    for (float v : plane) {
        expect(std::isfinite(v) && v>=0 && v<=1,"normalized gray");
        h = (h ^ static_cast<uint8_t>(std::lround(v*255.f))) * 1099511628211ull;
    }
    return h;
}

void run() {
    // Golden hashes were generated independently by Pillow 13 using the same deterministic image.
    std::vector<uint8_t> pixels(Width*Height);
    for (int y = 0; y < Height; ++y)
        for (int x = 0; x < Width; ++x) pixels[y*Width+x] = (x*17+y*29+x*y%37)%256;
    Device<uint8_t> input(pixels.size()), temp(ContentW*Height);
    input.put(pixels);
    Device<AxisTap> xAxis(ContentW), yAxis(ModelH);
    xAxis.put(coefficients(Width,ContentW)); yAxis.put(coefficients(Height,ModelH));
    Device<float> plane(ModelW*ModelH), heat(GridW*GridH);
    Device<Result> output(1); check(cudaMemset(output.p,0,sizeof(Result)));
    resizeFrame(input.p,temp.p,plane.p,xAxis.p,yAxis.p,nullptr);
    expect(byteHash(plane.get()) == 0xce1e4586cd3b18a8ull,"full frame Pillow letterbox");
    std::vector<float> grid(GridW*GridH,.01f);
    grid[0]=1.f; // Padding
    grid[1]=.9f;
    grid[GridW+2]=std::numeric_limits<float>::infinity(); // Ignore nonfinite neighbor
    grid[5*GridW+15]=.87f; // Different peak, same shifted window
    grid[15*GridW+27]=.8f; grid[(GridH-1)*GridW+190]=.8f;
    heat.put(grid); selectPeaks(heat.p,output.p,nullptr);
    auto observed = output.get().front();
    expect(observed.proposals == 3,"peak count");
    const std::array<int,3> lefts{0,104,1596}, tops{0,0,892};
    for (int i=0; i<NumCrops; ++i)
        expect(observed.regions[i].left == lefts[i] && observed.regions[i].top == tops[i],"native crop origins");

    for (bool small : {true,false}) {
        const auto mode = cropShape(small);
        Device<AxisTap> axis(mode.content); axis.put(coefficients(CropSize,mode.content));
        Device<float> batch(NumCrops*mode.width*mode.height), candidates(MaxBoxes*6);
        Device<uint8_t> intermediate(NumCrops*CropSize*mode.content);
        gatherCrops(input.p,output.p,intermediate.p,batch.p,axis.p,mode,nullptr);
        expect(byteHash(batch.get()) == (small ? 0xccfa3b3045844bebull : 0x9b5f6d50988f6f76ull),
               small ? "padded native batch" : "resized Pillow batch");

        std::vector<float> raw(MaxBoxes*6,0.f);
        auto add = [&](int rank, int row, float score, float cls) {
            float* v = raw.data()+(rank*Candidates+row)*6;
            v[0] = (190-lefts[rank])*mode.content/float(CropSize)+mode.padX;
            v[1] = (150-tops[rank])*mode.content/float(CropSize)+mode.padY;
            v[2] = (230-lefts[rank])*mode.content/float(CropSize)+mode.padX;
            v[3] = (200-tops[rank])*mode.content/float(CropSize)+mode.padY;
            v[4] = score; v[5] = cls;
        };
        add(0,0,.95f,0); add(1,0,.80f,0); add(1,1,.90f,1); add(0,1,.40f,1);
        std::array<float,6> padding{0,0,4,4,.99f,1};
        std::copy(padding.begin(),padding.end(),raw.begin()+12);
        candidates.put(raw); postprocess(candidates.p,output.p,mode,.5f,.65f,nullptr);
        observed = output.get().front();
        expect(observed.count == 2,"class-aware NMS across crops, center-in-padding test and score threshold");
        for (int i=0; i<2; ++i) {
            const auto& b = observed.boxes[i];
            expect(b.cls==i && b.crop==i && std::abs(b.x1-190)<.001 && std::abs(b.x2-230)<.001 &&
                   std::abs(b.y1-150)<.001 && std::abs(b.y2-200)<.001,"inverse box mapping");
        }
    }
    std::fill(grid.begin(),grid.end(),.1f);
    heat.put(grid); selectPeaks(heat.p,output.p,nullptr);
    expect(output.get().front().proposals == 0,"flat heatmap");
    Device<float> candidates(MaxBoxes*6);
    candidates.put(std::vector<float>(MaxBoxes*6,.9f));
    postprocess(candidates.p,output.p,cropShape(true),.5f,.65f,nullptr);
    expect(output.get().front().count == 0,"unused crop lanes");
}
}
int main() {
    try {
        run();
        std::cout << "PASS GPU geometry: full-frame and both crop tensors match Pillow; peaks, mapping and NMS verified.\n";
        return 0;
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n'; return 1;
    }
}
