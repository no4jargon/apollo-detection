#include "runtime.hpp"
#include "scenario.hpp"

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <initializer_list>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

namespace apollo {
namespace {

constexpr size_t ImagePixels = 1920 * 1216;
static_assert(std::is_trivially_copyable_v<Result>);

void check(cudaError_t error, const char* operation) {
    if (error != cudaSuccess) {
        throw std::runtime_error(std::string(operation) + ": " + cudaGetErrorString(error));
    }
}

struct Stream {
    cudaStream_t value{};
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "create CUDA stream"); }
    ~Stream() { cudaStreamDestroy(value); }
    Stream(const Stream&) = delete;
    Stream& operator=(const Stream&) = delete;
};

struct Event {
    cudaEvent_t value{};
    Event() { check(cudaEventCreate(&value), "create CUDA event"); }
    ~Event() { cudaEventDestroy(value); }
    Event(const Event&) = delete;
    Event& operator=(const Event&) = delete;

    void record(const Stream& stream) { check(cudaEventRecord(value, stream.value), "record CUDA event"); }
    void wait(const Stream& stream) const {
        check(cudaStreamWaitEvent(stream.value, value, 0), "wait for pipeline dependency");
    }
};

float elapsed(const Event& start, const Event& end) {
    float ms = 0.0F;
    check(cudaEventElapsedTime(&ms, start.value, end.value), "measure CUDA elapsed time");
    return ms;
}

template <typename T, bool Pinned = false>
class Buffer {
public:
    explicit Buffer(size_t count) {
        void* ptr{};
        if constexpr (Pinned) {
            check(cudaMallocHost(&ptr, sizeof(T) * count), "allocate pinned host buffer");
        } else {
            check(cudaMalloc(&ptr, sizeof(T) * count), "allocate device buffer");
        }
        ptr_ = static_cast<T*>(ptr);
    }
    ~Buffer() {
        if (ptr_) {
            if constexpr (Pinned) cudaFreeHost(ptr_);
            else cudaFree(ptr_);
        }
    }
    Buffer(Buffer&& other) noexcept : ptr_(std::exchange(other.ptr_, nullptr)) {}
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T* get() const { return ptr_; }
private:
    T* ptr_;
};

class Logger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* message) noexcept override {
        if (severity <= Severity::kWARNING) std::fprintf(stderr, "TensorRT: %s\n", message);
    }
};

struct Binding {
    const char* name;
    nvinfer1::TensorIOMode mode;
    std::array<int, 4> shape;
};
constexpr auto Input = nvinfer1::TensorIOMode::kINPUT;
constexpr auto Output = nvinfer1::TensorIOMode::kOUTPUT;

std::unique_ptr<nvinfer1::ICudaEngine>
loadEngine(nvinfer1::IRuntime& runtime, const std::filesystem::path& path) {
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    if (!file) throw std::runtime_error("Cannot open engine " + path.string());
    const std::streamoff size = file.tellg();
    if (size <= 0) throw std::runtime_error("Empty or unreadable engine " + path.string());
    std::vector<char> bytes(static_cast<size_t>(size));
    file.seekg(0);
    if (!file.read(bytes.data(), size)) throw std::runtime_error("Incomplete engine " + path.string());
    const auto start = std::chrono::steady_clock::now();
    std::unique_ptr<nvinfer1::ICudaEngine> engine(runtime.deserializeCudaEngine(bytes.data(), bytes.size()));
    const auto seconds = std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
    if (!engine) throw std::runtime_error("TensorRT could not deserialize " + path.string());
    std::fprintf(stderr, "engine %s deserialization_s=%.6f\n", path.stem().string().c_str(), seconds);
    return engine;
}

// Each network always runs on the same stream, context and tensor addresses.
// Stage-owned input/output memory can therefore be reused safely between slots.
class Stage {
public:
    Stage(nvinfer1::IRuntime& runtime, const std::filesystem::path& path,
          const std::vector<Binding>& bindings)
        : engine_(loadEngine(runtime, path)), context_(engine_->createExecutionContext()) {
        if (!context_) throw std::runtime_error("Could not create context for " + path.string());
        if (engine_->getNbIOTensors() != static_cast<int>(bindings.size())) {
            throw std::runtime_error("Unexpected I/O count in " + path.string());
        }
        buffers_.reserve(bindings.size());
        for (const auto& spec : bindings) {
            const auto dims = engine_->getTensorShape(spec.name);
            if (dims.nbDims != 4 || !std::equal(spec.shape.begin(), spec.shape.end(), dims.d)
                || engine_->getTensorIOMode(spec.name) != spec.mode
                || engine_->getTensorDataType(spec.name) != nvinfer1::DataType::kFLOAT
                || engine_->getTensorFormat(spec.name) != nvinfer1::TensorFormat::kLINEAR
                || engine_->getTensorLocation(spec.name) != nvinfer1::TensorLocation::kDEVICE) {
                throw std::runtime_error("Incompatible tensor " + std::string(spec.name) + " in " + path.string());
            }
            size_t count = 1;
            for (int dim : spec.shape) count *= dim;
            buffers_.emplace_back(count);
            if (!context_->setTensorAddress(spec.name, buffers_.back().get())) {
                throw std::runtime_error("Could not bind tensor " + std::string(spec.name));
            }
        }
    }
    float* tensor(size_t index) const { return buffers_[index].get(); }
    void enqueue(const Stream& stream) {
        if (!context_->enqueueV3(stream.value)) throw std::runtime_error("TensorRT enqueueV3 failed");
    }
private:
    std::vector<Buffer<float>> buffers_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
};

struct Slot {
    Buffer<uint8_t, true> hostImages{2 * ImagePixels};
    Buffer<uint8_t> images{2 * ImagePixels};
    Buffer<float> affine{6};
    Buffer<Result, true> hostResult{1};
    Buffer<Result> result{1};

    Event start, uploaded, motionStart, motionEnd, warpStart, warpEnd, resizeEnd, heatEnd;
    Event peaksEnd, packStart, packEnd, detectStart, detectEnd, decodeEnd, downloadStart, done;
    bool pending{};
};

std::unique_ptr<nvinfer1::IRuntime> createRuntime(Logger& logger) {
    if (!initLibNvInferPlugins(&logger, "")) throw std::runtime_error("Could not initialize TensorRT plugins");
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    if (!runtime) throw std::runtime_error("Could not initialize TensorRT runtime");
    return runtime;
}

std::vector<Binding> primaryBindings() {
    constexpr int w = scenario::inputWidth, h = scenario::inputHeight;
    std::vector<Binding> bindings{
        {"pair", Input, {1, 2, h, w}}, {"probability", Output, {1, 1, h/8, w/8}}
    };
    if constexpr (scenario::direct) {
        bindings.push_back({"offset", Output, {1, 2, h/8, w/8}});
        bindings.push_back({"size", Output, {1, 2, h/8, w/8}});
    }
    return bindings;
}

}  // namespace

struct Pipeline::Impl {
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    Stream upload, motion, heat, detect, download;
    Stage camflow, primary;
    std::unique_ptr<Stage> crop;
    std::unique_ptr<Buffer<float>> fullPairBuffer;
    std::vector<std::unique_ptr<Slot>> slots;
    Slot* previousCropReader{};
    bool failed{};

    Impl(const std::filesystem::path& dir, int depth)
        : runtime(createRuntime(logger)),
          camflow(*runtime, dir / "camflow-backward-576x320.engine", {
              {"previous_current", Input, {1,2,320,576}}, {"backward_samples", Output, {1,40,64,2}}}),
          primary(*runtime, dir / scenario::primaryFile, primaryBindings()) {
        if constexpr (!scenario::direct) {
            crop = std::make_unique<Stage>(*runtime, dir / scenario::cropFile, std::vector<Binding>{
                {"pair", Input, {3,2,512,512}}, {"probability", Output, {3,1,64,64}},
                {"offset", Output, {3,2,64,64}}, {"size", Output, {3,2,64,64}}});
        }
        if constexpr (scenario::halfSize) {
            fullPairBuffer = std::make_unique<Buffer<float>>(2 * ImagePixels);
        }
        for (int i = 0; i < depth; ++i) slots.emplace_back(std::make_unique<Slot>());
    }

    ~Impl() {
        // The user may abandon pending slots or an enqueue may have failed partway.
        for (const auto* s : {&upload, &motion, &heat, &detect, &download}) {
            cudaStreamSynchronize(s->value);
        }
    }

    Slot& slot(int index) {
        if (failed) throw std::runtime_error("Pipeline is unusable after a CUDA or TensorRT failure");
        if (index < 0 || size_t(index) >= slots.size()) throw std::out_of_range("Invalid slot index");
        return *slots[index];
    }

    void enqueue(Slot& s, float threshold) {
        s.start.record(upload);
        check(cudaMemcpyAsync(s.images.get(), s.hostImages.get(), 2 * ImagePixels,
                              cudaMemcpyHostToDevice, upload.value), "upload grayscale pair");
        s.uploaded.record(upload);

        s.uploaded.wait(motion);
        s.motionStart.record(motion);
        prepMotion(s.images.get(), s.images.get() + ImagePixels, camflow.tensor(0), motion.value);
        check(cudaGetLastError(), "preprocess CamFlow crop");
        camflow.enqueue(motion);
        fitMotion(camflow.tensor(1), s.affine.get(), motion.value);
        check(cudaGetLastError(), "fit background transform");
        s.motionEnd.record(motion);

        s.motionEnd.wait(heat);
        s.warpStart.record(heat);
        float* fullPair = scenario::halfSize ? fullPairBuffer->get() : primary.tensor(0);
        warpPair(s.images.get(), s.images.get() + ImagePixels, s.affine.get(), fullPair, heat.value);
        check(cudaGetLastError(), "warp full previous frame");
        s.warpEnd.record(heat);
        if constexpr (scenario::halfSize) {
            resizePairByHalf(fullPair, primary.tensor(0), heat.value);
            check(cudaGetLastError(), "resize paired proposal input");
            s.resizeEnd.record(heat);
        }
        primary.enqueue(heat);
        s.heatEnd.record(heat);
        check(cudaMemsetAsync(s.result.get(), 0, sizeof(Result), heat.value), "clear result");
        if constexpr (scenario::direct) {
            initializeResult(s.affine.get(), s.result.get(), heat.value);
            decodeBoxes(primary.tensor(1), primary.tensor(2), primary.tensor(3), threshold,
                        s.result.get(), heat.value);
            check(cudaGetLastError(), "decode full-frame detections");
            s.decodeEnd.record(heat);
        } else {
            selectPeaks(primary.tensor(1), s.affine.get(), s.result.get(), heat.value);
            check(cudaGetLastError(), "select native-frame peaks");
            s.peaksEnd.record(heat);

            // The crop input is shared by successive pairs. Wait for the previous
            // crop forward pass before overwriting it; decoding uses separate tensors.
            if (previousCropReader) previousCropReader->detectEnd.wait(heat);
            s.packStart.record(heat);
            gatherCrops(fullPair, s.result.get(), crop->tensor(0), heat.value);
            check(cudaGetLastError(), "pack three native-resolution paired crops");
            s.packEnd.record(heat);

            s.packEnd.wait(detect);
            s.detectStart.record(detect);
            crop->enqueue(detect);
            s.detectEnd.record(detect);
            previousCropReader = &s;
            decodeBoxes(crop->tensor(1), crop->tensor(2), crop->tensor(3), threshold,
                        s.result.get(), detect.value);
            check(cudaGetLastError(), "decode crop detections");
            s.decodeEnd.record(detect);
        }

        s.decodeEnd.wait(download);
        s.downloadStart.record(download);
        check(cudaMemcpyAsync(s.hostResult.get(), s.result.get(), sizeof(Result),
                              cudaMemcpyDeviceToHost, download.value), "download detections");
        s.done.record(download);
    }
};

Pipeline::Pipeline(const std::string& engineDir, int slots) {
    if (slots < 1 || slots > 3) throw std::invalid_argument("Pipeline depth must be 1, 2 or 3");
    impl_ = std::make_unique<Impl>(engineDir, slots);
}

Pipeline::~Pipeline() = default;

void Pipeline::submit(int index, const uint8_t* previous, const uint8_t* current, float threshold) {
    Slot& s = impl_->slot(index);
    if (s.pending) throw std::logic_error("Finish the pending pair before reusing this slot");
    if (!previous || !current || !(threshold > 0 && threshold <= 1)) {
        throw std::invalid_argument("Expected two grayscale frames and a threshold in (0,1]");
    }
    std::memcpy(s.hostImages.get(), previous, ImagePixels);
    std::memcpy(s.hostImages.get() + ImagePixels, current, ImagePixels);
    try {
        impl_->enqueue(s, threshold);
        s.pending = true;
    } catch (...) {
        impl_->failed = true;
        throw;
    }
}

Timing Pipeline::finish(int index, Result& result) {
    Slot& s = impl_->slot(index);
    if (!s.pending) throw std::logic_error("No pending pair to finish in this slot");
    try {
        check(cudaEventSynchronize(s.done.value), "complete inference for pair");
        result = *s.hostResult.get();
        Timing t{
            elapsed(s.start, s.uploaded),
            elapsed(s.motionStart, s.motionEnd) + elapsed(s.warpStart, s.warpEnd),
            scenario::halfSize ? elapsed(s.warpEnd, s.resizeEnd) : 0.0f,
            elapsed(scenario::halfSize ? s.resizeEnd : s.warpEnd, s.heatEnd),
            scenario::direct ? 0.0f : elapsed(s.heatEnd, s.peaksEnd) + elapsed(s.packStart, s.packEnd),
            scenario::direct ? 0.0f : elapsed(s.detectStart, s.detectEnd),
            elapsed(scenario::direct ? s.heatEnd : s.detectEnd, s.decodeEnd),
            elapsed(s.downloadStart, s.done),
            elapsed(s.start, s.done)
        };
        s.pending = false;
        return t;
    } catch (...) {
        impl_->failed = true;
        throw;
    }
}

}  // namespace apollo
