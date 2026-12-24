#include "runtime.hpp"
#include "gpu.hpp"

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

namespace gray {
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
    std::vector<int> shape;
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
            if (dims.nbDims != static_cast<int>(spec.shape.size()) || !std::equal(spec.shape.begin(), spec.shape.end(), dims.d)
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

std::unique_ptr<nvinfer1::IRuntime> createRuntime(Logger& logger) {
    if (!initLibNvInferPlugins(&logger, "")) throw std::runtime_error("Could not initialize TensorRT plugins");
    std::unique_ptr<nvinfer1::IRuntime> runtime(nvinfer1::createInferRuntime(logger));
    if (!runtime) throw std::runtime_error("Could not initialize TensorRT runtime");
    return runtime;
}

struct Slot {
    Buffer<uint8_t,true> host{ImagePixels};
    Buffer<uint8_t> source{ImagePixels};
    Buffer<Result,true> hostResult{1};
    Buffer<Result> result{1};
    Event start, uploaded, preStart, resized, inferred, peaked;
    Event packStart, packed, detected, mapped, downloadStart, done;
    bool pending{};
    Slot() { check(cudaMemset(result.get(),0,sizeof(Result)),"initialize result slot"); }
};

void prepareAxis(Buffer<AxisTap>& dst, int input, int output) {
    const auto taps = coefficients(input,output);
    check(cudaMemcpy(dst.get(),taps.data(),sizeof(AxisTap)*taps.size(),cudaMemcpyHostToDevice),
          "initialize fixed resize coefficients");
}
} // namespace

struct Pipeline::Impl {
    Logger logger;
    std::unique_ptr<nvinfer1::IRuntime> runtime;
    Stream upload, heat, crop, download;
    CropMode mode;
    Stage primary, detector;
    Buffer<AxisTap> frameX{ContentW}, frameY{ModelH}, cropAxis;
    Buffer<uint8_t> tmpFrame{ContentW*Height}, tmpCrop;
    std::vector<std::unique_ptr<Slot>> slots;
    bool failed{};

    Impl(const std::filesystem::path& dir, int depth, bool small)
        : runtime(createRuntime(logger)), mode(cropShape(small)),
          primary(*runtime,dir/"gray-heatmap.engine",{
              {"images",Input,{1,1,ModelH,ModelW}}, {"heatmap",Output,{1,1,GridH,GridW}}}),
          detector(*runtime,dir/(small ? "gray-boxes-b3-small.engine" : "gray-boxes-b3.engine"),{
              {"images",Input,{NumCrops,1,mode.height,mode.width}}, {"candidates",Output,{NumCrops,Candidates,6}}}),
          cropAxis(mode.content), tmpCrop(small ? 1 : NumCrops*CropSize*mode.content) {
        if (depth < 1 || depth > 3) throw std::invalid_argument("Select 1, 2 or 3 in-flight slots");
        prepareAxis(frameX,Width,ContentW);
        prepareAxis(frameY,Height,ModelH);
        if (!small) prepareAxis(cropAxis,CropSize,mode.content);
        for (int i = 0; i < depth; ++i) slots.push_back(std::make_unique<Slot>());
        check(cudaStreamSynchronize(nullptr),"finish initializing result slots");
    }
    ~Impl() {
        for (const Stream* s : {&upload,&heat,&crop,&download}) cudaStreamSynchronize(s->value);
    }
    Slot& slot(int index) {
        if (failed) throw std::runtime_error("Pipeline unusable after a previous execution error");
        if (index < 0 || size_t(index) >= slots.size()) throw std::out_of_range("Invalid slot");
        return *slots[index];
    }
    void enqueue(Slot& s, float threshold, float iou) {
        s.start.record(upload);
        check(cudaMemcpyAsync(s.source.get(),s.host.get(),ImagePixels,cudaMemcpyHostToDevice,upload.value),"upload frame");
        s.uploaded.record(upload);

        s.uploaded.wait(heat);
        s.preStart.record(heat);
        resizeFrame(s.source.get(),tmpFrame.get(),primary.tensor(0),frameX.get(),frameY.get(),heat.value);
        check(cudaGetLastError(),"resize and letterbox frame");
        s.resized.record(heat);
        primary.enqueue(heat);
        s.inferred.record(heat);
        selectPeaks(primary.tensor(1),s.result.get(),heat.value);
        check(cudaGetLastError(),"select heatmap peaks");
        s.peaked.record(heat);

        s.peaked.wait(crop);
        s.packStart.record(crop);
        gatherCrops(s.source.get(),s.result.get(),tmpCrop.get(),detector.tensor(0),cropAxis.get(),mode,crop.value);
        check(cudaGetLastError(),"pack native crops");
        s.packed.record(crop);
        detector.enqueue(crop);
        s.detected.record(crop);
        postprocess(detector.tensor(1),s.result.get(),mode,threshold,iou,crop.value);
        check(cudaGetLastError(),"map boxes and suppress overlaps");
        s.mapped.record(crop);

        s.mapped.wait(download);
        s.downloadStart.record(download);
        check(cudaMemcpyAsync(s.hostResult.get(),s.result.get(),sizeof(Result),cudaMemcpyDeviceToHost,download.value),
              "download frame result");
        s.done.record(download);
    }
};

Pipeline::Pipeline(const std::string& dir, int depth, bool small) : impl_(std::make_unique<Impl>(dir,depth,small)) {}
Pipeline::~Pipeline() = default;
void Pipeline::submit(int slot, const uint8_t* image, float threshold, float iou) {
    auto& s = impl_->slot(slot);
    if (s.pending) throw std::logic_error("Slot is already in flight");
    if (!image) throw std::invalid_argument("Missing grayscale image");
    std::memcpy(s.host.get(),image,ImagePixels);
    try { impl_->enqueue(s,threshold,iou); s.pending = true; }
    catch (...) { impl_->failed = true; throw; }
}
Timing Pipeline::finish(int slot, Result& result) {
    auto& s = impl_->slot(slot);
    if (!s.pending) throw std::logic_error("No frame in this slot");
    try {
        check(cudaEventSynchronize(s.done.value),"wait for frame");
        result = *s.hostResult.get(); s.pending = false;
        return {elapsed(s.start,s.uploaded),elapsed(s.preStart,s.resized),elapsed(s.resized,s.inferred),
                elapsed(s.inferred,s.peaked),elapsed(s.packStart,s.packed),elapsed(s.packed,s.detected),
                elapsed(s.detected,s.mapped),elapsed(s.downloadStart,s.done),elapsed(s.start,s.done)};
    } catch (...) { impl_->failed = true; throw; }
}
}
