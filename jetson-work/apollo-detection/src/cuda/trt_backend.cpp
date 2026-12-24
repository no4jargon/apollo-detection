#ifdef APOLLO_ENABLE_CUDA_TRT

#include "apollo/inference_backend.hpp"
#include "gpu_kernels.hpp"

#include <NvInfer.h>
#include <NvInferPlugin.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace apollo {
namespace {

void check_cuda(cudaError_t err, const char* op) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(op) + ": " + cudaGetErrorString(err));
    }
}

struct CudaStream {
    cudaStream_t value{};
    CudaStream() { check_cuda(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking), "cudaStreamCreate"); }
    ~CudaStream() { if (value) cudaStreamDestroy(value); }
    CudaStream(const CudaStream&) = delete;
    CudaStream& operator=(const CudaStream&) = delete;
};

struct CudaEvent {
    cudaEvent_t value{};
    CudaEvent() { check_cuda(cudaEventCreate(&value), "cudaEventCreate"); }
    ~CudaEvent() { if (value) cudaEventDestroy(value); }
    CudaEvent(const CudaEvent&) = delete;
    CudaEvent& operator=(const CudaEvent&) = delete;

    void record(const CudaStream& s) { check_cuda(cudaEventRecord(value, s.value), "cudaEventRecord"); }
};

float event_ms(const CudaEvent& a, const CudaEvent& b) {
    float ms = 0.0f;
    check_cuda(cudaEventElapsedTime(&ms, a.value, b.value), "cudaEventElapsedTime");
    return ms;
}

template <typename T, bool Pinned = false>
class CudaBuffer {
public:
    CudaBuffer() = default;
    explicit CudaBuffer(size_t count) { allocate(count); }
    ~CudaBuffer() { reset(); }

    void allocate(size_t count) {
        reset();
        if (count == 0) return;
        void* p = nullptr;
        if constexpr (Pinned) {
            check_cuda(cudaMallocHost(&p, sizeof(T) * count), "cudaMallocHost");
        } else {
            check_cuda(cudaMalloc(&p, sizeof(T) * count), "cudaMalloc");
        }
        ptr_ = static_cast<T*>(p);
    }

    void reset() {
        if (ptr_) {
            if constexpr (Pinned) cudaFreeHost(ptr_);
            else cudaFree(ptr_);
            ptr_ = nullptr;
        }
    }

    CudaBuffer(CudaBuffer&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)) {}
    CudaBuffer& operator=(CudaBuffer&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = std::exchange(o.ptr_, nullptr);
        }
        return *this;
    }
    CudaBuffer(const CudaBuffer&) = delete;
    CudaBuffer& operator=(const CudaBuffer&) = delete;

    T* get() const { return ptr_; }

private:
    T* ptr_ = nullptr;
};

class TrtLogger final : public nvinfer1::ILogger {
public:
    void log(Severity severity, const char* msg) noexcept override {
        if (severity <= Severity::kWARNING) {
            std::fprintf(stderr, "[TensorRT] %s\n", msg);
        }
    }
};

struct TensorSpec {
    const char* name;
    nvinfer1::TensorIOMode mode;
    std::vector<int> shape;
};

std::unique_ptr<nvinfer1::ICudaEngine> load_engine(
    nvinfer1::IRuntime& runtime,
    const std::filesystem::path& path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    if (!f) throw std::runtime_error("Cannot open TensorRT engine: " + path.string());
    const std::streamoff sz = f.tellg();
    if (sz <= 0) throw std::runtime_error("Empty TensorRT engine: " + path.string());
    std::vector<char> bytes(static_cast<size_t>(sz));
    f.seekg(0);
    if (!f.read(bytes.data(), sz)) {
        throw std::runtime_error("Failed reading TensorRT engine: " + path.string());
    }
    std::unique_ptr<nvinfer1::ICudaEngine> eng(runtime.deserializeCudaEngine(bytes.data(), bytes.size()));
    if (!eng) throw std::runtime_error("Failed deserializing TensorRT engine: " + path.string());
    return eng;
}

class TrtStage {
public:
    TrtStage(
        nvinfer1::IRuntime& runtime,
        const std::filesystem::path& path,
        const std::vector<TensorSpec>& specs)
        : engine_(load_engine(runtime, path)),
          context_(engine_->createExecutionContext()) {
        if (!context_) throw std::runtime_error("Failed creating context for: " + path.string());
        if (engine_->getNbIOTensors() != static_cast<int>(specs.size())) {
            throw std::runtime_error("Unexpected tensor count in: " + path.string());
        }
        buffers_.reserve(specs.size());
        for (const auto& s : specs) {
            const auto dims = engine_->getTensorShape(s.name);
            if (dims.nbDims != static_cast<int>(s.shape.size()) ||
                !std::equal(s.shape.begin(), s.shape.end(), dims.d) ||
                engine_->getTensorIOMode(s.name) != s.mode ||
                engine_->getTensorDataType(s.name) != nvinfer1::DataType::kFLOAT) {
                throw std::runtime_error("Incompatible tensor " + std::string(s.name) + " in " + path.string());
            }
            size_t count = 1;
            for (int d : s.shape) count *= static_cast<size_t>(d);
            buffers_.emplace_back(count);
            if (!context_->setTensorAddress(s.name, buffers_.back().get())) {
                throw std::runtime_error("Failed binding tensor: " + std::string(s.name));
            }
        }
    }

    float* tensor(size_t idx) const { return buffers_[idx].get(); }

    void enqueue(const CudaStream& stream) {
        if (!context_->enqueueV3(stream.value)) {
            throw std::runtime_error("TensorRT enqueueV3 failed");
        }
    }

private:
    std::vector<CudaBuffer<float>> buffers_;
    std::unique_ptr<nvinfer1::ICudaEngine> engine_;
    std::unique_ptr<nvinfer1::IExecutionContext> context_;
};

void upload_gray(const GrayFrameView& view, uint8_t* pinned_host, uint8_t* dev, const CudaStream& stream) {
    const size_t pixels = static_cast<size_t>(view.width) * view.height;
    if (view.stride_bytes == view.width) {
        std::memcpy(pinned_host, view.data, pixels);
    } else {
        for (int r = 0; r < view.height; ++r) {
            std::memcpy(
                pinned_host + static_cast<size_t>(r) * view.width,
                view.data + static_cast<size_t>(r) * view.stride_bytes,
                static_cast<size_t>(view.width));
        }
    }
    check_cuda(cudaMemcpyAsync(dev, pinned_host, pixels, cudaMemcpyHostToDevice, stream.value), "upload_gray");
}

}  // namespace

class TrtInferenceBackend final : public IInferenceBackend {
public:
    explicit TrtInferenceBackend(const std::filesystem::path& engine_dir)
        : runtime_(create_runtime()),
          w32_(std::make_unique<TrtStage>(
              *runtime_,
              engine_dir / "run9-w32-pair-1920x1216.engine",
              {
                  {"pair", nvinfer1::TensorIOMode::kINPUT, {1, 2, kFrameHeight, kFrameWidth}},
                  {"heatmap_probs", nvinfer1::TensorIOMode::kOUTPUT, {1, 2, kFrameHeight / 8, kFrameWidth / 8}},
              })),
          w48_(std::make_unique<TrtStage>(
              *runtime_,
              engine_dir / "run9-w48-three-pairs-512.engine",
              {
                  {"pair", nvinfer1::TensorIOMode::kINPUT, {3, 2, kW48CropSize, kW48CropSize}},
                  {"objectness", nvinfer1::TensorIOMode::kOUTPUT, {3, 1, 64, 64}},
                  {"offset", nvinfer1::TensorIOMode::kOUTPUT, {3, 2, 64, 64}},
                  {"size", nvinfer1::TensorIOMode::kOUTPUT, {3, 2, 64, 64}},
                  {"class_probs", nvinfer1::TensorIOMode::kOUTPUT, {3, 2, 64, 64}},
              })),
          mode2_b1_(std::make_unique<TrtStage>(
              *runtime_,
              engine_dir / "gray-boxes-b1-small.engine",
              {
                  {"images", nvinfer1::TensorIOMode::kINPUT, {1, 1, kMode2InputSize, kMode2InputSize}},
                  {"candidates", nvinfer1::TensorIOMode::kOUTPUT, {1, kMode2CandidatesPerCrop, 6}},
              })),
          mode2_b3_(std::make_unique<TrtStage>(
              *runtime_,
              engine_dir / "gray-boxes-b3-small.engine",
              {
                  {"images", nvinfer1::TensorIOMode::kINPUT, {3, 1, kMode2InputSize, kMode2InputSize}},
                  {"candidates", nvinfer1::TensorIOMode::kOUTPUT, {3, kMode2CandidatesPerCrop, 6}},
              })),
          h_curr_pinned_(static_cast<size_t>(kFrameWidth) * kFrameHeight),
          d_curr_(static_cast<size_t>(kFrameWidth) * kFrameHeight),
          h_prev_pinned_(static_cast<size_t>(kFrameWidth) * kFrameHeight),
          d_prev_(static_cast<size_t>(kFrameWidth) * kFrameHeight),
          d_h_mat_(9),
          d_warp_valid_(static_cast<size_t>(kFrameWidth) * kFrameHeight),
          d_run9_result_(1),
          h_run9_result_(1),
          d_crops_(3),
          d_mode2_result_(1),
          h_mode2_result_(1) {}

    ~TrtInferenceBackend() override {
        cudaStreamSynchronize(stream_.value);
    }

    bool run9_pair(
        const GrayFrameView& prev,
        const GrayFrameView& curr,
        const Mat3& h_prev_from_curr,
        float score_threshold,
        float nms_iou,
        std::vector<BoundingBox>& out_boxes,
        BackendTiming& out_timing) override {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!w32_ || !w48_) return false;

        float h_f[9];
        for (int i = 0; i < 9; ++i) h_f[i] = static_cast<float>(h_prev_from_curr[i]);

        ev_start_.record(stream_);
        upload_gray(prev, h_prev_pinned_.get(), d_prev_.get(), stream_);
        upload_gray(curr, h_curr_pinned_.get(), d_curr_.get(), stream_);
        check_cuda(
            cudaMemcpyAsync(d_h_mat_.get(), h_f, sizeof(h_f), cudaMemcpyHostToDevice, stream_.value),
            "copy_homography");

        launch_imu_warp_pair(
            d_prev_.get(), kFrameWidth, d_curr_.get(), kFrameWidth,
            kFrameWidth, kFrameHeight, d_h_mat_.get(), w32_->tensor(0), d_warp_valid_.get(), stream_.value);
        ev_warp_.record(stream_);

        w32_->enqueue(stream_);
        launch_w32_select_peaks(w32_->tensor(1), d_warp_valid_.get(), kFrameWidth, kFrameHeight, d_run9_result_.get(), stream_.value);
        ev_w32_.record(stream_);

        launch_w48_gather_crops(w32_->tensor(0), kFrameWidth, kFrameHeight, d_run9_result_.get(), w48_->tensor(0), stream_.value);
        w48_->enqueue(stream_);
        launch_w48_decode_boxes(
            w48_->tensor(1), w48_->tensor(2), w48_->tensor(3), w48_->tensor(4),
            kFrameWidth, kFrameHeight, score_threshold, nms_iou, d_run9_result_.get(), stream_.value);
        ev_w48_.record(stream_);

        check_cuda(
            cudaMemcpyAsync(h_run9_result_.get(), d_run9_result_.get(), sizeof(GpuRun9Result),
                            cudaMemcpyDeviceToHost, stream_.value),
            "download_run9");
        check_cuda(cudaStreamSynchronize(stream_.value), "sync_run9");

        out_timing.preprocess_warp_ms = event_ms(ev_start_, ev_warp_);
        out_timing.w32_ms = event_ms(ev_warp_, ev_w32_);
        out_timing.w48_ms = event_ms(ev_w32_, ev_w48_);
        out_timing.mode2_ms = 0.0f;

        out_boxes.clear();
        const int cnt = std::min(h_run9_result_.get()->count, kRun9MaxBoxes);
        for (int i = 0; i < cnt; ++i) {
            const GpuBox& b = h_run9_result_.get()->boxes[i];
            out_boxes.push_back({
                b.x1, b.y1, b.x2, b.y2, b.score, b.class_conf,
                b.cls == 0 ? ObjectClass::BIRD : ObjectClass::NON_BIRD,
                -1, false
            });
        }
        return true;
    }

    bool mode2_b1(
        const GrayFrameView& curr,
        const CropWindow& crop,
        float score_threshold,
        float nms_iou,
        std::vector<BoundingBox>& out_boxes,
        BackendTiming& out_timing) override {
        std::array<CropWindow, 3> arr{crop, crop, crop};
        return run_mode2_internal(curr, arr, 1, score_threshold, nms_iou, out_boxes, out_timing);
    }

    bool mode2_b3(
        const GrayFrameView& curr,
        const std::array<CropWindow, 3>& crops,
        float score_threshold,
        float nms_iou,
        std::vector<BoundingBox>& out_boxes,
        BackendTiming& out_timing) override {
        return run_mode2_internal(curr, crops, 3, score_threshold, nms_iou, out_boxes, out_timing);
    }

    void release_run9() override {
        std::lock_guard<std::mutex> lock(mutex_);
        cudaStreamSynchronize(stream_.value);
        w32_.reset();
        w48_.reset();
        h_prev_pinned_.reset();
        d_prev_.reset();
        d_h_mat_.reset();
        d_warp_valid_.reset();
        d_run9_result_.reset();
        h_run9_result_.reset();
    }

    bool run9_loaded() const override {
        std::lock_guard<std::mutex> lock(mutex_);
        return w32_ != nullptr && w48_ != nullptr;
    }

private:
    bool run_mode2_internal(
        const GrayFrameView& curr,
        const std::array<CropWindow, 3>& crops,
        int batch_size,
        float score_threshold,
        float nms_iou,
        std::vector<BoundingBox>& out_boxes,
        BackendTiming& out_timing) {
        std::lock_guard<std::mutex> lock(mutex_);
        TrtStage* stage = (batch_size == 1) ? mode2_b1_.get() : mode2_b3_.get();
        if (!stage) return false;

        ev_start_.record(stream_);
        upload_gray(curr, h_curr_pinned_.get(), d_curr_.get(), stream_);
        check_cuda(
            cudaMemcpyAsync(
                d_crops_.get(), crops.data(), sizeof(CropWindow) * batch_size,
                cudaMemcpyHostToDevice, stream_.value),
            "copy_mode2_crops");
        launch_mode2_pack_crops(
            d_curr_.get(), kFrameWidth, kFrameWidth, kFrameHeight,
            d_crops_.get(), batch_size, stage->tensor(0), stream_.value);
        ev_warp_.record(stream_);

        stage->enqueue(stream_);
        launch_mode2_decode_nms(
            stage->tensor(1), d_crops_.get(), batch_size, kFrameWidth, kFrameHeight,
            score_threshold, nms_iou, d_mode2_result_.get(), stream_.value);
        check_cuda(
            cudaMemcpyAsync(
                h_mode2_result_.get(), d_mode2_result_.get(), sizeof(GpuMode2Result),
                cudaMemcpyDeviceToHost, stream_.value),
            "download_mode2");
        ev_w48_.record(stream_);
        check_cuda(cudaStreamSynchronize(stream_.value), "sync_mode2");

        out_timing.preprocess_warp_ms = event_ms(ev_start_, ev_warp_);
        out_timing.w32_ms = 0.0f;
        out_timing.w48_ms = 0.0f;
        out_timing.mode2_ms = event_ms(ev_warp_, ev_w48_);

        out_boxes.clear();
        const int cnt = std::min(h_mode2_result_.get()->count, kMode2MaxBoxes);
        for (int i = 0; i < cnt; ++i) {
            const GpuBox& b = h_mode2_result_.get()->boxes[i];
            out_boxes.push_back({
                b.x1, b.y1, b.x2, b.y2, b.score, 1.0f,
                b.cls == 0 ? ObjectClass::BIRD : ObjectClass::NON_BIRD,
                -1, false
            });
        }
        return true;
    }

    std::unique_ptr<nvinfer1::IRuntime> create_runtime() {
        if (!initLibNvInferPlugins(&logger_, "")) {
            throw std::runtime_error("initLibNvInferPlugins failed");
        }
        std::unique_ptr<nvinfer1::IRuntime> rt(nvinfer1::createInferRuntime(logger_));
        if (!rt) throw std::runtime_error("createInferRuntime failed");
        return rt;
    }

    TrtLogger logger_;
    std::unique_ptr<nvinfer1::IRuntime> runtime_;
    CudaStream stream_;
    CudaEvent ev_start_, ev_warp_, ev_w32_, ev_w48_;

    std::unique_ptr<TrtStage> w32_;
    std::unique_ptr<TrtStage> w48_;
    std::unique_ptr<TrtStage> mode2_b1_;
    std::unique_ptr<TrtStage> mode2_b3_;

    CudaBuffer<uint8_t, true> h_curr_pinned_;
    CudaBuffer<uint8_t> d_curr_;

    CudaBuffer<uint8_t, true> h_prev_pinned_;
    CudaBuffer<uint8_t> d_prev_;
    CudaBuffer<float> d_h_mat_;
    CudaBuffer<uint8_t> d_warp_valid_;
    CudaBuffer<GpuRun9Result> d_run9_result_;
    CudaBuffer<GpuRun9Result, true> h_run9_result_;

    CudaBuffer<CropWindow> d_crops_;
    CudaBuffer<GpuMode2Result> d_mode2_result_;
    CudaBuffer<GpuMode2Result, true> h_mode2_result_;

    mutable std::mutex mutex_;
};

std::unique_ptr<IInferenceBackend> create_trt_backend(const std::string& engine_dir) {
    return std::make_unique<TrtInferenceBackend>(engine_dir);
}

}  // namespace apollo

#endif  // APOLLO_ENABLE_CUDA_TRT
