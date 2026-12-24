#include "gpu.hpp"
#include <cmath>
#include <cfloat>

namespace gray {
namespace {
constexpr int Threads = 256;
constexpr int blocks(int n) { return (n + Threads - 1) / Threads; }

__device__ int filtered(const uint8_t* source, int step, const AxisTap& tap) {
    int sum = 1 << (Precision - 1);
    for (int i = 0; i < tap.count; ++i) sum += source[(tap.first + i) * step] * tap.weight[i];
    return min(255, sum >> Precision);
}

__global__ void resizeHorizontal(const uint8_t* frame, uint8_t* tmp, const AxisTap* taps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ContentW * Height) return;
    tmp[i] = filtered(frame + (i / ContentW) * Width, 1, taps[i % ContentW]);
}
__global__ void resizeVertical(const uint8_t* tmp, float* image, const AxisTap* taps) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= ModelW * ModelH) return;
    const int x = i % ModelW - PadX;
    const int value = (x < 0 || x >= ContentW) ? PadValue : filtered(tmp + x, ContentW, taps[i / ModelW]);
    image[i] = static_cast<float>(value) / 255.f;
}

__device__ float centerX(int x) { return ((x + .5f) * Stride - PadX) * Width / ContentW; }
__device__ float centerY(int y) { return ((y + .5f) * Stride) * Height / ModelH; }
__device__ int origin(float center, int size) {
    return max(0,min(size - CropSize,int(floorf(center - CropSize * .5f + .5f))));
}
__device__ bool validGridX(int x) {
    const float center = (x + .5f) * Stride;
    return center >= PadX && center < PadX + ContentW;
}
__device__ bool localMax(const float* heat, int x, int y, float score) {
    for (int yy = max(0,y-1); yy <= min(GridH-1,y+1); ++yy) {
        for (int xx = max(0,x-1); xx <= min(GridW-1,x+1); ++xx) {
            const float neighbor = heat[yy * GridW + xx];
            if (validGridX(xx) && isfinite(neighbor) && neighbor > score) return false;
        }
    }
    return true;
}

__global__ void peaksKernel(const float* heat, Result* result) {
    __shared__ float scores[Threads];
    __shared__ int indexes[Threads];
    __shared__ float baseline;
    const int lane = threadIdx.x;
    float low = FLT_MAX;
    for (int i = lane; i < GridW * GridH; i += Threads)
        if (validGridX(i % GridW) && isfinite(heat[i])) low = fminf(low,heat[i]);
    scores[lane] = low;
    __syncthreads();
    for (int s = Threads / 2; s; s >>= 1) {
        if (lane < s) scores[lane] = fminf(scores[lane],scores[lane+s]);
        __syncthreads();
    }
    if (!lane) { baseline = scores[0]; result->proposals = 0; }
    __syncthreads();
    for (int rank = 0; rank < NumCrops; ++rank) {
        float best = -FLT_MAX;
        int bestIndex = GridW * GridH;
        for (int i = lane; i < GridW * GridH; i += Threads) {
            const int x = i % GridW, y = i / GridW;
            const float score = heat[i];
            if (!isfinite(score) || score <= baseline || score <= best || !validGridX(x)) continue;
            if (!localMax(heat,x,y,score)) continue;
            const float cx = centerX(x), cy = centerY(y);
            const int left = origin(cx,Width), top = origin(cy,Height);
            bool near = false;
            for (int j = 0; j < rank; ++j) {
                const auto& p = result->regions[j];
                const float dx = cx - p.x, dy = cy - p.y;
                near |= dx * dx + dy * dy <= MinimumDistance * MinimumDistance ||
                        (p.left == left && p.top == top);
            }
            if (!near) { best = score; bestIndex = i; }
        }
        scores[lane] = best;
        indexes[lane] = bestIndex;
        __syncthreads();
        for (int s = Threads / 2; s; s >>= 1) {
            if (lane < s && (scores[lane+s] > scores[lane] ||
                    (scores[lane+s] == scores[lane] && indexes[lane+s] < indexes[lane]))) {
                scores[lane] = scores[lane+s];
                indexes[lane] = indexes[lane+s];
            }
            __syncthreads();
        }
        const int winner = indexes[0];
        if (winner == GridW * GridH) return;
        if (!lane) {
            const int x = winner % GridW, y = winner / GridW;
            const float cx = centerX(x), cy = centerY(y);
            result->regions[rank] = {cx,cy,scores[0],x,y,origin(cx,Width),origin(cy,Height)};
            result->proposals = rank + 1;
        }
        __syncthreads();
    }
}

__global__ void cropHorizontal(const uint8_t* frame, const Result* result, uint8_t* tmp,
                               const AxisTap* axis, CropMode mode) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int stride = mode.content * CropSize;
    if (i >= NumCrops * stride) return;
    const int rank = i / stride;
    if (rank >= result->proposals) return;
    const int y = i % stride / mode.content, x = i % mode.content;
    const auto& p = result->regions[rank];
    tmp[i] = filtered(frame + (p.top + y) * Width + p.left, 1, axis[x]);
}
__global__ void cropBatch(const uint8_t* frame, const Result* result, const uint8_t* tmp,
                          const AxisTap* axis, float* batch, CropMode mode) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    const int pixels = mode.width * mode.height;
    if (i >= NumCrops * pixels) return;
    const int rank = i / pixels, x = i % mode.width - mode.padX;
    const int y = i % pixels / mode.width - mode.padY;
    int value = PadValue;
    if (rank < result->proposals && x >= 0 && y >= 0 && x < mode.content && y < mode.content) {
        if (mode.content == CropSize) {
            const auto& p = result->regions[rank];
            value = frame[(p.top+y)*Width+p.left+x];
        } else {
            value = filtered(tmp + rank * mode.content * CropSize + x, mode.content, axis[y]);
        }
    }
    batch[i] = static_cast<float>(value) / 255.f;
}

__device__ float sourceCoord(float model, int pad, int content, int origin) {
    return origin + fminf(float(content),fmaxf(0.f,model-pad)) * CropSize / content;
}
__device__ float overlap(const Box& a, const Box& b) {
    const float w = fmaxf(0.f,fminf(a.x2,b.x2)-fmaxf(a.x1,b.x1));
    const float h = fmaxf(0.f,fminf(a.y2,b.y2)-fmaxf(a.y1,b.y1));
    const float inter = w*h;
    return inter / ((a.x2-a.x1)*(a.y2-a.y1)+(b.x2-b.x1)*(b.y2-b.y1)-inter);
}
__global__ void mapNms(const float* candidates, Result* result, CropMode mode, float threshold, float iou) {
    __shared__ Box boxes[MaxBoxes];
    __shared__ float scores[Threads];
    __shared__ int winners[Threads];
    __shared__ int selected;
    const int i = threadIdx.x, crop = i / Candidates;
    float score = -1.f;
    if (i < MaxBoxes && crop < result->proposals) {
        const float* v = candidates + i*6;
        const float cx = .5f*(v[0]+v[2]), cy = .5f*(v[1]+v[3]);
        if (isfinite(v[0]) && isfinite(v[1]) && isfinite(v[2]) && isfinite(v[3]) &&
            isfinite(v[4]) && v[4] >= threshold && (v[5] == 0.f || v[5] == 1.f) &&
            cx >= mode.padX && cx < mode.padX+mode.content && cy >= mode.padY && cy < mode.padY+mode.content) {
            const auto& p = result->regions[crop];
            Box b{sourceCoord(v[0],mode.padX,mode.content,p.left), sourceCoord(v[1],mode.padY,mode.content,p.top),
                  sourceCoord(v[2],mode.padX,mode.content,p.left), sourceCoord(v[3],mode.padY,mode.content,p.top),
                  v[4],int(v[5]),crop};
            if (b.x2 > b.x1 && b.y2 > b.y1) { boxes[i] = b; score = b.score; }
        }
    }
    if (!i) result->count = 0;
    __syncthreads();
    for (int n = 0; n < MaxBoxes; ++n) {
        scores[i] = score; winners[i] = i;
        __syncthreads();
        for (int s = Threads / 2; s; s >>= 1) {
            if (i < s && (scores[i+s] > scores[i] ||
                    (scores[i+s] == scores[i] && winners[i+s] < winners[i]))) {
                scores[i] = scores[i+s];
                winners[i] = winners[i+s];
            }
            __syncthreads();
        }
        if (!i) {
            selected = scores[0] < 0 ? -1 : winners[0];
            if (selected >= 0) { result->boxes[n] = boxes[selected]; result->count = n+1; }
        }
        __syncthreads();
        if (selected < 0) return;
        if (i == selected || (score >= 0 && boxes[i].cls == boxes[selected].cls &&
                              overlap(boxes[i],boxes[selected]) > iou)) score = -1.f;
        __syncthreads();
    }
}
} // namespace

void resizeFrame(const uint8_t* src, uint8_t* tmp, float* image, const AxisTap* x, const AxisTap* y, cudaStream_t stream) {
    resizeHorizontal<<<blocks(ContentW*Height),Threads,0,stream>>>(src,tmp,x);
    resizeVertical<<<blocks(ModelW*ModelH),Threads,0,stream>>>(tmp,image,y);
}
void selectPeaks(const float* heat, Result* result, cudaStream_t stream) {
    peaksKernel<<<1,Threads,0,stream>>>(heat,result);
}
void gatherCrops(const uint8_t* src, const Result* result, uint8_t* tmp, float* image, const AxisTap* taps,
                 CropMode mode, cudaStream_t stream) {
    if (mode.content != CropSize)
        cropHorizontal<<<blocks(NumCrops*CropSize*mode.content),Threads,0,stream>>>(src,result,tmp,taps,mode);
    cropBatch<<<blocks(NumCrops*mode.width*mode.height),Threads,0,stream>>>(src,result,tmp,taps,image,mode);
}
void postprocess(const float* candidates, Result* result, CropMode mode, float threshold, float iou, cudaStream_t stream) {
    mapNms<<<1,Threads,0,stream>>>(candidates,result,mode,threshold,iou);
}
}
