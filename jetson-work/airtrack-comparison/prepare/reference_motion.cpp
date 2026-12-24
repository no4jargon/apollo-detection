#include <cstdint>
#include <cmath>
#include <array>
#include <algorithm>
using std::isfinite;
#define __device__
#define __global__
struct float2 {float x,y;};
struct Coord {int x,y,z;};
Coord blockIdx{},blockDim{1,1,1},threadIdx{};
int __float2int_rd(float f) { return int(std::floor(f)); }
int __float2int_rn(float f) { return int(std::nearbyint(f)); }
constexpr int width = 1920, height = 1216;
constexpr int left = 96, top = 486, roiWidth = 1728, roiHeight = 730;
constexpr int patchWidth = 576, patchHeight = 320;
constexpr int sampleCols = 64, sampleRows = 40, sampleCount = sampleCols * sampleRows;
constexpr int fitThreads = 128, scoringAnchors = 256;
constexpr float radius = roiWidth * .0025f;
constexpr float halfWidth = (roiWidth - 1) * .5f, halfHeight = (roiHeight - 1) * .5f;
constexpr float centerX = left + halfWidth, centerY = top + halfHeight;

__global__ void prepareKernel(const uint8_t* previous, const uint8_t* current, float* input) {
    const int x = blockIdx.x * blockDim.x + threadIdx.x;
    const int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= patchWidth || y >= patchHeight) return;
    const int plane = blockIdx.z;
    const uint8_t* pixels = plane ? current : previous;
    // OpenCV resize uses half-pixel centers. The horizontal factor of three
    // maps each patch pixel exactly onto a source column.
    const int sourceX = left + 3 * x + 1;
    const float sourceY = top + (y + .5f) * (float(roiHeight) / patchHeight) - .5f;
    const int y0 = __float2int_rd(sourceY);
    const float v0 = pixels[y0 * width + sourceX], v1 = pixels[(y0 + 1) * width + sourceX];
    const float value = fmaf(sourceY - y0, v1 - v0, v0);
    constexpr float scale = (1.f/69.85f + 1.f/68.81f + 1.f/72.45f) / 3.f;
    constexpr float offset = (118.93f/69.85f + 113.97f/68.81f + 102.60f/72.45f) / 3.f;
    input[(plane * patchHeight + y) * patchWidth + x] = fmaf(value, scale, -offset);
}

// x and y are [-1,1] coordinates in the ROI. The flow remains in native pixels.
struct Sample { float x, y, dx, dy; };
struct Field { float x0, xx, xy, y0, yx, yy; };

__device__ bool loadSample(const float* motion, int i, Sample& s) {
    // Integer rounding is identical to round(linspace(...)) for these odd denominators.
    const int px = ((i % sampleCols) * (roiWidth - 1) + (sampleCols - 1)/2) / (sampleCols - 1);
    const int py = ((i / sampleCols) * (roiHeight - 1) + (sampleRows - 1)/2) / (sampleRows - 1);
    const float2 d = reinterpret_cast<const float2*>(motion)[i];
    s = {(px - halfWidth) / halfWidth, (py - halfHeight) / halfHeight, d.x, d.y};
    return px + d.x >= 0 && px + d.x <= roiWidth - 1 && py + d.y >= 0 && py + d.y <= roiHeight - 1;
}

__device__ float errorSquared(const Field& f, const Sample& s) {
    const float ex = (f.x0 + f.xx*s.x + f.xy*s.y) - s.dx;
    const float ey = (f.y0 + f.yx*s.x + f.yy*s.y) - s.dy;
    return ex*ex + ey*ey;
}

__device__ bool usable(const Field& f) {
    const float det = (1.f + f.xx/halfWidth)*(1.f + f.yy/halfHeight)
                      - (f.xy/halfHeight)*(f.yx/halfWidth);
    return isfinite(f.x0) && isfinite(f.y0) && isfinite(det) && det > 1e-6f;
}

__device__ unsigned hashIndex(unsigned x) {
    x ^= x >> 16; x *= 0x7feb352dU;
    x ^= x >> 15; x *= 0x846ca68bU;
    return x ^ (x >> 16);
}

__device__ bool hypothesis(const float* samples, int id, Field& f) {
    Sample a,b,c;
    if (!loadSample(samples, hashIndex(3*id+1) % sampleCount, a) ||
        !loadSample(samples, hashIndex(3*id+2) % sampleCount, b) ||
        !loadSample(samples, hashIndex(3*id+3) % sampleCount, c)) return false;
    const float x1=b.x-a.x, y1=b.y-a.y, x2=c.x-a.x, y2=c.y-a.y;
    const float det=x1*y2-x2*y1;
    if (fabsf(det)<.001f) return false;
    f.xx=((b.dx-a.dx)*y2-(c.dx-a.dx)*y1)/det;
    f.xy=(x1*(c.dx-a.dx)-x2*(b.dx-a.dx))/det;
    f.yx=((b.dy-a.dy)*y2-(c.dy-a.dy)*y1)/det;
    f.yy=(x1*(c.dy-a.dy)-x2*(b.dy-a.dy))/det;
    f.x0=a.dx-f.xx*a.x-f.xy*a.y;
    f.y0=a.dy-f.yx*a.x-f.yy*a.y;
    return usable(f);
}

// Accumulate moments of the normalized positions and their two displacements.
enum Moment { N, X, Y, XX, XY, YY, DX, DY, XDX, YDX, XDY, YDY, momentCount };

__device__ Field regress(const float* m, Field fallback) {
    if (m[N] < 1.f) return fallback;
    const float x=m[X]/m[N], y=m[Y]/m[N], dx=m[DX]/m[N], dy=m[DY]/m[N];
    const float xx=m[XX]-m[X]*x, xy=m[XY]-m[X]*y, yy=m[YY]-m[Y]*y;
    const float det=xx*yy-xy*xy;
    if (!(m[N]>=3.f && det>1e-6f*fmaxf(1.f,xx*yy))) return {dx,0,0,dy,0,0};
    const float xdx=m[XDX]-m[X]*dx, ydx=m[YDX]-m[Y]*dx;
    const float xdy=m[XDY]-m[X]*dy, ydy=m[YDY]-m[Y]*dy;
    Field f{};
    f.xx=(yy*xdx-xy*ydx)/det; f.xy=(xx*ydx-xy*xdx)/det;
    f.yx=(yy*xdy-xy*ydy)/det; f.yy=(xx*ydy-xy*xdy)/det;
    f.x0=dx-f.xx*x-f.xy*y; f.y0=dy-f.yx*x-f.yy*y;
    return usable(f) ? f : fallback;
}

__device__ int readBlackBorder(const uint8_t* image, int x, int y) {
    return unsigned(x)<width && unsigned(y)<height ? image[y*width+x] : 0;
}

__global__ void warpKernel(const uint8_t* previous, const uint8_t* current,
                           const float* matrix, float* pair) {
    const int x=blockIdx.x*blockDim.x+threadIdx.x, y=blockIdx.y*blockDim.y+threadIdx.y;
    if (x>=width || y>=height) return;
    // Match OpenCV affine's 10-bit coordinate intermediates and 5-bit bilinear table.
    const int px=(__float2int_rn((matrix[1]*y+matrix[2])*1024.f) +
                  __float2int_rn(matrix[0]*x*1024.f) + 16) >> 5;
    const int py=(__float2int_rn((matrix[4]*y+matrix[5])*1024.f) +
                  __float2int_rn(matrix[3]*x*1024.f) + 16) >> 5;
    const int x0=px>>5, y0=py>>5, fx=px&31, fy=py&31;
    const int topRow=(32-fx)*readBlackBorder(previous,x0,y0)+fx*readBlackBorder(previous,x0+1,y0);
    const int bottomRow=(32-fx)*readBlackBorder(previous,x0,y0+1)+fx*readBlackBorder(previous,x0+1,y0+1);
    const int value=((32-fy)*topRow+fy*bottomRow+512)>>10;
    const int i=y*width+x;
    pair[i]=value*(1.f/255.f);
    pair[width*height+i]=current[i]*(1.f/255.f);
}


extern "C" void check_prep(const uint8_t* prev,const uint8_t* cur,float *out) {
 for(int z=0;z<2;z++) for(int y=0;y<320;y++) for(int x=0;x<576;x++){blockIdx={x,y,z};prepareKernel(prev,cur,out);}
}
extern "C" void check_warp(const uint8_t* prev,const uint8_t* cur,const float* m,float *out) {
 for(int y=0;y<1216;y++) for(int x=0;x<1920;x++){blockIdx={x,y,0};warpKernel(prev,cur,m,out);}
}
extern "C" void check_fit(const float* samples,float* mat){
  int winner=-1; float best=-1; Field fit{};
  for(int tid=0;tid<fitThreads;tid++){
   Field candidate{};
   if(!hypothesis(samples,tid,candidate))continue;
   int count=0;float cost=0;
   for(int j=0;j<scoringAnchors;j++){Sample s;if(loadSample(samples,hashIndex(10001+j)%sampleCount,s)){
      float e=errorSquared(candidate,s);if(e<=radius*radius){count++;cost+=e;}
   }}
   float quality=count-cost/(scoringAnchors*radius*radius);
   if(count>=3 && quality>best){best=quality;winner=tid;fit=candidate;}
  }
  for(int pass=0;pass<2;pass++){
    std::array<std::array<float,momentCount>,fitThreads> workers{};
    for(int i=0;i<sampleCount;i++){
       auto& m=workers[i%fitThreads]; Sample s;
       if(!loadSample(samples,i,s) || ((winner>=0 || pass>0) && errorSquared(fit,s)>radius*radius)) continue;
       m[N]+=1;m[X]+=s.x;m[Y]+=s.y;m[XX]+=s.x*s.x;m[XY]+=s.x*s.y;m[YY]+=s.y*s.y;
       m[DX]+=s.dx;m[DY]+=s.dy;m[XDX]+=s.x*s.dx;m[YDX]+=s.y*s.dx;m[XDY]+=s.x*s.dy;m[YDY]+=s.y*s.dy;
    }
    std::array<float,momentCount> m{};
    for(int w=0;w<fitThreads;w+=32){
      for(int off=16;off;off/=2) for(int j=0;j<off;j++) for(int k=0;k<momentCount;k++)workers[w+j][k]+=workers[w+j+off][k];
      for(int k=0;k<momentCount;k++)m[k]+=workers[w][k];
    }
    fit=regress(m.data(),fit);
  }
  const float ax=fit.xx/halfWidth, bx=fit.xy/halfHeight, ay=fit.yx/halfWidth, by=fit.yy/halfHeight;
  mat[0]=1+ax;mat[1]=bx;mat[2]=fit.x0-ax*centerX-bx*centerY;mat[3]=ay;mat[4]=1+by;mat[5]=fit.y0-ay*centerX-by*centerY;
}
