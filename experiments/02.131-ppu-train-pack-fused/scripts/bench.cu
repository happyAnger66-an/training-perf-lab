#include "../../02.109-ppu-train-lt/scripts/bench.cu"

// BF16 X[512,512] and Y[512,256]. The destination tails are cleared once.
// Exact vector counts, fixed 16-byte alignment and full CTAs, no scalar tail.
__global__ void stage_pair(const uint4 *x,const uint4 *y,uint4 *dst_x,uint4 *dst_y) {
    constexpr int nx=512*512/8;
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<nx) dst_x[i]=x[i];
    else dst_y[i-nx]=y[i-nx];
}

extern "C" void pack_pair(cudaStream_t stream,const uint4 *x,const uint4 *y,uint4 *a,uint4 *b) {
    stage_pair<<<192,256,0,stream>>>(x,y,a,b);
    CUDA(cudaGetLastError());
}
