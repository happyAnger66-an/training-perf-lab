#include "../../02.39-ppu-dw-partials/scripts/partials.cuh"

static cublasHandle_t handle;
extern "C" int init_handle() {
    BLAS(cublasCreate(&handle));
    int version; BLAS(cublasGetVersion(handle,&version)); return version;
}
extern "C" void close_handle() { BLAS(cublasDestroy(handle)); }

extern "C" void reference(int t,int h,int o,const BF *g,const BF *x,BF *gt,float *c) {
    pack(g,gt,t,o);
    reg4<<<dim3(h/64,o/64),dim3(16,16)>>>(gt,x,c,h,t);
    CUDA(cudaGetLastError());
    CUDA(cudaDeviceSynchronize());
}

extern "C" void run(int mode,int t,int h,int o,const BF *g,const BF *x,float *slots,BF *lo) {
    if (mode<4) staged<false>(handle,mode+1,t,h,o,g,x,slots,nullptr);
    else staged<true>(handle,mode-3,t,h,o,g,x,slots,lo);
    CUDA(cudaGetLastError());
}
