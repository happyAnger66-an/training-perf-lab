#include "../../02.37-ppu-dw-merge/scripts/merge.cuh"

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

extern "C" void run(int mode,int t,int h,int o,const BF *g,const BF *x,float *hi,BF *lo,float *delta) {
    compute(handle,mode,t,h,o,g,x,hi,delta,lo);
    CUDA(cudaGetLastError());
}
