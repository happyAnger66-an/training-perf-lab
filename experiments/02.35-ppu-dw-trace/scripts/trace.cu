#include "../../02.34-ppu-cast/scripts/cast.cuh"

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

extern "C" void run(int mode,int t,int h,int o,const BF *g,const BF *x,float *hi,BF *lo) {
    if (mode==2) grad_bf(handle,g,x,lo,4*t,h,o,0.f);
    else {
        for (int i=0;i<4;++i) {
            if (mode==1) grad_bf(handle,g+i*t*o,x+i*t*h,lo,t,h,o,i?1.f:0.f);
            else weight_grad(handle,g+i*t*o,x+i*t*h,hi,t,h,o,i?1.f:0.f);
        }
        if (mode>=3) convert(mode==3?1:(mode==4?4:8),hi,lo,h*o);
    }
    CUDA(cudaGetLastError());
}
