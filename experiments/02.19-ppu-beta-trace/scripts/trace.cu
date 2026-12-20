#include "dw.cuh"

static cublasHandle_t handle;
extern "C" int init_handle() {
    BLAS(cublasCreate(&handle));
    int version;
    BLAS(cublasGetVersion(handle,&version));
    return version;
}
extern "C" void close_handle() { BLAS(cublasDestroy(handle)); }

extern "C" void run(int mode,int t,int h,int o,const BF *g,const BF *x,float *c,float *tmp) {
    auto add=[&]() {
        int count=o*h/4;
        sum4<<<(count+255)/256,256>>>(reinterpret_cast<float4*>(c),
                                      reinterpret_cast<const float4*>(tmp),count);
    };
    if (mode==3 || mode==4) weight_grad(handle,g,x,c,t,h,o,float(mode-3));
    else if (mode==5) add();
    else if (mode==JOINED) weight_grad(handle,g,x,c,micro*t,h,o,0);
    else {
        weight_grad(handle,g,x,c,t,h,o,0);
        for (int b=1;b<micro;++b) {
            weight_grad(handle,g+b*t*o,x+b*t*h,mode==BETA?c:tmp,t,h,o,mode==BETA?1.f:0.f);
            if (mode==SEPARATE) add();
        }
    }
    CUDA(cudaGetLastError());
}
