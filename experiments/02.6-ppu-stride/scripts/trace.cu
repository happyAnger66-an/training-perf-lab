#include "kernels.cuh"
#include "padded.cuh"
#include "reuse.cuh"
extern "C" int trace_mm(int mode, BF *a,BF *b,float *c) {
    constexpr int n=4096;
    switch(mode) {
        case 0: reg4<<<dim3(64,64),dim3(16,16)>>>(a,b,c,n,n); break;
        case 1: tensor16<<<dim3(128,128),128>>>(a,b,c,n,n); break;
        case 2: padded_tensor16<<<dim3(128,128),128>>>(a,b,c,n,n,n,n); break;
        case 3: padded_tensor16<<<dim3(128,128),128>>>(a,b,c,n,n,n+64,n+64); break;
        case 4: reuse<1,2><<<dim3(64,128),128>>>(a,b,c,n,n); break;
        case 5: reuse<2,1><<<dim3(128,64),128>>>(a,b,c,n,n); break;
        case 6: reuse<2,2><<<dim3(64,64),128>>>(a,b,c,n,n); break;
        default: return -1;
    }
    return int(cudaGetLastError());
}
