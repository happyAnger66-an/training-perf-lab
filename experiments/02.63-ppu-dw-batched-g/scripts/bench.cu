#include "../../02.59-ppu-dw-strided-g/scripts/bench.cu"

// U[p,T,L] and Q[p,L,w] are already dense. Only the output layout changes.
extern "C" void batched(int t,int l,int p,int w,int interleave,
                        const BF *u,const BF *q,BF *g) {
    if (w*p!=8192 || w%128 || l%128 || t%128 || uintptr_t(g)%16) exit(3);
    const float one=1.f,zero=0.f;
    int ld=interleave?p*w:w;
    long long stride=interleave?w:t*w;
    if ((p-1)*stride+(t-1)*ld+w!=p*t*w) exit(3);
    BLAS(cublasGemmStridedBatchedEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,
        w,t,l,&one,q,CUDA_R_16BF,w,l*w,u,CUDA_R_16BF,l,t*l,&zero,
        g,CUDA_R_16BF,ld,stride,p,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}
