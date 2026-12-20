#include "../../02.47-ppu-dw-clip/scripts/bench.cu"

// Row-major G[T,O] = U[T,L] Q[L,O]. The library sees G^T = Q^T U^T.
// ld is the full output row stride even if g points into a narrow slice.
extern "C" void produce(int t,int l,int o,int ld,const BF *u,const BF *q,BF *g) {
    if (ld<o || (o%128) || (ld%128) || uintptr_t(g)%16) exit(3);
    const float one=1.f,zero=0.f;
    BLAS(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,o,t,l,&one,q,CUDA_R_16BF,o,
        u,CUDA_R_16BF,l,&zero,g,CUDA_R_16BF,ld,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}
