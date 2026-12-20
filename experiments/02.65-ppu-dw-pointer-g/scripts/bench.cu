#include "../../02.63-ppu-dw-batched-g/scripts/bench.cu"

// One device-resident table in the order [Q pointers, U pointers, G pointers].
extern "C" void pointer_batch(int t,int l,int p,int w,void **table) {
    static_assert(sizeof(void*)==8);
    if (w*p!=8192 || w%128 || l%128 || t%128 || uintptr_t(table)%8) exit(3);
    const float one=1.f,zero=0.f;
    BLAS(cublasGemmBatchedEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,w,t,l,&one,
        table,CUDA_R_16BF,w,table+p,CUDA_R_16BF,l,&zero,
        table+2*p,CUDA_R_16BF,p*w,p,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}
