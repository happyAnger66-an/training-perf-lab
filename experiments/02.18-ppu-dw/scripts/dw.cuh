#pragma once
#include "linear.cuh"

constexpr int micro=4;
enum Strategy { SEPARATE, BETA, JOINED };
const char *names[]={"separate","beta","joined"};

__global__ void sum4(float4 *out,const float4 *tmp,int vectors) {
    const int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if (idx<vectors) {
        float4 a=out[idx],b=tmp[idx];
        out[idx]=make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);
    }
}

void weight_grad(cublasHandle_t handle,const BF *g,const BF *x,float *c,
                 int t,int h,int o,float beta) {
    // dW[O,H] = G^T X + beta*dW. The library sees dW^T = X^T G.
    const float one=1;
    BLAS(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_T,h,o,t,&one,
         x,CUDA_R_16BF,h,g,CUDA_R_16BF,o,&beta,c,CUDA_R_32F,h,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}
