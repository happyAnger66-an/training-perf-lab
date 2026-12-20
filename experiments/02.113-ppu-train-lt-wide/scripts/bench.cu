#include "../../02.95-ppu-adamw-coeff/scripts/bench.cu"

extern "C" void bind_stream(cudaStream_t stream) {
    BLAS(cublasSetStream(handle,stream));
}

// The graph captures the same kernels as scheduled(4) on a non-default stream.
extern "C" void on_stream(cudaStream_t stream,int count,float *d,BF *lo,double *work,float *norm,float *scale,
                          float4 *w,float4 *m,float4 *v,float *step,float *coeff,BFGroup<4> *low,
                          const float2 *table) {
    if (count!=4096*4096 || uintptr_t(d)%16 || uintptr_t(w)%16 || uintptr_t(m)%16 ||
        uintptr_t(v)%16 || uintptr_t(low)%8 || uintptr_t(table)%8) exit(3);
    int n=count/4,blocks=std::min(4096,(n+255)/256);
    auto g=reinterpret_cast<float4*>(d);
    auto tmp=reinterpret_cast<float*>(work);
    partial_norm<true,false><<<blocks,256,0,stream>>>(g,reinterpret_cast<BFGroup<4>*>(lo),tmp,n);
    finish_step<true><<<1,256,0,stream>>>(tmp,norm,scale,blocks,step,coeff,table);
    // partial_norm grid-strides. decay_weights handles exactly one float4 per thread.
    decay_weights<<<(n+255)/256,256,0,stream>>>(w,m,v,g,scale,coeff,n,low);
    CUDA(cudaGetLastError());
}
#include <cublasLt.h>

namespace residual {
cublasLtHandle_t lt;
cublasLtMatmulDesc_t desc;
cublasLtMatrixLayout_t a,b,c,d;
cublasLtMatmulHeuristicResult_t choices[4]{};
int n=0,selected=-1;
constexpr size_t budget=32u<<20;
void *workspace=nullptr;
}

extern "C" int prepare_lt(int t,int h,int o,int *found) {
    using namespace residual;
    BLAS(cublasLtCreate(&lt));
    BLAS(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    // D^T = W X^T - Y^T. W is row-major O x H, hence transpose A.
    cublasOperation_t trans=CUBLAS_OP_T;
    BLAS(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    BLAS(cublasLtMatrixLayoutCreate(&a,CUDA_R_16BF,h,o,h));
    BLAS(cublasLtMatrixLayoutCreate(&b,CUDA_R_16BF,h,t,h));
    BLAS(cublasLtMatrixLayoutCreate(&c,CUDA_R_16BF,o,t,o));
    BLAS(cublasLtMatrixLayoutCreate(&d,CUDA_R_16BF,o,t,o));
    cublasLtMatmulPreference_t pref;
    BLAS(cublasLtMatmulPreferenceCreate(&pref));
    BLAS(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &budget,sizeof(budget)));
    auto rc=cublasLtMatmulAlgoGetHeuristic(lt,desc,a,b,c,d,pref,4,choices,&n);
    BLAS(cublasLtMatmulPreferenceDestroy(pref));
    *found=n;
    CUDA(cudaMalloc(&workspace,budget));
    return int(rc);
}

extern "C" int direct(cudaStream_t stream,int rank,const BF *w,const BF *x,const BF *y,BF *out) {
    using namespace residual;
    int k=rank<0?selected:rank;
    if (k<0 || k>=n || k>=4 || out==y) return -1;
    auto &v=choices[k];
    if (v.workspaceSize>budget || v.state!=CUBLAS_STATUS_SUCCESS) return -2;
    const float alpha=1.f,beta=-1.f;
    auto rc=cublasLtMatmul(lt,desc,&alpha,w,a,x,b,&beta,y,c,out,d,&v.algo,workspace,budget,stream);
    if (rank>=0 && rc==CUBLAS_STATUS_SUCCESS) selected=rank;
    return int(rc);
}

extern "C" void finish_lt() {
    using namespace residual;
    CUDA(cudaFree(workspace));
    BLAS(cublasLtMatrixLayoutDestroy(a));
    BLAS(cublasLtMatrixLayoutDestroy(b));
    BLAS(cublasLtMatrixLayoutDestroy(c));
    BLAS(cublasLtMatrixLayoutDestroy(d));
    BLAS(cublasLtMatmulDescDestroy(desc));
    BLAS(cublasLtDestroy(lt));
}
