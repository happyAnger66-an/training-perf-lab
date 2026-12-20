#define finish_lt close_original
#include "../../02.237-ppu-train-relu-mask-width/scripts/bench.cu"
#undef finish_lt

struct HiddenPlan : ResidualPlan {
    int prepare(int t,int h,int o,int *found) {
        BLAS(cublasLtCreate(&lt));
        BLAS(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
        // D^T = relu(W X^T), beta=0.
        cublasOperation_t trans=CUBLAS_OP_T;
        BLAS(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
        BLAS(cublasLtMatrixLayoutCreate(&a,CUDA_R_16BF,h,o,h));
        BLAS(cublasLtMatrixLayoutCreate(&b,CUDA_R_16BF,h,t,h));
        BLAS(cublasLtMatrixLayoutCreate(&c,CUDA_R_16BF,o,t,o));
        BLAS(cublasLtMatrixLayoutCreate(&d,CUDA_R_16BF,o,t,o));
        cublasLtEpilogue_t op=CUBLASLT_EPILOGUE_RELU;
        auto set=cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_EPILOGUE,&op,sizeof(op));
        if (set!=CUBLAS_STATUS_SUCCESS) return 1000+int(set);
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

    int apply(cudaStream_t stream,int rank,const BF *w,const BF *x,BF *out) {
        int k=rank<0?selected:rank;
        if (k<0 || k>=n || k>=4) return -1;
        auto &v=choices[k];
        if (v.workspaceSize>budget || v.state!=CUBLAS_STATUS_SUCCESS) return -2;
        const float alpha=1.f,beta=0.f;
        auto rc=cublasLtMatmul(lt,desc,&alpha,w,a,x,b,&beta,out,c,out,d,&v.algo,workspace,budget,stream);
        if (rank>=0 && rc==CUBLAS_STATUS_SUCCESS) selected=rank;
        return int(rc);
    }
};

static HiddenPlan hidden_plans[8];

extern "C" int setup_hidden(int t,int *found) {
    return hidden_plans[current].prepare(t,512,512,found);
}

extern "C" int activation(cudaStream_t stream,int rank,const BF *w,const BF *x,BF *out) {
    return hidden_plans[current].apply(stream,rank,w,x,out);
}

// All 16 Lt calls execute in order on a single stream. No overlap is allowed.
// Probes use private allocations in both arms. Only the steady-state reservation changes.
static bool shared_scratch=false;

extern "C" void layout_scratch(int share,unsigned long long *sizes) {
    CUDA(cudaDeviceSynchronize());
    size_t before,after,total;
    CUDA(cudaMemGetInfo(&before,&total));
    for(int i=0;i<16;++i) {
        ResidualPlan &p=i<8 ? plans[i] : static_cast<ResidualPlan&>(hidden_plans[i-8]);
        if (p.selected<0 || !p.workspace || p.budget!=plans[0].budget) exit(9);
        sizes[i]=p.choices[p.selected].workspaceSize;
        if (sizes[i]>p.budget) exit(10);
        if (share && i>0) {
            CUDA(cudaFree(p.workspace));
            p.workspace=plans[0].workspace;
        }
    }
    shared_scratch=share;
    CUDA(cudaMemGetInfo(&after,&total));
    sizes[16]=before;
    sizes[17]=after;
    sizes[18]=plans[0].budget;
}

static void detach_aliases() {
    if (!shared_scratch) return;
    // Only plans[0] owns the shared allocation. cudaFree(nullptr) is a no-op.
    for(int i=1;i<8;++i) plans[i].workspace=nullptr;
    for(auto &p:hidden_plans) p.workspace=nullptr;
    shared_scratch=false;
}

extern "C" void finish_lt() {
    detach_aliases();
    close_original();
    for (auto &p:hidden_plans) {
        if (p.lt) p.close_original();
        p=HiddenPlan{};
    }
}
