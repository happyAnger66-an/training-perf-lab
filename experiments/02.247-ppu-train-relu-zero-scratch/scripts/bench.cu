#include "../../02.245-ppu-train-relu-shared-scratch/scripts/bench.cu"

// Allocate once before the first query and keep a single owner in plans[0].
// Mode 0/private, 1/shared, 2/no scratch. Share only within this serial graph.
static int layout_mode=0;
static size_t start_free=0;
static int allocations=0;

extern "C" void begin_layout(int mode) {
    if (mode<0 || mode>2) exit(11);
    layout_mode=mode;
    allocations=0;
    CUDA(cudaDeviceSynchronize());
    size_t total;
    CUDA(cudaMemGetInfo(&start_free,&total));
}

static size_t bytes_per_buffer() {
    return layout_mode==2 ? 0 : ResidualPlan::budget;
}

extern "C" int make_plan(int relu,int t,int *found) {
    ResidualPlan &p=relu ? static_cast<ResidualPlan&>(hidden_plans[current]) : plans[current];
    const int h=512,o=relu?512:256;
    BLAS(cublasLtCreate(&p.lt));
    BLAS(cublasLtMatmulDescCreate(&p.desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t trans=CUBLAS_OP_T;
    BLAS(cublasLtMatmulDescSetAttribute(p.desc,CUBLASLT_MATMUL_DESC_TRANSA,&trans,sizeof(trans)));
    if (relu) {
        cublasLtEpilogue_t op=CUBLASLT_EPILOGUE_RELU;
        BLAS(cublasLtMatmulDescSetAttribute(p.desc,CUBLASLT_MATMUL_DESC_EPILOGUE,&op,sizeof(op)));
    }
    BLAS(cublasLtMatrixLayoutCreate(&p.a,CUDA_R_16BF,h,o,h));
    BLAS(cublasLtMatrixLayoutCreate(&p.b,CUDA_R_16BF,h,t,h));
    BLAS(cublasLtMatrixLayoutCreate(&p.c,CUDA_R_16BF,o,t,o));
    BLAS(cublasLtMatrixLayoutCreate(&p.d,CUDA_R_16BF,o,t,o));
    cublasLtMatmulPreference_t pref;
    BLAS(cublasLtMatmulPreferenceCreate(&pref));
    size_t bytes=bytes_per_buffer();
    BLAS(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &bytes,sizeof(bytes)));
    auto rc=cublasLtMatmulAlgoGetHeuristic(p.lt,p.desc,p.a,p.b,p.c,p.d,pref,4,p.choices,&p.n);
    BLAS(cublasLtMatmulPreferenceDestroy(pref));
    *found=p.n;
    if (bytes && (!layout_mode || !allocations)) {
        CUDA(cudaMalloc(&p.workspace,bytes));
        ++allocations;
    } else if (bytes) {
        p.workspace=plans[0].workspace;
        if (!p.workspace) exit(12);
    }
    shared_scratch=layout_mode==1;
    return int(rc);
}

extern "C" int run_plan(int relu,cudaStream_t stream,int rank,const BF *w,const BF *x,const BF *y,BF *out) {
    ResidualPlan &p=relu ? static_cast<ResidualPlan&>(hidden_plans[current]) : plans[current];
    int k=rank<0?p.selected:rank;
    if (k<0 || k>=p.n || k>=4 || (!relu && out==y)) return -1;
    auto &v=p.choices[k];
    size_t bytes=bytes_per_buffer();
    if (v.workspaceSize>bytes || v.state!=CUBLAS_STATUS_SUCCESS) return -2;
    const float alpha=1.f,beta=relu?0.f:-1.f;
    auto rc=cublasLtMatmul(p.lt,p.desc,&alpha,w,p.a,x,p.b,&beta,relu?out:y,p.c,out,p.d,
                          &v.algo,p.workspace,bytes,stream);
    if (rank>=0 && rc==CUBLAS_STATUS_SUCCESS) p.selected=rank;
    return int(rc);
}

extern "C" void read_layout(unsigned long long *sizes) {
    CUDA(cudaDeviceSynchronize());
    size_t total,after;
    CUDA(cudaMemGetInfo(&after,&total));
    for(int i=0;i<16;++i) {
        ResidualPlan &p=i<8 ? plans[i] : static_cast<ResidualPlan&>(hidden_plans[i-8]);
        if (p.selected<0) exit(13);
        sizes[i]=p.choices[p.selected].workspaceSize;
    }
    sizes[16]=start_free;
    sizes[17]=after;
    sizes[18]=bytes_per_buffer();
    sizes[19]=allocations;
}
