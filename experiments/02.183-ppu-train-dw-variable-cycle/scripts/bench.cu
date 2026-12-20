#include "../../02.105-ppu-train-graph/scripts/bench.cu"
#include <cublasLt.h>

struct ResidualPlan {
cublasLtHandle_t lt;
cublasLtMatmulDesc_t desc;
cublasLtMatrixLayout_t a,b,c,d;
cublasLtMatmulHeuristicResult_t choices[4]{};
int n=0,selected=-1;
static constexpr size_t budget=32u<<20;
void *workspace=nullptr;

int prepare_lt(int t,int h,int o,int *found) {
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

int direct(cudaStream_t stream,int rank,const BF *w,const BF *x,const BF *y,BF *out) {
    int k=rank<0?selected:rank;
    if (k<0 || k>=n || k>=4 || out==y) return -1;
    auto &v=choices[k];
    if (v.workspaceSize>budget || v.state!=CUBLAS_STATUS_SUCCESS) return -2;
    const float alpha=1.f,beta=-1.f;
    auto rc=cublasLtMatmul(lt,desc,&alpha,w,a,x,b,&beta,y,c,out,d,&v.algo,workspace,budget,stream);
    if (rank>=0 && rc==CUBLAS_STATUS_SUCCESS) selected=rank;
    return int(rc);
}

void finish_lt() {
    CUDA(cudaFree(workspace));
    BLAS(cublasLtMatrixLayoutDestroy(a));
    BLAS(cublasLtMatrixLayoutDestroy(b));
    BLAS(cublasLtMatrixLayoutDestroy(c));
    BLAS(cublasLtMatrixLayoutDestroy(d));
    BLAS(cublasLtMatmulDescDestroy(desc));
    BLAS(cublasLtDestroy(lt));
}

};

// Select at capture time and during independent eager replay, never inside a graph.
static ResidualPlan plans[8];
static int current=0;

extern "C" void select_lt(int slot) {
    if (slot<0 || slot>=8) exit(6);
    current=slot;
}
extern "C" int prepare_lt(int t,int h,int o,int *found) {
    return plans[current].prepare_lt(t,h,o,found);
}
extern "C" int direct(cudaStream_t stream,int rank,const BF *w,const BF *x,const BF *y,BF *out) {
    return plans[current].direct(stream,rank,w,x,y,out);
}
extern "C" void finish_lt() {
    for(auto &p:plans) {
        p.finish_lt();
        p=ResidualPlan{};
    }
}

// Reconstruct the omitted last R rows of G^T X before clipping the complete gradient.
// Each CTA updates 2 rows of the 256 x 512 matrix. No padded examples enter dW.
// Preserve the 8 virtual warp sums and the FP32 reduction tree of 02.45.
__device__ float row_pair_norm(float a,float b) {
    __shared__ float partial[8];
    int lane=threadIdx.x&31, warp=threadIdx.x/32;
    #pragma unroll
    for(int offset=16;offset;offset/=2) {
        a+=__shfl_down_sync(0xffffffff,a,offset);
        b+=__shfl_down_sync(0xffffffff,b,offset);
    }
    if(!lane) {
        partial[warp]=a;
        partial[warp+4]=b;
    }
    __syncthreads();
    if(!warp) {
        a=lane<8?partial[lane]:0.f;
        #pragma unroll
        for(int offset=4;offset;offset/=2)
            a+=__shfl_down_sync(0xffffffff,a,offset);
    }
    return a;
}

template<int R,int Rows>
__global__ void last_outer(float4 *d,const BF *g,const BFGroup<4> *x,float *tmp) {
    int i=blockIdx.x*256+threadIdx.x;
    float4 v=d[i],w;
    if constexpr (Rows==2) w=d[i+128];
    #pragma unroll
    for(int r=0;r<R;++r) {
        float a=__bfloat162float(g[r*256+i/128]);
        BFGroup<4> b=x[r*128+i%128];
        v.x+=a*__bfloat162float(b.data[0]);
        v.y+=a*__bfloat162float(b.data[1]);
        v.z+=a*__bfloat162float(b.data[2]);
        v.w+=a*__bfloat162float(b.data[3]);
        if constexpr (Rows==2) {
            float u=__bfloat162float(g[r*256+i/128+1]);
            w.x+=u*__bfloat162float(b.data[0]);
            w.y+=u*__bfloat162float(b.data[1]);
            w.z+=u*__bfloat162float(b.data[2]);
            w.w+=u*__bfloat162float(b.data[3]);
        }
    }
    d[i]=v;
    if constexpr (Rows==2) {
        d[i+128]=w;
        float sum=row_pair_norm((v.x*v.x+v.y*v.y)+(v.z*v.z+v.w*v.w),
                                (w.x*w.x+w.y*w.y)+(w.z*w.z+w.w*w.w));
        if (!threadIdx.x) tmp[blockIdx.x]=sum;
    } else {
        float sum=reduce_block((v.x*v.x+v.y*v.y)+(v.z*v.z+v.w*v.w));
        if (!threadIdx.x) tmp[blockIdx.x]=sum;
    }
}

extern "C" void attributes(int rows,int *values) {
    cudaFuncAttributes attr{};
    const void *fn=nullptr;
    switch(rows) {
        case 0: fn=reinterpret_cast<const void*>(partial_norm<true,false>); break;
        case 401: fn=reinterpret_cast<const void*>(last_outer<4,1>); break;
        case 402: fn=reinterpret_cast<const void*>(last_outer<4,2>); break;
        case 801: fn=reinterpret_cast<const void*>(last_outer<8,1>); break;
        case 802: fn=reinterpret_cast<const void*>(last_outer<8,2>); break;
        case 1601: fn=reinterpret_cast<const void*>(last_outer<16,1>); break;
        case 1602: fn=reinterpret_cast<const void*>(last_outer<16,2>); break;
        case 2401: fn=reinterpret_cast<const void*>(last_outer<24,1>); break;
        case 2402: fn=reinterpret_cast<const void*>(last_outer<24,2>); break;
        case 3201: fn=reinterpret_cast<const void*>(last_outer<32,1>); break;
        case 3202: fn=reinterpret_cast<const void*>(last_outer<32,2>); break;
        case 4001: fn=reinterpret_cast<const void*>(last_outer<40,1>); break;
        case 4002: fn=reinterpret_cast<const void*>(last_outer<40,2>); break;
        case 4401: fn=reinterpret_cast<const void*>(last_outer<44,1>); break;
        case 4402: fn=reinterpret_cast<const void*>(last_outer<44,2>); break;
        case 6401: fn=reinterpret_cast<const void*>(last_outer<64,1>); break;
        case 6402: fn=reinterpret_cast<const void*>(last_outer<64,2>); break;
        default: exit(5);
    }
    CUDA(cudaFuncGetAttributes(&attr,fn));
    values[0]=attr.numRegs;
    values[1]=int(attr.localSizeBytes);
    values[2]=int(attr.sharedSizeBytes);
    values[3]=attr.maxThreadsPerBlock;
}

extern "C" void norm_last(int rows,cudaStream_t stream,const BF *g,const BFGroup<4> *x,
                         int count,float *d,BF *lo,double *work,float *norm,float *scale,
                         float4 *w,float4 *m,float4 *v,float *step,float *coeff,BFGroup<4> *low,
                         const float2 *table) {
    if (count!=256*512 || uintptr_t(d)%16 || uintptr_t(x)%8) exit(3);
    auto out=reinterpret_cast<float4*>(d);
    auto tmp=reinterpret_cast<float*>(work);
    switch(rows) {
        case 401: last_outer<4,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 402: last_outer<4,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 801: last_outer<8,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 802: last_outer<8,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 1601: last_outer<16,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 1602: last_outer<16,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 2401: last_outer<24,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 2402: last_outer<24,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 3201: last_outer<32,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 3202: last_outer<32,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 4001: last_outer<40,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 4002: last_outer<40,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 4401: last_outer<44,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 4402: last_outer<44,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 6401: last_outer<64,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 6402: last_outer<64,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        default: exit(5);
    }
    finish_step<true><<<1,256,0,stream>>>(tmp,norm,scale,128,step,coeff,table);
    decay_weights<<<128,256,0,stream>>>(w,m,v,out,scale,coeff,32768,low);
    CUDA(cudaGetLastError());
}
