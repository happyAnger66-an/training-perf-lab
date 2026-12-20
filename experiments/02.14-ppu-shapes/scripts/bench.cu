#include "kernels.cuh"
#include "pipeline.cuh"
#include "stages.cuh"
#define PROBE_KERNEL_ONLY
#include "probe.cuh"
#include <cublas_v2.h>
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CUDA(call) do { cudaError_t status=(call); if (status!=cudaSuccess) { \
    fprintf(stderr,"%d: %s\n",__LINE__,cudaGetErrorString(status)); exit(1); } } while(0)
#define BLAS(call) do { cublasStatus_t status=(call); if (status!=CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr,"%d: BLAS %d\n",__LINE__,int(status)); exit(2); } } while(0)

struct Shape { int m,n,k; };
#ifdef GRID_SWEEP
#include "grid.cuh"
#endif
const char *labels[]={"s5","p5","blas"};
cublasHandle_t handle;

void bench(FILE *out,int seed,Shape shape,std::mt19937 &gen) {
    const int m=shape.m, n=shape.n, k=shape.k;
    if (m<128 || n<128 || k<128 || m%128 || n%128 || k%16 ||
        m>8192 || n>8192 || k>8192) exit(3);
    std::vector<BF> ha(m*k), hb(k*n);
    std::vector<float> ref(m*n), got(m*n);
    for (auto &v:ha) v=__float2bfloat16((int(gen()%17)-8)/8.f);
    for (auto &v:hb) v=__float2bfloat16((int(gen()%17)-8)/8.f);
    BF *a,*b;
    float *c;
    CUDA(cudaMalloc(&a,m*k*sizeof(BF)));
    CUDA(cudaMalloc(&b,k*n*sizeof(BF)));
    CUDA(cudaMalloc(&c,m*n*sizeof(float)));
    CUDA(cudaMemcpy(a,ha.data(),m*k*sizeof(BF),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(b,hb.data(),k*n*sizeof(BF),cudaMemcpyHostToDevice));
    const dim3 grid(n/128,m/128);
    const float alpha=1.f, beta=0.f;
    auto launch=[&](int mode) {
        switch (mode) {
        case 0: ring<5><<<grid,128>>>(a,b,c,n,k); break;
        case 1: probe<5,4,3,0><<<grid,128>>>(a,b,c,n,k); break;
        case 2:
            // Row-major C=A B is column-major C^T=B^T A^T.
            BLAS(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&alpha,
                              b,CUDA_R_16BF,n,a,CUDA_R_16BF,k,&beta,c,CUDA_R_32F,n,
                              CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
            break;
        default: exit(4);
        }
    };
    CUDA(cudaMemset(c,0xff,m*n*sizeof(float)));
    reg4<<<dim3(n/64,m/64),dim3(16,16)>>>(a,b,c,n,k);
    CUDA(cudaGetLastError());
    CUDA(cudaMemcpy(ref.data(),c,m*n*sizeof(float),cudaMemcpyDeviceToHost));
    for (int i=0;i<257;++i) {
        int idx = i==0 ? 0 : (i==1 ? m*n-1 : int(gen()%(m*n)));
        float gold=0;
        for (int t=0;t<k;++t)
            gold+=__bfloat162float(ha[(idx/n)*k+t])*__bfloat162float(hb[t*n+idx%n]);
        if (gold!=ref[idx]) { fprintf(stderr,"reg4 reference mismatch\n");exit(5); }
    }
#ifdef GRID_SWEEP
    std::array<int,2> order={0,1};
#ifndef GRID_BATCH
#define GRID_BATCH 16
#endif
    constexpr int batch=GRID_BATCH;
    static_assert(batch>0 && batch<=32);
#else
    std::array<int,3> order={0,1,2};
    const int batch=std::clamp(2*4096*4096/(m*k),2,32);
#endif
    cudaEvent_t start,end;
    CUDA(cudaEventCreate(&start));
    CUDA(cudaEventCreate(&end));
    for (int r=1;r<=5;++r) {
        std::shuffle(order.begin(),order.end(),gen);
        for (int v:order) {
            CUDA(cudaMemset(c,0xff,m*n*sizeof(float)));
            launch(v);
            CUDA(cudaGetLastError());
            CUDA(cudaMemcpy(got.data(),c,m*n*sizeof(float),cudaMemcpyDeviceToHost));
            if (got!=ref) {
                auto idx=std::mismatch(got.begin(),got.end(),ref.begin()).first-got.begin();
                fprintf(stderr,"m=%d n=%d k=%d %s mismatch at %zu: %g vs %g\n",
                        m,n,k,labels[v],size_t(idx),got[idx],ref[idx]);
                exit(6);
            }
            for (int j=0;j<4;++j) launch(v);
            CUDA(cudaGetLastError());
            CUDA(cudaDeviceSynchronize());
            fprintf(out,"{\"seed\":%d,\"m\":%d,\"n\":%d,\"k\":%d,\"round\":%d,\"kernel\":\"%s\","
                        "\"checked\":%d,\"cpu\":257,\"batch\":%d,\"us\":[",
                        seed,m,n,k,r,labels[v],m*n,batch);
            for (int w=0;w<7;++w) {
                CUDA(cudaEventRecord(start));
                for (int i=0;i<batch;++i) launch(v);
                CUDA(cudaEventRecord(end));
                CUDA(cudaEventSynchronize(end));
                float ms;
                CUDA(cudaEventElapsedTime(&ms,start,end));
                fprintf(out,"%s%.9g",w?",":"",ms*1000./batch);
            }
            CUDA(cudaGetLastError());
            fprintf(out,"]}\n");
            fflush(out);
        }
    }
    CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(end));
    CUDA(cudaFree(a)); CUDA(cudaFree(b)); CUDA(cudaFree(c));
}

int main(int argc,char **argv) {
    if (argc!=3) return 1;
    BLAS(cublasCreate(&handle));
    int version;
    BLAS(cublasGetVersion(handle,&version));
    FILE *out=fopen(argv[2],"wx");
    if (!out) return 2;
    int seed=atoi(argv[1]);
    if (!seed) {
        fprintf(out,"kernel,regs,local_B,static_B,blocks,blas_version\n");
        for (int v=0;v<2;++v) {
            auto fn=v ? probe<5,4,3,0> : ring<5>;
            cudaFuncAttributes attr{};
            CUDA(cudaFuncGetAttributes(&attr,fn));
            int blocks=-1;
            CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,128,0));
            fprintf(out,"%s,%d,%zu,%zu,%d,%d\n",labels[v],attr.numRegs,
                    attr.localSizeBytes,attr.sharedSizeBytes,blocks,version);
        }
    } else {
        std::mt19937 gen(seed);
#ifdef GRID_SWEEP
        auto shapes=grids();
#else
        std::vector<Shape> shapes;
        for (int v=128;v<=8192;v*=2) {
            shapes.push_back({v,4096,4096});
            if (v!=4096) shapes.push_back({4096,4096,v});
        }
#endif
        std::shuffle(shapes.begin(),shapes.end(),gen);
        for (auto shape:shapes) bench(out,seed,shape,gen);
    }
    BLAS(cublasDestroy(handle));
    return fclose(out)!=0;
}
