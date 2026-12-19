#include "kernels.cuh"
#include <cublas_v2.h>
#include <vector>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <limits>

#define CUDA(expr) do { cudaError_t err = (expr); if (err != cudaSuccess) { \
    fprintf(stderr,"%s:%d %s: %s\n",__FILE__,__LINE__,#expr,cudaGetErrorString(err)); exit(1); } } while(0)
#define BLAS(expr) do { cublasStatus_t err = (expr); if (err != CUBLAS_STATUS_SUCCESS) { \
    fprintf(stderr,"%s:%d %s: %d\n",__FILE__,__LINE__,#expr,int(err)); exit(1); } } while(0)

const char* names[] = {"naive","shared16","reg4","tensor16","cublas"};
cublasHandle_t handle;

void run(int m,int n,int k,bool timed) {
    // Multiples of 1/8: every dot product is exactly representable in FP32.
    std::mt19937 gen(42);
    std::vector<BF> ha(m*k), hb(k*n);
    for (auto &v:ha) v=__float2bfloat16((int(gen()%17)-8)/8.f);
    for (auto &v:hb) v=__float2bfloat16((int(gen()%17)-8)/8.f);
    std::vector<float> ref(m*n), got(m*n);
    BF *a,*b;
    float *c;
    CUDA(cudaMalloc(&a,m*k*sizeof(BF)));
    CUDA(cudaMalloc(&b,k*n*sizeof(BF)));
    CUDA(cudaMalloc(&c,m*n*sizeof(float)));
    CUDA(cudaMemcpy(a,ha.data(),m*k*sizeof(BF),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(b,hb.data(),k*n*sizeof(BF),cudaMemcpyHostToDevice));
    const float alpha=1, beta=0;
    auto launch = [&](int v) {
        switch(v) {
        case 0: naive<<<dim3(n/16,m/16),dim3(16,16)>>>(a,b,c,n,k); break;
        case 1: shared16<<<dim3(n/16,m/16),dim3(16,16)>>>(a,b,c,n,k); break;
        case 2: reg4<<<dim3(n/64,m/64),dim3(16,16)>>>(a,b,c,n,k); break;
        case 3: tensor16<<<dim3(n/32,m/32),128>>>(a,b,c,n,k); break;
        case 4:
            // Column-major cuBLAS evaluates C^T = B^T A^T.
            BLAS(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,n,m,k,&alpha,
                b,CUDA_R_16BF,n,a,CUDA_R_16BF,k,&beta,c,CUDA_R_32F,n,
                CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
        }
    };
    for (int v: {4,0,1,2,3}) {
        CUDA(cudaMemset(c,0xff,m*n*sizeof(float)));
        launch(v);
        CUDA(cudaGetLastError());
        CUDA(cudaMemcpy(got.data(),c,m*n*sizeof(float),cudaMemcpyDeviceToHost));
        if (v==4) {
            ref=got;
            int checks = timed ? 257 : m*n;
            for (int i=0; i<checks; ++i) {
                int idx = timed ? int(gen()%(m*n)) : i;
                float value=0;
                for(int p=0; p<k; ++p)
                    value+=__bfloat162float(ha[(idx/n)*k+p])*__bfloat162float(hb[p*n+idx%n]);
                if (ref[idx]!=value) {
                    fprintf(stderr,"cuBLAS mismatch at %d: %g vs %g\n",idx,ref[idx],value);
                    exit(2);
                }
            }
        } else if (got!=ref) {
            fprintf(stderr,"%s mismatch for %d x %d x %d\n",names[v],m,n,k);
            exit(2);
        }
    }
    printf("{\"kind\":\"check\",\"m\":%d,\"n\":%d,\"k\":%d,\"elements\":%d}\n",m,n,k,m*n);
    if (timed) {
        cudaEvent_t start,end;
        CUDA(cudaEventCreate(&start));
        CUDA(cudaEventCreate(&end));
        for (int r=0; r<5; ++r) for(int pos=0; pos<5; ++pos) {
            int v = (pos+r)%5;
            for(int j=0; j<5; ++j) launch(v);
            CUDA(cudaDeviceSynchronize());
            int batch = m<=1024 ? 32 : (m==2048 ? 8 : 4);
            std::vector<float> times;
            for(int i=0; i<11; ++i) {
                CUDA(cudaEventRecord(start));
                for(int j=0; j<batch; ++j) launch(v);
                CUDA(cudaEventRecord(end));
                CUDA(cudaEventSynchronize(end));
                float ms;
                CUDA(cudaEventElapsedTime(&ms,start,end));
                times.push_back(ms*1000/batch);
            }
            CUDA(cudaGetLastError());
            printf("{\"kind\":\"timing\",\"m\":%d,\"n\":%d,\"k\":%d,\"kernel\":\"%s\",\"round\":%d,\"batch\":%d,\"us\":[",m,n,k,names[v],r+1,batch);
            for (int i=0;i<11;++i) printf("%s%.8g",i?",":"",times[i]);
            puts("]}");
            fflush(stdout);
        }
        CUDA(cudaEventDestroy(start));
        CUDA(cudaEventDestroy(end));
    }
    CUDA(cudaFree(a)); CUDA(cudaFree(b)); CUDA(cudaFree(c));
}

int main() {
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p,0));
    if (p.major<8) {fprintf(stderr,"Requires BF16 support (SM80+)\n"); return 1;}
    BLAS(cublasCreate(&handle));
    int version;
    BLAS(cublasGetVersion(handle,&version));
    printf("{\"kind\":\"device\",\"cc\":\"%d.%d\",\"sms\":%d,\"cuda\":%d,\"cublas\":%d}\n",
           p.major,p.minor,p.multiProcessorCount,CUDART_VERSION,version);
    run(128,192,64,false);
    for (int n: {1024,2048,4096}) run(n,n,n,true);
    BLAS(cublasDestroy(handle));
}
