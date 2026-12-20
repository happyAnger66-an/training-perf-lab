#pragma once
#include "kernels.cuh"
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

struct Shape { int t,h,o; };
enum Op { FWD=0, DX=1, DW=2 };
const char *ops[]={"fwd","dx","dw"};
enum Path { DIRECT=0, PACKED=1, ONLINE=2, TRANSPOSE=3 };
const char *paths[]={"direct","packed","online","transpose"};
struct Problem {
    int m,n,k;
    bool ta,tb;
    int pack_rows() const {return ta ? k : n;}
    int pack_cols() const {return ta ? m : k;}
    int pack_elems() const {return (ta || tb) ? pack_rows()*pack_cols() : 0;}
};
Problem problem(Shape s, Op op) {
    if (op==FWD) return {s.t,s.o,s.h,false,true};
    if (op==DX) return {s.t,s.h,s.o,false,false};
    return {s.o,s.h,s.t,true,false};
}

template<typename U> struct Buffer {
    U *ptr=nullptr;
    size_t bytes;
    explicit Buffer(size_t count):bytes(count*sizeof(U)) {
        if (count) CUDA(cudaMalloc(&ptr,bytes));
    }
    ~Buffer() { if (ptr) CUDA(cudaFree(ptr)); }
    Buffer(const Buffer&)=delete;
    Buffer &operator=(const Buffer&)=delete;
    void upload(const std::vector<U>& src) {
        if (src.size()*sizeof(U)!=bytes) exit(3);
        CUDA(cudaMemcpy(ptr,src.data(),bytes,cudaMemcpyHostToDevice));
    }
    void download(std::vector<U>& dst) const {
        if (dst.size()*sizeof(U)!=bytes) exit(3);
        CUDA(cudaMemcpy(dst.data(),ptr,bytes,cudaMemcpyDeviceToHost));
    }
    void poison() {CUDA(cudaMemset(ptr,0xff,bytes));}
};

// Bitwise transpose. The host accepts only complete 32 x 32 tiles.
__global__ void transpose16(const unsigned short *src, unsigned short *dst, int rows, int cols) {
    __shared__ unsigned short tile[32][33];
    int x=threadIdx.x,y=threadIdx.y;
    int r=blockIdx.y*32,c=blockIdx.x*32;
    #pragma unroll
    for (int j=0;j<32;j+=8) tile[y+j][x]=src[(r+y+j)*cols+c+x];
    __syncthreads();
    #pragma unroll
    for (int j=0;j<32;j+=8) dst[(c+y+j)*rows+r+x]=tile[x][y+j];
}

void pack(const BF *src,BF *dst,int rows,int cols) {
    static_assert(sizeof(BF)==sizeof(unsigned short));
    transpose16<<<dim3(cols/32,rows/32),dim3(32,8)>>>(
        reinterpret_cast<const unsigned short*>(src),reinterpret_cast<unsigned short*>(dst),rows,cols);
}

// Column-major library: compute C^T = op(B)^T op(A)^T, using the physical strides.
void gemm(cublasHandle_t handle, const Problem &p, const BF *a, const BF *b, float *c, bool packed) {
    bool ta=p.ta && !packed, tb=p.tb && !packed;
    const float one=1,zero=0;
    BLAS(cublasGemmEx(handle,tb?CUBLAS_OP_T:CUBLAS_OP_N,ta?CUBLAS_OP_T:CUBLAS_OP_N,
                      p.n,p.m,p.k,&one,b,CUDA_R_16BF,tb?p.k:p.n,
                      a,CUDA_R_16BF,ta?p.m:p.k,&zero,c,CUDA_R_32F,p.n,
                      CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}

template<typename F> std::array<double,7> measure(int batch, F launch) {
    for (int i=0;i<4;++i) launch();
    CUDA(cudaGetLastError()); CUDA(cudaDeviceSynchronize());
    cudaEvent_t start,end;
    CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&end));
    std::array<double,7> us{};
    for (double &t:us) {
        CUDA(cudaEventRecord(start));
        for (int i=0;i<batch;++i) launch();
        CUDA(cudaEventRecord(end));
        CUDA(cudaEventSynchronize(end));
        float ms;
        CUDA(cudaEventElapsedTime(&ms,start,end));
        t=ms*1000./batch;
    }
    CUDA(cudaGetLastError());
    CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(end));
    return us;
}
