#pragma once
#ifndef HOST_INDEX_TEST
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <mma.h>

using BF = __nv_bfloat16;
#endif
// Row-major A[M,K], B[K,N], C[M,N]. The host enforces multiples of 64.
// V1: the x-coordinate walks across columns, each thread owns one C element.
extern "C" __global__ void naive(const BF *a, const BF *b, float *c, int n, int k) {
    int row = blockIdx.y * 16 + threadIdx.y;
    int col = blockIdx.x * 16 + threadIdx.x;
    float acc = 0;
    for (int p=0; p<k; ++p)
        acc = fmaf(__bfloat162float(a[row*k+p]), __bfloat162float(b[p*n+col]), acc);
    c[row*n+col] = acc;
}

// V2: cooperate on loading two 16 x 16 tiles. Both barriers are required.
extern "C" __global__ void shared16(const BF *a, const BF *b, float *c, int n, int k) {
    __shared__ BF sa[16][16], sb[16][16];
    int x = threadIdx.x, y = threadIdx.y;
    int row = blockIdx.y * 16 + y, col = blockIdx.x * 16 + x;
    float acc = 0;
    for (int t=0; t<k; t+=16) {
        sa[y][x] = a[row*k+t+x];
        sb[y][x] = b[(t+y)*n+col];
        __syncthreads();
        #pragma unroll
        for (int p=0; p<16; ++p)
            acc = fmaf(__bfloat162float(sa[y][p]), __bfloat162float(sb[p][x]), acc);
        __syncthreads();
    }
    c[row*n+col] = acc;
}

// V3: 16 x 16 threads cover a 64 x 64 tile. Each thread computes an outer product.
extern "C" __global__ void reg4(const BF *a, const BF *b, float *c, int n, int k) {
    __shared__ BF sa[64][16], sb[16][64];
    int x = threadIdx.x, y = threadIdx.y;
    int r = blockIdx.y * 64, s = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int t=0; t<k; t+=16) {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            sa[y+16*i][x] = a[(r+y+16*i)*k+t+x];
            sb[y][x+16*i] = b[(t+y)*n+s+x+16*i];
        }
        __syncthreads();
        #pragma unroll
        for (int p=0; p<16; ++p) {
            float u[4], v[4];
            #pragma unroll
            for (int i=0; i<4; ++i) {
                u[i] = __bfloat162float(sa[y+16*i][p]);
                v[i] = __bfloat162float(sb[p][x+16*i]);
            }
            #pragma unroll
            for (int i=0; i<4; ++i)
                #pragma unroll
                for (int j=0; j<4; ++j)
                    acc[i][j] = fmaf(u[i],v[j],acc[i][j]);
        }
        __syncthreads();
    }
    #pragma unroll
    for (int i=0; i<4; ++i)
        #pragma unroll
        for (int j=0; j<4; ++j)
            c[(r+y+16*i)*n+s+x+16*j] = acc[i][j];
}

// V4: four warps, each computing a 16 x 16 tile directly from global memory.
// This is an independent Tensor Core baseline, not a pipelined version of V3.
extern "C" __global__ void tensor16(const BF *a, const BF *b, float *c, int n, int k) {
    using namespace nvcuda::wmma;
    int warp = threadIdx.x / 32;
    int row = 32*blockIdx.y + (warp/2)*16;
    int col = 32*blockIdx.x + (warp%2)*16;
    fragment<matrix_a,16,16,16,BF,row_major> fa;
    fragment<matrix_b,16,16,16,BF,row_major> fb;
    fragment<accumulator,16,16,16,float> fc;
    fill_fragment(fc,0.0f);
    for (int t=0; t<k; t+=16) {
        load_matrix_sync(fa,a+row*k+t,k);
        load_matrix_sync(fb,b+t*n+col,n);
        mma_sync(fc,fa,fb,fc);
    }
    store_matrix_sync(c+row*n+col,fc,n,mem_row_major);
}
