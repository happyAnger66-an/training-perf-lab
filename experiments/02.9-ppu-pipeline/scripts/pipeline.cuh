// Fixed contract: 128 threads, full 128x128 blocks, K >= 16 and divisible by 16.
#ifdef TRY_ASYNC
#include <cuda_pipeline.h>
#endif
constexpr int lda9 = 24, ldb9 = 136;
struct __align__(32) Tile {
    BF a[128*lda9], b[16*ldb9];
};
struct Payload { uint4 a[2], b[2]; };
static_assert(sizeof(Tile)==10496 && sizeof(Payload)==64);

template<bool Fetch, bool Publish, bool Async=false>
__device__ __forceinline__ void transfer(Tile &dst, Payload &v,
                                         const BF *a, const BF *b, int n, int k, int t) {
    #pragma unroll
    for (int i=0; i<2; ++i) {
        int q = threadIdx.x*8 + i*1024;
        auto ga = reinterpret_cast<const uint4 *>(a + (q/16)*k + t + q%16);
        auto gb = reinterpret_cast<const uint4 *>(b + (t+q/128)*n + q%128);
        auto sa = reinterpret_cast<uint4 *>(dst.a + (q/16)*lda9 + q%16);
        auto sb = reinterpret_cast<uint4 *>(dst.b + (q/128)*ldb9 + q%128);
#ifdef TRY_ASYNC
        if constexpr (Async) {
            __pipeline_memcpy_async(sa, ga, 16);
            __pipeline_memcpy_async(sb, gb, 16);
        } else
#endif
        {
            if constexpr (Fetch) { v.a[i] = *ga; v.b[i] = *gb; }
            if constexpr (Publish) { *sa = v.a[i]; *sb = v.b[i]; }
        }
    }
}

// Mode 0: copy after MMA. Mode 1: fetch before MMA, publish afterwards.
// Mode 2: submit asynchronous copy before MMA, wait afterwards.
template<int Mode>
__device__ __forceinline__ void pipeline_body(const BF *a, const BF *b, float *c, int n, int k) {
    using namespace nvcuda::wmma;
    __shared__ Tile slots[2];
    int w = threadIdx.x / 32;
    int wr = (w/2)*64, wc = (w%2)*64;
    int row = blockIdx.y*128, col = blockIdx.x*128;
    a += row*k;
    b += col;
    fragment<matrix_a,16,16,16,BF,row_major> fa[4];
    fragment<matrix_b,16,16,16,BF,row_major> fb[4];
    fragment<accumulator,16,16,16,float> fc[4][4];
    #pragma unroll
    for (int i=0; i<4; ++i)
        #pragma unroll
        for (int j=0; j<4; ++j) fill_fragment(fc[i][j],0.f);

    Payload v;
    transfer<true,true>(slots[0],v,a,b,n,k,0);
    __syncthreads();  // Prologue: publish tile 0 to all four warps.
    for (int t=0; t<k; t+=16) {
        int cur = (t/16)&1, next = cur^1;
        bool more = t+16 < k;
        if (more) {
            if constexpr (Mode==1)
                transfer<true,false>(slots[next],v,a,b,n,k,t+16);
#ifdef TRY_ASYNC
            if constexpr (Mode==2 || Mode==3) {
                transfer<true,true,true>(slots[next],v,a,b,n,k,t+16);
                __pipeline_commit();
                if constexpr (Mode==3) __pipeline_wait_prior(0);
            }
#endif
        }
        #pragma unroll
        for (int i=0; i<4; ++i)
            load_matrix_sync(fa[i],slots[cur].a+(wr+16*i)*lda9,lda9);
        #pragma unroll
        for (int j=0; j<4; ++j)
            load_matrix_sync(fb[j],slots[cur].b+wc+16*j,ldb9);
        #pragma unroll
        for (int i=0; i<4; ++i)
            #pragma unroll
            for (int j=0; j<4; ++j)
                mma_sync(fc[i][j],fa[i],fb[j],fc[i][j]);
        if (more) {
            if constexpr (Mode==0)
                transfer<true,true>(slots[next],v,a,b,n,k,t+16);
            if constexpr (Mode==1)
                transfer<false,true>(slots[next],v,a,b,n,k,t+16);
#ifdef TRY_ASYNC
            if constexpr (Mode==2) __pipeline_wait_prior(0);
#endif
            // All warps finish reading cur and writing next before swapping.
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i=0; i<4; ++i)
        #pragma unroll
        for (int j=0; j<4; ++j)
            store_matrix_sync(c+(row+wr+16*i)*n+col+wc+16*j,fc[i][j],n,mem_row_major);
}

template<int Mode>
__global__ void pingpong(const BF *a, const BF *b, float *c, int n, int k) {
    pipeline_body<Mode>(a,b,c,n,k);
}
#ifdef EXTRA
__global__ void __launch_bounds__(128) bounded(const BF *a, const BF *b, float *c, int n, int k) {
    pipeline_body<2>(a,b,c,n,k);
}
#endif
#ifdef MATCHED
template<int Mode>
__global__ void __launch_bounds__(128) control(const BF *a,const BF *b,float *c,int n,int k) {
    pipeline_body<Mode>(a,b,c,n,k);
}
#endif
