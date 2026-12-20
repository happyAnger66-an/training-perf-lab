// One 128-thread block stages A[128,16] and B[16,128] in a single buffer.
// n and k are multiples of 128 and 16. Each warp owns a 64x64 output.
template<int Width>
__device__ __forceinline__ void stage(BF *dst, const BF *src) {
    if constexpr (Width == 1)
        *dst = *src;
    else
        *reinterpret_cast<uint4 *>(dst) = *reinterpret_cast<const uint4 *>(src);
}

#ifdef EXTRA
template<int Width, int Pad, bool Early, int PadB = Pad, int Unroll = 16/Width>
#else
template<int Width, int Pad, bool Early>
#endif
__global__ void staged(const BF *a, const BF *b, float *c, int n, int k) {
    using namespace nvcuda::wmma;
    static_assert((Width == 1 || Width == 8) && Pad % 8 == 0);
#ifndef EXTRA
    constexpr int PadB = Pad;
#endif
    static_assert(PadB % 8 == 0);
    constexpr int lda = 16 + Pad, ldb = 128 + PadB;
    __shared__ __align__(32) BF as[128 * lda];
    __shared__ __align__(32) BF bs[16 * ldb];
    const int tid = threadIdx.x, warp = tid / 32;
    const int row = blockIdx.y * 128, col = blockIdx.x * 128;
    const int wr = (warp / 2) * 64, wc = (warp % 2) * 64;

    fragment<matrix_a,16,16,16,BF,row_major> fa[4];
    fragment<matrix_b,16,16,16,BF,row_major> fb[4];
    fragment<accumulator,16,16,16,float> fc[4][4];
    #pragma unroll
    for (int i=0; i<4; ++i)
        #pragma unroll
        for (int j=0; j<4; ++j)
            fill_fragment(fc[i][j], 0.f);

    for (int t=0; t<k; t+=16) {
        // Map a linear offset to different shapes. Padding is never read as data.
#ifdef EXTRA
        #pragma unroll Unroll
#else
        #pragma unroll
#endif
        for (int p=0; p<2048; p+=128*Width) {
            int q = p + tid*Width;
            int ar = q/16, ac = q%16, br = q/128, bc = q%128;
            stage<Width>(as + ar*lda + ac, a + (row+ar)*k + t + ac);
            stage<Width>(bs + br*ldb + bc, b + (t+br)*n + col + bc);
        }
        __syncthreads();  // All shared writes complete before any warp reads.

        #pragma unroll
        for (int i=0; i<4; ++i)
            load_matrix_sync(fa[i], as + (wr+16*i)*lda, lda);
        #pragma unroll
        for (int j=0; j<4; ++j)
            load_matrix_sync(fb[j], bs + wc+16*j, ldb);

        // Exactly one of these two barriers is emitted (compile-time choice).
        if constexpr (Early) __syncthreads();
        #pragma unroll
        for (int i=0; i<4; ++i)
            #pragma unroll
            for (int j=0; j<4; ++j)
                mma_sync(fc[i][j], fa[i], fb[j], fc[i][j]);
        if constexpr (!Early) __syncthreads();
    }
    #pragma unroll
    for (int i=0; i<4; ++i)
        #pragma unroll
        for (int j=0; j<4; ++j)
            store_matrix_sync(c+(row+wr+16*i)*n+col+wc+16*j,fc[i][j],n,mem_row_major);
}
