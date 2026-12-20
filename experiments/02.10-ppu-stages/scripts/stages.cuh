// Reuse 02.9 Tile and transfer. Contract: full 128x128 blocks, K=4096.
template<int S>
__global__ void __launch_bounds__(128) ring(const BF *a, const BF *b, float *c, int n, int k) {
    static_assert(S>=1 && S<=8);
    using namespace nvcuda::wmma;
    __shared__ Tile slots[S];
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

    const int steps = k / 16;
    if constexpr (S>1) {
        // Stage zero is immediately needed. Queue the next S-2 groups.
        transfer<true,true>(slots[0],v,a,b,n,k,0);
        #pragma unroll
        for (int j=1; j<S-1; ++j) {
            transfer<true,true,true>(slots[j],v,a,b,n,k,16*j);
            __pipeline_commit();
        }
        __syncthreads();
    }
    for (int step=0; step<steps; ++step) {
        int cur = step % S;
        int future = step+S-1;
        if (future < steps) {
            transfer<true,true,true>(slots[future%S],v,a,b,n,k,16*future);
            __pipeline_commit();
        }
        if constexpr (S==1) {
            __pipeline_wait_prior(0);
            __syncthreads();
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

        if (step+1 < steps) {
            if constexpr (S>1) {
                // Oldest group is step+1. No new group in the tail: drain all.
                if (future < steps) __pipeline_wait_prior(S-2);
                else __pipeline_wait_prior(0);
            }
            // Publish step+1 across warps and release cur for the next producer.
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i=0; i<4; ++i)
        #pragma unroll
        for (int j=0; j<4; ++j)
            store_matrix_sync(c+(row+wr+16*i)*n+col+wc+16*j,fc[i][j],n,mem_row_major);
}
