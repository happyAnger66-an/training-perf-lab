extern "C" __global__ void padded_reg4(const BF *a, const BF *b, float *c, int n, int k, int lda, int ldb) {
    __shared__ BF sa[64][16], sb[16][64];
    int x = threadIdx.x, y = threadIdx.y;
    int r = blockIdx.y * 64, s = blockIdx.x * 64;
    float acc[4][4] = {};
    for (int t=0; t<k; t+=16) {
        #pragma unroll
        for (int i=0; i<4; ++i) {
            sa[y+16*i][x] = a[(r+y+16*i)*lda+t+x];
            sb[y][x+16*i] = b[(t+y)*ldb+s+x+16*i];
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
extern "C" __global__ void padded_tensor16(const BF *a, const BF *b, float *c, int n, int k, int lda, int ldb) {
    using namespace nvcuda::wmma;
    int warp = threadIdx.x / 32;
    int row = 32*blockIdx.y + (warp/2)*16;
    int col = 32*blockIdx.x + (warp%2)*16;
    fragment<matrix_a,16,16,16,BF,row_major> fa;
    fragment<matrix_b,16,16,16,BF,row_major> fb;
    fragment<accumulator,16,16,16,float> fc;
    fill_fragment(fc,0.0f);
    for (int t=0; t<k; t+=16) {
        load_matrix_sync(fa,a+row*lda+t,lda);
        load_matrix_sync(fb,b+t*ldb+col,ldb);
        mma_sync(fc,fa,fb,fc);
    }
    store_matrix_sync(c+row*n+col,fc,n,mem_row_major);
}
