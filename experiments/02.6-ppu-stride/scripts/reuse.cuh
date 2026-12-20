// A warp holds Rows * Cols accumulator fragments and reuses each input fragment.
template<int Rows,int Cols>
__global__ void reuse(const BF *a,const BF *b,float *c,int n,int k) {
    using namespace nvcuda::wmma;
    int warp=threadIdx.x/32;
    int row=(2*blockIdx.y+warp/2)*Rows*16;
    int col=(2*blockIdx.x+warp%2)*Cols*16;
    fragment<matrix_a,16,16,16,BF,row_major> fa[Rows];
    fragment<matrix_b,16,16,16,BF,row_major> fb[Cols];
    fragment<accumulator,16,16,16,float> fc[Rows][Cols];
    #pragma unroll
    for (int i=0;i<Rows;++i)
        #pragma unroll
        for (int j=0;j<Cols;++j)
            fill_fragment(fc[i][j],0.f);
    for (int t=0;t<k;t+=16) {
        #pragma unroll
        for (int i=0;i<Rows;++i)
            load_matrix_sync(fa[i],a+(row+16*i)*k+t,k);
        #pragma unroll
        for (int j=0;j<Cols;++j)
            load_matrix_sync(fb[j],b+t*n+col+16*j,n);
        #pragma unroll
        for (int i=0;i<Rows;++i)
            #pragma unroll
            for (int j=0;j<Cols;++j)
                mma_sync(fc[i][j],fa[i],fb[j],fc[i][j]);
    }
    #pragma unroll
    for (int i=0;i<Rows;++i)
        #pragma unroll
        for (int j=0;j<Cols;++j)
            store_matrix_sync(c+(row+16*i)*n+col+16*j,fc[i][j],n,mem_row_major);
}
