#include "../../02.85-ppu-clip-scatter/scripts/bench.cu"

__global__ void expand_rows(float4 *const *base,const int2 *mapping,float4 **rows) {
    int i=blockIdx.x*256+threadIdx.x;
    int2 p=mapping[i];
    rows[i]=base[p.x]+1024*p.y;
}

extern "C" void expand_table(float4 *const *base,const int2 *mapping,float4 **rows) {
    expand_rows<<<16,256>>>(base,mapping,rows);
    CUDA(cudaGetLastError());
}
