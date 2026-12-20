#include "../../02.209-ppu-train-adam-table-full/scripts/bench.cu"

// Contiguous [512x512, 256x512] gradients use one shared norm and one step counter.
extern "C" void update_two(int limit,cudaStream_t stream,int count,float *d,BF *lo,double *work,float *norm,float *scale,
                          float4 *w,float4 *m,float4 *v,float *step,float *coeff,BFGroup<4> *low,
                          const float2 *table) {
    if (count!=768*512 || uintptr_t(d)%16 || uintptr_t(w)%16 || uintptr_t(m)%16 ||
        uintptr_t(v)%16 || uintptr_t(low)%8 || uintptr_t(table)%8) exit(3);
    int n=count/4,blocks=(n+255)/256;
    auto g=reinterpret_cast<float4*>(d);
    auto tmp=reinterpret_cast<float*>(work);
    partial_norm<true,false><<<blocks,256,0,stream>>>(g,reinterpret_cast<BFGroup<4>*>(lo),tmp,n);
    launch_finish(limit,stream,tmp,norm,scale,blocks,step,coeff,table);
    decay_weights<<<blocks,256,0,stream>>>(w,m,v,g,scale,coeff,n,low);
    CUDA(cudaGetLastError());
}
