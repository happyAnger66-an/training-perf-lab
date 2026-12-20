#include "../../02.183-ppu-train-dw-variable-cycle/scripts/bench.cu"

// Split one optimizer step over two graphs without changing its launches.
extern "C" void split_update(int begin,int end,cudaStream_t stream,int count,float *d,BF *lo,double *work,float *norm,float *scale,
                          float4 *w,float4 *m,float4 *v,float *step,float *coeff,BFGroup<4> *low,
                          const float2 *table) {
    if (count!=256*512 || uintptr_t(d)%16 || uintptr_t(w)%16 || uintptr_t(m)%16 ||
        uintptr_t(v)%16 || uintptr_t(low)%8 || uintptr_t(table)%8) exit(3);
    int n=count/4,blocks=(n+255)/256;
    auto g=reinterpret_cast<float4*>(d);
    auto tmp=reinterpret_cast<float*>(work);
    if(begin<=0 && end>0) partial_norm<true,false><<<blocks,256,0,stream>>>(g,reinterpret_cast<BFGroup<4>*>(lo),tmp,n);
    if(begin<=1 && end>1) finish_step<true><<<1,256,0,stream>>>(tmp,norm,scale,blocks,step,coeff,table);
    if(begin<=2 && end>2) decay_weights<<<blocks,256,0,stream>>>(w,m,v,g,scale,coeff,n,low);
    CUDA(cudaGetLastError());
}
