#include "../../02.109-ppu-train-lt/scripts/bench.cu"

// Reconstruct the omitted last two rows of G^T X before clipping the complete gradient.
// Each CTA updates 2 rows of the 256 x 512 matrix. No padded examples enter dW.
template<bool Norm>
__global__ void last_outer(float4 *d,const BF *g,const BFGroup<4> *x,float *tmp) {
    int i=blockIdx.x*256+threadIdx.x;
    float4 v=d[i];
    #pragma unroll
    for(int r=0;r<2;++r) {
        float a=__bfloat162float(g[r*256+i/128]);
        BFGroup<4> b=x[r*128+i%128];
        v.x+=a*__bfloat162float(b.data[0]);
        v.y+=a*__bfloat162float(b.data[1]);
        v.z+=a*__bfloat162float(b.data[2]);
        v.w+=a*__bfloat162float(b.data[3]);
    }
    d[i]=v;
    if constexpr (Norm) {
        float sum=reduce_block((v.x*v.x+v.y*v.y)+(v.z*v.z+v.w*v.w));
        if (!threadIdx.x) tmp[blockIdx.x]=sum;
    }
}

extern "C" void add_last(cudaStream_t stream,float4 *d,const BF *g,const BFGroup<4> *x) {
    last_outer<false><<<128,256,0,stream>>>(d,g,x,nullptr);
    CUDA(cudaGetLastError());
}

extern "C" void norm_last(cudaStream_t stream,const BF *g,const BFGroup<4> *x,
                         int count,float *d,BF *lo,double *work,float *norm,float *scale,
                         float4 *w,float4 *m,float4 *v,float *step,float *coeff,BFGroup<4> *low,
                         const float2 *table) {
    if (count!=256*512 || uintptr_t(d)%16 || uintptr_t(x)%8) exit(3);
    auto out=reinterpret_cast<float4*>(d);
    auto tmp=reinterpret_cast<float*>(work);
    last_outer<true><<<128,256,0,stream>>>(out,g,x,tmp);
    finish_step<true><<<1,256,0,stream>>>(tmp,norm,scale,128,step,coeff,table);
    decay_weights<<<128,256,0,stream>>>(w,m,v,out,scale,coeff,32768,low);
    CUDA(cudaGetLastError());
}
