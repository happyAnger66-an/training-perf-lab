#include "../../02.109-ppu-train-lt/scripts/bench.cu"

// Reconstruct the omitted last R rows of G^T X before clipping the complete gradient.
// Each CTA updates 2 rows of the 256 x 512 matrix. No padded examples enter dW.
template<int R,int U>
__global__ void last_outer(float4 *d,const BF *g,const BFGroup<4> *x,float *tmp) {
    int i=blockIdx.x*256+threadIdx.x;
    float4 v=d[i];
    // Process 16 rows per outer loop iteration. U counts rows per load group.
    static_assert(16%U==0 && R%16==0);
    #pragma unroll 1
    for(int base=0;base<R;base+=16) {
        #pragma unroll
        for(int tile=0;tile<16;tile+=U) {
            BF ga[U];
            BFGroup<4> xb[U];
            #pragma unroll
            for(int j=0;j<U;++j) {
                int r=base+tile+j;
                ga[j]=g[r*256+i/128];
                xb[j]=x[r*128+i%128];
            }
            #pragma unroll
            for(int j=0;j<U;++j) {
                float a=__bfloat162float(ga[j]);
                BFGroup<4> b=xb[j];
                v.x+=a*__bfloat162float(b.data[0]);
                v.y+=a*__bfloat162float(b.data[1]);
                v.z+=a*__bfloat162float(b.data[2]);
                v.w+=a*__bfloat162float(b.data[3]);
            }
        }
    }
    d[i]=v;
    {
        float sum=reduce_block((v.x*v.x+v.y*v.y)+(v.z*v.z+v.w*v.w));
        if (!threadIdx.x) tmp[blockIdx.x]=sum;
    }
}

extern "C" void attributes(int rows,int *values) {
    cudaFuncAttributes attr{};
    const void *fn=nullptr;
    switch(rows) {
        case 0: fn=reinterpret_cast<const void*>(partial_norm<true,false>); break;
        case 4801: fn=reinterpret_cast<const void*>(last_outer<48,1>); break;
        case 4804: fn=reinterpret_cast<const void*>(last_outer<48,4>); break;
        case 4808: fn=reinterpret_cast<const void*>(last_outer<48,8>); break;
        case 4816: fn=reinterpret_cast<const void*>(last_outer<48,16>); break;
        default: exit(5);
    }
    CUDA(cudaFuncGetAttributes(&attr,fn));
    values[0]=attr.numRegs;
    values[1]=int(attr.localSizeBytes);
    values[2]=int(attr.sharedSizeBytes);
    values[3]=attr.maxThreadsPerBlock;
}

extern "C" void norm_last(int rows,cudaStream_t stream,const BF *g,const BFGroup<4> *x,
                         int count,float *d,BF *lo,double *work,float *norm,float *scale,
                         float4 *w,float4 *m,float4 *v,float *step,float *coeff,BFGroup<4> *low,
                         const float2 *table) {
    if (count!=256*512 || uintptr_t(d)%16 || uintptr_t(x)%8) exit(3);
    auto out=reinterpret_cast<float4*>(d);
    auto tmp=reinterpret_cast<float*>(work);
    switch(rows) {
        case 4801: last_outer<48,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 4804: last_outer<48,4><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 4808: last_outer<48,8><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 4816: last_outer<48,16><<<128,256,0,stream>>>(out,g,x,tmp); break;
        default: exit(5);
    }
    finish_step<true><<<1,256,0,stream>>>(tmp,norm,scale,128,step,coeff,table);
    decay_weights<<<128,256,0,stream>>>(w,m,v,out,scale,coeff,32768,low);
    CUDA(cudaGetLastError());
}
