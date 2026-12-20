#include "../../02.109-ppu-train-lt/scripts/bench.cu"

// Reconstruct the omitted last R rows of G^T X before clipping the complete gradient.
// Each CTA updates 2 rows of the 256 x 512 matrix. No padded examples enter dW.
// Preserve the 8 virtual warp sums and the FP32 reduction tree of 02.45.
__device__ float row_pair_norm(float a,float b) {
    __shared__ float partial[8];
    int lane=threadIdx.x&31, warp=threadIdx.x/32;
    #pragma unroll
    for(int offset=16;offset;offset/=2) {
        a+=__shfl_down_sync(0xffffffff,a,offset);
        b+=__shfl_down_sync(0xffffffff,b,offset);
    }
    if(!lane) {
        partial[warp]=a;
        partial[warp+4]=b;
    }
    __syncthreads();
    if(!warp) {
        a=lane<8?partial[lane]:0.f;
        #pragma unroll
        for(int offset=4;offset;offset/=2)
            a+=__shfl_down_sync(0xffffffff,a,offset);
    }
    return a;
}

template<int R,int Rows>
__global__ void last_outer(float4 *d,const BF *g,const BFGroup<4> *x,float *tmp) {
    int i=blockIdx.x*256+threadIdx.x;
    float4 v=d[i],w;
    if constexpr (Rows==2) w=d[i+128];
    #pragma unroll
    for(int r=0;r<R;++r) {
        float a=__bfloat162float(g[r*256+i/128]);
        BFGroup<4> b=x[r*128+i%128];
        v.x+=a*__bfloat162float(b.data[0]);
        v.y+=a*__bfloat162float(b.data[1]);
        v.z+=a*__bfloat162float(b.data[2]);
        v.w+=a*__bfloat162float(b.data[3]);
        if constexpr (Rows==2) {
            float u=__bfloat162float(g[r*256+i/128+1]);
            w.x+=u*__bfloat162float(b.data[0]);
            w.y+=u*__bfloat162float(b.data[1]);
            w.z+=u*__bfloat162float(b.data[2]);
            w.w+=u*__bfloat162float(b.data[3]);
        }
    }
    d[i]=v;
    if constexpr (Rows==2) {
        d[i+128]=w;
        float sum=row_pair_norm((v.x*v.x+v.y*v.y)+(v.z*v.z+v.w*v.w),
                                (w.x*w.x+w.y*w.y)+(w.z*w.z+w.w*w.w));
        if (!threadIdx.x) tmp[blockIdx.x]=sum;
    } else {
        float sum=reduce_block((v.x*v.x+v.y*v.y)+(v.z*v.z+v.w*v.w));
        if (!threadIdx.x) tmp[blockIdx.x]=sum;
    }
}

extern "C" void attributes(int rows,int *values) {
    cudaFuncAttributes attr{};
    const void *fn=nullptr;
    switch(rows) {
        case 0: fn=reinterpret_cast<const void*>(partial_norm<true,false>); break;
        case 4001: fn=reinterpret_cast<const void*>(last_outer<40,1>); break;
        case 4002: fn=reinterpret_cast<const void*>(last_outer<40,2>); break;
        case 4401: fn=reinterpret_cast<const void*>(last_outer<44,1>); break;
        case 4402: fn=reinterpret_cast<const void*>(last_outer<44,2>); break;
        case 4501: fn=reinterpret_cast<const void*>(last_outer<45,1>); break;
        case 4502: fn=reinterpret_cast<const void*>(last_outer<45,2>); break;
        case 4601: fn=reinterpret_cast<const void*>(last_outer<46,1>); break;
        case 4602: fn=reinterpret_cast<const void*>(last_outer<46,2>); break;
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
        case 4001: last_outer<40,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 4002: last_outer<40,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 4401: last_outer<44,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 4402: last_outer<44,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 4501: last_outer<45,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 4502: last_outer<45,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 4601: last_outer<46,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 4602: last_outer<46,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        default: exit(5);
    }
    finish_step<true><<<1,256,0,stream>>>(tmp,norm,scale,128,step,coeff,table);
    decay_weights<<<128,256,0,stream>>>(w,m,v,out,scale,coeff,32768,low);
    CUDA(cudaGetLastError());
}
