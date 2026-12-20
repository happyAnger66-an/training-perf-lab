#include "../../02.217-ppu-train-two-layer-table/scripts/bench.cu"

// The combined launch uses one CTA per two output rows in concatenated dW.
// The left input changes stride between layers, the right one always has 512 columns.
template<int R,bool Joint>
__global__ void two_outer(float4 *d,const BF *dz,const BFGroup<4> *input,
                          const BF *residual,const BFGroup<4> *hidden,float *tmp) {
    constexpr int Rows=2;
    bool first=!Joint || blockIdx.x<256;
    int row=first ? 2*blockIdx.x : 2*(blockIdx.x-256);
    int stride=first ? 512 : 256;
    auto g=first ? dz : residual;
    auto x=first ? input : hidden;
    int i=blockIdx.x*256+threadIdx.x;
    float4 v=d[i],w;
    if constexpr (Rows==2) w=d[i+128];
    #pragma unroll
    for(int r=0;r<R;++r) {
        float a=__bfloat162float(g[r*stride+row]);
        BFGroup<4> b=x[r*128+i%128];
        v.x+=a*__bfloat162float(b.data[0]);
        v.y+=a*__bfloat162float(b.data[1]);
        v.z+=a*__bfloat162float(b.data[2]);
        v.w+=a*__bfloat162float(b.data[3]);
        if constexpr (Rows==2) {
            float u=__bfloat162float(g[r*stride+row+1]);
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


extern "C" void joint_attrs(int rows,int joint,int *values) {
    cudaFuncAttributes a{};
    switch(rows) {
        case 4: if(joint) { CUDA(cudaFuncGetAttributes(&a,two_outer<4,true>)); }
                 else { CUDA(cudaFuncGetAttributes(&a,two_outer<4,false>)); } break;
        case 8: if(joint) { CUDA(cudaFuncGetAttributes(&a,two_outer<8,true>)); }
                 else { CUDA(cudaFuncGetAttributes(&a,two_outer<8,false>)); } break;
        case 16: if(joint) { CUDA(cudaFuncGetAttributes(&a,two_outer<16,true>)); }
                 else { CUDA(cudaFuncGetAttributes(&a,two_outer<16,false>)); } break;
        case 24: if(joint) { CUDA(cudaFuncGetAttributes(&a,two_outer<24,true>)); }
                 else { CUDA(cudaFuncGetAttributes(&a,two_outer<24,false>)); } break;
        case 32: if(joint) { CUDA(cudaFuncGetAttributes(&a,two_outer<32,true>)); }
                 else { CUDA(cudaFuncGetAttributes(&a,two_outer<32,false>)); } break;
        case 40: if(joint) { CUDA(cudaFuncGetAttributes(&a,two_outer<40,true>)); }
                 else { CUDA(cudaFuncGetAttributes(&a,two_outer<40,false>)); } break;
        case 44: if(joint) { CUDA(cudaFuncGetAttributes(&a,two_outer<44,true>)); }
                 else { CUDA(cudaFuncGetAttributes(&a,two_outer<44,false>)); } break;
        case 64: if(joint) { CUDA(cudaFuncGetAttributes(&a,two_outer<64,true>)); }
                 else { CUDA(cudaFuncGetAttributes(&a,two_outer<64,false>)); } break;
        default: exit(6);
    }
    values[0]=a.numRegs;
    values[1]=a.localSizeBytes;
    values[2]=a.sharedSizeBytes;
    values[3]=a.maxThreadsPerBlock;
}

template<int R>
static void reconstruct(int joint,cudaStream_t stream,float4 *out,const BF *dz,const BFGroup<4> *input,
                        const BF *g,const BFGroup<4> *z,float *tmp) {
    if (joint) {
        two_outer<R,true><<<384,128,0,stream>>>(out,dz,input,g,z,tmp);
    } else {
        two_outer<R,false><<<256,128,0,stream>>>(out,dz,input,g,z,tmp);
        last_outer<R,2><<<128,128,0,stream>>>(out+65536,g,z,tmp+256);
    }
}

extern "C" void joint_update(int rows,int joint,cudaStream_t stream,const BF *dz,const BFGroup<4> *input,
                         const BF *g,const BFGroup<4> *z,
                         int count,float *d,BF *lo,double *work,float *norm,float *scale,
                         float4 *w,float4 *m,float4 *v,float *step,float *coeff,BFGroup<4> *low,
                         const float2 *table) {
    if (count!=768*512 || uintptr_t(d)%16 || uintptr_t(input)%8 || uintptr_t(z)%8) exit(3);
    auto out=reinterpret_cast<float4*>(d);
    auto tmp=reinterpret_cast<float*>(work);
    switch(rows) {
        case 4: reconstruct<4>(joint,stream,out,dz,input,g,z,tmp); break;
        case 8: reconstruct<8>(joint,stream,out,dz,input,g,z,tmp); break;
        case 16: reconstruct<16>(joint,stream,out,dz,input,g,z,tmp); break;
        case 24: reconstruct<24>(joint,stream,out,dz,input,g,z,tmp); break;
        case 32: reconstruct<32>(joint,stream,out,dz,input,g,z,tmp); break;
        case 40: reconstruct<40>(joint,stream,out,dz,input,g,z,tmp); break;
        case 44: reconstruct<44>(joint,stream,out,dz,input,g,z,tmp); break;
        case 64: reconstruct<64>(joint,stream,out,dz,input,g,z,tmp); break;
        default: exit(5);
    }
    launch_finish(1024,stream,tmp,norm,scale,384,step,coeff,table);
    decay_weights<<<384,256,0,stream>>>(w,m,v,out,scale,coeff,98304,low);
    CUDA(cudaGetLastError());
}
