#include "../../02.183-ppu-train-dw-variable-cycle/scripts/bench.cu"

// Precompute using exactly the coefficient function used by the fallback.
__global__ void initialize_wide(float2 *table,int n) {
    int t=blockIdx.x*blockDim.x+threadIdx.x;
    if(t>0 && t<n) table[t]=coeff_at(t);
}

extern "C" void populate(int n,float2 *table) {
    if(n<256 || n>4096) exit(8);
    initialize_wide<<<(n+255)/256,256>>>(table,n);
    CUDA(cudaGetLastError());
}

template<int Limit>
__global__ void wide_finish(const float *partial,float *norm,float *scale,int n,
                            float *step,float *coeff,const float2 *table) {
    float x=0.f;
    for(int i=threadIdx.x;i<n;i+=blockDim.x) x+=partial[i];
    float sum=reduce_block(x);
    if(!threadIdx.x) {
        float value=sqrtf(sum);
        *norm=value;
        *scale=fminf(1.f,8192.f/(value+1.e-6f));
        int t=int(*step)+1;
        *step=float(t);
        float2 c=(t>0 && t<Limit) ? table[t] : coeff_at(t);
        coeff[0]=c.x;
        coeff[1]=c.y;
    }
}

static void launch_finish(int limit,cudaStream_t stream,const float *tmp,float *norm,float *scale,
                          int n,float *step,float *coeff,const float2 *table) {
    switch(limit) {
        case 256: finish_step<true><<<1,256,0,stream>>>(tmp,norm,scale,n,step,coeff,table); break;
        case 512: wide_finish<512><<<1,256,0,stream>>>(tmp,norm,scale,n,step,coeff,table); break;
        case 768: wide_finish<768><<<1,256,0,stream>>>(tmp,norm,scale,n,step,coeff,table); break;
        case 769: wide_finish<769><<<1,256,0,stream>>>(tmp,norm,scale,n,step,coeff,table); break;
        case 1024: wide_finish<1024><<<1,256,0,stream>>>(tmp,norm,scale,n,step,coeff,table); break;
        case 4096: wide_finish<4096><<<1,256,0,stream>>>(tmp,norm,scale,n,step,coeff,table); break;
        default: exit(9);
    }
}

extern "C" void update_limit(int limit,cudaStream_t stream,int count,float *d,BF *lo,double *work,float *norm,float *scale,
                          float4 *w,float4 *m,float4 *v,float *step,float *coeff,BFGroup<4> *low,
                          const float2 *table) {
    if (count!=256*512 || uintptr_t(d)%16 || uintptr_t(w)%16 || uintptr_t(m)%16 ||
        uintptr_t(v)%16 || uintptr_t(low)%8 || uintptr_t(table)%8) exit(3);
    int n=count/4,blocks=(n+255)/256;
    auto g=reinterpret_cast<float4*>(d);
    auto tmp=reinterpret_cast<float*>(work);
    partial_norm<true,false><<<blocks,256,0,stream>>>(g,reinterpret_cast<BFGroup<4>*>(lo),tmp,n);
    launch_finish(limit,stream,tmp,norm,scale,blocks,step,coeff,table);
    decay_weights<<<blocks,256,0,stream>>>(w,m,v,g,scale,coeff,n,low);
    CUDA(cudaGetLastError());
}

extern "C" void last_limit(int limit,int rows,cudaStream_t stream,const BF *g,const BFGroup<4> *x,
                         int count,float *d,BF *lo,double *work,float *norm,float *scale,
                         float4 *w,float4 *m,float4 *v,float *step,float *coeff,BFGroup<4> *low,
                         const float2 *table) {
    if (count!=256*512 || uintptr_t(d)%16 || uintptr_t(x)%8) exit(3);
    auto out=reinterpret_cast<float4*>(d);
    auto tmp=reinterpret_cast<float*>(work);
    switch(rows) {
        case 401: last_outer<4,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 402: last_outer<4,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 801: last_outer<8,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 802: last_outer<8,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 1601: last_outer<16,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 1602: last_outer<16,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 2401: last_outer<24,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 2402: last_outer<24,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 3201: last_outer<32,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 3202: last_outer<32,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 4001: last_outer<40,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 4002: last_outer<40,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 4401: last_outer<44,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 4402: last_outer<44,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        case 6401: last_outer<64,1><<<128,256,0,stream>>>(out,g,x,tmp); break;
        case 6402: last_outer<64,2><<<128,128,0,stream>>>(out,g,x,tmp); break;
        default: exit(5);
    }
    launch_finish(limit,stream,tmp,norm,scale,128,step,coeff,table);
    decay_weights<<<128,256,0,stream>>>(w,m,v,out,scale,coeff,32768,low);
    CUDA(cudaGetLastError());
}
