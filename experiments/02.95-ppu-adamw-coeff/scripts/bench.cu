#include "../../02.93-ppu-adamw-drift/scripts/bench.cu"

__device__ float2 coeff_at(int t) {
    return make_float2(float(.001/(1.-pow(.9,double(t)))),float(sqrt(1.-pow(.999,double(t)))));
}

__global__ void init_coeff(float2 *table) {
    int t=threadIdx.x;
    if (t) table[t]=coeff_at(t);
}

extern "C" void fill_table(float2 *table) {
    init_coeff<<<1,256>>>(table);
    CUDA(cudaGetLastError());
}

template<bool Lookup>
__device__ void next_step(float *step,float *coeff,const float2 *table) {
    int t=int(*step)+1;
    *step=float(t);
    float2 c=(Lookup && t>0 && t<256) ? table[t] : coeff_at(t);
    coeff[0]=c.x;
    coeff[1]=c.y;
}

__global__ void table_step(float *step,float *coeff,const float2 *table) {
    next_step<true>(step,coeff,table);
}

template<bool Lookup>
__global__ void finish_step(const float *partial,float *norm,float *scale,int n,
                            float *step,float *coeff,const float2 *table) {
    float x=0.f;
    for (int i=threadIdx.x;i<n;i+=blockDim.x) x+=partial[i];
    float sum=reduce_block(x);
    if (!threadIdx.x) {
        float value=sqrtf(sum);
        *norm=value;
        *scale=fminf(1.f,8192.f/(value+1.e-6f));
        next_step<Lookup>(step,coeff,table);
    }
}

extern "C" void scheduled(int mode,int count,float *d,BF *lo,double *work,float *norm,float *scale,
                         float4 *w,float4 *m,float4 *v,float *step,float *coeff,BFGroup<4> *low,
                         const float2 *table) {
    if (mode<=1) return adjust(mode==0 ? 0 : 3,count,d,lo,work,norm,scale,w,m,v,step,coeff,low);
    if (count%4 || uintptr_t(d)%16 || uintptr_t(w)%16 || uintptr_t(m)%16 ||
        uintptr_t(v)%16 || uintptr_t(low)%8 || uintptr_t(table)%8) exit(3);
    int n=count/4,blocks=std::min(4096,(n+255)/256);
    auto g=reinterpret_cast<float4*>(d);
    auto tmp=reinterpret_cast<float*>(work);
    partial_norm<true,false><<<blocks,256>>>(g,reinterpret_cast<BFGroup<4>*>(lo),tmp,n);
    if (mode==2) finish_step<false><<<1,256>>>(tmp,norm,scale,blocks,step,coeff,table);
    else if (mode==3) {
        finish_clip<<<1,256>>>(tmp,norm,scale,blocks);
        table_step<<<1,1>>>(step,coeff,table);
    } else if (mode==4) finish_step<true><<<1,256>>>(tmp,norm,scale,blocks,step,coeff,table);
    else exit(4);
    decay_weights<<<(n+255)/256,256>>>(w,m,v,g,scale,coeff,n,low);
    CUDA(cudaGetLastError());
}
