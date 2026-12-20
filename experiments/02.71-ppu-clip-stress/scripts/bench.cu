#include "../../02.69-ppu-dw-clip-precision/scripts/bench.cu"

// This experiment accepts nonnegative integer inputs only. All nonzero products
// are normals in the BF16 range. Rounding via float would change halfway cases.
__device__ BF single_round(double v) {
    if (v==0.) return __float2bfloat16(0.f);
    unsigned long long raw=__double_as_longlong(v);
    unsigned long long rem=raw&((1ULL<<45)-1);
    unsigned int hi=(raw>>45)-((1023-127)<<7);
    hi+=(rem>(1ULL<<44) || (rem==(1ULL<<44) && (hi&1)));
    return __float2bfloat16(__uint_as_float(hi<<16));
}

__global__ void finish_exact(const double *partial,float *norm,float *scale,double *wide) {
    double acc=0.;
    for (int i=threadIdx.x;i<4096;i+=blockDim.x) acc+=partial[i];
    double total=reduce_wide(acc);
    if (!threadIdx.x) {
        double value=sqrt(total);
        *norm=float(value);
        double s=fmin(1.,8192./(value+1.e-6));
        *scale=float(s);
        *wide=s;
    }
}

__global__ void exact_copy(const float4 *src,BFGroup<4> *dst,const double *scale) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float4 x=src[i];
    double s=*scale;
    BFGroup<4> out;
    out.data[0]=single_round(x.x*s);
    out.data[1]=single_round(x.y*s);
    out.data[2]=single_round(x.z*s);
    out.data[3]=single_round(x.w*s);
    dst[i]=out;
}

extern "C" void stress(int mode,int copy,int count,const float *d,BF *dst,
                       double *work,float *norm,float *scale) {
    if (count!=8192*4096 || uintptr_t(d)%16 || uintptr_t(dst)%8 || uintptr_t(work)%8) exit(3);
    if (mode<3) {
        variant(mode,copy,count,d,dst,work,norm,scale);
        return;
    }
    auto a=reinterpret_cast<const float4*>(d);
    auto b=reinterpret_cast<BFGroup<4>*>(dst);
    partial_wide<<<4096,256>>>(a,work,count/4);
    finish_exact<<<1,256>>>(work,norm,scale,work+4096);
    if (copy) exact_copy<<<32768,256>>>(a,b,work+4096);
    CUDA(cudaGetLastError());
}
