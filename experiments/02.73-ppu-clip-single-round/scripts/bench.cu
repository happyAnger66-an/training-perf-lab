#include "../../02.71-ppu-clip-stress/scripts/bench.cu"

// Only finite products that are zero or normal in BF16 occur in this experiment.
__device__ unsigned short packed_round(double value) {
    unsigned long long raw=__double_as_longlong(value);
    unsigned sign=(raw>>48)&0x8000u;
    unsigned long long mag=raw&0x7fffffffffffffffULL;
    unsigned long long rounded=(mag+((1ULL<<44)-1)+((mag>>45)&1))>>45;
    return sign|(mag?unsigned(rounded)-((1023-127)<<7):0u);
}

template<int Mode>
__device__ unsigned short convert_value(float x,double scale) {
    if (Mode==0) {
        BF y=single_round(double(fabsf(x))*scale);
        return (__float_as_uint(__bfloat162float(y))>>16)|((__float_as_uint(x)>>16)&0x8000u);
    }
    if (Mode==2) {
        unsigned a=__float_as_uint(x*float(scale));
        unsigned tail=a&0xffffu;
        if (tail<0x7ffeu || tail>0x8002u)
            return (a+0x7fffu+((a>>16)&1))>>16;
    }
    return packed_round(double(x)*scale);
}

template<int Mode>
__global__ void rounded_copy(const float4 *src,ushort4 *dst,const double *scale) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    float4 x=src[i];
    double s=*scale;
    dst[i]=make_ushort4(convert_value<Mode>(x.x,s),convert_value<Mode>(x.y,s),
                        convert_value<Mode>(x.z,s),convert_value<Mode>(x.w,s));
}

extern "C" void rounded(int mode,int count,const float *d,BF *dst,
                        double *work,float *norm,float *scale) {
    if (count!=8192*4096 || uintptr_t(d)%16 || uintptr_t(dst)%8 || uintptr_t(work)%8) exit(3);
    auto a=reinterpret_cast<const float4*>(d);
    auto b=reinterpret_cast<ushort4*>(dst);
    partial_wide<<<4096,256>>>(a,work,count/4);
    finish_exact<<<1,256>>>(work,norm,scale,work+4096);
    if (mode==0) rounded_copy<0><<<32768,256>>>(a,b,work+4096);
    else if (mode==1) rounded_copy<1><<<32768,256>>>(a,b,work+4096);
    else if (mode==2) rounded_copy<2><<<32768,256>>>(a,b,work+4096);
    else exit(4);
    CUDA(cudaGetLastError());
}
