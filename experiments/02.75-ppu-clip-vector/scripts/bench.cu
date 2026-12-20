#include "../../02.73-ppu-clip-single-round/scripts/bench.cu"

// Explicit vector loads/stores; fixed length and alignment are checked before launch.
template<int Groups>
__global__ void vector_guard(const float4 *src,ushort4 *dst,const double *scale) {
    int i=(blockIdx.x*blockDim.x+threadIdx.x)*Groups;
    double s=*scale;
    float4 v[Groups];
    ushort4 out[Groups];
    #pragma unroll
    for (int j=0;j<Groups;j++) v[j]=src[i+j];
    #pragma unroll
    for (int j=0;j<Groups;j++) {
        auto a=v[j];
        out[j]=make_ushort4(convert_value<2>(a.x,s),convert_value<2>(a.y,s),
                            convert_value<2>(a.z,s),convert_value<2>(a.w,s));
    }
    #pragma unroll
    for (int j=0;j<Groups;j++) dst[i+j]=out[j];
}

extern "C" void vector_post(int mode,int count,const float *d,BF *dst,
                            double *work,float *norm,float *scale) {
    if (count!=8192*4096 || uintptr_t(d)%16 || uintptr_t(dst)%8 || uintptr_t(work)%8) exit(3);
    if (mode<2) return variant(mode==0?0:2,1,count,d,dst,work,norm,scale);
    if (mode==2) return rounded(2,count,d,dst,work,norm,scale);
    auto a=reinterpret_cast<const float4*>(d);
    auto b=reinterpret_cast<ushort4*>(dst);
    partial_wide<<<4096,256>>>(a,work,count/4);
    finish_exact<<<1,256>>>(work,norm,scale,work+4096);
    if (mode==3) vector_guard<2><<<16384,256>>>(a,b,work+4096);
    else if (mode==4) vector_guard<4><<<8192,256>>>(a,b,work+4096);
    else exit(4);
    CUDA(cudaGetLastError());
}
