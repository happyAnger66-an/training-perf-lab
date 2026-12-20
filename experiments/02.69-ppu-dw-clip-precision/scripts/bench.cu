#include "../../02.47-ppu-dw-clip/scripts/bench.cu"

__device__ double reduce_wide(double x) {
    __shared__ double warp[8];
    int lane=threadIdx.x&31;
    #pragma unroll
    for (int i=16;i>0;i/=2) x+=__shfl_down_sync(0xffffffff,x,i);
    if (!lane) warp[threadIdx.x/32]=x;
    __syncthreads();
    if (threadIdx.x<32) {
        x=lane<8?warp[lane]:0.;
        #pragma unroll
        for (int i=4;i>0;i/=2) x+=__shfl_down_sync(0xffffffff,x,i);
    }
    return x;
}

__global__ void partial_wide(const float4 *src,double *partial,int n) {
    double acc=0.;
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        float4 v=src[i];
        acc+=(double(v.x)*v.x+double(v.y)*v.y)+(double(v.z)*v.z+double(v.w)*v.w);
    }
    double total=reduce_wide(acc);
    if (!threadIdx.x) partial[blockIdx.x]=total;
}

template<typename T>
__global__ void finish_wide(const T *partial,float *norm,float *scale,int n) {
    double acc=0.;
    for (int i=threadIdx.x;i<n;i+=blockDim.x) acc+=double(partial[i]);
    double total=reduce_wide(acc);
    if (!threadIdx.x) {
        double value=sqrt(total);
        *norm=float(value);
        *scale=float(fmin(1.,8192./(value+1.e-6)));
    }
}

extern "C" void variant(int mode,int copy,int count,const float *d,BF *dst,
                        double *work,float *norm,float *scale) {
    if (count%4 || uintptr_t(d)%16 || uintptr_t(dst)%8 || uintptr_t(work)%8) exit(3);
    const int n=count/4,blocks=std::min(4096,(n+255)/256);
    auto a=reinterpret_cast<const float4*>(d);
    auto b=reinterpret_cast<BFGroup<4>*>(dst);
    if (mode==0) {
        // clip(0) in 02.47 only finishes the norm. We need the scale even without copy.
        auto tmp=reinterpret_cast<float*>(work);
        partial_norm<true,false><<<blocks,256>>>(a,b,tmp,n);
        finish_clip<<<1,256>>>(tmp,norm,scale,blocks);
    } else if (mode==1) {
        auto tmp=reinterpret_cast<float*>(work);
        partial_norm<true,false><<<blocks,256>>>(a,b,tmp,n);
        finish_wide<<<1,256>>>(tmp,norm,scale,blocks);
    } else if (mode==2) {
        partial_wide<<<blocks,256>>>(a,work,n);
        finish_wide<<<1,256>>>(work,norm,scale,blocks);
    } else exit(4);
    if (copy) scaled_copy<<<(n+255)/256,256>>>(a,b,scale,n);
    CUDA(cudaGetLastError());
}
