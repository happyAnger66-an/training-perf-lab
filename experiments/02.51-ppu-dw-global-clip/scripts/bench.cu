#include "../../02.47-ppu-dw-clip/scripts/bench.cu"

// Each block belongs to one tensor. There are 4096 reduction blocks in total.
__global__ void table_partial(const float4 *const *src,float *partial,int n) {
    const int p=blockIdx.y;
    const float4 *d=src[p];
    float acc=0.f;
    for (int i=blockIdx.x*blockDim.x+threadIdx.x;i<n;i+=gridDim.x*blockDim.x) {
        float4 v=d[i];
        acc+=(v.x*v.x+v.y*v.y)+(v.z*v.z+v.w*v.w);
    }
    float sum=reduce_block(acc);
    if (!threadIdx.x) partial[p*gridDim.x+blockIdx.x]=sum;
}

__global__ void table_copy(const float4 *const *src,BFGroup<4> *const *dest,const float *scale,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    int p=blockIdx.y;
    float4 v=src[p][i];
    float s=*scale;
    BFGroup<4> b;
    b.data[0]=__float2bfloat16(v.x*s);
    b.data[1]=__float2bfloat16(v.y*s);
    b.data[2]=__float2bfloat16(v.z*s);
    b.data[3]=__float2bfloat16(v.w*s);
    dest[p][i]=b;
}

extern "C" void table_clip(int p,int per,const float4 *const *src,BFGroup<4> *const *dest,
                           float *partial,float *norm,float *scale) {
    if (p<=0 || 4096%p || per%1024 || per*p!=8192*4096) exit(3);
    table_partial<<<dim3(4096/p,p),256>>>(src,partial,per/4);
    finish_clip<<<1,256>>>(partial,norm,scale,4096);
    table_copy<<<dim3(per/1024,p),256>>>(src,dest,scale,per/4);
    CUDA(cudaGetLastError());
}
