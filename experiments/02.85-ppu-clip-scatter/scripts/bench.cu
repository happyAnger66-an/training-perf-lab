#include "../../02.77-ppu-clip-inplace/scripts/bench.cu"

// One logical row is exactly 4096 FP32 values. The table lives on device.
template<bool Gather>
__global__ void move_rows(float4 *const *rows,float4 *flat) {
    int r=blockIdx.x/4, i=(blockIdx.x%4)*256+threadIdx.x;
    if constexpr (Gather) flat[1024*r+i]=rows[r][i];
    else rows[r][i]=flat[1024*r+i];
}

__global__ void row_partial(float4 *const *rows,float *partial) {
    const float4 *row=rows[blockIdx.x];
    float acc=0.f;
    #pragma unroll
    for (int j=0;j<4;j++) {
        float4 v=row[threadIdx.x+256*j];
        acc+=(v.x*v.x+v.y*v.y)+(v.z*v.z+v.w*v.w);
    }
    float sum=reduce_block(acc);
    if (!threadIdx.x) partial[blockIdx.x]=sum;
}

__global__ void row_apply(float4 *const *rows,const float *scale) {
    int i=(blockIdx.x%4)*256+threadIdx.x;
    float4 *row=rows[blockIdx.x/4];
    float4 a=row[i];
    float s=*scale;
    row[i]=make_float4(a.x*s,a.y*s,a.z*s,a.w*s);
}

extern "C" void scatter_op(int op,float4 *const *rows,float4 *flat,float *tmp,float *norm,float *scale) {
    if (op==0) move_rows<false><<<16384,256>>>(rows,flat);
    else if (op==1) move_rows<true><<<16384,256>>>(rows,flat);
    else if (op==2) {
        row_partial<<<4096,256>>>(rows,tmp);
        finish_clip<<<1,256>>>(tmp,norm,scale,4096);
        row_apply<<<16384,256>>>(rows,scale);
    } else exit(4);
    CUDA(cudaGetLastError());
}
