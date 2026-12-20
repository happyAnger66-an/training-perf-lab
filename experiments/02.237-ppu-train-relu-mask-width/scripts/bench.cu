#include "../../02.223-ppu-train-two-layer-drop-256/scripts/bench.cu"

// Z has already passed through ReLU. Keep +0 at all blocked positions.
// Only contiguous, aligned multiples are accepted by this experiment.
template<int N>
__global__ void mask_relu(int groups,const BFGroup<N> *z,BFGroup<N> *dz) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=groups) return;
    auto a=z[i],b=dz[i];
    #pragma unroll
    for (int j=0;j<N;++j)
        if (__bfloat162float(a.data[j])<=0.f) b.data[j]=__float2bfloat16(0.f);
    dz[i]=b;
}

template<int N>
static void run_mask(cudaStream_t stream,int count,const BF *z,BF *dz) {
    if (count<=0 || count%N || uintptr_t(z)%(N*2) || uintptr_t(dz)%(N*2)) exit(7);
    int n=count/N;
    mask_relu<N><<<(n+255)/256,256,0,stream>>>(
        n,reinterpret_cast<const BFGroup<N>*>(z),reinterpret_cast<BFGroup<N>*>(dz));
}

extern "C" void mask_launch(int width,cudaStream_t stream,int count,const BF *z,BF *dz) {
    switch(width) {
        case 1: run_mask<1>(stream,count,z,dz); break;
        case 2: run_mask<2>(stream,count,z,dz); break;
        case 4: run_mask<4>(stream,count,z,dz); break;
        case 8: run_mask<8>(stream,count,z,dz); break;
        default: exit(8);
    }
    CUDA(cudaGetLastError());
}
