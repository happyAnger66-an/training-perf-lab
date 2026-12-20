#include "kernels.cuh"
#include "reuse.cuh"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CUDA(call) do { auto e=(call); if(e!=cudaSuccess) { \
    fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1); } } while(0)

constexpr int n=4096, elems=n*n;
const char *names[]={"reg4","1x1","1x2","2x2","2x4","4x2","4x4"
#ifdef EXTENDED
                     ,"4x8","8x4"
#endif
};
constexpr int count=sizeof(names)/sizeof(names[0]);

template<int R,int C>
void tile(BF *a,BF *b,float *c) {
    static_assert(n%(32*R)==0 && n%(32*C)==0);
    reuse<R,C><<<dim3(n/(32*C),n/(32*R)),128>>>(a,b,c,n,n);
}

extern "C" int trace_mm(int mode,BF *a,BF *b,float *c) {
    switch(mode) {
        case 0: reg4<<<dim3(n/64,n/64),dim3(16,16)>>>(a,b,c,n,n); break;
        case 1: tile<1,1>(a,b,c); break;
        case 2: tile<1,2>(a,b,c); break;
        case 3: tile<2,2>(a,b,c); break;
        case 4: tile<2,4>(a,b,c); break;
        case 5: tile<4,2>(a,b,c); break;
        case 6: tile<4,4>(a,b,c); break;
#ifdef EXTENDED
        case 7: tile<4,8>(a,b,c); break;
        case 8: tile<8,4>(a,b,c); break;
#endif
        default: return -1;
    }
    return int(cudaGetLastError());
}

#ifndef TRACE_ONLY
template<int R,int C>
void resources(FILE *f, const cudaDeviceProp &p) {
    cudaFuncAttributes attr{};
    CUDA(cudaFuncGetAttributes(&attr,reuse<R,C>));
    int blocks=-1;
    auto status=cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,reuse<R,C>,128,0);
    fprintf(f,"%dx%d,%d,%zu,%zu,%d,%d,%d,%d,%d,%d,%d\n",R,C,
            attr.numRegs,attr.localSizeBytes,attr.sharedSizeBytes,
            int(status),blocks,p.maxThreadsPerMultiProcessor,p.warpSize,
            p.multiProcessorCount,p.regsPerMultiprocessor,p.regsPerBlock);
    cudaGetLastError();
}

int main(int argc,char **argv) {
    if (argc==2) {
        cudaDeviceProp p{};
        CUDA(cudaGetDeviceProperties(&p,0));
        FILE *out=fopen(argv[1],"wx");
        if (!out) return 1;
        fprintf(out,"case,regs,local_B,shared_B,occ_status,blocks_per_sm,max_threads_sm,warp,sm_count,regs_sm,regs_block\n");
        resources<1,1>(out,p); resources<1,2>(out,p); resources<2,2>(out,p);
        resources<2,4>(out,p); resources<4,2>(out,p); resources<4,4>(out,p);
#ifdef EXTENDED
        resources<4,8>(out,p); resources<8,4>(out,p);
#endif
        return fclose(out)!=0;
    }
    BF *a,*b;
    float *c;
    auto launch=[&](int v){ CUDA(cudaError_t(trace_mm(v,a,b,c))); };
    if (argc!=3) return 1;
    int seed=atoi(argv[1]);
    FILE *f=fopen(argv[2],"wx");
    if (!f) return 1;
    std::mt19937 rng(seed);
    std::vector<BF> ha(elems),hb(elems);
    for (auto &x:ha) x=__float2bfloat16((int(rng()%17)-8)/8.f);
    for (auto &x:hb) x=__float2bfloat16((int(rng()%17)-8)/8.f);
    std::vector<float> ref(elems),got(elems);
    CUDA(cudaMalloc(&a,elems*sizeof(BF)));
    CUDA(cudaMalloc(&b,elems*sizeof(BF)));
    CUDA(cudaMalloc(&c,elems*sizeof(float)));
    CUDA(cudaMemcpy(a,ha.data(),elems*sizeof(BF),cudaMemcpyHostToDevice));
    CUDA(cudaMemcpy(b,hb.data(),elems*sizeof(BF),cudaMemcpyHostToDevice));
    launch(0);
    CUDA(cudaMemcpy(ref.data(),c,elems*sizeof(float),cudaMemcpyDeviceToHost));
    // Multiples of 1/8 give exactly representable FP32 partial sums.
    for (int t=0;t<257;++t) {
        int idx=rng()%elems;
        float expected=0;
        for (int k=0;k<n;++k)
            expected+=__bfloat162float(ha[(idx/n)*n+k])*__bfloat162float(hb[k*n+idx%n]);
        if (ref[idx]!=expected) {fprintf(stderr,"CPU check failed\n");return 2;}
    }
    cudaEvent_t start,end;
    CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&end));
    std::vector<int> order;
    for (int v=1;v<count;++v) order.push_back(v);
    for (int r=0;r<5;++r) {
        std::shuffle(order.begin(),order.end(),rng);
        for (int v:order) {
            CUDA(cudaMemset(c,0xff,elems*sizeof(float)));
            launch(v);
            CUDA(cudaMemcpy(got.data(),c,elems*sizeof(float),cudaMemcpyDeviceToHost));
            if (got!=ref) {fprintf(stderr,"Mismatch %s\n",names[v]);return 3;}
            for (int t=0;t<4;++t) launch(v);
            CUDA(cudaDeviceSynchronize());
            fprintf(f,"{\"seed\":%d,\"round\":%d,\"kernel\":\"%s\",\"checked\":%d,\"batch\":2,\"us\":[",
                    seed,r+1,names[v],elems);
            for (int t=0;t<7;++t) {
                CUDA(cudaEventRecord(start));
                for (int i=0;i<2;++i) launch(v);
                CUDA(cudaEventRecord(end));
                CUDA(cudaEventSynchronize(end));
                float ms;
                CUDA(cudaEventElapsedTime(&ms,start,end));
                fprintf(f,"%s%.8g",t?",":"",ms*500);
            }
            CUDA(cudaGetLastError());
            fprintf(f,"]}\n");fflush(f);
        }
    }
    CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(end));
    CUDA(cudaFree(a)); CUDA(cudaFree(b)); CUDA(cudaFree(c));
    return fclose(f)!=0;
}
#endif
