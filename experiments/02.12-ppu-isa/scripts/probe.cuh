// Reuse 02.9 Tile and transfer. Contract: full 128x128 blocks, K=4096.
template<int S, int D, int Keep, int Index>
__global__ void __launch_bounds__(128) probe(const BF *a, const BF *b, float *c, int n, int k) {
    static_assert(S>=3 && D>=2 && D<S && Keep>=0 && Keep<D);
    static_assert(Index>=0 && Index<=3);
    static_assert(Index!=2 || (S & (S-1))==0);
    static_assert(Index!=3 || D==S-1);
    using namespace nvcuda::wmma;
    __shared__ Tile slots[S];
    int w = threadIdx.x / 32;
    int wr = (w/2)*64, wc = (w%2)*64;
    int row = blockIdx.y*128, col = blockIdx.x*128;
    a += row*k;
    b += col;
    fragment<matrix_a,16,16,16,BF,row_major> fa[4];
    fragment<matrix_b,16,16,16,BF,row_major> fb[4];
    fragment<accumulator,16,16,16,float> fc[4][4];
    #pragma unroll
    for (int i=0; i<4; ++i)
        #pragma unroll
        for (int j=0; j<4; ++j) fill_fragment(fc[i][j],0.f);

    Payload v;

    const int steps = k / 16;
    {
        // Stage zero is immediately needed. Queue the next D-1 groups.
        transfer<true,true>(slots[0],v,a,b,n,k,0);
        #pragma unroll
        for (int j=1; j<D; ++j) {
            transfer<true,true,true>(slots[j],v,a,b,n,k,16*j);
            __pipeline_commit();
        }
        __syncthreads();
    }
    int cursor=0;
    for (int step=0; step<steps; ++step) {
        int future = step + D;
        int cur = step % S, dst = future % S;
        if constexpr (Index==1) {
            cur = cursor;
            dst = cur + D;
            if (dst>=S) dst-=S;
            cursor = cur+1==S ? 0 : cur+1;
        } else if constexpr (Index==2) {
            cur = step & (S-1);
            dst = future & (S-1);
        } else if constexpr (Index==3) {
            dst = cur==0 ? S-1 : cur-1;
        }
        if (future < steps) {
            transfer<true,true,true>(slots[dst],v,a,b,n,k,16*future);
            __pipeline_commit();
        }
        #pragma unroll
        for (int i=0; i<4; ++i)
            load_matrix_sync(fa[i],slots[cur].a+(wr+16*i)*lda9,lda9);
        #pragma unroll
        for (int j=0; j<4; ++j)
            load_matrix_sync(fb[j],slots[cur].b+wc+16*j,ldb9);
        #pragma unroll
        for (int i=0; i<4; ++i)
            #pragma unroll
            for (int j=0; j<4; ++j)
                mma_sync(fc[i][j],fa[i],fb[j],fc[i][j]);

        if (step+1 < steps) {
            {
                // Oldest group is step+1. No new group in the tail: drain all.
                if (future < steps) __pipeline_wait_prior(Keep);
                else __pipeline_wait_prior(0);
            }
            // Publish step+1 across warps and release cur for the next producer.
            __syncthreads();
        }
    }
    #pragma unroll
    for (int i=0; i<4; ++i)
        #pragma unroll
        for (int j=0; j<4; ++j)
            store_matrix_sync(c+(row+wr+16*i)*n+col+wc+16*j,fc[i][j],n,mem_row_major);
}

#ifndef PROBE_KERNEL_ONLY
struct Config {
    const char *name;
    int slots, distance, keep, index;
    decltype(&ring<3>) fn;
};
#ifdef INDEX_TRANSFER
#include "index_cases.cuh"
#else
constexpr Config configs[] = {
    {"reg4",0,0,0,0,nullptr},
    {"s3",3,2,1,0,ring<3>}, {"s4",4,3,2,0,ring<4>},
    {"p3",3,2,1,0,probe<3,2,1,0>}, {"p4",4,3,2,0,probe<4,3,2,0>},
    {"wait1",4,3,1,0,probe<4,3,1,0>}, {"near",4,2,1,0,probe<4,2,1,0>},
    {"roll3",3,2,1,1,probe<3,2,1,1>}, {"roll4",4,3,2,1,probe<4,3,2,1>},
    {"mask4",4,3,2,2,probe<4,3,2,2>}, {"prev4",4,3,2,3,probe<4,3,2,3>}
};
#endif
constexpr int count=sizeof(configs)/sizeof(configs[0]);
const char *case_name(int id) {return configs[id].name;}
int extra(int id) {return configs[id].slots==3 ? 10496 : 0;}

extern "C" int trace_mm(int id,BF *a,BF *b,float *c) {
    if (id<0 || id>=count) return -1;
    if (!id) reg4<<<dim3(n/64,n/64),dim3(16,16)>>>(a,b,c,n,n);
    else {
        int size=n;
        void *args[] = {&a,&b,&c,&size,&size};
        return int(cudaLaunchKernel((const void*)configs[id].fn,dim3(32,32),dim3(128),
                                    args,extra(id),nullptr));
    }
    return int(cudaGetLastError());
}

#ifndef TRACE_ONLY
int dump_resources(const char *path) {
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p,0));
    FILE *out=fopen(path,"wx");
    if (!out) return 1;
    fprintf(out,"case,slots,distance,keep,index,regs,local_B,static_B,extra_B,blocks,max_threads_sm,sm_count\n");
    for (int i=1;i<count;++i) {
        auto cfg=configs[i];
        cudaFuncAttributes attr{};
        CUDA(cudaFuncGetAttributes(&attr,cfg.fn));
        int blocks=-1;
        CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,cfg.fn,128,extra(i)));
        fprintf(out,"%s,%d,%d,%d,%d,%d,%zu,%zu,%d,%d,%d,%d\n",cfg.name,cfg.slots,
                cfg.distance,cfg.keep,cfg.index,attr.numRegs,attr.localSizeBytes,
                attr.sharedSizeBytes,extra(i),blocks,p.maxThreadsPerMultiProcessor,p.multiProcessorCount);
    }
    return fclose(out)!=0;
}
#endif
#endif  // PROBE_KERNEL_ONLY
