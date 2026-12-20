// The same ring<S> binary receives different dynamic shared memory requests.
// These bytes are reserved at launch only. No load/store uses the extra space.
struct Config { const char *name; int depth, extra; };
constexpr Config configs[] = {
    {"reg4",0,0},
    {"s3",3,0}, {"s3eq",3,10496}, {"s4",4,0},
    {"s5",5,0}, {"s5mid",5,2304}, {"s5eq",5,20992},
    {"s6",6,0}, {"s6lo",6,2560}, {"s6hi",6,2816}, {"s6eq",6,18688},
    {"s7",7,0}
};
constexpr int count=sizeof(configs)/sizeof(configs[0]);
const char *case_name(int id) { return configs[id].name; }

extern "C" int trace_mm(int mode,BF *a,BF *b,float *c) {
    if (mode<0 || mode>=count) return -1;
    auto cfg=configs[mode];
    switch(cfg.depth) {
        case 0: reg4<<<dim3(n/64,n/64),dim3(16,16)>>>(a,b,c,n,n); break;
        case 3: ring<3><<<dim3(32,32),128,cfg.extra>>>(a,b,c,n,n); break;
        case 4: ring<4><<<dim3(32,32),128,cfg.extra>>>(a,b,c,n,n); break;
        case 5: ring<5><<<dim3(32,32),128,cfg.extra>>>(a,b,c,n,n); break;
        case 6: ring<6><<<dim3(32,32),128,cfg.extra>>>(a,b,c,n,n); break;
        case 7: ring<7><<<dim3(32,32),128,cfg.extra>>>(a,b,c,n,n); break;
        default: return -1;
    }
    return int(cudaGetLastError());
}

#ifndef TRACE_ONLY
int dump_resources(const char *path) {
    cudaDeviceProp p{};
    CUDA(cudaGetDeviceProperties(&p,0));
    FILE *out=fopen(path,"wx");
    if (!out) return 1;
    fprintf(out,"case,depth,regs,local_B,static_B,extra_B,blocks,max_threads_sm,sm_count\n");
    for (int i=1;i<count;++i) {
        auto cfg=configs[i];
        auto fn=ring<3>;
        switch(cfg.depth) {
            case 3: break;
            case 4: fn=ring<4>; break;
            case 5: fn=ring<5>; break;
            case 6: fn=ring<6>; break;
            case 7: fn=ring<7>; break;
            default: return 2;
        }
        cudaFuncAttributes attr{};
        CUDA(cudaFuncGetAttributes(&attr,fn));
        int blocks=-1;
        CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&blocks,fn,128,cfg.extra));
        fprintf(out,"%s,%d,%d,%zu,%zu,%d,%d,%d,%d\n",cfg.name,cfg.depth,attr.numRegs,
                attr.localSizeBytes,attr.sharedSizeBytes,cfg.extra,blocks,
                p.maxThreadsPerMultiProcessor,p.multiProcessorCount);
    }
    return fclose(out)!=0;
}
#endif
