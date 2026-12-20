#include "merge.cuh"

void bench(FILE *out,cublasHandle_t handle,int seed,Shape s,std::mt19937 &gen) {
    const int t=s.t,h=s.h,o=s.o,total=4*t,count=h*o;
    std::vector<BF> hg(total*o),hx(total*h);
    for (auto &v:hg) v=__float2bfloat16(gen()%2?1.f:-1.f);
    for (auto &v:hx) v=__float2bfloat16(gen()%2?1.f:-1.f);
    Buffer<BF> g(total*o),x(total*h),lo(count),gt(total*o);
    g.upload(hg);x.upload(hx);
    Buffer<float> hi(count),delta(count);
    std::vector<BF> ref(count),got(count);
    std::vector<float> acc(count);
    pack(g.ptr,gt.ptr,total,o);
    hi.poison();
    reg4<<<dim3(h/64,o/64),dim3(16,16)>>>(gt.ptr,x.ptr,hi.ptr,h,total);
    CUDA(cudaGetLastError()); hi.download(acc);
    for (int i=0;i<count;++i) {
        if (!std::isfinite(acc[i])) exit(4);
        ref[i]=__float2bfloat16(acc[i]);
    }
    std::set<int> ids={0,count-1};
    while (ids.size()<257) ids.insert(int(gen()%count));
    for (int i:ids) {
        int dot=0;
        for (int k=0;k<total;++k)
            dot+=int(__bfloat162float(hg[k*o+i/h]))*int(__bfloat162float(hx[k*h+i%h]));
        if (dot!=acc[i]) exit(4);
    }
    std::vector<int> order={MERGE_DIRECT,MERGE_SPLIT,MERGE_FUSED};
    for (int r=1;r<=5;++r) {
        std::shuffle(order.begin(),order.end(),gen);
        for (int path:order) {
            auto launch=[&]() { compute(handle,path,t,h,o,g.ptr,x.ptr,hi.ptr,delta.ptr,lo.ptr); };
            if (r==1) {
                lo.poison();hi.poison();delta.poison();
                launch(); CUDA(cudaGetLastError()); lo.download(got);
                if (memcmp(got.data(),ref.data(),lo.bytes)) exit(5);
            }
            auto times=measure(2,launch);
            fprintf(out,"{\"seed\":%d,\"t\":%d,\"h\":%d,\"o\":%d,\"mode\":\"%s\","
                        "\"round\":%d,\"cpu\":257,\"checked\":%d,\"batch\":2,\"us\":[",
                    seed,t,h,o,merge_names[path],r,r==1?count:0);
            for (int j=0;j<7;++j) fprintf(out,"%s%.9g",j?",":"",times[j]);
            fprintf(out,"]}\n");fflush(out);
        }
    }
}

int main(int argc,char **argv) {
    if (argc!=3) return 1;
    cublasHandle_t handle;
    BLAS(cublasCreate(&handle));
    int version=0;
    BLAS(cublasGetVersion(handle,&version));
    FILE *f=fopen(argv[2],"wx");
    if (!f) return 2;
    int seed=atoi(argv[1]);
    if (!seed) {
        cudaDeviceProp p{};
        CUDA(cudaGetDeviceProperties(&p,0));
        fprintf(f,"blas_version,sm_count,warp\n%d,%d,%d\n",version,p.multiProcessorCount,p.warpSize);
    } else {
        std::mt19937 gen(seed);
        std::vector<Shape> shapes;
        for (int t:{128,256,1024}) shapes.push_back({t,4096,8192});
        std::shuffle(shapes.begin(),shapes.end(),gen);
        for (auto s:shapes) bench(f,handle,seed,s,gen);
    }
    BLAS(cublasDestroy(handle));
    return fclose(f)!=0;
}
