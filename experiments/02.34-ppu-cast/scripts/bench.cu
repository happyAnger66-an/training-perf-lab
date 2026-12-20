#include "cast.cuh"

void bench(FILE *out,cublasHandle_t handle,int seed,Shape s,std::mt19937 &gen) {
    const int t=s.t,h=s.h,o=s.o,total=4*t,count=h*o;
    std::vector<BF> hg(total*o),hx(total*h);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    for (auto &v:hg) v=__float2bfloat16(dist(gen));
    for (auto &v:hx) v=__float2bfloat16(dist(gen));
    Buffer<BF> g(total*o),x(total*h),lo(count);
    g.upload(hg);x.upload(hx);
    Buffer<float> hi(count);
    std::vector<BF> ref(count),got(count);
    auto update=[&]() {
        for (int i=0;i<4;++i)
            weight_grad(handle,g.ptr+i*t*o,x.ptr+i*t*h,hi.ptr,t,h,o,i?1.f:0.f);
    };
    update();
    convert(1,hi.ptr,lo.ptr,count);
    lo.download(ref);
    std::vector<float> acc(count);
    hi.download(acc);
    for (int i=0;i<count;++i) {
        BF value=__float2bfloat16(acc[i]);
        if (!std::isfinite(acc[i]) || memcmp(&value,&ref[i],sizeof(BF))) exit(4);
    }
    std::vector<std::pair<int,bool>> order;
    for (int width:{1,4,8}) for (bool full:{false,true}) order.push_back({width,full});
    for (int r=1;r<=5;++r) {
        std::shuffle(order.begin(),order.end(),gen);
        for (auto item:order) {
            int width=item.first;
            bool full=item.second;
            auto launch=[&]() {
                if (full) update();
                convert(width,hi.ptr,lo.ptr,count);
            };
            if (r==1) {
                lo.poison(); if (full) hi.poison();
                launch(); CUDA(cudaGetLastError()); lo.download(got);
                if (memcmp(got.data(),ref.data(),lo.bytes)) exit(5);
            }
            auto times=measure(2,launch);
            fprintf(out,"{\"seed\":%d,\"t\":%d,\"h\":%d,\"o\":%d,\"mode\":\"%s\","
                        "\"round\":%d,\"width\":%d,\"checked\":%d,\"batch\":2,\"us\":[",
                    seed,t,h,o,full?"full":"cast",r,width,r==1?count:0);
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
