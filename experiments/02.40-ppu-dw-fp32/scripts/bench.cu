#include "../../02.39-ppu-dw-partials/scripts/partials.cuh"

constexpr const char *strategies[]={"pack","p1","p2","p3","p4","join"};

void trial(FILE *out,cublasHandle_t handle,int seed,Shape s,std::mt19937 &gen,bool stress) {
    const int t=s.t,h=s.h,o=s.o,total=4*t,count=h*o;
    std::vector<BF> hg(total*o),hx(total*h);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    for (auto &v:hg) v=__float2bfloat16(dist(gen));
    for (auto &v:hx) v=__float2bfloat16(dist(gen));
    if (stress) {
        const int a=t*o,b=t*h;
        for (int i=0;i<a;++i) {
            hg[2*a+i]=__float2bfloat16(-__bfloat162float(hg[i]));
            hg[3*a+i]=__float2bfloat16(-__bfloat162float(hg[a+i])*(63.f/64.f));
        }
        for (int i=0;i<2*b;++i) hx[2*b+i]=hx[i];
    }
    Buffer<BF> g(total*o),x(total*h),gt(total*o),pg(total*o),px(total*h);
    g.upload(hg);x.upload(hx);
    Buffer<float> hi(count),slots(4*count);
    std::vector<float> ref(count),got(count);
    std::vector<float> baseline(count);
    pack(g.ptr,gt.ptr,total,o);
    hi.poison();
    reg4<<<dim3(h/64,o/64),dim3(16,16)>>>(gt.ptr,x.ptr,hi.ptr,h,total);
    CUDA(cudaGetLastError());hi.download(ref);
    double ref2=0;
    for (float v:ref) { if (!std::isfinite(v)) exit(4); ref2+=double(v)*v; }
    if (!(ref2>0)) exit(4);
    std::set<int> ids={0,count-1};
    while (ids.size()<samples) ids.insert(int(gen()%count));
    staged<false>(handle,1,t,h,o,g.ptr,x.ptr,hi.ptr,nullptr);
    CUDA(cudaGetLastError());hi.download(baseline);
    fprintf(out,"{\"seed\":%d,\"t\":%d,\"h\":%d,\"o\":%d,\"stress\":%d,\"ref2\":%.17g,\"dots\":[",
            seed,t,h,o,int(stress),ref2);
    int z=0;
    for (int idx:ids) {
        fprintf(out,"%s[%d,%.9g",z++?",":"",idx,ref[idx]);
        for (int i=0;i<4;++i) {
            double value=0;
            for (int k=i*t;k<(i+1)*t;++k)
                value+=double(__bfloat162float(hg[k*o+idx/h]))*__bfloat162float(hx[k*h+idx%h]);
            fprintf(out,",%.17g",value);
        }
        fprintf(out,"]");
    }
    fprintf(out,"],\"trials\":[");
    std::vector<int> modes={0,1,2,3,4,5};
    int entry=0;
    for (int r=1;r<=5;++r) {
        std::shuffle(modes.begin(),modes.end(),gen);
        for (int m:modes) {
            auto launch=[&]() {
                if (m==0) {
                    for (int i=0;i<4;++i) {
                        CUDA(cudaMemcpyAsync(pg.ptr+i*t*o,g.ptr+i*t*o,t*o*sizeof(BF),cudaMemcpyDeviceToDevice,0));
                        CUDA(cudaMemcpyAsync(px.ptr+i*t*h,x.ptr+i*t*h,t*h*sizeof(BF),cudaMemcpyDeviceToDevice,0));
                    }
                    weight_grad(handle,pg.ptr,px.ptr,slots.ptr,total,h,o,0.f);
                } else if (m==5) weight_grad(handle,g.ptr,x.ptr,slots.ptr,total,h,o,0.f);
                else staged<false>(handle,m,t,h,o,g.ptr,x.ptr,slots.ptr,nullptr);
            };
            fprintf(out,"%s{\"round\":%d,\"mode\":\"%s\",",entry++?",":"",r,strategies[m]);
            if (r==1) {
                slots.poison();pg.poison();px.poison();launch();CUDA(cudaGetLastError());
                CUDA(cudaMemcpy(got.data(),slots.ptr,count*sizeof(float),cudaMemcpyDeviceToHost));
                double diff2=0,linf=0,base2=0;
                int changes=0;
                for (int i=0;i<count;++i) {
                    double d=double(got[i])-ref[i],b=double(got[i])-baseline[i];
                    if (!std::isfinite(d) || !std::isfinite(b)) exit(5);
                    changes+=memcmp(&got[i],&baseline[i],sizeof(float))!=0;
                    diff2+=d*d;base2+=b*b;
                    linf=std::max(linf,std::abs(d));
                }
                fprintf(out,"\"checked\":%d,\"changed\":%d,\"base2\":%.17g,\"diff2\":%.17g,\"linf\":%.17g,\"values\":[",
                        count,changes,base2,diff2,linf);
                int p=0;
                for (int idx:ids) fprintf(out,"%s%.9g",p++?",":"",got[idx]);
                fprintf(out,"],");
            }
            auto times=measure(2,launch);
            fprintf(out,"\"batch\":2,\"us\":[");
            for (int i=0;i<7;++i) fprintf(out,"%s%.9g",i?",":"",times[i]);
            fprintf(out,"]}");
        }
    }
    fprintf(out,"]}\n");fflush(out);
}


void bench(FILE *out,cublasHandle_t handle,int seed,Shape s,std::mt19937 &gen) {
    bool first=gen()%2;
    trial(out,handle,seed,s,gen,first);
    trial(out,handle,seed,s,gen,!first);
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
        for (int t:{128,256,1024}) for (int o:{4096,8192}) shapes.push_back({t,4096,o});
        std::shuffle(shapes.begin(),shapes.end(),gen);
        for (auto s:shapes) bench(f,handle,seed,s,gen);
    }
    BLAS(cublasDestroy(handle));
    return fclose(f)!=0;
}
