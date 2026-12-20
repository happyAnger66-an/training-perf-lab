#pragma once
#include "dw.cuh"
#include <cmath>
#include <set>

enum Mode { BETA32, JOIN32, BETA16, FINAL16, JOIN16, PAIR16, REORDER16 };
const char *labels[]={"beta32","join32","beta16","final16","join16","pair16","reorder16"};
constexpr int samples=513;

__global__ void round_output(const float *src,BF *dst,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) dst[i]=__float2bfloat16(src[i]);
}

void grad_bf(cublasHandle_t handle,const BF *g,const BF *x,BF *c,int k,int h,int o,float beta) {
    const float one=1;
    BLAS(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_T,h,o,k,&one,
        x,CUDA_R_16BF,h,g,CUDA_R_16BF,o,&beta,c,CUDA_R_16BF,h,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}

template<class Setup>
void benchmark(FILE *out,cublasHandle_t handle,int seed,Shape s,std::mt19937 &gen,Setup setup) {
    const int t=s.t,h=s.h,o=s.o,total=4*t,count=h*o;
    std::vector<BF> hg(total*o),hx(total*h);
    std::uniform_real_distribution<float> dist(-1.f,1.f);
    for (auto &v:hg) v=__float2bfloat16(dist(gen));
    for (auto &v:hx) v=__float2bfloat16(dist(gen));
    setup.inputs(s,hg,hx);
    Buffer<BF> g(total*o),x(total*h),gt(total*o),lo(count);
    g.upload(hg);x.upload(hx);
    Buffer<float> hi(count);
    std::vector<float> ref(count),got(count);
    std::vector<BF> rounded(count);
    pack(g.ptr,gt.ptr,total,o);
    hi.poison();
    reg4<<<dim3(h/64,o/64),dim3(16,16)>>>(gt.ptr,x.ptr,hi.ptr,h,total);
    CUDA(cudaGetLastError());hi.download(ref);
    double ref2=0;
    for (float v:ref) { if (!std::isfinite(v)) exit(4); ref2+=double(v)*v; }
    if (!(ref2>0)) exit(4);
    std::set<int> ids={0,count-1};
    while (ids.size()<samples) ids.insert(int(gen()%count));
    fprintf(out,"{\"seed\":%d,\"t\":%d,\"h\":%d,\"o\":%d,\"ref2\":%.17g,\"dots\":[",seed,t,h,o,ref2);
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
    auto modes=setup.modes();
    int trial=0;
    for (int r=1;r<=5;++r) {
        std::shuffle(modes.begin(),modes.end(),gen);
        for (auto m:modes) {
            auto launch=[&]() {
                if (m==JOIN32) weight_grad(handle,g.ptr,x.ptr,hi.ptr,total,h,o,0.f);
                else if (m==JOIN16) grad_bf(handle,g.ptr,x.ptr,lo.ptr,total,h,o,0.f);
                else {
                    const int order[]={0,2,1,3};
                    int group=m==PAIR16?2:1;
                    for (int i=0;i<4;i+=group) {
                        int j=m==REORDER16?order[i]:i;
                        const BF *a=g.ptr+j*t*o,*b=x.ptr+j*t*h;
                        if (m==BETA32 || m==FINAL16)
                            weight_grad(handle,a,b,hi.ptr,t,h,o,i?1.f:0.f);
                        else grad_bf(handle,a,b,lo.ptr,group*t,h,o,i?1.f:0.f);
                    }
                    if (m==FINAL16)
                        round_output<<<(count+255)/256,256>>>(hi.ptr,lo.ptr,count);
                }
            };
            // Validate each shape and strategy once per input, outside timed windows.
            fprintf(out,"%s{\"round\":%d,\"mode\":\"%s\",",trial++?",":"",r,labels[m]);
            if (r==1) {
                hi.poison();lo.poison();launch();CUDA(cudaGetLastError());
                if (m==BETA32 || m==JOIN32) hi.download(got);
                else {
                    lo.download(rounded);
                    for (int i=0;i<count;++i) got[i]=__bfloat162float(rounded[i]);
                }
                double diff2=0,linf=0;
                for (int i=0;i<count;++i) {
                    double d=double(got[i])-ref[i];
                    if (!std::isfinite(d)) {fprintf(stderr,"invalid %s\n",labels[m]);exit(5);}
                    diff2+=d*d;
                    linf=std::max(linf,std::abs(d));
                }
                fprintf(out,"\"checked\":%d,\"diff2\":%.17g,\"linf\":%.17g,\"values\":[",count,diff2,linf);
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

template<class Setup>
int run(Setup setup,int argc,char **argv) {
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
        for (auto s:shapes) benchmark(f,handle,seed,s,gen,setup);
    }
    BLAS(cublasDestroy(handle));
    return fclose(f)!=0;
}
