#include "dw.cuh"
#include <memory>
#include <string>

// A digit is the number of consecutive microbatches consumed by one GEMM.
using Plans=std::array<const char *,8>;

void bench(FILE *out,cublasHandle_t handle,int seed,Shape shape,std::mt19937 &gen) {
    const int t=shape.t,h=shape.h,o=shape.o,total=micro*t;
    for (int d:{t,h,o}) if (d<64 || d%64 || d>8192) exit(3);
    std::vector<BF> hg(total*o),hx(total*h);
    for (auto &v:hg) v=__float2bfloat16((int(gen()%17)-8)/8.f);
    for (auto &v:hx) v=__float2bfloat16((int(gen()%17)-8)/8.f);
    Buffer<BF> g(total*o),x(total*h);
    g.upload(hg);x.upload(hx);
    Buffer<float> grad(o*h);
    std::array<std::unique_ptr<Buffer<BF>>,micro> gs,xs;
    for (int i=0;i<micro;++i) {
        gs[i]=std::make_unique<Buffer<BF>>(t*o);
        xs[i]=std::make_unique<Buffer<BF>>(t*h);
        CUDA(cudaMemcpy(gs[i]->ptr,g.ptr+i*t*o,gs[i]->bytes,cudaMemcpyDeviceToDevice));
        CUDA(cudaMemcpy(xs[i]->ptr,x.ptr+i*t*h,xs[i]->bytes,cudaMemcpyDeviceToDevice));
    }
    Buffer<BF> pg(total*o),px(total*h);
    std::vector<float> ref(o*h), got(o*h);
    {
        Buffer<BF> gt(total*o);
        gt.poison();grad.poison();
        pack(g.ptr,gt.ptr,total,o);
        CUDA(cudaGetLastError());
        reg4<<<dim3(h/64,o/64),dim3(16,16)>>>(gt.ptr,x.ptr,grad.ptr,h,total);
        CUDA(cudaGetLastError()); grad.download(ref);
    }
    for (int i=0;i<257;++i) {
        int idx=i==0 ? 0 : (i==1 ? o*h-1 : int(gen()%(o*h)));
        float value=0;
        for (int q=0;q<total;++q)
            value+=__bfloat162float(hg[q*o+idx/h])*__bfloat162float(hx[q*h+idx%h]);
        if (value!=ref[idx]) {fprintf(stderr,"reference mismatch\n");exit(4);}
    }

    cudaEvent_t mark[5];
    for (auto &e:mark) CUDA(cudaEventCreate(&e));
    Plans plans={"1111","112","121","211","13","31","22","4"};
    for (int r=1;r<=5;++r) {
        std::shuffle(plans.begin(),plans.end(),gen);
        for (const char *plan:plans) {
            const int n=std::char_traits<char>::length(plan);
            auto launch=[&](bool record) {
                int b=0;
                if (record) CUDA(cudaEventRecord(mark[0]));
                for (int i=0;i<n;++i) {
                    int group=plan[i]-'0';
                    if (group<1 || b+group>micro) exit(3);
                    if (group==1) {
                        weight_grad(handle,gs[b]->ptr,xs[b]->ptr,grad.ptr,t,h,o,b?1.f:0.f);
                    } else {
                        for (int j=0;j<group;++j) {
                            CUDA(cudaMemcpyAsync(pg.ptr+j*t*o,gs[b+j]->ptr,gs[b+j]->bytes,cudaMemcpyDeviceToDevice,0));
                            CUDA(cudaMemcpyAsync(px.ptr+j*t*h,xs[b+j]->ptr,xs[b+j]->bytes,cudaMemcpyDeviceToDevice,0));
                        }
                        weight_grad(handle,pg.ptr,px.ptr,grad.ptr,t*group,h,o,b?1.f:0.f);
                    }
                    b+=group;
                    if (record) CUDA(cudaEventRecord(mark[i+1]));
                }
                if (b!=micro) exit(3);
            };
            grad.poison(); pg.poison(); px.poison(); launch(false);
            CUDA(cudaGetLastError()); grad.download(got);
            if (ref!=got) {fprintf(stderr,"%s group mismatch\n",plan);exit(5);}
            auto total_us=measure(1,[&](){launch(false);});
            fprintf(out,"{\"seed\":%d,\"t\":%d,\"h\":%d,\"o\":%d,\"plan\":\"%s\","
                        "\"round\":%d,\"batch\":1,\"checked\":%d,\"cpu\":257,\"us\":[",
                    seed,t,h,o,plan,r,h*o);
            for (int j=0;j<7;++j) fprintf(out,"%s%.9g",j?",":"",total_us[j]);
            fprintf(out,"],\"stages_us\":[");
            for (int j=0;j<7;++j) {
                launch(true);
                CUDA(cudaEventSynchronize(mark[n]));
                fprintf(out,"%s[",j?",":"");
                for (int i=0;i<n;++i) {
                    float ms;
                    CUDA(cudaEventElapsedTime(&ms,mark[i],mark[i+1]));
                    fprintf(out,"%s%.9g",i?",":"",ms*1000.);
                }
                fprintf(out,"]");
            }
            fprintf(out,"]}\n");fflush(out);
        }
    }
    for (auto e:mark) CUDA(cudaEventDestroy(e));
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
