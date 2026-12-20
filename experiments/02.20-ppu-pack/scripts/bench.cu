#include "dw.cuh"
#include <memory>

enum Method { SERIAL, READY, PACK2, PACK4 };
const char *method_names[]={"beta","joined","pack2","pack4"};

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
    std::array<Method,4> methods={SERIAL,READY,PACK2,PACK4};
    for (int r=1;r<=5;++r) {
        std::shuffle(methods.begin(),methods.end(),gen);
        for (Method v:methods) {
            auto launch=[&]() {
                if (v==READY) {
                    weight_grad(handle,g.ptr,x.ptr,grad.ptr,total,h,o,0);
                    return;
                }
                int group=v==PACK4 ? 4 : (v==PACK2 ? 2 : 1);
                for (int b=0;b<micro;b+=group) {
                    if (group==1) {
                        weight_grad(handle,gs[b]->ptr,xs[b]->ptr,grad.ptr,t,h,o,b?1.f:0.f);
                        continue;
                    }
                    for (int j=0;j<group;++j) {
                        CUDA(cudaMemcpyAsync(pg.ptr+j*t*o,gs[b+j]->ptr,gs[b+j]->bytes,cudaMemcpyDeviceToDevice,0));
                        CUDA(cudaMemcpyAsync(px.ptr+j*t*h,xs[b+j]->ptr,xs[b+j]->bytes,cudaMemcpyDeviceToDevice,0));
                    }
                    weight_grad(handle,pg.ptr,px.ptr,grad.ptr,t*group,h,o,b?1.f:0.f);
                }
            };
            grad.poison(); pg.poison(); px.poison(); launch(); CUDA(cudaGetLastError());
            grad.download(got);
            if (ref!=got) {
                auto idx=std::mismatch(ref.begin(),ref.end(),got.begin()).first-ref.begin();
                fprintf(stderr,"%s %dx%dx%d mismatch %zu: %g vs %g\n",method_names[v],t,h,o,size_t(idx),ref[idx],got[idx]);
                exit(5);
            }
            auto times=measure(2,launch);
            fprintf(out,"{\"seed\":%d,\"t\":%d,\"h\":%d,\"o\":%d,\"mode\":\"%s\","
                        "\"round\":%d,\"batch\":2,\"micro\":4,\"checked\":%d,\"cpu\":257,\"us\":[",
                    seed,t,h,o,method_names[v],r,h*o);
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
        for (int t:{128,256,1024}) for (int o:{4096,8192}) shapes.push_back({t,4096,o});
        std::shuffle(shapes.begin(),shapes.end(),gen);
        for (auto s:shapes) bench(f,handle,seed,s,gen);
    }
    BLAS(cublasDestroy(handle));
    return fclose(f)!=0;
}
