#pragma once
#include "dw.cuh"
#include <memory>
#include <string>


// One handle per non-blocking stream. Producer and consumer share no workspace.
struct Stream {
    cudaStream_t stream;
    cublasHandle_t handle;
    Stream() {
        CUDA(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
        BLAS(cublasCreate(&handle));
        BLAS(cublasSetStream(handle,stream));
    }
    ~Stream() { BLAS(cublasDestroy(handle)); CUDA(cudaStreamDestroy(stream)); }
    void wait(cudaEvent_t event) { CUDA(cudaStreamWaitEvent(stream,event,0)); }
    void record(cudaEvent_t event) { CUDA(cudaEventRecord(event,stream)); }
};

double elapsed(cudaEvent_t begin,cudaEvent_t end) {
    float ms;
    CUDA(cudaEventElapsedTime(&ms,begin,end));
    return ms*1000.;
}

template<class Schedule>
void backward(FILE *out,Schedule schedule,cublasHandle_t ref_handle,int seed,Shape s,int l,std::mt19937 &gen) {
    int t=s.t,h=s.h,o=s.o,total=micro*t;
    std::vector<BF> hu(total*l),hq(l*o),hx(total*h),hg(total*o);
    // Integer products let us compare all dW elements exactly after rounding G to BF16.
    for (auto &v:hu) v=__float2bfloat16((gen()%2)?1.f:-1.f);
    for (auto &v:hq) v=__float2bfloat16((gen()%2)?1.f:-1.f);
    for (auto &v:hx) v=__float2bfloat16((gen()%2)?1.f:-1.f);
    Buffer<BF> u(total*l),q(l*o),x(total*h),g(total*o);
    u.upload(hu); q.upload(hq); x.upload(hx);
    auto produce=[&](cublasHandle_t handle,int i,BF *dest) {
        const float one=1,zero=0;
        // G[T,O] = U[T,L] Q[L,O], one independent upstream GEMM per microbatch.
        BLAS(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_N,o,t,l,&one,q.ptr,CUDA_R_16BF,o,
             u.ptr+i*t*l,CUDA_R_16BF,l,&zero,dest,CUDA_R_16BF,o,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
    };
    g.poison();
    for (int i=0;i<micro;++i) produce(ref_handle,i,g.ptr+i*t*o);
    g.download(hg);
    int max_g=0;
    for (BF v:hg) {
        float z=__bfloat162float(v);
        if (!(z>=-l && z<=l) || int(z)!=z) exit(3);
        max_g=std::max(max_g,std::abs(int(z)));
    }
    if (max_g*std::max(total,o)>16777216) exit(3);
    for (int j=0;j<257;++j) {
        int idx=j==0?0:(j==1?total*o-1:int(gen()%(total*o)));
        float expected=0;
        for (int k=0;k<l;++k)
            expected+=__bfloat162float(hu[(idx/o)*l+k])*__bfloat162float(hq[k*o+idx%o]);
        if (__bfloat162float(__float2bfloat16(expected))!=__bfloat162float(hg[idx])) {
            fprintf(stderr,"producer reference mismatch\n");exit(4);
        }
    }
    Buffer<float> grad(o*h);
    std::array<std::unique_ptr<Buffer<BF>>,micro> xs;
    for (int i=0;i<micro;++i) {
        xs[i]=std::make_unique<Buffer<BF>>(t*h);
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

    std::vector<BF> hw(o*h);
    for (auto &v:hw) v=__float2bfloat16((gen()%2)?1.f:-1.f);
    Buffer<BF> w(o*h);
    w.upload(hw);
    Buffer<float> dx(total*h);
    std::vector<float> dx_ref(total*h), dx_got(total*h);
    dx.poison();
    reg4<<<dim3(h/64,total/64),dim3(16,16)>>>(g.ptr,w.ptr,dx.ptr,h,o);
    CUDA(cudaGetLastError());
    dx.download(dx_ref);
    for (int j=0;j<257;++j) {
        int idx=j==0?0:(j==1?total*h-1:int(gen()%(total*h)));
        float expected=0;
        for (int k=0;k<o;++k)
            expected+=__bfloat162float(hg[(idx/h)*o+k])*__bfloat162float(hw[k*h+idx%h]);
        if (expected!=dx_ref[idx]) {fprintf(stderr,"input gradient reference mismatch\n");exit(4);}
    }

    Stream producer,consumer;
    cudaEvent_t begin,ready[micro],first_x,all_x,done_w;
    for (auto event:{&begin,&first_x,&all_x,&done_w}) CUDA(cudaEventCreate(event));
    for (auto &event:ready) CUDA(cudaEventCreate(&event));
    auto launch=[&](const auto &policy,bool scattered) {
        auto upstream=[&](Stream &stream,int i) {
            produce(stream.handle,i,pg.ptr+i*t*o);
            stream.record(ready[i]);
        };
        auto copy_x=[&](Stream &stream) {
            for (int i=0;i<micro;++i)
                CUDA(cudaMemcpyAsync(px.ptr+i*t*h,xs[i]->ptr,xs[i]->bytes,
                                     cudaMemcpyDeviceToDevice,stream.stream));
        };
        auto input_grad=[&](Stream &stream,int pos,int count) {
            gemm(stream.handle,problem({count*t,h,o},DX),pg.ptr+pos*t*o,w.ptr,
                 dx.ptr+pos*t*h,false);
            if (!pos) stream.record(first_x);
            if (pos+count==micro) stream.record(all_x);
        };
        auto update=[&](Stream &stream,int pos,int count) {
            const BF *src=scattered ? (count==1?xs[pos]->ptr:px.ptr+pos*t*h) : x.ptr+pos*t*h;
            weight_grad(stream.handle,pg.ptr+pos*t*o,src,grad.ptr,count*t,h,o,pos?1.f:0.f);
            if (pos+count==micro) stream.record(done_w);
        };
        producer.record(begin);
        schedule(policy,scattered,producer,consumer,begin,ready,upstream,copy_x,input_grad,update);
        CUDA(cudaEventSynchronize(all_x));
        CUDA(cudaEventSynchronize(done_w));
    };
    auto order=schedule.order();
    for (int r=1;r<=5;++r) {
        std::shuffle(order.begin(),order.end(),gen);
        for (auto item:order) {
            auto policy=item.first;
            bool scattered=item.second;
            const char *name=schedule.name(policy);
            grad.poison();dx.poison();pg.poison();px.poison();
            CUDA(cudaDeviceSynchronize());
            launch(policy,scattered);
            grad.download(got);dx.download(dx_got);
            if (ref!=got || dx_ref!=dx_got) {fprintf(stderr,"%s dual gradient mismatch\n",name);exit(5);}
            for (int i=0;i<4;++i) launch(policy,scattered);
            fprintf(out,"{\"seed\":%d,\"t\":%d,\"h\":%d,\"o\":%d,\"l\":%d,\"mode\":\"%s\","
                        "\"layout\":\"%s\",\"round\":%d,\"checked_dw\":%d,\"checked_dx\":%d,"
                        "\"cpu_g\":257,\"cpu_dx\":257,\"cpu_dw\":257,\"max_g\":%d,\"us\":[",
                    seed,t,h,o,l,name,scattered?"split":"saved",r,h*o,total*h,max_g);
            for (int j=0;j<7;++j) {
                launch(policy,scattered);
                fprintf(out,"%s[",j?",":"");
                for (auto event:ready) fprintf(out,"%.9g,",elapsed(begin,event));
                fprintf(out,"%.9g,%.9g,%.9g]",elapsed(begin,first_x),
                        elapsed(begin,all_x),elapsed(begin,done_w));
            }
            fprintf(out,"]}\n");fflush(out);
        }
    }
    for (auto event:{begin,first_x,all_x,done_w}) CUDA(cudaEventDestroy(event));
    for (auto event:ready) CUDA(cudaEventDestroy(event));
}

template<class Schedule>
int run_backward(Schedule schedule,int argc,char **argv) {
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
        std::vector<std::pair<Shape,int>> shapes;
        for (int t:{128,256,1024}) for (int l:{2048,8192}) shapes.push_back({{t,4096,8192},l});
        std::shuffle(shapes.begin(),shapes.end(),gen);
        for (auto s:shapes) backward(f,schedule,handle,seed,s.first,s.second,gen);
    }
    BLAS(cublasDestroy(handle));
    return fclose(f)!=0;
}
