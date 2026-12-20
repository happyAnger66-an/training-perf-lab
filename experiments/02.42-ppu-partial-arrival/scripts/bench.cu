#include "../../02.39-ppu-dw-partials/scripts/partials.cuh"
#include <memory>
#include <string>

enum Policy { SERIAL_BETA, BETA_ARRIVAL, SERIAL_FOUR, PACK_ALL, COPY_EARLY, ARRIVAL_FOUR };
const char *policies[]={"serial1","p1","serial4","pack","early","p4"};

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

void bench(FILE *out,cublasHandle_t ref_handle,int seed,Shape s,int l,std::mt19937 &gen) {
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
    if (max_g*total>16777216) exit(3);
    for (int j=0;j<257;++j) {
        int idx=j==0?0:(j==1?total*o-1:int(gen()%(total*o)));
        float expected=0;
        for (int k=0;k<l;++k)
            expected+=__bfloat162float(hu[(idx/o)*l+k])*__bfloat162float(hq[k*o+idx%o]);
        if (__bfloat162float(__float2bfloat16(expected))!=__bfloat162float(hg[idx])) {
            fprintf(stderr,"producer reference mismatch\n");exit(4);
        }
    }
    Buffer<float> grad(o*h),slots(4*o*h);
    std::array<std::unique_ptr<Buffer<BF>>,micro> gs,xs;
    for (int i=0;i<micro;++i) {
        gs[i]=std::make_unique<Buffer<BF>>(t*o);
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

    Stream producer, consumer;
    cudaEvent_t begin,end,ready[micro];
    CUDA(cudaEventCreate(&begin)); CUDA(cudaEventCreate(&end));
    for (auto &event:ready) CUDA(cudaEventCreate(&event));
    auto launch=[&](Policy policy) {
        producer.record(begin);
        for (int i=0;i<micro;++i) {
            produce(producer.handle,i,gs[i]->ptr);
            producer.record(ready[i]);
        }
        auto copy=[&](int src,int slot) {
            CUDA(cudaMemcpyAsync(pg.ptr+slot*t*o,gs[src]->ptr,gs[src]->bytes,
                                 cudaMemcpyDeviceToDevice,consumer.stream));
            CUDA(cudaMemcpyAsync(px.ptr+slot*t*h,xs[src]->ptr,xs[src]->bytes,
                                 cudaMemcpyDeviceToDevice,consumer.stream));
        };
        bool four=policy==SERIAL_FOUR || policy==ARRIVAL_FOUR;
        bool serial=policy==SERIAL_BETA || policy==SERIAL_FOUR;
        if (serial) consumer.wait(ready[3]);
        int group=((policy==PACK_ALL||policy==COPY_EARLY)?4:1);
        for (int b=0;b<micro;b+=group) {
            if (!serial && policy!=COPY_EARLY) consumer.wait(ready[b+group-1]);
            if (group>1) {
                for (int j=0;j<group;++j) {
                    if (policy==COPY_EARLY) consumer.wait(ready[b+j]);
                    copy(b+j,j);
                }
            }
            weight_grad(consumer.handle,group==1?gs[b]->ptr:pg.ptr,group==1?xs[b]->ptr:px.ptr,
                        slots.ptr+(four?b*o*h:0),t*group,h,o,b && !four?1.f:0.f);
        }
        if (four) {
            finalize<4,false><<<o*h/1024,256,0,consumer.stream>>>(
                reinterpret_cast<float4*>(slots.ptr),nullptr,o*h/4);
            CUDA(cudaGetLastError());
        }
        consumer.record(end);
        CUDA(cudaEventSynchronize(end));
    };
    std::array<Policy,6> order={SERIAL_BETA,BETA_ARRIVAL,SERIAL_FOUR,PACK_ALL,COPY_EARLY,ARRIVAL_FOUR};
    for (int r=1;r<=5;++r) {
        std::shuffle(order.begin(),order.end(),gen);
        for (auto policy:order) {
            for (auto &buf:gs) buf->poison();
            slots.poison();pg.poison();px.poison();
            CUDA(cudaDeviceSynchronize());
            launch(policy);
            CUDA(cudaMemcpy(got.data(),slots.ptr,h*o*sizeof(float),cudaMemcpyDeviceToHost));
            if (ref!=got) {fprintf(stderr,"%s gradient mismatch\n",policies[policy]);exit(5);}
            for (int i=0;i<4;++i) launch(policy);
            fprintf(out,"{\"seed\":%d,\"t\":%d,\"h\":%d,\"o\":%d,\"l\":%d,\"mode\":\"%s\","
                        "\"round\":%d,\"checked\":%d,\"cpu_g\":257,\"cpu_dw\":257,\"max_g\":%d,\"us\":[",
                    seed,t,h,o,l,policies[policy],r,h*o,max_g);
            for (int j=0;j<7;++j) {
                launch(policy);
                fprintf(out,"%s[",j?",":"");
                for (auto event:ready) fprintf(out,"%.9g,",elapsed(begin,event));
                fprintf(out,"%.9g]",elapsed(begin,end));
            }
            fprintf(out,"]}\n");fflush(out);
        }
    }
    CUDA(cudaEventDestroy(begin)); CUDA(cudaEventDestroy(end));
    for (auto event:ready) CUDA(cudaEventDestroy(event));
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
        std::vector<std::pair<Shape,int>> shapes;
        for (int t:{128,256,1024}) for (int l:{2048,8192}) shapes.push_back({{t,4096,8192},l});
        std::shuffle(shapes.begin(),shapes.end(),gen);
        for (auto s:shapes) bench(f,handle,seed,s.first,s.second,gen);
    }
    BLAS(cublasDestroy(handle));
    return fclose(f)!=0;
}
