__global__ void relu_grad(const BF *saved,const float *dx,float *dz,int n) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i<n) dz[i]=__bfloat162float(saved[i])>0 ? dx[i] : 0.f;
}

using Capture=int(*)(int,void(*)(void*,double*),void*);
extern "C" int trace_case(int seed,int t0,int l,Capture capture) {
    cublasHandle_t ref_handle;
    BLAS(cublasCreate(&ref_handle));
    int version=0;
    BLAS(cublasGetVersion(ref_handle,&version));
    Shape s={t0,4096,8192};
    std::mt19937 gen(seed);
    // INSERT_FIXTURE
    Buffer<float> dz(total*h);
    std::vector<float> dz_got(total*h);
    Stream producer,consumer,downstream;
    cudaEvent_t begin,g1,g4,first,used,finished;
    for (auto e:{&begin,&g1,&g4,&first,&used,&finished}) CUDA(cudaEventCreate(e));
    enum { SAME, WAIT, LATE, FENCE };
    std::array<int,4> policies={SAME,WAIT,LATE,FENCE};
    std::shuffle(policies.begin(),policies.end(),gen);
    for (int policy:policies) {
        const bool other=policy!=SAME;
        auto invoke=[&](double *times) {
            auto first_relu=[&]() {
                Stream &next=other?downstream:producer;
                if (other) next.wait(first);
                relu_grad<<<(t*h+255)/256,256,0,next.stream>>>(xs[0]->ptr,dx.ptr,dz.ptr,t*h);
                next.record(used);
            };
            producer.record(begin);
            produce(producer.handle,0,pg.ptr);
            producer.record(g1);
            gemm(producer.handle,problem({t,h,o},DX),pg.ptr,w.ptr,dx.ptr,false);
            producer.record(first);
            // SAME and FENCE enforce device order; WAIT and LATE only alter host submission.
            if (policy!=LATE) first_relu();
            if (policy==FENCE) producer.wait(used);
            produce(producer.handle,1,pg.ptr+t*o);
            if (policy==LATE) first_relu();
            for (int i=2;i<micro;++i) produce(producer.handle,i,pg.ptr+i*t*o);
            producer.record(g4);
            consumer.wait(begin);
            for (int i=0;i<micro;++i)
                CUDA(cudaMemcpyAsync(px.ptr+i*t*h,xs[i]->ptr,xs[i]->bytes,cudaMemcpyDeviceToDevice,consumer.stream));
            consumer.wait(g4);
            gemm(consumer.handle,problem({3*t,h,o},DX),pg.ptr+t*o,w.ptr,dx.ptr+t*h,false);
            relu_grad<<<(3*t*h+255)/256,256,0,consumer.stream>>>(px.ptr+t*h,dx.ptr+t*h,dz.ptr+t*h,3*t*h);
            weight_grad(consumer.handle,pg.ptr,px.ptr,grad.ptr,total,h,o,0.f);
            consumer.record(finished);
            CUDA(cudaEventSynchronize(used)); CUDA(cudaEventSynchronize(finished));
            CUDA(cudaGetLastError());
            times[0]=elapsed(begin,g1);
            times[1]=elapsed(begin,g4);
            times[2]=elapsed(begin,first);
            times[3]=elapsed(begin,used);
            times[4]=elapsed(begin,finished);
        };
        double warm[5]; for (int i=0;i<4;++i) invoke(warm);
        grad.poison();dx.poison();dz.poison();pg.poison();px.poison();
        CUDA(cudaDeviceSynchronize());
        auto call=[](void *ctx,double *v){(*static_cast<decltype(invoke)*>(ctx))(v);};
        if (capture(policy,call,&invoke)!=0) return -1;
        grad.download(got);dx.download(dx_got);dz.download(dz_got);
        if (ref!=got || dx_ref!=dx_got) return -2;
        for (int i=0;i<total*h;++i)
            if (dz_got[i]!=(__bfloat162float(hx[i])>0?dx_ref[i]:0.f)) return -3;
    }
    for (auto e:{begin,g1,g4,first,used,finished}) CUDA(cudaEventDestroy(e));
    BLAS(cublasDestroy(ref_handle));
    return version;
}
