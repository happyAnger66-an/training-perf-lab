#include "linear.cuh"

void verify_pack(const std::vector<BF> &src,const Buffer<BF> &buf,int rows,int cols) {
    std::vector<BF> dst(rows*cols);
    buf.download(dst);
    for (int i=0;i<rows;++i) for (int j=0;j<cols;++j)
        if (__bfloat162float(src[i*cols+j])!=__bfloat162float(dst[j*rows+i])) {
            fprintf(stderr,"bad transpose at %d %d\n",i,j); exit(4);
        }
}

void bench(FILE *f,cublasHandle_t handle,int seed,Shape s,Op op,std::mt19937 &rng) {
    const Problem p=problem(s,op);
    int m=p.m,n=p.n,k=p.k;
    for (int d: {m,n,k}) if (d<64 || d%64 || d>8192) exit(3);
    std::vector<BF> ha(m*k),hb(k*n);
    std::vector<float> ref(m*n),got(m*n);
    for (auto &x:ha) x=__float2bfloat16((int(rng()%17)-8)/8.f);
    for (auto &x:hb) x=__float2bfloat16((int(rng()%17)-8)/8.f);
    Buffer<BF> a(m*k),b(k*n),tmp(p.pack_elems());
    Buffer<float> c(m*n);
    a.upload(ha); b.upload(hb);
    auto transpose=[&](){ pack(p.ta?a.ptr:b.ptr,tmp.ptr,p.pack_rows(),p.pack_cols()); };
    auto verify=[&](){verify_pack(p.ta?ha:hb,tmp,p.pack_rows(),p.pack_cols());};
    if (p.pack_elems()) {
        tmp.poison(); transpose(); CUDA(cudaGetLastError()); verify();
    }
    const BF *ap=p.ta?tmp.ptr:a.ptr, *bp=p.tb?tmp.ptr:b.ptr;
    c.poison();
    reg4<<<dim3(n/64,m/64),dim3(16,16)>>>(ap,bp,c.ptr,n,k);
    CUDA(cudaGetLastError());
    c.download(ref);
    for (int i=0;i<257;++i) {
        int idx=i==0?0:(i==1?m*n-1:int(rng()%(m*n)));
        int row=idx/n,col=idx%n;
        float value=0;
        for (int q=0;q<k;++q)
            value+=__bfloat162float(ha[p.ta?q*m+row:row*k+q])*
                   __bfloat162float(hb[p.tb?col*k+q:q*n+col]);
        if (ref[idx]!=value) {fprintf(stderr,"reference mismatch\n");exit(5);}
    }
    std::vector<Path> modes{DIRECT};
    if (p.pack_elems()) modes.insert(modes.end(),{PACKED,ONLINE,TRANSPOSE});
    const int batch=int(std::clamp(2LL*4096*4096*4096/(1LL*m*n*k),2LL,16LL));
    for (int r=1;r<=5;++r) {
        std::shuffle(modes.begin(),modes.end(),rng);
        for (Path mode:modes) {
            auto launch=[&]() {
                if (mode==TRANSPOSE || mode==ONLINE) transpose();
                if (mode==DIRECT) gemm(handle,p,a.ptr,b.ptr,c.ptr,false);
                else if (mode!=TRANSPOSE) gemm(handle,p,ap,bp,c.ptr,true);
            };
            if (mode==TRANSPOSE || mode==ONLINE) tmp.poison();
            if (mode!=TRANSPOSE) c.poison();
            launch(); CUDA(cudaGetLastError());
            if (mode==TRANSPOSE) verify();
            else {
                c.download(got);
                if (got!=ref) {
                    auto i=std::mismatch(got.begin(),got.end(),ref.begin()).first-got.begin();
                    fprintf(stderr,"m=%d n=%d k=%d %s/%s mismatch at %zu: %g vs %g\n",
                            m,n,k,ops[op],paths[mode],size_t(i),got[i],ref[i]); exit(6);
                }
            }
            auto us=measure(batch, launch);
            fprintf(f,"{\"seed\":%d,\"t\":%d,\"h\":%d,\"o\":%d,\"op\":\"%s\",\"mode\":\"%s\","
                      "\"round\":%d,\"batch\":%d,\"checked\":%d,\"cpu\":257,\"us\":[",
                    seed,s.t,s.h,s.o,ops[op],paths[mode],r,batch,
                    mode==TRANSPOSE?p.pack_elems():m*n);
            for (int w=0;w<7;++w) fprintf(f,"%s%.9g",w?",":"",us[w]);
            fprintf(f,"]}\n"); fflush(f);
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
        std::mt19937 rng(seed);
        std::vector<Shape> shapes={{512,2048,4096}};
        for (int t: {128,1024,4096}) for (int o: {4096,8192}) shapes.push_back({t,4096,o});
        std::shuffle(shapes.begin(),shapes.end(),rng);
        for (auto shape:shapes) {
            std::array<Op,3> order={FWD,DX,DW};
            std::shuffle(order.begin(),order.end(),rng);
            for (Op op:order) bench(f,handle,seed,shape,op,rng);
        }
    }
    BLAS(cublasDestroy(handle));
    return fclose(f)!=0;
}
