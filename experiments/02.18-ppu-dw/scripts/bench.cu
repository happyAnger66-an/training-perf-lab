#include "linear.cuh"

constexpr int micro=4;
enum Strategy { SEPARATE, BETA, JOINED };
const char *names[]={"separate","beta","joined"};

__global__ void sum4(float4 *out,const float4 *tmp,int vectors) {
    const int idx=blockIdx.x*blockDim.x+threadIdx.x;
    if (idx<vectors) {
        float4 a=out[idx],b=tmp[idx];
        out[idx]=make_float4(a.x+b.x,a.y+b.y,a.z+b.z,a.w+b.w);
    }
}

void weight_grad(cublasHandle_t handle,const BF *g,const BF *x,float *c,
                 int t,int h,int o,float beta) {
    // dW[O,H] = G^T X + beta*dW. The library sees dW^T = X^T G.
    const float one=1;
    BLAS(cublasGemmEx(handle,CUBLAS_OP_N,CUBLAS_OP_T,h,o,t,&one,
         x,CUDA_R_16BF,h,g,CUDA_R_16BF,o,&beta,c,CUDA_R_32F,h,CUBLAS_COMPUTE_32F,CUBLAS_GEMM_DEFAULT));
}

void bench(FILE *out,cublasHandle_t handle,int seed,Shape shape,std::mt19937 &gen) {
    const int t=shape.t,h=shape.h,o=shape.o,total=micro*t;
    for (int d:{t,h,o}) if (d<64 || d%64 || d>8192) exit(3);
    std::vector<BF> hg(total*o),hx(total*h);
    for (auto &v:hg) v=__float2bfloat16((int(gen()%17)-8)/8.f);
    for (auto &v:hx) v=__float2bfloat16((int(gen()%17)-8)/8.f);
    Buffer<BF> g(total*o),x(total*h);
    g.upload(hg);x.upload(hx);
    Buffer<float> grad(o*h),tmp(o*h);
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
    std::array<Strategy,3> methods={SEPARATE,BETA,JOINED};
    for (int r=1;r<=5;++r) {
        std::shuffle(methods.begin(),methods.end(),gen);
        for (Strategy v:methods) {
            auto launch=[&]() {
                if (v==JOINED) {
                    weight_grad(handle,g.ptr,x.ptr,grad.ptr,total,h,o,0);
                    return;
                }
                weight_grad(handle,g.ptr,x.ptr,grad.ptr,t,h,o,0);
                for (int b=1;b<micro;++b) {
                    weight_grad(handle,g.ptr+b*t*o,x.ptr+b*t*h,v==BETA?grad.ptr:tmp.ptr,
                                t,h,o,v==BETA?1.f:0.f);
                    if (v==SEPARATE) {
                        const int count=o*h/4;
                        sum4<<<(count+255)/256,256>>>(reinterpret_cast<float4*>(grad.ptr),
                                           reinterpret_cast<const float4*>(tmp.ptr),count);
                    }
                }
            };
            grad.poison(); tmp.poison(); launch(); CUDA(cudaGetLastError());
            grad.download(got);
            if (ref!=got) {
                auto idx=std::mismatch(ref.begin(),ref.end(),got.begin()).first-ref.begin();
                fprintf(stderr,"%s %dx%dx%d mismatch %zu: %g vs %g\n",names[v],t,h,o,size_t(idx),ref[idx],got[idx]);
                exit(5);
            }
            auto times=measure(2,launch);
            fprintf(out,"{\"seed\":%d,\"t\":%d,\"h\":%d,\"o\":%d,\"mode\":\"%s\","
                        "\"round\":%d,\"batch\":2,\"micro\":4,\"checked\":%d,\"cpu\":257,\"us\":[",
                    seed,t,h,o,names[v],r,h*o);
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
