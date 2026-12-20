#include "dw.cuh"
#include <cublasLt.h>
#include <cstring>

void trial(FILE *out,cublasLtHandle_t lt,int seed,int t,int h,int o,
           const BF *g,const BF *x,const std::vector<float>& ref,
           Buffer<float>& cf,Buffer<BF>& cb,Buffer<float>& df,Buffer<BF>& db,Buffer<char>& work,int mode) {
    cublasLtMatmulDesc_t desc;
    cublasLtMatrixLayout_t a,b,c,d;
    cublasLtMatmulPreference_t pref;
    BLAS(cublasLtMatmulDescCreate(&desc,CUBLAS_COMPUTE_32F,CUDA_R_32F));
    cublasOperation_t trans=CUBLAS_OP_T;
    BLAS(cublasLtMatmulDescSetAttribute(desc,CUBLASLT_MATMUL_DESC_TRANSB,&trans,sizeof(trans)));
    BLAS(cublasLtMatrixLayoutCreate(&a,CUDA_R_16BF,h,t,h));
    BLAS(cublasLtMatrixLayoutCreate(&b,CUDA_R_16BF,o,t,o));
    BLAS(cublasLtMatrixLayoutCreate(&c,mode==1?CUDA_R_16BF:CUDA_R_32F,h,o,h));
    BLAS(cublasLtMatrixLayoutCreate(&d,mode==0?CUDA_R_32F:CUDA_R_16BF,h,o,h));
    BLAS(cublasLtMatmulPreferenceCreate(&pref));
    size_t budget=work.bytes;
    BLAS(cublasLtMatmulPreferenceSetAttribute(pref,CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
                                              &budget,sizeof(budget)));
    int n=0;
    cublasLtMatmulHeuristicResult_t choices[4]{};
    auto status=cublasLtMatmulAlgoGetHeuristic(lt,desc,a,b,c,d,pref,4,choices,&n);
    const char *labels[]={"fp32","bf16","mixed"};
    fprintf(out,"{\"seed\":%d,\"t\":%d,\"h\":%d,\"o\":%d,\"mode\":\"%s\","
                "\"query\":%d,\"returned\":%d,\"attempts\":[",seed,t,h,o,labels[mode],int(status),n);
    fflush(out);
    const float one=1.f;
    const void *src=mode==1?(void*)cb.ptr:(void*)cf.ptr;
    void *dst=mode==0?(void*)df.ptr:(void*)db.ptr;
    if (status==CUBLAS_STATUS_SUCCESS) {
        if (n<0 || n>4) exit(4);
        for (int i=0;i<n;++i) {
            auto &v=choices[i];
            auto launch=[&](){return cublasLtMatmul(lt,desc,&one,x,a,g,b,&one,src,c,dst,d,
                                              &v.algo,work.ptr,budget,0);};
            if (v.workspaceSize>budget || v.state!=CUBLAS_STATUS_SUCCESS) exit(4);
            df.poison();db.poison();
            auto rc=launch();
            fprintf(out,"%s{\"rank\":%d,\"bytes\":%zu,\"status\":%d",i?",":"",i,v.workspaceSize,int(rc));
            if (rc==CUBLAS_STATUS_SUCCESS) {
                CUDA(cudaDeviceSynchronize());
                int bad=0;
                if (mode==0) {
                    std::vector<float> got(h*o);
                    df.download(got);
                    for (int j=0;j<h*o;++j) bad+=got[j]!=ref[j];
                } else {
                    std::vector<BF> got(h*o);
                    db.download(got);
                    for (int j=0;j<h*o;++j)
                        bad+=__bfloat162float(got[j])!=__bfloat162float(__float2bfloat16(ref[j]));
                }
                fprintf(out,",\"checked\":%d,\"bad\":%d",h*o,bad);
                if (!bad) {
                    auto times=measure(2,[&](){BLAS(launch());});
                    fprintf(out,",\"us\":[");
                    for (int j=0;j<7;++j) fprintf(out,"%s%.9g",j?",":"",times[j]);
                    fprintf(out,"]");
                }
            }
            fprintf(out,"}");
            if (rc==CUBLAS_STATUS_SUCCESS) break;
        }
    }
    fprintf(out,"]}\n");fflush(out);
    BLAS(cublasLtMatmulPreferenceDestroy(pref));
    for (auto m:{a,b,c,d}) BLAS(cublasLtMatrixLayoutDestroy(m));
    BLAS(cublasLtMatmulDescDestroy(desc));
}

void bench(FILE *out,cublasHandle_t handle,int seed,Shape s,std::mt19937 &gen) {
    cublasLtHandle_t lt;
    BLAS(cublasLtCreate(&lt));
    const int t=s.t,h=s.h,o=s.o;
    std::vector<BF> hg(t*o),hx(t*h),bc(h*o);
    std::vector<float> fc(h*o),ref(h*o);
    for (auto &v:hg) v=__float2bfloat16(gen()%2?1.f:-1.f);
    for (auto &v:hx) v=__float2bfloat16(gen()%2?1.f:-1.f);
    for (int i=0;i<h*o;++i) {
        fc[i]=gen()%2?.75f:-.75f;
        bc[i]=__float2bfloat16(fc[i]);
    }
    Buffer<BF> g(t*o),x(t*h),gt(t*o),cb(h*o),db(h*o);
    Buffer<float> cf(h*o),df(h*o);
    Buffer<char> work(32*1024*1024);
    g.upload(hg);x.upload(hx);cf.upload(fc);cb.upload(bc);
    pack(g.ptr,gt.ptr,t,o);
    df.poison();
    reg4<<<dim3(h/64,o/64),dim3(16,16)>>>(gt.ptr,x.ptr,df.ptr,h,t);
    CUDA(cudaGetLastError());df.download(ref);
    for (int i=0;i<h*o;++i) ref[i]+=fc[i];
    for (int j=0;j<257;++j) {
        int idx=gen()%(h*o);
        float value=fc[idx];
        for (int k=0;k<t;++k) value+=__bfloat162float(hg[k*o+idx/h])*__bfloat162float(hx[k*h+idx%h]);
        if (value!=ref[idx]) exit(5);
    }
    for (int mode:{0,1,2}) trial(out,lt,seed,t,h,o,g.ptr,x.ptr,ref,cf,cb,df,db,work,mode);
    BLAS(cublasLtDestroy(lt));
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
