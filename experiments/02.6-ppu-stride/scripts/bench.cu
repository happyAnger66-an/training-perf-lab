#include "kernels.cuh"
#include "padded.cuh"
#ifdef TEST_REUSE
#include "reuse.cuh"
#endif
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CUDA(call) do { auto e=(call); if(e!=cudaSuccess) { \
  fprintf(stderr,"line %d: %s\n",__LINE__,cudaGetErrorString(e)); exit(1); } } while(0)

constexpr int n=4096, max_pad=512, elems=n*n;
struct Case { int a,b; };
const Case cases[]={{0,0},{16,0},{0,16},{16,16},{32,32},{64,0},{0,64},{64,64},
                    {128,128},{256,256},{512,512}};
#ifdef TEST_REUSE
const char *names[]={"reg4","tensor16","1x1","1x2","2x1","2x2"};
#else
const char *names[]={"reg4","tensor16"};
#endif
BF *a,*b;
float *c;
void launch(bool original,int v,Case p) {
#ifdef TEST_REUSE
    if (v==2) {reuse<1,1><<<dim3(n/32,n/32),128>>>(a,b,c,n,n); return;}
    if (v==3) {reuse<1,2><<<dim3(n/64,n/32),128>>>(a,b,c,n,n); return;}
    if (v==4) {reuse<2,1><<<dim3(n/32,n/64),128>>>(a,b,c,n,n); return;}
    if (v==5) {reuse<2,2><<<dim3(n/64,n/64),128>>>(a,b,c,n,n); return;}
#endif
    if (original) {
        if (v==0) reg4<<<dim3(n/64,n/64),dim3(16,16)>>>(a,b,c,n,n);
        else tensor16<<<dim3(n/32,n/32),128>>>(a,b,c,n,n);
    } else {
        if (v==0) padded_reg4<<<dim3(n/64,n/64),dim3(16,16)>>>(a,b,c,n,n,n+p.a,n+p.b);
        else padded_tensor16<<<dim3(n/32,n/32),128>>>(a,b,c,n,n,n+p.a,n+p.b);
    }
}

int main(int argc,char **argv) {
    if (argc!=3) return 1;
    int seed=atoi(argv[1]);
    FILE *f=fopen(argv[2],"wx");
    if (!f) return 1;
    std::mt19937 rng(seed);
    std::vector<BF> ha(elems),hb(elems);
    for (auto &x:ha) x=__float2bfloat16((int(rng()%17)-8)/8.f);
    for (auto &x:hb) x=__float2bfloat16((int(rng()%17)-8)/8.f);
    std::vector<float> ref(elems),got(elems);
    const size_t capacity=n*(n+max_pad)*sizeof(BF);
    CUDA(cudaMalloc(&a,capacity));
    CUDA(cudaMalloc(&b,capacity));
    CUDA(cudaMalloc(&c,elems*sizeof(float)));
    auto pack=[&](BF *dst,const BF *src,int pad) {
        // Keep base pointers constant and poison every gap with BF16 NaNs.
        CUDA(cudaMemset(dst,0xff,capacity));
        CUDA(cudaMemcpy2D(dst,(n+pad)*sizeof(BF),src,n*sizeof(BF),
                          n*sizeof(BF),n,cudaMemcpyHostToDevice));
    };
    pack(a,ha.data(),0); pack(b,hb.data(),0);
    launch(true,0,{0,0});
    CUDA(cudaGetLastError());
    CUDA(cudaMemcpy(ref.data(),c,elems*sizeof(float),cudaMemcpyDeviceToHost));
    // Multiples of 1/8 give exactly representable FP32 partial sums.
    for (int t=0;t<257;++t) {
        int idx=rng()%elems;
        float expected=0;
        for (int k=0;k<n;++k)
            expected+=__bfloat162float(ha[(idx/n)*n+k])*__bfloat162float(hb[k*n+idx%n]);
        if (ref[idx]!=expected) {fprintf(stderr,"CPU check failed\n");return 2;}
    }
    cudaEvent_t start,end;
    CUDA(cudaEventCreate(&start)); CUDA(cudaEventCreate(&end));
    std::vector<int> order;
#ifdef TEST_REUSE
    pack(a,ha.data(),0); pack(b,hb.data(),0);
    for (int v=0;v<6;++v) order.push_back(v);
#else
    for (int i=-1;i<int(sizeof(cases)/sizeof(Case));++i) order.push_back(i);
#endif
    for (int r=0;r<5;++r) {
        std::shuffle(order.begin(),order.end(),rng);
        for (int id:order) {
#ifdef TEST_REUSE
            bool original=(id<=1);
            Case p={0,0};
            {
                int v=id;
#else
            bool original=(id==-1);
            Case p=cases[original ? 0 : id];
            pack(a,ha.data(),p.a); pack(b,hb.data(),p.b);
            for (int j=0;j<2;++j) {
                int v=(j+r+seed)%2;
#endif
                CUDA(cudaMemset(c,0xff,elems*sizeof(float)));
                launch(original,v,p);
                CUDA(cudaGetLastError());
                CUDA(cudaMemcpy(got.data(),c,elems*sizeof(float),cudaMemcpyDeviceToHost));
                if (got!=ref) {fprintf(stderr,"Mismatch %d %d %d\n",v,p.a,p.b);return 3;}
                for (int t=0;t<4;++t) launch(original,v,p);
                CUDA(cudaDeviceSynchronize());
                fprintf(f,"{\"seed\":%d,\"round\":%d,\"original\":%s,\"kernel\":\"%s\",\"pad_a\":%d,\"pad_b\":%d,\"checked\":%d,\"batch\":2,\"us\":[",
                    seed,r+1,original?"true":"false",names[v],p.a,p.b,elems);
                for (int t=0;t<7;++t) {
                    CUDA(cudaEventRecord(start));
                    for (int i=0;i<2;++i) launch(original,v,p);
                    CUDA(cudaEventRecord(end));
                    CUDA(cudaEventSynchronize(end));
                    float ms;
                    CUDA(cudaEventElapsedTime(&ms,start,end));
                    fprintf(f,"%s%.8g",t?",":"",ms*500);
                }
                CUDA(cudaGetLastError());
                fprintf(f,"]}\n");fflush(f);
            }
        }
    }
    CUDA(cudaEventDestroy(start)); CUDA(cudaEventDestroy(end));
    CUDA(cudaFree(a)); CUDA(cudaFree(b)); CUDA(cudaFree(c));
    return fclose(f)!=0;
}
