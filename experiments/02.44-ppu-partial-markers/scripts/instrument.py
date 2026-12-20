"""Compile a profiling harness around the exact launch closure in 02.42."""
from pathlib import Path
import sys

source = Path("../02.42-ppu-partial-arrival/scripts/bench.cu").read_text()
marker = "    for (int r=1;r<=5;++r) {"
assert source.count(marker) == 1
head = source.split(marker)[0]
assert "auto launch=" in head and "std::array<Policy,6> order" in head
head = head.replace("void bench(FILE *out,cublasHandle_t ref_handle,int seed,Shape s,int l,std::mt19937 &gen) {",
                    '''using Capture = int(*)(int,void(*)(void*,double*),void*);
extern "C" int trace_case(int seed,int t0,int l,Capture capture) {
    cublasHandle_t ref_handle;
    BLAS(cublasCreate(&ref_handle));
    int version=0;
    BLAS(cublasGetVersion(ref_handle,&version));
    Shape s={t0,4096,8192};
    std::mt19937 gen(seed);''')
assert 'extern "C" int trace_case' in head
Path(sys.argv[1]).write_text(head + """
    std::shuffle(order.begin(),order.end(),gen);
    for (auto policy:order) {
        for (int i=0;i<4;++i) launch(policy);
        slots.poison();pg.poison();px.poison();
        for (auto &buf:gs) buf->poison();
        CUDA(cudaDeviceSynchronize());
        auto invoke=[&](double *times){
            launch(policy);
            for (int j=0;j<4;++j) times[j]=elapsed(begin,ready[j]);
            times[4]=elapsed(begin,end);
        };
        auto call=[](void *ctx,double *times){(*static_cast<decltype(invoke)*>(ctx))(times);};
        if (capture(int(policy),call,&invoke)!=0) return -1;
        CUDA(cudaMemcpy(got.data(),slots.ptr,h*o*sizeof(float),cudaMemcpyDeviceToHost));
        if (got!=ref) return -2;
    }
    CUDA(cudaEventDestroy(begin)); CUDA(cudaEventDestroy(end));
    for (auto event:ready) CUDA(cudaEventDestroy(event));
    BLAS(cublasDestroy(ref_handle));
    return version;
}
""")
