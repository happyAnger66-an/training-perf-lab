"""Generate a profiling entry point with the original setup and scheduled launches."""
from pathlib import Path
import sys

base=Path("../02.26-ppu-backward/scripts/backward.cuh").read_text()
policy=Path("../02.27-ppu-gradient-order/scripts/bench.cu").read_text()
schedule=policy[policy.index("struct Schedule"):policy.index("int main")]
setup=base[:base.index("template<class Schedule>")].replace("#pragma once","")
body=base[base.index("    int t=s.t,"):base.index("    auto order=schedule.order();")]
assert "auto launch=" in body and "schedule(policy,scattered" in body
Path(sys.argv[1]).write_text(setup + schedule + """
using Capture=int(*)(int,void(*)(void*),void*);
extern "C" int trace_case(int seed,int t0,int l,Capture capture) {
    cublasHandle_t ref_handle;
    BLAS(cublasCreate(&ref_handle));
    int version=0;
    BLAS(cublasGetVersion(ref_handle,&version));
    Shape s={t0,4096,8192};
    std::mt19937 gen(seed);
    Schedule schedule;
""" + body + """
    auto order=schedule.order();
    std::shuffle(order.begin(),order.end(),gen);
    for (auto item:order) {
        if (!item.second) continue;
        auto invoke=[&](){launch(item.first,true);};
        for (int i=0;i<4;++i) invoke();
        grad.poison();dx.poison();pg.poison();px.poison();
        CUDA(cudaDeviceSynchronize());
        auto call=[](void *ctx){(*static_cast<decltype(invoke)*>(ctx))();};
        if (capture(int(item.first),call,&invoke)!=0) return -1;
        grad.download(got);dx.download(dx_got);
        if (ref!=got || dx_ref!=dx_got) return -2;
    }
    for (auto event:{begin,first_x,all_x,done_w}) CUDA(cudaEventDestroy(event));
    for (auto event:ready) CUDA(cudaEventDestroy(event));
    BLAS(cublasDestroy(ref_handle));
    return version;
}
""")
