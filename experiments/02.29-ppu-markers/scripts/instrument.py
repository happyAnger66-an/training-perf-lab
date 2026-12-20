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
using Capture=int(*)(int,void(*)(void*,double*),void*);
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
        if (!item.second || (item.first!=Schedule::HEAD && item.first!=Schedule::FRONT
                             && item.first!=Schedule::FULL)) continue;
        auto invoke=[&](double *times){
            launch(item.first,true);
            int j=0;
            for (auto event:{ready[0],ready[3],first_x,all_x,done_w}) times[j++]=elapsed(begin,event);
        };
        double warm[5]; for (int i=0;i<4;++i) invoke(warm);
        grad.poison();dx.poison();pg.poison();px.poison();
        CUDA(cudaDeviceSynchronize());
        auto call=[](void *ctx,double *v){(*static_cast<decltype(invoke)*>(ctx))(v);};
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
