#include "../../02.32-ppu-dw-rounding/scripts/accuracy.cuh"

struct Cancellation {
    void inputs(Shape s,std::vector<BF>&g,std::vector<BF>&x) const {
        const int a=s.t*s.o,b=s.t*s.h;
        for (int i=0;i<a;++i) {
            g[2*a+i]=__float2bfloat16(-__bfloat162float(g[i]));
            g[3*a+i]=__float2bfloat16(-__bfloat162float(g[a+i])*(63.f/64.f));
        }
        for (int i=0;i<2*b;++i) x[2*b+i]=x[i];
    }
    std::vector<Mode> modes() const {
        return {BETA32,JOIN32,BETA16,PAIR16,FINAL16,JOIN16,REORDER16};
    }
};

int main(int argc,char **argv) { return run(Cancellation{},argc,argv); }
