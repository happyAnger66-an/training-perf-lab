#include "backward.cuh"

struct Schedule {
    enum Policy { BETA, DEFER, PAIRS, HEAD, FULL, W_FIRST };
    auto order() const {
        std::vector<std::pair<Policy,bool>> cases;
        for (Policy v:{BETA,DEFER,PAIRS,HEAD,FULL,W_FIRST})
            for (bool split:{false,true}) cases.push_back({v,split});
        return cases;
    }
    const char *name(Policy v) const {
        const char *labels[]={"beta","defer","pairs","head","full","w_first"};
        return labels[v];
    }
    template<class Produce,class Copy,class Input,class Update>
    void operator()(Policy v,bool split,Stream &producer,Stream &consumer,
                    cudaEvent_t begin,cudaEvent_t *ready,Produce produce,Copy copy,
                    Input dx,Update dw) const {
        for (int i=0;i<micro;++i) produce(producer,i);
        if (split && v!=BETA) {
            consumer.wait(begin);
            copy(consumer);
        }
        // dX and dW share the consumer stream. w_first reverses only their order.
        if (v==W_FIRST) {
            consumer.wait(ready[3]);
            dw(consumer,0,4);
            dx(consumer,0,4);
            return;
        }
        for (int i=0;i<micro;) {
            int n=v==FULL?4:(v==PAIRS?2:(v==HEAD && i?3:1));
            consumer.wait(ready[i+n-1]);
            dx(consumer,i,n);
            if (v==BETA) dw(consumer,i,1);
            i+=n;
        }
        if (v!=BETA) dw(consumer,0,4);
    }
};

int main(int argc,char **argv) { return run_backward(Schedule{},argc,argv); }
