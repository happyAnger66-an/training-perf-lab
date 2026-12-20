#include "../../02.26-ppu-backward/scripts/backward.cuh"

struct Schedule {
    enum Policy { HEAD, FRONT, FRONT_FORK, FULL, FULL_FORK, DEFER };
    auto order() const {
        std::vector<std::pair<Policy,bool>> cases;
        for (Policy v:{HEAD,FRONT,FRONT_FORK,FULL,FULL_FORK,DEFER})
            for (bool split:{false,true}) cases.push_back({v,split});
        return cases;
    }
    const char *name(Policy v) const {
        const char *labels[]={"head","front","front_fork","full","full_fork","defer"};
        return labels[v];
    }
    template<class Produce,class Copy,class Input,class Update>
    void operator()(Policy v,bool split,Stream &producer,Stream &consumer,
                    cudaEvent_t begin,cudaEvent_t *ready,Produce produce,Copy copy,
                    Input dx,Update dw) const {
        bool first=v==FRONT || v==FRONT_FORK;
        bool fork=v==FRONT_FORK || v==FULL_FORK;
        produce(producer,0);
        if (first) dx(producer,0,1);
        for (int i=1;i<micro;++i) produce(producer,i);
        if (split) {
            consumer.wait(begin);
            copy(consumer);
        }
        if (v==DEFER) {
            for (int i=0;i<micro;++i) {
                consumer.wait(ready[i]);
                dx(consumer,i,1);
            }
        } else {
            if (v==HEAD) {
                consumer.wait(ready[0]);
                dx(consumer,0,1);
            }
            // G4 is a common predecessor. The fork only moves the final dX.
            consumer.wait(ready[3]);
            Stream &lane=fork?producer:consumer;
            if (first || v==HEAD) dx(lane,1,3);
            else dx(lane,0,4);
        }
        dw(consumer,0,4);
    }
};

int main(int argc,char **argv) { return run_backward(Schedule{},argc,argv); }
