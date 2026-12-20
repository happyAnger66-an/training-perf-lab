#include "accuracy.cuh"

struct RandomInputs {
    void inputs(Shape,std::vector<BF>&,std::vector<BF>&) const {}
    std::vector<Mode> modes() const { return {BETA32,JOIN32,BETA16,FINAL16,JOIN16,PAIR16}; }
};

int main(int argc,char **argv) { return run(RandomInputs{},argc,argv); }
