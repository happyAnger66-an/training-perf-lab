// Reuse exactly the 02.12 compute kernel. No artificial padding for S>=4.
#define ROW(S) \
    {"s" #S,S,S-1,S-2,0,ring<S>}, \
    {"p" #S,S,S-1,S-2,0,probe<S,S-1,S-2,0>}, \
    {"roll" #S,S,S-1,S-2,1,probe<S,S-1,S-2,1>}, \
    {"prev" #S,S,S-1,S-2,3,probe<S,S-1,S-2,3>}
constexpr Config configs[] = {
    {"reg4",0,0,0,0,nullptr},
    ROW(4), ROW(5), ROW(6)
};
#undef ROW
