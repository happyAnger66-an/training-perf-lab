#include "../../02.217-ppu-train-two-layer-table/scripts/bench.cu"

extern "C" void tail_two(int limit,int rows,cudaStream_t stream,const BF *g,const BFGroup<4> *x,
                         int count,float *d,BF *lo,double *work,float *norm,float *scale,
                         float4 *w,float4 *m,float4 *v,float *step,float *coeff,BFGroup<4> *low,
                         const float2 *table) {
    if (count!=768*512 || uintptr_t(d)%16 || uintptr_t(x)%8) exit(3);
    auto out=reinterpret_cast<float4*>(d);
    auto tmp=reinterpret_cast<float*>(work);
    // First 256 partials cover W1, last 128 cover W2 after the correction.
    partial_norm<true,false><<<256,256,0,stream>>>(out,reinterpret_cast<BFGroup<4>*>(lo),tmp,65536);
    switch(rows) {
        case 401: last_outer<4,1><<<128,256,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 402: last_outer<4,2><<<128,128,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 801: last_outer<8,1><<<128,256,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 802: last_outer<8,2><<<128,128,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 1601: last_outer<16,1><<<128,256,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 1602: last_outer<16,2><<<128,128,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 2401: last_outer<24,1><<<128,256,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 2402: last_outer<24,2><<<128,128,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 3201: last_outer<32,1><<<128,256,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 3202: last_outer<32,2><<<128,128,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 4001: last_outer<40,1><<<128,256,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 4002: last_outer<40,2><<<128,128,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 4401: last_outer<44,1><<<128,256,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 4402: last_outer<44,2><<<128,128,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 6401: last_outer<64,1><<<128,256,0,stream>>>(out+65536,g,x,tmp+256); break;
        case 6402: last_outer<64,2><<<128,128,0,stream>>>(out+65536,g,x,tmp+256); break;
        default: exit(5);
    }
    launch_finish(limit,stream,tmp,norm,scale,384,step,coeff,table);
    decay_weights<<<384,256,0,stream>>>(w,m,v,out,scale,coeff,98304,low);
    CUDA(cudaGetLastError());
}
