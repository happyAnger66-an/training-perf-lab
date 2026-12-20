#include "../../02.221-ppu-train-two-layer-joint/scripts/bench.cu"

// 02.123 schedule generalized to two layers and a configurable boundary.
__global__ void scheduled_weights(float4 *w,float4 *m,float4 *v,float4 *d,
                          const float *scale,const float *coeff,int n,BFGroup<4> *low,const float *step,int cutoff) {
    int i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    float4 a=w[i],b=m[i],c=v[i],g=d[i];
    float s=*scale;
    const bool late=*step>cutoff;
    float lr=late?coeff[0]*.1f:coeff[0],corr=coeff[1];
    float wd=late?.000001f:.00001f;
    float ww[4]={a.x,a.y,a.z,a.w};
    float mm[4]={b.x,b.y,b.z,b.w};
    float vv[4]={c.x,c.y,c.z,c.w};
    float gg[4]={g.x,g.y,g.z,g.w};
    #pragma unroll
    for (int j=0;j<4;j++) {
        gg[j]*=s;
        mm[j]+=.1f*(gg[j]-mm[j]);
        vv[j]=.999f*vv[j]+.001f*gg[j]*gg[j];
        float update=lr*mm[j]/(sqrtf(vv[j])/corr+1.e-8f);
        ww[j]-=fmaf(wd,ww[j],update);
    }
    w[i]=make_float4(ww[0],ww[1],ww[2],ww[3]);
    m[i]=make_float4(mm[0],mm[1],mm[2],mm[3]);
    v[i]=make_float4(vv[0],vv[1],vv[2],vv[3]);
    BFGroup<4> copy;
    #pragma unroll
    for (int j=0;j<4;j++) copy.data[j]=__float2bfloat16(ww[j]);
    low[i]=copy;
    d[i]=make_float4(gg[0],gg[1],gg[2],gg[3]);
}

extern "C" void schedule_two(int cutoff,int rows,int joint,cudaStream_t stream,const BF *dz,const BFGroup<4> *input,
                         const BF *g,const BFGroup<4> *z,
                         int count,float *d,BF *lo,double *work,float *norm,float *scale,
                         float4 *w,float4 *m,float4 *v,float *step,float *coeff,BFGroup<4> *low,
                         const float2 *table) {
    if (count!=768*512 || uintptr_t(d)%16 || uintptr_t(input)%8 || uintptr_t(z)%8) exit(3);
    auto out=reinterpret_cast<float4*>(d);
    auto tmp=reinterpret_cast<float*>(work);
    if (rows==0) {
        partial_norm<true,false><<<384,256,0,stream>>>(out,reinterpret_cast<BFGroup<4>*>(lo),tmp,98304);
    } else switch(rows) {
        case 4: reconstruct<4>(joint,stream,out,dz,input,g,z,tmp); break;
        case 8: reconstruct<8>(joint,stream,out,dz,input,g,z,tmp); break;
        case 16: reconstruct<16>(joint,stream,out,dz,input,g,z,tmp); break;
        case 24: reconstruct<24>(joint,stream,out,dz,input,g,z,tmp); break;
        case 32: reconstruct<32>(joint,stream,out,dz,input,g,z,tmp); break;
        case 40: reconstruct<40>(joint,stream,out,dz,input,g,z,tmp); break;
        case 44: reconstruct<44>(joint,stream,out,dz,input,g,z,tmp); break;
        case 64: reconstruct<64>(joint,stream,out,dz,input,g,z,tmp); break;
        default: exit(5);
    }
    launch_finish(1024,stream,tmp,norm,scale,384,step,coeff,table);
    scheduled_weights<<<384,256,0,stream>>>(w,m,v,out,scale,coeff,98304,low,step,cutoff);
    CUDA(cudaGetLastError());
}
