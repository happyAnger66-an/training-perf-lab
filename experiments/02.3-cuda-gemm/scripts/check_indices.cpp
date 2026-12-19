// CPU index check. Map one OpenMP team to one CUDA block. In the WMMA
// version, a single CPU thread evaluates the operations of a complete warp.
#include <omp.h>
#include <cmath>
#include <cstdio>
#include <vector>
#include <random>
#include <algorithm>
#include <cstdlib>

#define HOST_INDEX_TEST
#define __global__
#define __shared__ static
#define __syncthreads() _Pragma("omp barrier")
using BF = float;
float __bfloat162float(float v) { return v; }
struct Id { int x,y; };
Id blockIdx;
thread_local Id threadIdx;
namespace nvcuda::wmma {
struct matrix_a {};
struct matrix_b {};
struct accumulator {};
struct row_major {};
enum Layout {mem_row_major};
template<class Kind, int M,int N,int K,class T,class Order=void>
struct fragment { float v[M][N]; };
template<class F> void fill_fragment(F &f,float value) {
    for(auto &row:f.v) for(auto &x:row) x=value;
}
template<class F> void load_matrix_sync(F &f,const float *p,int stride) {
    for(int i=0;i<16;i++) for(int j=0;j<16;j++) f.v[i][j]=p[i*stride+j];
}
template<class F> void store_matrix_sync(float *p,const F &f,int stride,Layout) {
    for(int i=0;i<16;i++) for(int j=0;j<16;j++) p[i*stride+j]=f.v[i][j];
}
template<class D,class A,class B> void mma_sync(D &d,const A &a,const B &b,const D &c) {
    for(int i=0;i<16;i++) for(int j=0;j<16;j++) {
        float value=c.v[i][j];
        for(int k=0;k<16;k++) value+=a.v[i][k]*b.v[k][j];
        d.v[i][j]=value;
    }
}
}
#include "kernels.cuh"
int main() {
    constexpr int m=128,n=192,k=64;
    std::vector<float> a(m*k),b(k*n),ref(m*n),got(m*n);
    std::mt19937 gen(42);
    for(auto &v:a) v=(int(gen()%17)-8)/8.f;
    for(auto &v:b) v=(int(gen()%17)-8)/8.f;
    for(int i=0;i<m;i++) for(int j=0;j<n;j++) for(int p=0;p<k;p++)
        ref[i*n+j]+=a[i*k+p]*b[p*n+j];
    int v=0;
    for(auto kernel:{naive,shared16,reg4,tensor16}) {
        int tile = v==3 ? 32 : v==2 ? 64 : 16;
        std::fill(got.begin(),got.end(),NAN);
        int team = v==3 ? 4 : 256;
        #pragma omp parallel num_threads(team)
        {
            if(omp_get_num_threads()!=team) std::abort();
            int id=omp_get_thread_num();
            threadIdx = v==3 ? Id{id*32,0} : Id{id%16,id/16};
            for(int i=0;i<m/tile;i++) for(int j=0;j<n/tile;j++) {
                #pragma omp single
                { blockIdx = {j,i}; }
                kernel(a.data(),b.data(),got.data(),n,k);
                #pragma omp barrier
            }
        }
        if(got!=ref) return 1;
        printf("V%d: %d/%d elements match (CPU index model)\n",++v,m*n,m*n);
    }
}
