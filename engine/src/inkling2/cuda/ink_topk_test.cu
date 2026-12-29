// Regression test for the exact GPU Top-128 candidate path.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <random>
#include <vector>
#include <cuda_runtime.h>
#include "ink_topk.cuh"

#define CUDA_OK(x) do { cudaError_t e=(x); if(e!=cudaSuccess){ std::fprintf(stderr,"%s:%d: %s\\n",__FILE__,__LINE__,cudaGetErrorString(e)); return 2; } } while(0)

int main() {
    int devices=0;
    cudaError_t de=cudaGetDeviceCount(&devices);
    if(de!=cudaSuccess || devices==0) return 77;
    constexpr int V=200058, R=3, K=128;
    std::vector<float> h((size_t)V*R);
    std::mt19937 rng(0x51a7);
    std::uniform_int_distribution<int> dist(-100000,100000);
    for(int i=0;i<V;++i) {
        h[i]=static_cast<float>(dist(rng))/997.0f;
        h[(size_t)V+i]=static_cast<float>((i*37)%101); // many exact ties
        h[(size_t)2*V+i]=static_cast<float>(dist(rng))/991.0f;
    }
    // Deliberately put a NaN at an index the old stride-67 check could miss.
    h[(size_t)2*V+12345]=std::numeric_limits<float>::quiet_NaN();

    float* d=nullptr;
    CUDA_OK(cudaMalloc(&d,h.size()*sizeof(float)));
    CUDA_OK(cudaMemcpy(d,h.data(),h.size()*sizeof(float),cudaMemcpyHostToDevice));
    strata::ink::InkTopkScratch scratch;
    if(!scratch.ensure(R)) { cudaFree(d); return 2; }
    cudaError_t e=scratch.run(d,R,V,0);
    if(e==cudaSuccess) e=cudaDeviceSynchronize();
    if(e!=cudaSuccess) { std::fprintf(stderr,"TopK launch: %s\\n",cudaGetErrorString(e)); scratch.free_all(); cudaFree(d); return 2; }

    bool failed=false;
    for(int row=0;row<2;++row) {
        std::vector<int> ids(V);
        for(int i=0;i<V;++i) ids[i]=i;
        const float* src=h.data()+(size_t)row*V;
        std::partial_sort(ids.begin(),ids.begin()+K,ids.end(),[&](int a,int b){
            return src[a]>src[b] || (src[a]==src[b] && a<b);
        });
        for(int j=0;j<K;++j) {
            const uint64_t key=scratch.h_out[(size_t)row*K+j];
            const int got=strata::ink::ink_topk_key_index(key);
            const float val=strata::ink::ink_topk_key_value(key);
            if(got!=ids[j] || val!=src[ids[j]]) {
                std::fprintf(stderr,"row %d rank %d: got id=%d val=%g expected id=%d val=%g\\n",
                             row,j,got,val,ids[j],src[ids[j]]);
                failed=true; break;
            }
        }
        if(scratch.h_fin[row]==0) {
            std::fprintf(stderr,"row %d incorrectly marked non-finite\\n",row);
            failed=true;
        }
    }
    if(scratch.h_fin[2]!=0) {
        std::fprintf(stderr,"NaN row was not flagged (flag=%d)\\n",scratch.h_fin[2]);
        failed=true;
    }
    scratch.free_all();
    cudaFree(d);
    std::puts(failed?"RESULT: FAIL":"RESULT: PASS");
    return failed?1:0;
}
