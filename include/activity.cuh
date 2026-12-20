// A whole batch stays on GPU. Return only length and two duration counters.
// Blocks process arbitrary event counts and clip both ends to [on,off).
#pragma once
namespace wave {
__global__ void activity(Event* const* waves,const size_t* lengths,tUnit on,tUnit off,
                         Activity* totals) {
    constexpr int threads=128;
    static_assert(threads==128);
    const unsigned id=blockIdx.x;
    const size_t n=lengths[id];
    const Event* events=waves[id];
    tUnit zero=0,one=0;
    for (size_t k=threadIdx.x; k+1<n; k+=threads) {
        const tUnit start=max(on,events[k].t);
        const tUnit end=min(off,events[k+1].t);
        if (end>start) {
            if (events[k].v==0) zero+=end-start;
            if (events[k].v==1) one+=end-start;
        }
    }
    __shared__ tUnit partial[2][threads/32];
    int lane=threadIdx.x%32,warp=threadIdx.x/32;
    for (int d=16; d; d/=2) {
        zero+=__shfl_down_sync(0xffffffffu,zero,d);
        one+=__shfl_down_sync(0xffffffffu,one,d);
    }
    if (!lane) {partial[0][warp]=zero;partial[1][warp]=one;}
    __syncthreads();
    if (!threadIdx.x) {
        tUnit z=0,o=0;
        #pragma unroll
        for (int w=0; w<threads/32; ++w) {z+=partial[0][w];o+=partial[1][w];}
        totals[id]={n,z,o};
    }
}
}
