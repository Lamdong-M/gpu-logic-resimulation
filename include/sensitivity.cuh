// The dispatcher uses two spare bits of the anchor field for flags.
#pragma once
namespace wave {
constexpr unsigned pinMask=7, skipFlag=8, countFlag=16;
using SkipCount=unsigned long long;
__device__ SkipCount skipped[2];

// Cofactor certificate. Other inputs stay fixed for this segment. In
// particular, neither X nor Z may be inferred from the two Boolean rows.
__device__ __forceinline__ bool insensitive(const char* tt, unsigned pattern, unsigned shift) {
    unsigned base=pattern & ~(3u<<shift);
    int out=lookup(tt,base);
    return lookup(tt,base|(1u<<shift))==out &&
           lookup(tt,base|(2u<<shift))==out &&
           lookup(tt,base|(3u<<shift))==out;
}

// Anchor transitions are strictly increasing. The cut at lane i is the
// (floor(n*i/lanes)+1)-st transition, except the first lane starts at 0.
// Clip diagnostic counts when a delayed input extends past the window.
__device__ __noinline__ void recordSkip(const Event* input, unsigned n, tUnit stop) {
    const unsigned i=threadIdx.x;
    unsigned first=size_t(n)*i/blockDim.x;
    unsigned end=size_t(n)*(i+1)/blockDim.x;
    if (end>first && input[end].t>stop) end=before(input,n,stop+1);
    if (end>first) {
        atomicAdd(skipped,1ULL);
        atomicAdd(skipped+1,SkipCount(end-first));
    }
}
}
