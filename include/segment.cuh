#include <type_traits>
// A short gate uses a single thread. Long gates split a chronological
// input merge across a CTA. The only scratch for events is the original output.
#pragma once

namespace wave {
constexpr int lanes = 128;
constexpr tUnit forever = lastTick;

__device__ __forceinline__ int lookup(const char* table, unsigned pattern) {
    return (table[pattern>>2] >> ((pattern&3)*2)) & 3;
}

__device__ __forceinline__ unsigned arc(int old, int now) {
    // 01, 10, 0X, X1, 1X, X0. The upstream delay model has no Z output arc.
    switch ((old<<2)|now) {
        case 1: return 0;
        case 4: return 1;
        case 2: return 2;
        case 9: return 3;
        case 6: return 4;
        default: return 5;
    }
}

// Return the number of transitions strictly before the cut. Inputs contain
// a time-zero initial state at 0 and a sentinel at count+1.
__device__ __forceinline__ unsigned before(const Event* p, unsigned count, tUnit cut) {
    unsigned lo=0, hi=count;
    while (lo<hi) {
        unsigned mid=lo+(hi-lo)/2;
        if (p[mid+1].t < cut) lo=mid+1;
        else hi=mid;
    }
    return lo;
}

} // namespace wave
#include "sensitivity.cuh"
namespace wave {
template<int N, bool split, class GateDesc>
__device__ __forceinline__ size_t simulate(const GateDesc& gate, const char* tt,
        tUnit stop, tUnit lo, tUnit hi, Event* dst, size_t capacity, unsigned& start) {
    const Event* cursor[N];
    tUnit next[N], time=forever;
    unsigned prev=0, rank=0;
    #pragma unroll
    for (int j=0; j<N; ++j) {
        const Event* in=gate.iPort[j];
        unsigned skip=split && lo ? before(in,gate.changes[j],lo) : 0;
        rank+=skip;
        cursor[j]=in+skip+1;
        prev=(prev<<2)|unsigned(in[skip].v);
        next[j]=cursor[j]->t;
        time=min(time,next[j]);
    }
    start=split ? 1+rank : 0;
    // rank==0 must still evaluate the first event group from X.
    // If any non-anchor input changes in this half-open segment, fall
    // back to the original full merge, including simultaneous changes.
    // The following segment reconstructs its own complete pre-cut state.
    if constexpr (split && N>1) {
        const unsigned flags=gate.anchor;
        if ((flags & skipFlag) && rank && time<hi && time<=stop) {
            const unsigned pin=flags & pinMask;
            bool fixed=true;
            #pragma unroll
            for (int j=0; j<N; ++j)
                if (unsigned(j)!=pin && next[j]<hi && next[j]<=stop) fixed=false;
            if (fixed && insensitive(tt,prev,2*(N-1-pin))) {
                if (flags & countFlag) recordSkip(gate.iPort[pin],gate.changes[pin],stop);
                return 0;
            }
        }
    }
    Event* stack=dst+start;
    // Only a waveform begins in X. Each subsequent segment starts with
    // the logical value immediately before its cut, even across glitches.
    int logical=split && rank ? lookup(tt,prev) : valueX;
    size_t size=split ? 0 : 1;
    Event top={0,valueX};
    if (!split) stack[0]=top;
    while (time < hi && time <= stop) {
        tUnit upcoming=forever;
        unsigned pat=prev;
        #pragma unroll
        for (int j=0; j<N; ++j) {
            constexpr unsigned mask=3;
            const int shift=2*(N-1-j);
            if (next[j]==time) {
                pat=(pat & ~(mask<<shift)) | (unsigned(cursor[j]->v)<<shift);
                next[j]=(++cursor[j])->t;
            }
            upcoming=min(upcoming,next[j]);
        }
        int val=lookup(tt,pat);
        if (val!=logical) {
            unsigned a=arc(logical,val);
            dUnit delay=~dUnit(0);
            #pragma unroll
            for (int j=0; j<N; ++j) {
                int shift=2*(N-1-j);
                unsigned old=(prev>>shift)&3, now=(pat>>shift)&3;
                if (old!=now) {
                    unsigned index=a+((old==1 || now==0)?6:0);
                    delay=min(delay,arcDelay(gate,j,index));
                }
            }
            tUnit arrival=time+delay;
            while (size && top.t>=arrival) {
                if (--size) top=stack[size-1];
            }
            if (!size || top.v!=val) {
                top={arrival,static_cast<tUnit>(val)};
                stack[size++]=top;
                if (!split && size==capacity) return size; // retry with more capacity
            }
            logical=val;
        }
        prev=pat;
        time=upcoming;
    }
    return size;
}

template<bool split, class GateDesc>
__device__ __forceinline__ size_t dispatch(const GateDesc& g, const char* tt,
        tUnit stop, tUnit lo, tUnit hi, Event* dst, size_t cap, unsigned& start) {
#define ARITY(n) case n: return simulate<n,split>(g,tt,stop,lo,hi,dst,cap,start)
    switch (tt[TRUTH_SIZE-1]) {
        ARITY(1); ARITY(2); ARITY(3); ARITY(4); ARITY(5); ARITY(6);
    }
#undef ARITY
    // A constant gate with no input changes follows the upstream X initialization.
    start=0;
    dst[0]={0,valueX};
    return 1;
}

// Warp scans compute the exclusive suffix minimum, the previous nonempty
// prefix and the emitted lengths. Only four summaries cross warp boundaries.
template<int Width>
struct Parts {
    tUnit first[Width/32];
    unsigned last[Width/32], sum[Width/32];
    unsigned source[Width], end[Width];
};

template<int Width>
__device__ __forceinline__ void merge(Parts<Width>& p, Event* dst, unsigned begin, unsigned n,
                                      size_t* length) {
    constexpr unsigned all=0xffffffffu;
    const int i=threadIdx.x, w=i>>5, l=i&31;
    tUnit tail=n ? dst[begin].t : forever;
    #pragma unroll
    for (int step=1; step<32; step*=2) {
        tUnit next=__shfl_down_sync(all,tail,step);
        if (l+step<32) tail=min(tail,next);
    }
    if (!l) p.first[w]=tail;
    tUnit cut=__shfl_down_sync(all,tail,1);
    if (l==31) cut=forever;
    __syncthreads();
    #pragma unroll
    for (int k=1;k<Width/32;++k) if (w<k) cut=min(cut,p.first[k]);
    if (n && dst[begin+n-1].t>=cut) {
        unsigned low=0;
        while (low<n) {
            unsigned mid=low+(n-low)/2;
            if (dst[begin+mid].t<cut) low=mid+1;
            else n=mid;
        }
    }
    // More recent nonempty segments have larger keys than any older value.
    unsigned key=n ? ((i+1)<<2)|unsigned(dst[begin+n-1].v) : unsigned(valueX);
    #pragma unroll
    for (int step=1;step<32;step*=2) key=max(key,__shfl_up_sync(all,key,step));
    if (l==31) p.last[w]=key;
    unsigned previous=__shfl_up_sync(all,key,1);
    if (!l) previous=valueX;
    __syncthreads();
    #pragma unroll
    for (int k=0;k<Width/32-1;++k) if (w>k) previous=max(previous,p.last[k]);
    if (n && dst[begin].v==(previous&3u)) {++begin; --n;}
    unsigned count=n;
    #pragma unroll
    for (int step=1;step<32;step*=2) {
        unsigned left=__shfl_up_sync(all,count,step);
        if (l>=step) count+=left;
    }
    if (l==31) p.sum[w]=count;
    __syncthreads();
    #pragma unroll
    for (int k=0;k<Width/32-1;++k) if (w>k) count+=p.sum[k];
    p.end[i]=count;
    p.source[i]=begin-(count-n);
    // A dense prefix already occupies its final positions. Otherwise move
    // left in increasing tiles, with a barrier after all source loads.
    bool copy=__syncthreads_or(n && p.source[i]!=1);
    const unsigned total=p.end[Width-1];
    if (copy) {
        for (size_t base=0; base<total; base+=Width) {
            size_t k=base+i;
            Event event{};
            if (k<total) {
                int a=0;
                #pragma unroll
                for (int half=Width/2;half;half>>=1)
                    if (p.end[a+half-1]<=k) a+=half;
                event=dst[p.source[a]+k];
            }
            __syncthreads();
            if (k<total) dst[1+k]=event;
            __syncthreads();
        }
    }
    if (!i) {
        dst[0]={0,valueX};
        dst[total+1]={forever,valueZ};
        *length=size_t(total)+2;
    }
}

// Use one of the longest input's event times for each cut. lower_bound
// keeps all same-time changes on all pins inside exactly one segment.
template<int Width, class GateDesc>
__global__ __launch_bounds__(Width) void segmented(bool* overflow, const GateDesc* gates, Event** outputs,
        size_t* limits, size_t* lengths, const char* tables, tUnit stop, unsigned offset) {
    const unsigned id=gates[offset+blockIdx.x].longId;
    const GateDesc& g=gates[id];
    if (limits[id]<size_t(g.total)+2) return; // scalar retry owns this gate
    const int i=threadIdx.x;
    const Event* anchor=g.iPort[g.anchor & pinMask];
    unsigned count=g.changes[g.anchor & pinMask];
    tUnit lo=i==0 ? 0 : anchor[1+size_t(count)*i/Width].t;
    tUnit hi=i==Width-1 ? forever : anchor[1+size_t(count)*(i+1)/Width].t;
    unsigned start;
    const auto* truth=tables+g.funcSer*TRUTH_SIZE;
    unsigned n;
    if constexpr (std::is_same_v<GateDesc,PackedGate>) {
        // The twelve slots are reused by the entire CTA. Expand each
        // active pin once, even for an arbitrarily long input train.
        __shared__ gpu_GATE cache;
        unsigned arity=unsigned(truth[TRUTH_SIZE-1]);
        if (i<arity) {
            cache.iPort[i]=g.iPort[i];
            cache.changes[i]=g.changes[i];
        }
        if (i==0) cache.anchor=g.anchor;
        for (unsigned slot=i;slot<arity*MAX_DTUPLE;slot+=Width)
            cache.dTable[slot]=arcDelay(g,slot/MAX_DTUPLE,slot%MAX_DTUPLE);
        __syncthreads();
        n=dispatch<true>(cache,truth,stop,lo,hi,outputs[id],limits[id],start);
    } else n=dispatch<true>(g,truth,stop,lo,hi,outputs[id],limits[id],start);
    // No second segment emitted anything. A sole candidate in lane 0
    // already resides at dst[1]. It may be X after a pulse cancellation.
    if (!__syncthreads_or(i ? n!=0 : n>1)) {
        if (!i) {
            auto dst=outputs[id];
            dst[0]={0,valueX};
            unsigned kept=n && dst[1].v!=valueX;
            dst[1+kept]={forever,valueZ};
            lengths[id]=2+kept;
            overflow[id]=false;
        }
        return;
    }
    __shared__ Parts<Width> parts;
    merge(parts,outputs[id],start,n,lengths+id);
    if (i==0) overflow[id]=false;
}
} // namespace wave

template<class GateDesc>
__global__ void simulateParallel(bool* overflow, const GateDesc* gates, Event** outputs,
        size_t* limits, size_t* lengths, const char* tables, size_t count, tUnit stop) {
    const unsigned id=blockIdx.x*blockDim.x+threadIdx.x;
    if (id>=count) return;
    const GateDesc& g=gates[id];
    if (g.total && limits[id]>=size_t(g.total)+2) return;
    unsigned start;
    size_t n=wave::dispatch<false>(g,tables+g.funcSer*TRUTH_SIZE,stop,0,wave::forever,
                                    outputs[id],limits[id],start);
    overflow[id]=n==limits[id];
    if (n!=limits[id]) outputs[id][n++]={wave::forever,valueZ};
    lengths[id]=n;
}
