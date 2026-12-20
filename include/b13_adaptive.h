// Keep descriptors and ownership in parser order. Only the longId payload,
// used by the split kernels, is partitioned into contiguous ranges.
#pragma once
#include <climits>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <cstdio>

namespace wave {
struct Adaptive {
    static unsigned parameter(const char* name, unsigned fallback, unsigned limit=UINT_MAX) {
        const char* p=std::getenv(name);
        if (!p) return fallback;
        unsigned v=0;
        if (!*p) throw std::invalid_argument(name);
        for (;*p;++p) {
            unsigned d=unsigned(*p-'0');
            if (d>9 || d>limit || v>(limit-d)/10) throw std::invalid_argument(name);
            v=10*v+d;
        }
        return v;
    }
    bool enabled=parameter("WAVE_ADAPT",1,1);
    bool stats=parameter("WAVE_ADAPT_STATS",0,1);
    unsigned warpMax=parameter("WAVE_WARP_MAX",0);
    unsigned wideMin=parameter("WAVE_WIDE_MIN",64);
    unsigned warp=0,wide=0,ultra=0;
    unsigned ultraMin=parameter("WAVE_ULTRA_MIN",4096);
    size_t ultraGates=0;
    size_t warpGates=0,wideGates=0,ordinaryGates=0;
    unsigned order[C_PARALLEL_LIMIT];
    template<class Gate>
    void arrange(Gate* tile, unsigned count) {
        warp=wide=ultra=0;
        if (enabled && count) {
            // A narrow tile needs the full CTA even for mid-sized gates.
            unsigned m=0;
            for (unsigned k=0;k<count;++k) {
                unsigned id=tile[k].longId;
                unsigned n=tile[id].total;
                if (wideMin && n>=wideMin) order[count-1-wide++]=id;
                else if (count>=256 && n<=warpMax) order[warp++]=id;
                else tile[m++].longId=id;
            }
            // The ultra-long subset grows from the same end. Its write
            // cursor never passes the read cursor, preserving every ID.
            for (unsigned k=0;k<wide;++k) {
                unsigned id=order[count-1-k];
                if (ultraMin && tile[id].total>=ultraMin) order[count-1-ultra++]=id;
                else tile[m++].longId=id;
            }
            for (unsigned k=0;k<ultra;++k) tile[m++].longId=order[count-1-k];
            wide-=ultra;
            for (unsigned k=0;k<warp;++k) tile[m++].longId=order[k];
        }
        if (stats) {
            warpGates+=warp;
            wideGates+=wide;
            ultraGates+=ultra;
            ordinaryGates+=count-wide-warp-ultra;
        }
    }
    void report() const {
        if (stats) std::fprintf(stderr,"adaptive warp=%zu ordinary=%zu wide=%zu ultra=%zu\n",
                                warpGates,ordinaryGates,wideGates,ultraGates);
    }
};
}
