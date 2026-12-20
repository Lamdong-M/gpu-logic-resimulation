// Compact only the descriptor sent to the GPU. The parser and the CPU
// fallback retain all twelve 32-bit delays for every active input pin.
#pragma once
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <new>
#include <stdexcept>
#include <vector>

namespace wave {
static_assert(sizeof(dUnit)==4 && MAX_DTUPLE==12 && MAX_INPUT_PORT==6);

// 0... : a 31-bit constant
// 10.. : rise and fall (15 bits each), repeated as R F R R F F R F R R F F
// 11.. : 30-bit word offset into the current tile's full-width exceptions
constexpr unsigned delayPair=0x80000000u, delayFull=0xc0000000u;

inline unsigned packPin(const dUnit* p, dUnit* exceptions, unsigned& used) {
    const unsigned r=p[0], f=p[1];
    if (((r|f)<=32767u || (r==f && r<delayPair)) &&
        p[2]==r && p[3]==r && p[4]==f && p[5]==f &&
        p[6]==r && p[7]==f && p[8]==r && p[9]==r && p[10]==f && p[11]==f)
        return r==f ? r : delayPair | (f<<15) | r;
    const unsigned offset=used;
    std::memcpy(exceptions+offset,p,sizeof(dUnit)*MAX_DTUPLE);
    used+=MAX_DTUPLE;
    return delayFull | offset;
}

#ifdef __CUDACC__
__host__ __device__ __forceinline__
#else
inline
#endif
dUnit unpackPin(unsigned code, unsigned slot, const dUnit* exceptions) {
    if (code<delayPair) return code;
    if (code>=delayFull) return exceptions[(code & 0x3fffffffu) + slot];
    // Bit i selects f for slots 1,4,5,7,10,11.
    const unsigned shift=((0xcb2u>>slot)&1u)*15u;
    return (code>>shift)&32767u;
}

struct PackedGate {
    size_t funcSer;
    Event* iPort[MAX_INPUT_PORT];
    unsigned changes[MAX_INPUT_PORT];
    unsigned total,anchor,longId;
    unsigned codes[MAX_INPUT_PORT];
    const dUnit* exceptions;
};

#ifdef __CUDACC__
__device__ __forceinline__ dUnit arcDelay(const gpu_GATE& gate, unsigned pin, unsigned slot) {
    return gate.dTable[pin*MAX_DTUPLE + slot];
}
__device__ __forceinline__ dUnit arcDelay(const PackedGate& gate, unsigned pin, unsigned slot) {
    return unpackPin(gate.codes[pin],slot,gate.exceptions);
}
#endif

class DelayUpload {
    static_assert(C_PARALLEL_LIMIT * MAX_DTABLE < (1u<<30));
    static_assert(sizeof(PackedGate)<sizeof(gpu_GATE));
    bool enabled=true,stats=false;
    std::vector<unsigned char> arity;
    std::unique_ptr<unsigned char[]> space;
    size_t gates=0,pins=0,constants=0,pairs=0,full=0;
    size_t raw=0,sent=0,rawTiles=0,packedTiles=0,packedGates=0,exceptionWords=0;

public:
    bool packed=false;
    const void* source=nullptr;
    size_t bytes=0;
    DelayUpload() {
        if (auto p=std::getenv("WAVE_DELAY")) {
            if ((*p!='0' && *p!='1') || p[1]) throw std::invalid_argument("WAVE_DELAY must be 0 or 1");
            enabled=*p=='1';
        }
        if (auto p=std::getenv("WAVE_DELAY_STATS")) stats=std::strcmp(p,"1")==0;
    }
    void init(const char* tables, size_t count) {
        if (!enabled && !stats) return;
        // Never read unused input pins or stale delay words in the host array.
        arity.resize(count);
        for (size_t i=0; i<count; ++i) {
            unsigned n=(unsigned char)tables[(i+1)*TRUTH_SIZE-1];
            if (n>MAX_INPUT_PORT) throw std::invalid_argument("delay codec arity");
            arity[i]=n;
        }
        constexpr size_t maxBytes=C_PARALLEL_LIMIT*(sizeof(PackedGate)+MAX_DTABLE*sizeof(dUnit));
        space.reset(new unsigned char[maxBytes]);
    }
    void encode(const gpu_GATE* input, size_t count, gpu_GATE* device, size_t longCount) {
        source=input;
        bytes=sizeof(gpu_GATE)*count;
        packed=false;
        if (!enabled && !stats) return;
        if (!space || count>C_PARALLEL_LIMIT || longCount>count)
            throw std::logic_error("delay codec tile");
        const size_t prefix=count*sizeof(PackedGate);
        auto exceptions=reinterpret_cast<dUnit*>(space.get()+prefix);
        const auto remote=reinterpret_cast<const dUnit*>(
                reinterpret_cast<const unsigned char*>(device)+prefix);
        unsigned used=0;
        for (size_t i=0; i<count; ++i) {
            const auto& src=input[i];
            const unsigned n=arity.at(src.funcSer);
            auto& dst=*new (space.get()+i*sizeof(PackedGate)) PackedGate{};
            dst.funcSer=src.funcSer;
            dst.total=src.total;
            dst.anchor=src.anchor;
            if (i<longCount) dst.longId=src.longId;
            dst.exceptions=remote;
            for (unsigned j=0; j<n; ++j) {
                dst.iPort[j]=src.iPort[j];
                dst.changes[j]=src.changes[j];
                const unsigned code=packPin(src.dTable+MAX_DTUPLE*j,exceptions,used);
                dst.codes[j]=code;
                if (stats) {
                    ++pins;
                    if (code<delayPair) ++constants;
                    else if (code<delayFull) ++pairs;
                    else ++full;
                }
            }
        }
        // One contiguous H2D copy, even for the exceptional case. The old
        // allocation is sufficient even when all six pins are irregular.
        const size_t compressed=prefix+used*sizeof(dUnit);
        if (enabled && compressed<bytes) {
            source=space.get();
            bytes=compressed;
            packed=true;
        }
        if (stats) {
            gates+=count;
            raw+=count*sizeof(gpu_GATE);
            sent+=bytes;
            if (packed) {++packedTiles; packedGates+=count; exceptionWords+=used;}
            else ++rawTiles;
        }
    }
    void report() const {
        if (stats) std::fprintf(stderr,
            "delay enabled=%d gates=%zu pins=%zu const=%zu pair=%zu full=%zu raw_bytes=%zu sent_bytes=%zu "
            "raw_tiles=%zu packed_tiles=%zu packed_gates=%zu exception_words=%zu raw_gate_bytes=%zu packed_gate_bytes=%zu\n",
            int(enabled),gates,pins,constants,pairs,full,raw,sent,rawTiles,packedTiles,
            packedGates,exceptionWords,sizeof(gpu_GATE),sizeof(PackedGate));
    }
};
} // namespace wave
