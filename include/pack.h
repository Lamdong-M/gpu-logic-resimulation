// gather completed waveforms into bounded batches, leaving on-device
// destinations owned by the same pool as the input waveforms. Called only after overflow retries.
#pragma once
#include <cstring>
#include <memory>
#include <vector>
#include <chrono>

namespace wave {
inline size_t staging_bytes() {
    const char *s=std::getenv("WAVE_PACK_KIB");
    if (!s) return 8192u*1024;
    size_t value=0;
    if (!*s) throw std::invalid_argument("empty WAVE_PACK_KIB");
    for (; *s; ++s) {
        if (*s<'0'||*s>'9'||value>((SIZE_MAX>>10)-(*s-'0'))/10)
            throw std::invalid_argument("invalid WAVE_PACK_KIB");
        value=value*10+(*s-'0');
    }
    return value<<10;
}

struct ReturnBuffer {
    size_t cap=staging_bytes()/sizeof(Event);
    size_t reserved=0;
    std::unique_ptr<Event[]> host;
    Event* device=nullptr;
    std::vector<size_t> offsets;
#ifdef WAVE_PROFILE
    size_t groups=0, direct=0, payload=0, metadata=0, pack_peak=0;
    double launch_ms=0, dma_ms=0, unpack_ms=0, offset_ms=0, gather_ms=0;
#endif
    // On allocation failure, keep using the blocking path.
    bool ensure(size_t need) {
        if (need<=reserved) return true;
        if (device) Cuda::release(device);
        device=nullptr;
        host.reset();
        reserved=0;
        auto next=std::min(cap, std::max(need, size_t(65536)));
        host.reset(new(std::nothrow) Event[next]);
        if (host) device=Cuda::allocate(next*sizeof(Event));
        if (!device) {
            host.reset();
            cap=0;
            return false;
        }
        reserved=next;
#ifdef WAVE_PROFILE
        pack_peak=std::max(pack_peak,next*sizeof(Event));
#endif
        return true;
    }
    void clear() {
        if (device) Cuda::release(device);
        device=nullptr;
        host.reset();
        reserved=0;
#ifdef WAVE_PROFILE
        auto f=std::fopen("pack.csv","w");
        if (!f) throw std::runtime_error("open pack.csv");
        std::fprintf(f,"packed_groups,direct_waves,payload_bytes,offset_bytes,peak_staging_each_bytes,"
                       "launch_wait_ms,device_pack_ms,payload_d2h_ms,restore_ms,offset_h2d_ms\n"
                       "%zu,%zu,%zu,%zu,%zu,%.6f,%.6f,%.6f,%.6f,%.6f\n",
                     groups,direct,payload,metadata,pack_peak,launch_ms,gather_ms,dma_ms,unpack_ms,offset_ms);
        std::fclose(f);
#endif
    }
};
}
