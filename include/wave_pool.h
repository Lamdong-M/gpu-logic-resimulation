// Host-side owner of time-ordered waveform buffers. Size keys count Events.
// All calls are on the dispatcher thread after the preceding batch's blocking
// D2H. Reuse with multiple streams would require additional synchronization.
#pragma once
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstdio>
#include <limits>
#include <map>
#include <stdexcept>
#include <unordered_map>
#include <vector>

namespace wave {

inline size_t budget_bytes() {
    const char* env = std::getenv("WAVE_CACHE_MIB");
    if (!env) return 8u << 20;
    if (!*env) throw std::invalid_argument("empty WAVE_CACHE_MIB");
    size_t value = 0;
    constexpr size_t max_mib = SIZE_MAX >> 20;
    for (; *env; ++env) {
        if (*env < '0' || *env > '9' || value > (max_mib - (*env-'0'))/10)
            throw std::invalid_argument("invalid WAVE_CACHE_MIB");
        value = 10*value + (*env-'0');
    }
    return value << 20;
}

inline size_t grow(size_t n) {
    const size_t extra = std::max<size_t>(1,n/2);
    if (n > SIZE_MAX-extra) throw std::overflow_error("waveform growth");
    return n+extra;
}

struct Stats {
    size_t requests=0, hits=0, evicted=0, bypass=0, retries=0;
    size_t idle=0, peak_idle=0, peak_active_count=0, peak_slack=0;
};

// Device::allocate returns nullptr only on OOM. All sizes passed to Device
// are bytes. Cache holds actual capacities, never rounded logical lengths.
template<class T, class Device>
class Pool {
    struct Block { size_t capacity, requested; };
    const size_t limit;
    std::map<size_t, std::vector<T*>> idle;
    std::unordered_map<T*,Block> active;
    size_t slack=0;
    Stats stats_;

    T* take(typename decltype(idle)::iterator bin) {
        T* ptr = bin->second.back();
        bin->second.pop_back();
        stats_.idle -= bin->first*sizeof(T);
        if (bin->second.empty()) idle.erase(bin);
        return ptr;
    }
    void drop_largest() {
        Device::release(take(std::prev(idle.end())));
        ++stats_.evicted;
    }
public:
    explicit Pool(size_t byte_limit) : limit(byte_limit) {}
    Pool(const Pool&)=delete;
    Pool& operator=(const Pool&)=delete;
    ~Pool() { drain(); }

    T* acquire(size_t n) {
        if (n==0 || n>SIZE_MAX/sizeof(T)) throw std::length_error("invalid waveform length");
        ++stats_.requests;
        T* ptr = nullptr;
        size_t capacity=n;
        auto bin=idle.lower_bound(n);
        // Smallest fit with at most 25% padding (exact for 1..3 elements).
        if (bin!=idle.end() && bin->first-n <= n/4) {
            capacity=bin->first;
            ptr=take(bin);
            ++stats_.hits;
        } else {
            ptr=Device::allocate(n*sizeof(T));
            if (!ptr && !idle.empty()) {
                ++stats_.retries;
                while (!idle.empty()) drop_largest();
                ptr=Device::allocate(n*sizeof(T));
            }
            if (!ptr) throw std::bad_alloc();
        }
        if (!active.emplace(ptr,Block{capacity,n}).second)
            throw std::logic_error("duplicate live GPU pointer");
        slack+=(capacity-n)*sizeof(T);
        stats_.peak_slack=std::max(slack,stats_.peak_slack);
        stats_.peak_active_count=std::max(active.size(),stats_.peak_active_count);
        return ptr;
    }

    void release(T* ptr) {
        const auto it=active.find(ptr);
        if (it==active.end()) throw std::logic_error("unknown or already released waveform");
        const auto b=it->second;
        active.erase(it);
        slack-=(b.capacity-b.requested)*sizeof(T);
        const size_t bytes=b.capacity*sizeof(T);
        // Prefer small waveforms: they save more calls per resident byte.
        while (bytes<=limit && stats_.idle>limit-bytes && !idle.empty()
               && idle.rbegin()->first>b.capacity) drop_largest();
        if (bytes>limit-stats_.idle) {
            ++stats_.bypass;
            Device::release(ptr);
            return;
        }
        idle[b.capacity].push_back(ptr);
        stats_.idle+=bytes;
        stats_.peak_idle=std::max(stats_.peak_idle,stats_.idle);
    }

    void drain() {
        for (const auto& entry:active) Device::release(entry.first);
        active.clear();
        for (const auto& bin:idle)
            for (auto ptr:bin.second) Device::release(ptr);
        idle.clear();
        stats_.idle=0;
        slack=0;
    }
    size_t live_count() const { return active.size(); }
    const Stats& stats() const { return stats_; }
    void report(const char* file) const {
        if (!file) return;
        FILE* f=std::fopen(file,"w");
        if (!f) throw std::runtime_error("cannot open WAVE_STATS");
        auto s=stats_;
        std::fprintf(f,"budget_bytes,requests,hits,evictions,bypasses,oom_retries,"
                     "peak_idle_bytes,peak_active_count,peak_padding_bytes,idle_at_cleanup,live_at_cleanup\n"
                     "%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n",
                     limit,s.requests,s.hits,s.evicted,s.bypass,s.retries,
                     s.peak_idle,s.peak_active_count,s.peak_slack,s.idle,active.size());
        if (std::fclose(f)) throw std::runtime_error("cannot save WAVE_STATS");
    }
};
}
