// short waveforms share fixed-size slots. A dense array indexed by IR
// signal ID stores the lease, so valid IDs never need an associative lookup.
// All activity is on the dispatcher after the previous tile has completed.
#pragma once
#include "b13_lifetime.h"
#include <array>
#include <cstring>

namespace wave {
template<class T, class Device>
class ShortWaves {
    static constexpr unsigned classes=5; // 4, 8, 16, 32, 64 events
    static constexpr unsigned large=classes;
    using LargeArena=LifetimeArena<T,Device>;
    using Lease=typename LargeArena::Lease;
    struct Entry : Lease { unsigned bin=large; };
    struct Bucket {
        std::vector<T*> slots;
        size_t pages=0;
    };
    LargeArena arena;
    std::array<Bucket,classes> bins;
    std::vector<Entry> entries;
    size_t count=0,shortCount=0,shortBytes=0,requests=0;
    bool enabled;
    void putBack(Entry e) {
        if (e.bin==large) arena.release(e);
        else bins[e.bin].slots.push_back(e.address);
    }
    Entry obtain(size_t n) {
        ++requests;
        if (!n) throw std::length_error("empty waveform");
        if (!enabled || n>64) return {arena.take(n),large};
        unsigned b=0;
        while ((4u<<b)<n) ++b;
        auto& bin=bins[b];
        if (bin.slots.empty()) {
            constexpr size_t events=4096;
            constexpr size_t bytes=events*sizeof(T);
            const size_t width=4u<<b;
            const size_t slots=events/width;
            // Reserve all possible return slots before acquiring the page.
            bin.slots.reserve((bin.pages+1)*slots);
            T* page;
            try { page=arena.take(events).address; }
            catch (const std::bad_alloc&) { return {arena.take(n),large}; }
            for (size_t i=0; i<events; i+=width) bin.slots.push_back(page+i);
            shortBytes+=bytes;
            ++bin.pages;
        }
        ++shortCount;
        T* result=bin.slots.back();
        bin.slots.pop_back();
        return {{result,nullptr},b};
    }
public:
    ShortWaves(size_t slab,size_t cache,bool useBins)
        : arena(slab,cache),enabled(useBins && slab!=0) {}
    void init(size_t signals) {
        if (!entries.empty() || signals>SIZE_MAX-4) throw std::logic_error("invalid signal count");
        entries.resize(signals+4);
    }
    T* acquire(size_t id,size_t n) {
        auto& slot=entries.at(id);
        if (slot.address) throw std::logic_error("duplicate signal");
        slot=obtain(n);
        ++count;
        return slot.address;
    }
    T* at(size_t id) const {
        T* p=entries.at(id).address;
        if (!p) throw std::logic_error("inactive signal");
        return p;
    }
    void release(size_t id) {
        auto& e=entries.at(id);
        if (!e.address) throw std::logic_error("inactive signal");
        putBack(e);
        e={};
        --count;
    }
    // IR wire IDs start at 4. Slot 0 owns the replacement during D2D.
    void replace(size_t id) {
        if (id<4 || !at(0)) throw std::logic_error("invalid replacement");
        release(id);
        entries[id]=entries[0];
        entries[0]={};
    }
    size_t trim(size_t id,size_t used) {
        auto e=entries.at(id);
        if (!e.address || !used) throw std::logic_error("invalid prefix");
        if (e.bin==large) return arena.trim(e,used);
        if (used>(4u<<e.bin)) throw std::logic_error("prefix exceeds slot");
        return 0;
    }
    void report(const char* path) const {
        arena.report(path);
        if (!path) return;
        auto f=std::fopen("short.csv","w");
        if (!f) throw std::runtime_error("short.csv");
        std::fprintf(f,"requests,short_requests,short_page_bytes,live_signals\n%zu,%zu,%zu,%zu\n",
                     requests,shortCount,shortBytes,count);
        if (std::fclose(f)) throw std::runtime_error("short.csv flush");
    }
    void drain() {
        size_t pages=0,liveLarge=0,liveShort=0,freeSlots=0;
        for (unsigned i=0;i<classes;++i) {
            pages+=bins[i].pages;
            freeSlots+=bins[i].slots.size();
            liveShort+=bins[i].pages*(4096/(4u<<i));
        }
        for (auto e:entries) if (e.address && e.bin==large) ++liveLarge;
        if (arena.live_count()!=pages+liveLarge || liveShort+liveLarge!=freeSlots+count)
            throw std::logic_error("waveform ownership mismatch");
        arena.drain();
        entries.clear();
        for (auto& b:bins) b={};
        count=shortCount=shortBytes=requests=0;
    }
};
inline bool useBins() {
    const char* s=std::getenv("WAVE_SHORT");
    return !s || std::strcmp(s,"0")!=0;
}
} // namespace wave
