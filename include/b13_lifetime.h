// Host-side allocation of GPU event ranges. A signal owns its descriptor
// from acquire until the IR pop. The dispatch thread is the sole writer.
// No waveform moves and no mapped input needs a look-ahead pass.
#pragma once
#include "wave_arena.h"
#include <array>
#include <cstring>
#include <deque>

namespace wave {
inline bool useLifetime() {
    const char* v=std::getenv("WAVE_LIFETIME");
    if (!v) return true;
    if ((*v!='0' && *v!='1') || v[1]) throw std::invalid_argument("WAVE_LIFETIME must be 0 or 1");
    return *v=='1';
}

template<class T,class Device>
class LifetimeArena {
    static_assert(sizeof(size_t)==8);
    // A slab is a chain of disjoint event intervals. Its first node always
    // survives a merge. Free nodes also belong to an intrusive size list.
    struct Block {
        T* address;
        size_t length;
        Block *left,*right;
        Block *next,**back; // back==nullptr for an allocated interval
        size_t index;       // index in slabs, used only by the first node
    };
public:
    // Internal non-owning token. ShortWaves is the single owner. Copies are
    // invalid after release, replacement or drain, even if the address is reused.
    struct Lease { T* address; Block* block; };
private:
    size_t unit, idleLimit;
    Arena<T,Device> legacy;
    bool enabled;
    std::deque<Block> nodes; // references stay stable across growth
    Block* recycled=nullptr;
    std::vector<Block*> slabs;
    // Row 0 covers 1..63, then one row per power of two, 64 bins per row.
    // Only the index is rounded; a live waveform occupies its exact length.
    std::array<Block*,64*64> heads{};
    std::array<uint64_t,64> columns{};
    uint64_t rows=0;
    size_t requests=0, acquired=0, returned=0, joins=0, retries=0;
    size_t reserved=0, peakReserved=0, active=0, peakActive=0, idle=0, live=0;

    static unsigned key(size_t n) {
        if (n<64) return unsigned(n);
        const unsigned shift=57u-unsigned(__builtin_clzll(n));
        return (shift<<6)+unsigned(n>>shift);
    }
    Block* fresh() {
        if (!recycled) return &nodes.emplace_back();
        Block* p=recycled;
        recycled=p->next;
        return p;
    }
    void recycle(Block* b) {
        b->next=recycled;
        recycled=b;
    }
    void link(Block* b) {
        unsigned k=key(b->length);
        b->back=&heads[k];
        b->next=heads[k];
        if (b->next) b->next->back=&b->next;
        heads[k]=b;
        columns[k>>6]|=uint64_t(1)<<(k&63);
        rows|=uint64_t(1)<<(k>>6);
    }
    void unlink(Block* b) {
        *b->back=b->next;
        if (b->next) b->next->back=b->back;
        b->back=nullptr;
        unsigned k=key(b->length);
        if (!heads[k]) {
            columns[k>>6]&=~(uint64_t(1)<<(k&63));
            if (!columns[k>>6]) rows&=~(uint64_t(1)<<(k>>6));
        }
    }
    Block* find(size_t n) const {
        unsigned k=key(n);
        // Only the first bin can hold undersized intervals. Limit the
        // common-case probe. Before growing, exhaust it to avoid false OOM.
        Block* p=heads[k];
        for (int i=0;i<4 && p;++i,p=p->next)
            if (p->length>=n) return p;
        ++k;
        unsigned r=k>>6;
        uint64_t cols=columns[r] & (~uint64_t(0)<<(k&63));
        if (!cols) {
            uint64_t mask=rows & (~uint64_t(0)<<(r+1));
            if (!mask) {
                while (p && p->length<n) p=p->next;
                return p;
            }
            r=unsigned(__builtin_ctzll(mask));
            cols=columns[r];
        }
        return heads[(r<<6)+unsigned(__builtin_ctzll(cols))];
    }
    void discard(Block* b) {
        Device::release(b->address);
        slabs[b->index]=slabs.back();
        slabs[b->index]->index=b->index;
        slabs.pop_back();
        reserved-=b->length;
        ++returned;
        recycle(b);
    }
    Block* extend(size_t n) {
        // Reserve all metadata before transferring ownership from Device.
        if (slabs.size()==slabs.capacity()) slabs.reserve(2*slabs.size()+8);
        Block* b=fresh();
        size_t capacity=std::max(n,unit);
        T* address=Device::allocate(capacity*sizeof(T));
        if (!address) {
            ++retries;
            for (size_t i=slabs.size();i && idle;) {
                Block* s=slabs[--i];
                if (!s->right && s->back) {
                    unlink(s);
                    idle-=s->length;
                    discard(s);
                }
            }
            address=Device::allocate(n*sizeof(T));
            capacity=n;
        }
        if (!address) {recycle(b); throw std::bad_alloc();}
        *b={address,capacity,nullptr,nullptr,nullptr,nullptr,slabs.size()};
        slabs.push_back(b);
        ++acquired;
        reserved+=capacity;
        peakReserved=std::max(peakReserved,reserved);
        return b;
    }
    Block* split(Block* b,size_t n) {
        Block* tail=fresh();
        *tail={b->address+n,b->length-n,b,b->right,nullptr,nullptr,0};
        if (tail->right) tail->right->left=tail;
        b->length=n;
        b->right=tail;
        return tail;
    }
    void mergeRight(Block* b) {
        Block* r=b->right;
        b->length+=r->length;
        b->right=r->right;
        if (b->right) b->right->left=b;
        recycle(r);
        ++joins;
    }
    void put(Block* b) {
        if (b->right && b->right->back) {
            unlink(b->right);
            mergeRight(b);
        }
        if (b->left && b->left->back) {
            b=b->left;
            unlink(b);
            mergeRight(b);
        }
        if (!b->left && !b->right) {
            if (b->length>idleLimit-idle) {discard(b); return;}
            idle+=b->length;
        }
        link(b);
    }
    static Block* check(Lease e) {
        Block* b=e.block;
        if (!b || b->address!=e.address || b->back) throw std::logic_error("invalid waveform lease");
        return b;
    }
public:
    LifetimeArena(size_t bytes,size_t cache)
        : unit(bytes/sizeof(T)),idleLimit(cache/sizeof(T)),legacy(bytes,cache),enabled(useLifetime() && unit) {}
    ~LifetimeArena() {drain();}
    LifetimeArena(const LifetimeArena&)=delete;
    LifetimeArena& operator=(const LifetimeArena&)=delete;
    Lease take(size_t n) {
        if (!enabled) return {legacy.acquire(n),nullptr};
        if (!n || n>SIZE_MAX/sizeof(T)) throw std::length_error("invalid waveform size");
        ++requests;
        Block* b=find(n);
        if (b) {
            unlink(b);
            if (!b->left && !b->right) idle-=b->length;
        } else b=extend(n);
        if (b->length!=n) link(split(b,n));
        ++live;
        active+=n;
        peakActive=std::max(peakActive,active);
        return {b->address,b};
    }
    void release(Lease e) {
        if (!enabled) return legacy.release(e.address);
        Block* b=check(e);
        active-=b->length;
        --live;
        put(b);
    }
    size_t trim(Lease e,size_t used) {
        if (!enabled) return legacy.trim(e.address,used);
        Block* b=check(e);
        if (!used || used>b->length) throw std::logic_error("invalid trim length");
        size_t saved=b->length-used;
        if (saved<512) return 0;
        put(split(b,used));
        active-=saved;
        return saved*sizeof(T);
    }
    size_t live_count() const {return enabled ? live : legacy.live_count();}
    size_t live_bytes() const {return enabled ? active*sizeof(T) : legacy.live_bytes();}
    size_t held_bytes() const {return enabled ? reserved*sizeof(T) : legacy.held_bytes();}
    void drain() {
        if (!enabled) return legacy.drain();
        for (auto s:slabs) Device::release(s->address);
        slabs.clear();
        nodes.clear();
        recycled=nullptr;
        heads.fill(nullptr);
        columns.fill(0);
        rows=live=active=idle=reserved=0;
    }
    void report(const char* path) const {
        if (!enabled) return legacy.report(path);
        if (!path) return;
        auto f=std::fopen(path,"w");
        if (!f) throw std::runtime_error("arena stats");
        std::fprintf(f,"slab_bytes,idle_limit_bytes,requests,slab_allocs,slab_frees_before_drain,"
                    "coalesces,oom_retries,peak_reserved_bytes,peak_live_bytes,empty_bytes_at_cleanup,"
                    "live_at_cleanup,slabs_at_cleanup\n"
                    "%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n",
                    unit*sizeof(T),idleLimit*sizeof(T),requests,acquired,returned,joins,retries,
                    peakReserved*sizeof(T),peakActive*sizeof(T),idle*sizeof(T),live,slabs.size());
        if (std::fclose(f)) throw std::runtime_error("arena stats flush");
    }
};
}
