// Non-moving best-fit allocations in units of Event. Neighbours within a slab
// coalesce on last use. Empty-slab retention is independent of active storage.
#pragma once
#include "wave_pool.h"
#include <memory>
#include <set>

namespace wave {
inline size_t slab_bytes() {
    const char* s=std::getenv("WAVE_SLAB_KIB");
    if (!s) return size_t(2048)<<10;
    if (!*s) throw std::invalid_argument("empty WAVE_SLAB_KIB");
    size_t n=0;
    for (;*s;++s) {
        if (*s<'0'||*s>'9'||n>((SIZE_MAX>>10)-(*s-'0'))/10)
            throw std::invalid_argument("invalid WAVE_SLAB_KIB");
        n=n*10+(*s-'0');
    }
    return n<<10;
}

template<class T,class Device>
class Arena {
    struct Slab;
    struct Region { Slab* slab; size_t offset; };
    using FreeList=std::multimap<size_t,Region>;
    using Iterator=typename FreeList::iterator;
    struct Slab {
        T* base;
        size_t length;
        std::map<size_t,Iterator> gaps;
        Slab(T* p,size_t n):base(p),length(n){}
    };
    struct Lease { Region part; size_t length; };
    std::unordered_map<T*,Lease> leases;
    std::unordered_map<T*,std::unique_ptr<Slab>> slabs;
    FreeList freeList;
    std::set<Slab*> empty;
    size_t unit, idleLimit;
    Pool<T,Device> fallback;
    size_t requests=0, acquired=0, returned=0, joins=0, retries=0;
    size_t reserved=0, peakReserved=0, active=0, peakActive=0, idle=0;

    void insert(Slab* s,size_t offset,size_t n) {
        auto i=freeList.emplace(n,Region{s,offset});
        if (!s->gaps.emplace(offset,i).second) throw std::logic_error("duplicate gap");
    }
    void discard(Slab* s) {
        if (s->gaps.size()!=1 || s->gaps.begin()->second->first!=s->length)
            throw std::logic_error("discarding a nonempty slab");
        freeList.erase(s->gaps.begin()->second);
        if (empty.erase(s)) idle-=s->length;
        T* base=s->base;
        reserved-=s->length;
        slabs.erase(base);
        Device::release(base);
        ++returned;
    }
    void extend(size_t n) {
        size_t length=std::max(n,unit);
        T* ptr=Device::allocate(length*sizeof(T));
        if (!ptr) {
            ++retries;
            while (!empty.empty()) discard(*empty.begin());
            length=n;
            ptr=Device::allocate(n*sizeof(T));
        }
        if (!ptr) throw std::bad_alloc();
        ++acquired;
        reserved+=length;
        peakReserved=std::max(peakReserved,reserved);
        auto slab=std::make_unique<Slab>(ptr,length);
        auto s=slab.get();
        if (!slabs.emplace(ptr,std::move(slab)).second) throw std::logic_error("duplicate slab");
        insert(s,0,length);
    }
public:
    Arena(size_t bytes,size_t cache):unit(bytes/sizeof(T)),idleLimit(cache/sizeof(T)),fallback(cache){}
    ~Arena(){ drain(); }
    Arena(const Arena&)=delete;
    Arena& operator=(const Arena&)=delete;
    T* acquire(size_t n) {
        if (!unit) return fallback.acquire(n);
        if (!n||n>SIZE_MAX/sizeof(T)) throw std::length_error("invalid waveform size");
        ++requests;
        auto i=freeList.lower_bound(n);
        if (i==freeList.end()) { extend(n); i=freeList.lower_bound(n); }
        Region r=i->second;
        auto s=r.slab;
        if (empty.erase(s)) idle-=s->length;
        size_t len=i->first;
        s->gaps.erase(r.offset);
        freeList.erase(i);
        if (len>n) insert(s,r.offset+n,len-n);
        T* addr=s->base+r.offset;
        if (!leases.emplace(addr,Lease{r,n}).second) throw std::logic_error("duplicate lease");
        active+=n;
        peakActive=std::max(peakActive,active);
        return addr;
    }
    void release(T* ptr) {
        if (!unit) return fallback.release(ptr);
        auto pos=leases.find(ptr);
        if (pos==leases.end()) throw std::logic_error("unknown lease");
        auto lease=pos->second;
        leases.erase(pos);
        auto s=lease.part.slab;
        size_t start=lease.part.offset,n=lease.length;
        active-=n;
        auto next=s->gaps.lower_bound(start);
        if (next!=s->gaps.end() && start+n==next->first) {
            n+=next->second->first;
            freeList.erase(next->second);
            next=s->gaps.erase(next);
            ++joins;
        }
        if (next!=s->gaps.begin()) {
            auto prev=std::prev(next);
            if (prev->first+prev->second->first==start) {
                start=prev->first;
                n+=prev->second->first;
                freeList.erase(prev->second);
                s->gaps.erase(prev);
                ++joins;
            }
        }
        insert(s,start,n);
        if (n==s->length) {
            if (n>idleLimit-idle) discard(s);
            else {empty.insert(s); idle+=n;}
        }
    }
    // Shrink a live prefix without moving it. Release only the unused suffix
    // after GPU completion. No kernel may still write into this storage.
    size_t trim(T* ptr,size_t used) {
        if (!unit) return 0;
        auto& lease=leases.at(ptr);
        if (!used || used>lease.length) throw std::logic_error("invalid trim length");
        size_t saved=lease.length-used;
        if (saved<512) return 0;
        auto tail=lease.part;
        tail.offset+=used;
        lease.length=used;
        if (!leases.emplace(ptr+used,Lease{tail,saved}).second)
            throw std::logic_error("overlapping suffix");
        release(ptr+used);
        return saved*sizeof(T);
    }
    void drain() {
        if (!unit) return fallback.drain();
        leases.clear(); freeList.clear(); empty.clear();
        for (auto& kv:slabs) {Device::release(kv.first); ++returned;}
        slabs.clear();
        reserved=idle=active=0;
    }
    size_t live_count() const {return unit ? leases.size() : fallback.live_count();}
    size_t held_bytes() const {return reserved*sizeof(T);}
    size_t live_bytes() const {return active*sizeof(T);}
    void report(const char* path) const {
        if (!unit) return fallback.report(path);
        if (!path) return;
        auto f=std::fopen(path,"w");
        if (!f) throw std::runtime_error("arena stats");
        std::fprintf(f,"slab_bytes,idle_limit_bytes,requests,slab_allocs,slab_frees_before_drain,"
                       "coalesces,oom_retries,peak_reserved_bytes,peak_live_bytes,empty_bytes_at_cleanup,"
                       "live_at_cleanup,slabs_at_cleanup\n"
                       "%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n",
                  unit*sizeof(T),idleLimit*sizeof(T),requests,acquired,returned,joins,retries,
                  peakReserved*sizeof(T),peakActive*sizeof(T),idle*sizeof(T),leases.size(),slabs.size());
        if (std::fclose(f)) throw std::runtime_error("arena stats flush");
    }
};
}
