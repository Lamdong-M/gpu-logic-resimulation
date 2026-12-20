// Stage many short primary input histories in one transfer; leave each
// destination under the arena's ownership. Both descriptor and payload
// storage are aligned and reused across all batches.
#pragma once
namespace wave {
struct UploadRange { Event* dst; unsigned base, count; };
struct Upload {
    static constexpr size_t capacity=(1024*1024)/sizeof(Event);
    static constexpr size_t maxRanges=10000;
    std::vector<UploadRange> descriptors;
    std::vector<Event> payload;
    Event* device=nullptr;
    bool enabled=true;
#ifdef WAVE_PROFILE
    size_t groups=0,packed=0,individual=0,bytes=0;
#endif
    Upload() {
        if (const char* flag=std::getenv("WAVE_UPLOAD")) enabled=std::strcmp(flag,"0")!=0;
        if (enabled) {payload.reserve(capacity);descriptors.reserve(maxRanges);}
    }
    void send();
    void add(Event*,const Event*,size_t);
    void clear() {
        if (!descriptors.empty()) throw std::logic_error("unconsumed uploads");
        if (device) Cuda::release(device);
        device=nullptr;
    }
};
}
