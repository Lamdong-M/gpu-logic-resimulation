// Included inside wave::parallel_vcd after append(). The VCD mapping stays
// alive and read-only until both the indexers and all transpose jobs finish.
inline bool vectorEnabled() {
    const char* opt = std::getenv("WAVE_VECTOR");
    if (!opt || !std::strcmp(opt,"1")) return true;
    if (!std::strcmp(opt,"0")) return false;
    throw std::invalid_argument("WAVE_VECTOR must be 0 or 1");
}

struct BusValue {
    tUnit tick;
    const char* text;
    size_t pad;
};
using BusIndex = std::vector<std::vector<BusValue>>;
using BusFlags = std::vector<unsigned char>;

inline BusFlags privateBuses(const std::vector<Indices>& table, size_t bits) {
    // A history may be shared by multiple identifiers or multiple bits of
    // one identifier. Preserve source order for *every* such write.
    BusFlags seen(bits), eligible(table.size());
    for (const auto& ids:table)
        for (unsigned id:ids) seen[id] = seen[id] ? 2 : 1;
    for (size_t k=0; k<table.size(); ++k) {
        const auto& ids=table[k];
        if (ids.size()>=4 && std::all_of(ids.begin(),ids.end(),[&](unsigned id){return seen[id]==1;}))
            eligible[k]=1;
    }
    return eligible;
}

struct BusJob {
    size_t symbol, first, count, records;
};
constexpr size_t busLanes=16;
inline std::vector<BusJob> busJobs(const std::vector<Indices>& table, const BusFlags& eligible,
                                   const std::vector<BusIndex>& slices) {
    std::vector<BusJob> jobs;
    for (size_t k=0; k<eligible.size(); ++k) if (eligible[k]) {
        size_t records=0;
        for (const auto& slice:slices) records+=slice[k].size();
        if (records) for (size_t pos=0;pos<table[k].size();pos+=busLanes)
            jobs.push_back({k,pos,std::min(busLanes,table[k].size()-pos),records});
    }
    std::sort(jobs.begin(),jobs.end(),[](const auto& a,const auto& b){
        return a.records*a.count>b.records*b.count;
    });
    return jobs;
}

inline unsigned changedMask(const char* row, const char* prior, size_t width) {
#if defined(__SSE2__)
    // Both point to complete 16-byte *local* rows. Never overread mmap input.
    auto x=_mm_loadu_si128(reinterpret_cast<const __m128i*>(row));
    auto y=_mm_loadu_si128(reinterpret_cast<const __m128i*>(prior));
    const unsigned same=_mm_movemask_epi8(_mm_cmpeq_epi8(x,y));
    return (~same)&((1u<<width)-1);
#else
    unsigned mask=0;
    for (unsigned i=0;i<width;++i) mask|=unsigned(row[i]!=prior[i])<<i;
    return mask;
#endif
}

struct Transpose {
    EventList scratch[busLanes];
    void run(const BusJob& job, const Indices& ids, const std::vector<BusIndex>& slices,
             const std::vector<tHistory*>& histories) {
        // Bound temporary memory even for a bus written millions of times.
        constexpr size_t batch=2048;
        for (size_t i=0;i<job.count;++i) {
            scratch[i].clear();
            scratch[i].reserve(std::min(job.records,batch));
        }
        auto flush=[&](bool last) {
            for (size_t i=0;i<job.count;++i) {
                auto& history=*histories[ids[job.first+i]];
                // Exact final allocation leaves room for the upload sentinel.
                // Earlier batches retain geometric growth for very long buses.
                if (last && !scratch[i].empty())
                    history.reserveInput(history.size()+scratch[i].size()+1);
                history.appendInput(scratch[i]);
                scratch[i].clear();
            }
        };
        size_t pending=0;
        alignas(16) char prior[busLanes]={};
        for (const auto& slice:slices) {
            for (const auto& item:slice[job.symbol]) {
                if (pending==batch) {flush(false); pending=0;}
                alignas(16) char row[busLanes]={};
                if (item.pad<=job.first) {
                    const char* p=item.text+(job.first-item.pad);
                    if (job.count==busLanes) std::memcpy(row,p,busLanes);
                    else std::memcpy(row,p,job.count);
                } else {
                    size_t n=std::min(job.count,item.pad-job.first);
                    std::memset(row,*item.text=='1'?'0':*item.text,n);
                    if (n<job.count) std::memcpy(row+n,item.text,job.count-n);
                }
                unsigned mask=changedMask(row,prior,job.count);
                while (mask) {
                    unsigned lane=__builtin_ctz(mask);
                    append(scratch[lane],item.tick,row[lane]);
                    mask&=mask-1;
                }
                std::memcpy(prior,row,busLanes);
                ++pending;
            }
        }
        if (pending) flush(true);
    }
};
