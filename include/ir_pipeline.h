// One producer reads only the mapped static IR and the immutable arity table.
// A slot cannot be recycled before the consumer has finished binding its IDs.
#pragma once
#include <array>
#include <algorithm>
#include <functional>
#include <charconv>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <system_error>
#include <vector>

namespace wave {
inline unsigned pipelineMode() {
    const char* p=std::getenv("WAVE_PIPE");
    if (!p) return 3;
    if (*p<'0' || *p>'3' || p[1]) throw std::invalid_argument("WAVE_PIPE must be 0..3");
    return unsigned(*p-'0');
}

struct StaticBatch {
    std::vector<size_t> pop, drop, add;
    // Records of [function, input IDs, output ID, 12 delay words per pin].
    // Only live gates are stored. No device addresses cross the thread boundary.
    std::vector<unsigned> words;
    size_t gates=0;
    char* end=nullptr;
};

class IRPipeline {
    static constexpr size_t depth=8;
    std::array<StaticBatch,depth> slots;
    std::thread worker;
    std::mutex mutex;
    std::condition_variable changed;
    std::exception_ptr error;
    size_t ready=0, released=0;
    bool cancelled=false;
    const char* limit=nullptr;
    size_t signals=0;

    unsigned number(char*& p) const {
        unsigned x;
        auto r=std::from_chars(p,limit,x);
        if (r.ec!=std::errc{} || r.ptr==limit || (*r.ptr!=' ' && *r.ptr!='\n'))
            throw std::invalid_argument("invalid or truncated IR number");
        p=const_cast<char*>(r.ptr)+1;
        return x;
    }
    unsigned id(char*& p) const {
        unsigned v=number(p);
        if (v<4 || v-4>=signals) throw std::invalid_argument("invalid IR wire ID");
        return v;
    }
    void list(char*& p,std::vector<size_t>& out) const {
        unsigned n=number(p);
        if (n>signals) throw std::invalid_argument("invalid IR wire count");
        out.clear();
        out.reserve(n);
        for (unsigned i=0; i<n; ++i) out.push_back(id(p));
    }
    void parse(StaticBatch& b,char*& p,const std::vector<char>& arities) const {
        list(p,b.pop);
        list(p,b.drop);
        list(p,b.add);
        b.words.clear();
        b.gates=0;
        for (size_t i=0; i<C_PARALLEL_LIMIT; ++i) {
            char* token=p;
            unsigned f=number(p);
            if (f>=arities.size()) {
                // Verify a run of identical tokens in logarithmically many
                // memcmp calls. Never cross a batch boundary or the mmap.
                size_t width=p-token, run=1;
                while (i+1<C_PARALLEL_LIMIT) {
                    size_t step=std::min(run,C_PARALLEL_LIMIT-i-1);
                    size_t bytes=step*width;
                    if (bytes>size_t(limit-p) || std::memcmp(token,p,bytes)) break;
                    p+=bytes;
                    i+=step;
                    run+=step;
                }
                continue;
            }
            if (i!=b.gates) throw std::invalid_argument("non-trailing GPU padding");
            ++b.gates;
            unsigned n=arities[f];
            b.words.push_back(f);
            for (unsigned j=0;j<=n;++j) b.words.push_back(id(p));
            for (unsigned j=0;j<n*MAX_DTUPLE;++j) b.words.push_back(number(p));
        }
        if (!b.gates) throw std::invalid_argument("empty GPU batch");
        b.end=p;
    }
    void produce(char* p,size_t count,const std::vector<char>& arities) {
        try {
            for (size_t i=0;i<count;++i) {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock,[&]{return cancelled || i-released<depth;});
                if (cancelled) return;
                lock.unlock();
                parse(slots[i%depth],p,arities);
                lock.lock();
                ++ready;
                changed.notify_one();
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            error=std::current_exception();
            changed.notify_one();
        }
    }
public:
    ~IRPipeline() {
        if (!active()) return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            cancelled=true;
            changed.notify_one();
        }
        worker.join();
    }
    bool active() const {return worker.joinable();}
    void start(char* p,const char* end,size_t count,size_t wires,const std::vector<char>& table) {
        if (!(pipelineMode()&1) || !count) return;
        limit=end;
        signals=wires;
        try {worker=std::thread(&IRPipeline::produce,this,p,count,std::cref(table));}
        catch (const std::system_error&) {} // keep the original synchronous parser
    }
    const StaticBatch& front() {
        std::unique_lock<std::mutex> lock(mutex);
        changed.wait(lock,[&]{return error || ready>released;});
        if (error) std::rethrow_exception(error);
        return slots[released%depth];
    }
    void pop() {
        std::lock_guard<std::mutex> lock(mutex);
        ++released;
        changed.notify_one();
    }
};
} // namespace wave
