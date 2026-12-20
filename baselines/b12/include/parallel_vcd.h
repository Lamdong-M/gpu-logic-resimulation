// The upstream parser owns declarations and dumpvars. For large VCD bodies,
// split at line-start timestamps and merge per-history streams in file order.
#pragma once
#include "fast_vcd.h"
#include "fast_saif.h"
#include <algorithm>
#include <atomic>
#include <system_error>
#include <thread>

namespace wave::parallel_vcd {
using Streams = std::vector<EventList>;
using Indices = std::vector<unsigned>;

inline unsigned threads() {
    if (const char* opt = std::getenv("WAVE_VCD_THREADS")) {
        char* end;
        auto n = std::strtol(opt, &end, 10);
        if (*opt && !*end && n >= 0 && n <= 64) return unsigned(n);
    }
    return std::min(12u, std::thread::hardware_concurrency());
}

// Execute worker 0 on the caller. A failed launch runs that slice inline.
template<class Fn>
inline void parallel(unsigned n, Fn work) {
    std::vector<std::thread> pool;
    pool.reserve(n-1);
    std::vector<std::exception_ptr> failures(n);
    auto guarded=[&](unsigned i) {
        try {work(i);} catch (...) {failures[i]=std::current_exception();}
    };
    for (unsigned i=1; i<n; ++i) {
        try { pool.emplace_back(guarded, i); }
        catch (const std::system_error&) { guarded(i); }
    }
    guarded(0);
    for (auto& w : pool) w.join();
    for (auto& e:failures) if (e) std::rethrow_exception(e);
}

inline void append(EventList& s, tUnit time, char c) {
    unsigned value = c == '0' ? value0 : c == '1' ? value1 : c == 'x' ? valueX : valueZ;
    if (!s.empty() && s.back().t == time) s.pop_back();
    if (s.empty() || s.back().v != value) s.push_back({time, value});
}

// A slice starts just after '#', ends just after the next slice's '#' or EOF.
// A rejected slice leaves all real histories untouched for the serial parser.
inline bool parse(char* p, char* end, const std::vector<Indices>& table,
                  tUnit stop, Streams& out) {
    using namespace wave::vcd;
    while (p < end) {
        tUnit time = 0;
        while (p < end && unsigned(*p-'0') < 10)
            time = time*10 + (*p++ - '0');
        if (time > stop || p == end) break;
        if (!separator(*p++)) return false;
        while (p < end) {
            if (*p == '#') { ++p; break; }
            bool vec = *p == 'b';
            char* val = p + vec;
            ++p;
            if (vec) {
                while (p < end && *p != ' ') ++p;
                if (p == end) return false;
                ++p;
            }
            if (p == end || digit(*p) >= radix) return false;
            unsigned col = digit(*p);
            unsigned row = end-p == 1 || separator(p[1]) ? 0 : 1+digit(p[1]);
            if (row && (row > radix || (end-p > 2 && !separator(p[2])))) return false;
            auto& ids = table[row*radix+col];
            if (ids.empty()) return false;
            if (ids.size()==1) {
                append(out[ids[0]], time, *val);
            } else {
                if (!vec || size_t(p-val-1)>ids.size()) return false;
                size_t pad = ids.size() - (p-val-1);
                char ext = *val == '1' ? '0' : *val;
                size_t i = 0;
                for (; i<pad; ++i) append(out[ids[i]], time, ext);
                for (; i<ids.size(); ++i) append(out[ids[i]], time, *val++);
            }
            p += row ? 2 : 1;
            if (p < end) ++p;  // optional final newline
        }
    }
    return true;
}

inline bool body(char* cursor, char* end,
                 const std::unordered_map<std::string, Wire*>& symbols, tUnit stop,tUnit on,bool reduce) {
    using namespace wave::vcd;
    unsigned n = threads();
    if (!end || n<2 || end-cursor < (2<<20)) return false;
    std::vector<Indices> table(radix*(radix+1));
    std::unordered_map<tHistory*, unsigned> lookup;
    std::vector<tHistory*> histories;
    for (const auto& [key, wire] : symbols) {
        if (!wire || key.empty() || key.size()>2 || digit(key[0]) >= radix ||
            (key.size()==2 && digit(key[1]) >= radix)) return false;
        auto& ids = table[(key.size()==1 ? 0 : 1+digit(key[1]))*radix+digit(key[0])];
        auto add = [&](tHistory* h) {
            auto [it, fresh] = lookup.emplace(h, histories.size());
            if (fresh) histories.push_back(h);
            ids.push_back(it->second);
        };
        if (auto* s = dynamic_cast<sWire*>(wire)) add(s->getHis());
        else if (auto* m = dynamic_cast<mWire*>(wire))
            for (size_t i=0; i<m->getSize(); ++i) add((*m)[i]);
        else return false;
    }
    std::vector<char*> cuts{cursor};
    for (unsigned i=1; i<n; ++i) {
        char* p = cursor+(end-cursor)*i/n;
        while (p < end && (*p!='#' || p[-1]!='\n')) ++p;
        if (p < end && p+1 > cuts.back()) cuts.push_back(p+1);
    }
    n = cuts.size();
    cuts.push_back(end);
    std::vector<Streams> parts(n, Streams(histories.size()));
    std::atomic<bool> ok{true};
    parallel(n, [&](unsigned i) {
        if (!parse(cuts[i], cuts[i+1], table, stop, parts[i])) ok = false;
    });
    if (!ok) return false;
    std::atomic<size_t> next{0};
    parallel(n, [&](unsigned) {
        for (;;) {
            size_t k = next.fetch_add(32);
            if (k>=histories.size()) break;
            for (size_t j=k; j<std::min(k+32,histories.size()); ++j) {
                auto& h=*histories[j];
                for (auto& chunk : parts) h.appendInput(chunk[j]);
                if (reduce) h.inputTotals=durations(h,on,stop);
            }
        }
    });
    return true;
}
} // namespace wave::parallel_vcd
