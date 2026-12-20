// CPU-only scheduler for the independent gates of one tail batch. The parser
// owns all gates and histories and may release them as soon as run() returns.
#pragma once
#include "Gate.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <mutex>
#include <stdexcept>
#include <thread>
#include <vector>

namespace wave {

class TailPool {
    static unsigned threadLimit() {
        const char* s=std::getenv("WAVE_TAIL_THREADS");
        if (!s) {
            unsigned n=std::thread::hardware_concurrency();
            return std::min(16u, std::max(1u,n));
        }
        if (!*s) throw std::invalid_argument("empty WAVE_TAIL_THREADS");
        unsigned n=0;
        for (; *s; ++s) {
            if (*s<'0' || *s>'9' || (n=n*10+(*s-'0'))>64)
                throw std::invalid_argument("WAVE_TAIL_THREADS must be in [0,64]");
        }
        return n;
    }

    const unsigned limit=threadLimit(); // includes the calling thread
    struct Task { Gate* gate; size_t cost; };
    std::vector<Task> order;
    std::vector<size_t> boundaries;
    std::function<void(Gate*)> simulate;
    std::atomic<size_t> next{0};
    std::vector<std::thread> workers;
    std::mutex mutex;
    std::condition_variable ready, done;
    size_t epoch=0, pending=0;
    bool stopping=false;
    std::exception_ptr failure;
#ifdef WAVE_PROFILE
    using Clock=std::chrono::steady_clock;
    size_t batches=0, gates=0, chunks=0, singles=0, inputStates=0;
    double scheduleMs=0;
#endif

    void prepare(const std::vector<Gate*>& list) {
        order.clear();
        order.reserve(list.size());
        for (auto* gate:list) {
            auto& ports=gate->getPortTable();
            size_t cost=0;
            for (size_t i=0; i<gate->getInputSize(); ++i)
                cost+=ports[i]->size();
            order.push_back({gate,cost});
#ifdef WAVE_PROFILE
            inputStates+=cost;
#endif
        }
        // Only sort private descriptors. The port table and GateMgr order
        // remain intact for the next batch and for SAIF generation.
        std::stable_sort(order.begin(),order.end(),[](const Task& a,const Task& b) {
            return a.cost>b.cost;
        });
        boundaries.clear();
        boundaries.push_back(0);
        size_t i=0;
        while (i<order.size()) {
            size_t first=i, work=order[i++].cost;
            // Give a long gate its own claim. Amortize the atomic operation
            // only for short gates, limiting both state count and gate count.
            while (i<order.size() && i-first<8 && work<512 && order[i].cost<=512-work)
                work+=order[i++].cost;
            boundaries.push_back(i);
#ifdef WAVE_PROFILE
            ++chunks;
            if (i-first==1) ++singles;
#endif
        }
    }

    void consume() {
        try {
            for (;;) {
                size_t chunk=next.fetch_add(1,std::memory_order_relaxed);
                if (chunk>=boundaries.size()-1) break;
                for (size_t i=boundaries[chunk]; i<boundaries[chunk+1]; ++i)
                    simulate(order[i].gate);
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            if (!failure) failure=std::current_exception();
        }
    }

    void worker(size_t seen) {
        std::unique_lock<std::mutex> lock(mutex);
        for (;;) {
            ready.wait(lock,[&]{ return stopping || epoch!=seen; });
            if (stopping) return;
            seen=epoch;
            lock.unlock();
            consume();
            lock.lock();
            if (--pending==0) done.notify_one();
        }
    }

    void stop() {
        {
            std::lock_guard<std::mutex> lock(mutex);
            if (stopping) return;
            stopping=true;
        }
        ready.notify_all();
        for (auto& w:workers) w.join();
    }

public:
    ~TailPool() { stop(); }

    // False requests the unchanged upstream launch path. The other modes
    // share the same per-gate evaluator, including the one-thread mode.
    template<class Simulator>
    bool run(Simulator& owner,const std::vector<Gate*>& list) {
#ifdef WAVE_PROFILE
        ++batches;
        gates+=list.size();
#endif
        if (!limit) return false;
        if (list.empty()) return true;
#ifdef WAVE_PROFILE
        auto begin=Clock::now();
#endif
        prepare(list);
        size_t count=std::min<size_t>(limit,boundaries.size()-1);
#ifdef WAVE_PROFILE
        scheduleMs+=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
#endif
        if (count==1) {
            for (auto& task:order) owner.simulate(task.gate);
            return true;
        }
        // Grow lazily, including on later batches that have more parallelism.
        // The captured epoch lets a new worker observe a just-published job.
        while (workers.size()+1<count)
            workers.emplace_back(&TailPool::worker,this,epoch);
        simulate=[&owner](Gate* gate){ owner.simulate(gate); };
        next.store(0,std::memory_order_relaxed);
        {
            std::lock_guard<std::mutex> lock(mutex);
            pending=workers.size();
            ++epoch;
        }
        ready.notify_all();
        consume();
        // The parser cannot advance, recycle a gate or read its output until
        // all workers have left consume(), including any that claimed no job.
        std::unique_lock<std::mutex> lock(mutex);
        done.wait(lock,[&]{ return pending==0; });
        simulate=nullptr;
        if (failure) std::rethrow_exception(failure);
        return true;
    }

    void finish() {
#ifdef WAVE_PROFILE
        auto begin=Clock::now();
#endif
        stop();
#ifdef WAVE_PROFILE
        double teardown=std::chrono::duration<double,std::milli>(Clock::now()-begin).count();
        auto* file=std::fopen("tail.csv","w");
        if (!file) throw std::runtime_error("open tail.csv");
        std::fprintf(file,"threads,workers,batches,gates,chunks,single_chunks,input_states,"
                          "schedule_ms,teardown_ms\n%u,%zu,%zu,%zu,%zu,%zu,%zu,%.6f,%.6f\n",
                     limit,workers.size(),batches,gates,chunks,singles,inputStates,
                     scheduleMs,teardown);
        if (std::fclose(file)) throw std::runtime_error("write tail.csv");
#endif
    }
};
}
