// The consumer never sees tHistory, including when multiple names share it.
// Names are owned by the wire manager for the whole simulation. The single
// writer is joined before SAIF close or destruction of its destination.
#pragma once
#include "fast_saif.h"
#include <array>
#include <mutex>
#include <thread>
#include <system_error>
#include <condition_variable>
#include <exception>

namespace wave {
class SaifQueue {
    struct Row {const std::string* name; tUnit zero,one;};
    static constexpr size_t depth=4, chunk=2048;
    std::array<std::vector<Row>,depth> queue;
    std::thread worker;
    std::condition_variable changed;
    std::mutex mutex;
    std::exception_ptr failure;
    size_t pending=0,done=0;
    bool closed=false;

    void consume(std::string* buffer,tUnit duration) {
        try {
            for (;;) {
                std::unique_lock<std::mutex> lock(mutex);
                changed.wait(lock,[&]{return pending>done || closed;});
                if (pending==done) return;
                auto& rows=queue[done%depth];
                lock.unlock();
                for (auto row:rows) appendRow(*buffer,*row.name,row.zero,row.one,duration);
                rows.clear();
                lock.lock();
                ++done;
                changed.notify_one();
            }
        } catch (...) {
            std::lock_guard<std::mutex> lock(mutex);
            failure=std::current_exception();
            changed.notify_one();
        }
    }
    void publish() {
        std::unique_lock<std::mutex> lock(mutex);
        ++pending;
        changed.notify_one();
        changed.wait(lock,[&]{return failure || pending-done<depth;});
        if (failure) std::rethrow_exception(failure);
    }
    void stop() {
        if (!active()) return;
        {
            std::lock_guard<std::mutex> lock(mutex);
            closed=true;
            changed.notify_one();
        }
        worker.join();
    }
public:
    ~SaifQueue() {stop();}
    bool active() const {return worker.joinable();}
    void start(std::string& buffer,tUnit duration) {
        for (auto& rows:queue) rows.reserve(chunk);
        try {worker=std::thread(&SaifQueue::consume,this,&buffer,duration);}
        catch (const std::system_error&) {} // sequential output
    }
    void add(const std::string& name,tHistory& h,tUnit on,tUnit off) {
        auto& rows=queue[pending%depth];
        auto a=durations(h,on,off);
        rows.push_back({&name,a.zero,a.one});
        if (rows.size()==chunk) publish();
    }
    void finish() {
        if (!active()) return;
        if (!queue[pending%depth].empty()) publish();
        stop();
        if (failure) std::rethrow_exception(failure);
    }
};
} // namespace wave
