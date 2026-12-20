#pragma once
#include "wave_pool.h"
#include <cuda_runtime.h>

namespace wave {
struct Cuda {
    static Event* allocate(size_t bytes) {
        Event* p=nullptr;
#ifdef WAVE_PROFILE
        trace::allocate(&p,bytes);
#else
        auto status=cudaMalloc(&p,bytes);
        if (status==cudaErrorMemoryAllocation) {
            cudaGetLastError();
            return nullptr;
        }
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#endif
        return p;
    }
    static void release(Event* p) {
#ifdef WAVE_PROFILE
        trace::release(p);
#else
        auto status=cudaFree(p);
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#endif
    }
};
struct Direct {
    Event* acquire(size_t n) {
        if (!n || n>SIZE_MAX/sizeof(Event)) throw std::length_error("waveform length");
        auto p=Cuda::allocate(n*sizeof(Event));
        if (!p) throw std::bad_alloc();
        return p;
    }
    void release(Event* ptr) { Cuda::release(ptr); }
};
}
