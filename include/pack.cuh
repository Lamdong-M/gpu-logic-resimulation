// One CTA per waveform, independent of the logic-simulation kernel.
namespace wave {
__global__ void gather(Event* const* waves, const size_t* sizes,
                       const size_t* offsets, Event* scratch) {
    const unsigned i=blockIdx.x;
    const size_t length=sizes[i];
    Event* dst=scratch+offsets[i];
    const Event* src=waves[i];
    for (size_t j=threadIdx.x; j<length; j+=blockDim.x) dst[j]=src[j];
}

inline void transfer(void* dst, const void* src, size_t bytes, cudaMemcpyKind kind) {
#ifdef WAVE_PROFILE
    trace::copy(dst,src,bytes,kind);
#else
    auto status=cudaMemcpy(dst,src,bytes,kind);
    if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#endif
}

// d_oHisMax is dead after the last overflow check. Reuse it for offsets;
// the next batch always overwrites it before simulation.
inline void collect(ReturnBuffer& buf, size_t count, tHistory** out,
                    Event** hostPointers, Event** devicePointers, const size_t* lengths,
                    const size_t* deviceLengths, size_t* deviceOffsets) {
    buf.offsets.resize(count);
    for (size_t first=0; first<count;) {
        size_t last=first, events=0;
        while (last<count && lengths[last]<=buf.cap-events) {
            buf.offsets[last-first]=events;
            events+=lengths[last++];
        }
        // No extra allocation, launch or staging for a single or oversized wave.
        if (last-first<2 || !buf.ensure(events)) {
            size_t size=lengths[first];
            out[first]->resize(size);
            transfer(out[first]->getHis(), hostPointers[first], size*sizeof(Event), cudaMemcpyDeviceToHost);
#ifdef WAVE_PROFILE
            ++buf.direct;
            buf.payload+=size*sizeof(Event);
#endif
            ++first;
            continue;
        }
        size_t bytes=events*sizeof(Event), n=last-first;
#ifdef WAVE_PROFILE
        auto now=trace::Clock::now();
#endif
        transfer(deviceOffsets,buf.offsets.data(),n*sizeof(size_t),cudaMemcpyHostToDevice);
#ifdef WAVE_PROFILE
        buf.offset_ms+=trace::ms(now);
        now=trace::Clock::now();
        trace::check(cudaEventRecord(trace::begin_event));
#endif
        gather<<<n,128>>>(devicePointers+first,deviceLengths+first,deviceOffsets,buf.device);
        auto status=cudaGetLastError();
        if (status!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
#ifdef WAVE_PROFILE
        trace::check(cudaEventRecord(trace::end_event));
        trace::check(cudaEventSynchronize(trace::end_event));
        buf.launch_ms+=trace::ms(now);
        float ms;
        trace::check(cudaEventElapsedTime(&ms,trace::begin_event,trace::end_event));
        buf.gather_ms+=ms;
        now=trace::Clock::now();
#endif
        transfer(buf.host.get(),buf.device,bytes,cudaMemcpyDeviceToHost);
#ifdef WAVE_PROFILE
        buf.dma_ms+=trace::ms(now);
        now=trace::Clock::now();
#endif
        for (size_t i=first; i<last; ++i) {
            size_t size=lengths[i];
            out[i]->resize(size);
            std::memcpy(out[i]->getHis(),buf.host.get()+buf.offsets[i-first],size*sizeof(Event));
        }
#ifdef WAVE_PROFILE
        buf.unpack_ms+=trace::ms(now);
        buf.payload+=bytes;
        buf.metadata+=n*sizeof(size_t);
        ++buf.groups;
#endif
        first=last;
    }
}
}
