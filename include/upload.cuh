#pragma once
namespace wave {
__global__ void scatterInputs(const Event* payload,const UploadRange* ranges) {
    auto r=ranges[blockIdx.x];
    for (unsigned j=threadIdx.x; j<r.count; j+=blockDim.x) r.dst[j]=payload[r.base+j];
}

inline void Upload::send() {
        if (descriptors.empty()) return;
        if (!device) device=Cuda::allocate(capacity*sizeof(Event)+maxRanges*sizeof(UploadRange));
        if (!device) {
            enabled=false;
            for (auto range:descriptors) {
                transfer(range.dst,payload.data()+range.base,range.count*sizeof(Event),cudaMemcpyHostToDevice);
#ifdef WAVE_PROFILE
                ++individual;
#endif
            }
        } else {
            auto ranges=reinterpret_cast<UploadRange*>(device+capacity);
            transfer(ranges,descriptors.data(),descriptors.size()*sizeof(UploadRange),cudaMemcpyHostToDevice);
            transfer(device,payload.data(),payload.size()*sizeof(Event),cudaMemcpyHostToDevice);
            scatterInputs<<<descriptors.size(),128>>>(device,ranges);
            auto err=cudaGetLastError();
            if (err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
#ifdef WAVE_PROFILE
            ++groups;
            packed+=descriptors.size();
#endif
        }
        descriptors.clear();
        payload.clear();
    }
inline void Upload::add(Event* dst,const Event* src,size_t count) {
#ifdef WAVE_PROFILE
        bytes+=count*sizeof(Event);
#endif
        if (descriptors.size()==maxRanges || count>capacity-payload.size()) send();
        if (!enabled || count>capacity) {
            transfer(dst,src,count*sizeof(Event),cudaMemcpyHostToDevice);
#ifdef WAVE_PROFILE
            ++individual;
#endif
            return;
        }
        descriptors.push_back({dst,unsigned(payload.size()),unsigned(count)});
        payload.insert(payload.end(),src,src+count);
    }
}
