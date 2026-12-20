#ifndef SIMULATOR_H
#define SIMULATOR_H

#include "Gate.h"

#include <cuda_runtime.h>
#include "wave_device.h"
#include <unordered_map>
using std::unordered_map;
using std::make_pair;

#define TRUTH_SIZE 1025
#define C_THREAD_LIMIT 32

const size_t C_PARALLEL_LIMIT = 10000;

typedef struct {
    size_t funcSer;
    Event* iPort[MAX_INPUT_PORT];
    dUnit  dTable[MAX_DTABLE];
} gpu_GATE;


class Simulator {
    private:
        tUnit dumpOff;
        bool cleaned=false;
#ifdef WAVE_REUSE
        wave::Pool<Event,wave::Cuda> storage{wave::budget_bytes()};
#else
        wave::Direct storage;
#endif

        size_t    parallelSize;

        char*     d_eTableMgr=nullptr;
        gpu_GATE* d_gateMgr;

        bool      h_overflow[C_PARALLEL_LIMIT];
        bool*     d_overflow;

        size_t    h_oHisSize[C_PARALLEL_LIMIT];
        size_t*   d_oHisSize;

        size_t    h_oHisMax[C_PARALLEL_LIMIT];
        size_t*   d_oHisMax;

        Event*    h_oHisArr[C_PARALLEL_LIMIT];
        Event**   d_oHisArr;

        unordered_map<size_t, Event*> d_wireMapper;
        // Temp cache
        Event*    d_HisTmp;


    public:
        Simulator(tUnit);
        ~Simulator() { cleanGPU(); }


        void addEvalMgr(char*, size_t);
        void addTrans(tHistory*, size_t&);
        Event* getTrans(size_t&);
        void popTrans(size_t&);
        void addGateMgr(gpu_GATE*, size_t&);
        void simulateBlock(tHistory**, size_t*, size_t[][3]);
        void cleanGPU() {
            if (cleaned) return;
            cleaned=true;
            cudaFree(d_overflow);
            if (d_eTableMgr) cudaFree(d_eTableMgr);
            cudaFree(d_oHisSize);
            cudaFree(d_oHisArr);
            cudaFree(d_oHisMax);
            cudaFree(d_gateMgr);
#ifdef WAVE_REUSE
            if (storage.live_count()!=d_wireMapper.size())
                throw std::logic_error("waveform ownership mismatch");
            storage.report(std::getenv("WAVE_STATS"));
            storage.drain();
#else
            for (const auto &pair: d_wireMapper) storage.release(pair.second);
#endif
            d_wireMapper.clear();
        }

        void simulate(Gate*);
        void simulateBlock(vector<Gate*>&);

    #ifdef GPU_DEBUG
        void checkEvalMgr(char*, size_t);
        void checkTrans(size_t, size_t );
        void checkGate(gpu_GATE*);
    #endif
};

#endif
