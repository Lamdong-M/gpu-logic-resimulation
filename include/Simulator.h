#ifndef SIMULATOR_H
#define SIMULATOR_H

#include "Gate.h"

#include <cuda_runtime.h>
#include "wave_device.h"
#include "short_waves.h"
#include "pack.h"
#include "upload.h"
#include "tail_pool.h"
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
    unsigned changes[MAX_INPUT_PORT];
    unsigned total, anchor, longId;
} gpu_GATE;
#include "delay_codec.h"
#include "b13_adaptive.h"


class Simulator {
    private:
        tUnit dumpOff, dumpOn;
        int residence=1; // 0: CPU cutoff, 1: GPU activity, 2: all-GPU full D2H
        Activity* d_activity=nullptr;
        std::vector<Activity> compact;
#ifdef WAVE_PROFILE
        size_t activityBatches=0,activityWaves=0,activityStates=0;
        double activityMs=0;
#endif
        bool cleaned=true; // still uninitialized
        wave::ReturnBuffer buffer;
        wave::Upload uploads;
        size_t tileLimit=32u<<20;
        bool trim=true;
#ifdef WAVE_PROFILE
        size_t tiles=0,trimmedBytes=0,slices=0;
        bool tiling=false;
#endif
        wave::TailPool tail;
        unsigned skipMode=1;
        bool skipStats=false;
        size_t skipInputs=0, skipCandidates=0, skipAnchors=0;
        const char* skipTables=nullptr;
        void reportSkip();
        unsigned threshold=64, longCount=0;
        wave::Adaptive adaptive;
#ifdef WAVE_PROFILE
        size_t gpuBatches=0, totalSplit=0, splitEvents=0, allEvents=0;
        double scheduleMs=0;
#endif
#ifdef WAVE_REUSE
        wave::ShortWaves<Event,wave::Cuda> storage{wave::slab_bytes(),wave::budget_bytes(),wave::useBins()};
#else
        wave::Direct storage;
#endif

        size_t    parallelSize;

        char*     d_eTableMgr=nullptr;
        gpu_GATE* d_gateMgr=nullptr;
        wave::DelayUpload delays;

        bool      h_overflow[C_PARALLEL_LIMIT];
        bool*     d_overflow=nullptr;

        size_t    h_oHisSize[C_PARALLEL_LIMIT];
        size_t*   d_oHisSize=nullptr;

        size_t    h_oHisMax[C_PARALLEL_LIMIT];
        size_t*   d_oHisMax=nullptr;

        Event*    h_oHisArr[C_PARALLEL_LIMIT];
        Event**   d_oHisArr=nullptr;


        // Temp cache
        Event*    d_HisTmp;


    public:
        Simulator(tUnit,tUnit);
        bool allDevice() const {return residence!=0;}
        ~Simulator() {
            if (cleaned) return;
            uploads.descriptors.clear();
            uploads.payload.clear();
            try { cleanGPU(); }
            catch (const std::exception& e) { std::fprintf(stderr,"CUDA cleanup: %s\n",e.what()); }
        }


        void setSignals(size_t n) {storage.init(n);}
        void allocateDevice();
        void addEvalMgr(char*, size_t);
        void addTrans(tHistory*, size_t&);
        Event* getTrans(size_t&);
        void popTrans(size_t&);
        void runBatch(gpu_GATE*,size_t,tHistory**,size_t*,size_t[][3]);
        void addGateMgr(gpu_GATE*, size_t&);
        void simulateBlock(tHistory**, size_t*, size_t[][3]);
        void cleanGPU() {
            if (cleaned) return;
            cleaned=true;
            if (skipStats) reportSkip();
            buffer.clear();
            uploads.clear();
#ifdef WAVE_PROFILE
            auto tf=std::fopen("tile.csv","w");
            if (!tf) throw std::runtime_error("tile.csv");
            std::fprintf(tf,"tile_limit_bytes,tiles,sliced_batches,trimmed_bytes,upload_groups,packed_inputs,direct_inputs,payload_bytes\n"
                            "%zu,%zu,%zu,%zu,%zu,%zu,%zu,%zu\n",tileLimit,tiles,slices,trimmedBytes,
                            uploads.groups,uploads.packed,uploads.individual,uploads.bytes);
            std::fclose(tf);
#endif
            if (d_activity) cudaFree(d_activity);
#ifdef WAVE_PROFILE
            auto aFile=std::fopen("activity.csv","w");
            if (!aFile) throw std::runtime_error("activity.csv");
            std::fprintf(aFile,"mode,batches,waves,states,activity_device_ms\n%d,%zu,%zu,%zu,%.6f\n",
                         residence,activityBatches,activityWaves,activityStates,activityMs);
            std::fclose(aFile);
#endif
#ifdef WAVE_PROFILE
            auto f=std::fopen("split.csv","w");
            if (!f) throw std::runtime_error("split.csv");
            std::fprintf(f,"threshold,batches,split_gates,split_input_events,total_input_events,schedule_ms\n"
                           "%u,%zu,%zu,%zu,%zu,%.6f\n",threshold,gpuBatches,totalSplit,splitEvents,allEvents,scheduleMs);
            std::fclose(f);
#endif
            cudaFree(d_overflow);
            if (d_eTableMgr) cudaFree(d_eTableMgr);
            cudaFree(d_oHisSize);
            cudaFree(d_oHisArr);
            cudaFree(d_oHisMax);
            delays.report(); adaptive.report();
            cudaFree(d_gateMgr);
#ifdef WAVE_REUSE

            storage.report(std::getenv("WAVE_STATS"));
            storage.drain();
#endif
        }

        void finishTail() { tail.finish(); }
        void simulate(Gate*);
        void simulateBlock(vector<Gate*>&);

    #ifdef GPU_DEBUG
        void checkEvalMgr(char*, size_t);
        void checkTrans(size_t, size_t );
        void checkGate(gpu_GATE*);
    #endif
};

#endif
