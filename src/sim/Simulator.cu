#include "Simulator.h"
#include "pack.cuh"
#include "segment.cuh"
#include "activity.cuh"
#include "upload.cuh"
#include "util.h"
#include <climits>
#include <thread>
using std::thread;

#include <stdio.h>

#ifdef GPU_DEBUG
#include <cmath>

void
printEvalTable(char* h_eTable, size_t eSize){
	char 	inLen;
	size_t  tHeader;
	for (size_t i=0;i<eSize;++i) {
		tHeader = i*TRUTH_SIZE;
		inLen = h_eTable[tHeader+TRUTH_SIZE-1];

		cout << (size_t)(h_eTable[tHeader + TRUTH_SIZE - 1]) << ' ';
		for (size_t j=0;j<short(pow(4,inLen));++j)
            cout << (short)((h_eTable[tHeader+(j>>2)]>>(2*(j&3)))&3);
		cout << endl;
	}
}

void
Simulator::checkEvalMgr(char* d_eTableMgr, size_t eSize) {
	char* 	h_eTableMgr = new char[TRUTH_SIZE * eSize];
	cudaMemcpy( h_eTableMgr, d_eTableMgr,
				sizeof(char) * TRUTH_SIZE * eSize,
				cudaMemcpyDeviceToHost);
	printEvalTable(h_eTableMgr, eSize);
	delete [] h_eTableMgr;
}

void
printTransTable(Event* table, size_t size) {
	for(size_t i=0;i<size;++i) {
		cout << table[i].t << ' ' << (short)table[i].v << endl;
	}
}

void
Simulator::checkTrans(size_t wireSer, size_t size) {
	Event* d_tHis = storage.at(wireSer);
	Event* h_tHis = new Event[size];
	cudaMemcpy( h_tHis, d_tHis,
				sizeof(Event) * size,
				cudaMemcpyDeviceToHost);
	cout << wireSer << ": " << endl;
	printTransTable(h_tHis, size);
	delete [] h_tHis;
}

void
printGate(gpu_GATE* gate) {
	cout << "funcSer: " << gate->funcSer << endl;
	for(size_t i=0;i<MAX_INPUT_PORT;++i)
		cout << gate->iPort[i] << ' ';
	for(size_t i=0;i<MAX_DTABLE;++i)
		cout << gate->dTable[i] << ' ';
	cout << endl;

}

void
Simulator::checkGate(gpu_GATE* d_gate) {
	gpu_GATE* h_gate = new gpu_GATE;
	cudaMemcpy( h_gate, d_gate,
				sizeof(gpu_GATE),
				cudaMemcpyDeviceToHost);
	printGate(h_gate);
	delete h_gate;
}

void
printWireMapper(unordered_map<size_t, Event*>& WireMapper) {
	for(auto &d: WireMapper)
		cout << d.first << ' ' << d.second << endl;
}

#endif


Simulator::Simulator(tUnit off,tUnit on): dumpOff(off),dumpOn(on) {
    if (auto mode=std::getenv("WAVE_SKIP")) {
        if (*mode<'0'||*mode>'2'||mode[1]) throw std::invalid_argument("WAVE_SKIP must be 0, 1 or 2");
        skipMode=*mode-'0';
    }
    if (auto flag=std::getenv("WAVE_SKIP_STATS")) skipStats=std::strcmp(flag,"1")==0;
    if (auto flag=std::getenv("WAVE_TRIM")) trim=std::strcmp(flag,"0")!=0;
    if (auto flag=std::getenv("WAVE_TILE_MIB")) {
        if (!*flag) throw std::invalid_argument("empty WAVE_TILE_MIB");
        tileLimit=0;
        for (;*flag;++flag) {
            if (*flag<'0'||*flag>'9'||tileLimit>((SIZE_MAX>>20)-(*flag-'0'))/10)
                throw std::invalid_argument("invalid WAVE_TILE_MIB");
            tileLimit=tileLimit*10+(*flag-'0');
        }
        tileLimit<<=20;
    }
    if (on>off) throw std::invalid_argument("reversed dump window");
    if (auto mode=std::getenv("WAVE_RESIDENT")) {
        if (*mode<'0' || *mode>'2' || mode[1]) throw std::invalid_argument("WAVE_RESIDENT must be 0,1 or 2");
        residence=*mode-'0';
    }
    if (off>=lastTick-UINT_MAX) throw std::invalid_argument("62-bit event time limit exceeded");
    if (auto setting=std::getenv("WAVE_SPLIT")) {
        if (!*setting) throw std::invalid_argument("empty WAVE_SPLIT");
        threshold=0;
        for (;*setting;++setting) {
            if (*setting<'0'||*setting>'9'||threshold>(UINT_MAX-(*setting-'0'))/10)
                throw std::invalid_argument("invalid WAVE_SPLIT");
            threshold=threshold*10+(*setting-'0');
        }
    }
}

void Simulator::reportSkip() {
    wave::SkipCount data[2]={};
    if (cudaMemcpyFromSymbol(data,wave::skipped,sizeof(data))!=cudaSuccess)
        throw std::runtime_error("skip statistics download failed");
    std::fprintf(stderr,"skip_stats {\"mode\":%u,\"input_events\":%zu,\"candidate_gates\":%zu,"
                 "\"candidate_events\":%zu,\"skipped_segments\":%llu,\"skipped_events\":%llu}\n",
                 skipMode,skipInputs,skipCandidates,skipAnchors,data[0],data[1]);
}

void Simulator::allocateDevice() {
    if (!cleaned) throw std::logic_error("device already initialized");
    cleaned=false;
    if (skipStats) {
        wave::SkipCount zero[2]={};
        if (cudaMemcpyToSymbol(wave::skipped,zero,sizeof(zero))!=cudaSuccess)
            throw std::runtime_error("skip statistics reset failed");
    }
    if (residence==1) {
        compact.resize(C_PARALLEL_LIMIT);
        cudaMalloc(&d_activity,sizeof(Activity)*C_PARALLEL_LIMIT);
        if (!d_activity) throw std::bad_alloc();
    }
	cudaMalloc(&d_overflow, sizeof(bool)     * C_PARALLEL_LIMIT);
	cudaMalloc(&d_oHisSize, sizeof(size_t)   * C_PARALLEL_LIMIT);
	cudaMalloc(&d_oHisMax , sizeof(size_t)   * C_PARALLEL_LIMIT);
	cudaMalloc(&d_oHisArr , sizeof(Event*)   * C_PARALLEL_LIMIT);
	cudaMalloc(&d_gateMgr , sizeof(gpu_GATE) * C_PARALLEL_LIMIT);
}



void
Simulator::addEvalMgr(char* h_eTableMgr, size_t eSize) {
    delays.init(h_eTableMgr,eSize);
    skipTables=h_eTableMgr;
	cudaMalloc( (void**) &d_eTableMgr, sizeof(char) * TRUTH_SIZE * eSize);
	cudaMemcpy( d_eTableMgr, h_eTableMgr,
				sizeof(char) * TRUTH_SIZE * eSize,
				cudaMemcpyHostToDevice);
#ifdef GPU_DEBUG
	// checkEvalMgr(d_eTableMgr, eSize);
#endif
}

void
Simulator::addTrans(tHistory* trans, size_t& wireSer) {
	trans->initializeInput();
    if (!trans->size() || trans->isDeleted()) throw std::logic_error("upload of deleted history");
    if (trans->measured.length) throw std::logic_error("resident output re-upload");
    trans->push_end();
	d_HisTmp = storage.acquire(wireSer,trans->size());
	uploads.add(d_HisTmp,&trans->front(),trans->size());

#ifdef GPU_DEBUG
	// checkTrans(wireSer, trans->size());
#endif
}

Event*
Simulator::getTrans(size_t& wireSer) {
	return storage.at(wireSer);
}

void
Simulator::popTrans(size_t& wireSer) {
	storage.release(wireSer);
}

void Simulator::runBatch(gpu_GATE* gates,size_t n,tHistory** wires,size_t* ids,size_t expected[][3]) {
    uploads.send();
    if (!n) throw std::invalid_argument("empty GPU batch");
#ifdef WAVE_PROFILE
    tiling=residence==1;
    size_t previous=tiles;
#endif
    for (size_t first=0; first<n;) {
        size_t last=first,events=0;
        const size_t bound=(residence==1 && tileLimit) ? tileLimit/sizeof(Event) : SIZE_MAX;
        while (last<n && expected[last][0]<=bound-events) events+=expected[last++][0];
        if (first==last) ++last; // a single oversized gate stays indivisible
        size_t count=last-first;
        addGateMgr(gates+first,count);
        simulateBlock(wires+first,ids+first,expected+first);
#ifdef WAVE_PROFILE
        ++tiles;
#endif
        first=last;
    }
#ifdef WAVE_PROFILE
    if (tiling) {
        if (tiles-previous>1) ++slices;
        for (size_t i=0;i<n;++i) h_oHisSize[i]=wires[i]->measured.length;
        trace::batch(n,h_oHisSize);
    }
    tiling=false;
#endif
}

void
Simulator::addGateMgr(gpu_GATE* h_gateMgr, size_t& simSize) {
	parallelSize = simSize;
#ifdef WAVE_PROFILE
    auto started=trace::Clock::now();
    ++gpuBatches;
#endif
    longCount=0;
    for (unsigned i=0; i<simSize; ++i) {
        auto& gate=h_gateMgr[i];
        unsigned anchor=0;
        size_t total=0;
        for (unsigned j=0; j<MAX_INPUT_PORT; ++j) {
            if (gate.changes[j]>gate.changes[anchor]) anchor=j;
            total+=gate.changes[j];
        }
        if (skipStats) skipInputs+=total;
        gate.anchor=anchor;
        gate.total=0;
#ifdef WAVE_PROFILE
        allEvents+=total;
#endif
        if (threshold && total>=threshold && total<=UINT_MAX-2) {
            gate.total=unsigned(total);
            const unsigned n=gate.changes[anchor];
            if (skipMode && (skipMode==2 || (n>=1024 && n/8>=total-n)) &&
                skipTables[gate.funcSer*TRUTH_SIZE+TRUTH_SIZE-1]>1) {
                gate.anchor|=wave::skipFlag;
                if (skipStats) {
                    gate.anchor|=wave::countFlag;
                    ++skipCandidates;
                    skipAnchors+=n;
                }
            }
            h_gateMgr[longCount++].longId=i;
#ifdef WAVE_PROFILE
            splitEvents+=total;
            ++totalSplit;
#endif
        }
    }
#ifdef WAVE_PROFILE
    scheduleMs+=trace::ms(started);
#endif
    adaptive.arrange(h_gateMgr,longCount);
	delays.encode(h_gateMgr,simSize,d_gateMgr,longCount);
    wave::transfer(d_gateMgr,delays.source,delays.bytes,cudaMemcpyHostToDevice);
#ifdef GPU_DEBUG
	// printWireMapper(d_wireMapper);
	// for(size_t i=0;i<parallelSize;++i) {
		// checkGate(d_gateMgr+i);
	// }
#endif
}

void
Simulator::simulateBlock(tHistory** h_oWireArr, size_t* oWireSer, size_t expArr[][3]) {
	bool finish;
	// Determine grid size
	size_t gridSize = (parallelSize + C_THREAD_LIMIT - 1) / C_THREAD_LIMIT;
	#ifdef GPU_DEBUG
		cout << "Grid size " << gridSize << endl;
	#endif
	// Allocate new output tHis mem in GPU
	for(size_t i=0;i<parallelSize;++i) {
		h_oHisMax[i] = expArr[i][0];
		d_HisTmp = storage.acquire(oWireSer[i],h_oHisMax[i]);
		h_oHisArr[i] = d_HisTmp;
	}

	size_t loop=1;
	do {
		finish = true;
		// Copy output tHis address
		cudaMemcpy( d_oHisArr, h_oHisArr,
					sizeof(Event*) * parallelSize,
					cudaMemcpyHostToDevice);

		// Copy Max Ouput tHis size
		cudaMemcpy( d_oHisMax, h_oHisMax,
					sizeof(size_t) * parallelSize,
					cudaMemcpyHostToDevice);

		// Simulate
		auto launch=[&](const auto* descriptors) {
        simulateParallel<<<gridSize, C_THREAD_LIMIT>>>(
			d_overflow, descriptors, d_oHisArr, d_oHisMax,
			d_oHisSize, d_eTableMgr, parallelSize, dumpOff);

		        const unsigned regular=longCount-adaptive.warp-adaptive.wide-adaptive.ultra;
        if (regular)
            wave::segmented<128><<<regular,128>>>(
                d_overflow,descriptors,d_oHisArr,d_oHisMax,d_oHisSize,d_eTableMgr,dumpOff,0);
        if (adaptive.wide)
            wave::segmented<512><<<adaptive.wide,512>>>(
                d_overflow,descriptors,d_oHisArr,d_oHisMax,d_oHisSize,d_eTableMgr,dumpOff,regular);
        if (adaptive.ultra)
            wave::segmented<1024><<<adaptive.ultra,1024>>>(
                d_overflow,descriptors,d_oHisArr,d_oHisMax,d_oHisSize,d_eTableMgr,dumpOff,regular+adaptive.wide);
        if (adaptive.warp)
            wave::segmented<32><<<adaptive.warp,32>>>(
                d_overflow,descriptors,d_oHisArr,d_oHisMax,d_oHisSize,d_eTableMgr,dumpOff,regular+adaptive.wide+adaptive.ultra);
        };
        if (delays.packed) launch(reinterpret_cast<const wave::PackedGate*>(d_gateMgr));
        else launch(d_gateMgr);
        auto err=cudaGetLastError();
        if (err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
        // Copy final Output tHis size and overflow flag
		cudaMemcpy( h_overflow, d_overflow,
					sizeof(bool) * parallelSize,
					cudaMemcpyDeviceToHost );

		// Handle overflow
		size_t n_oHisSize;
		for (size_t i=0;i<parallelSize;++i) {
			if (h_overflow[i]) {
				n_oHisSize = wave::grow(h_oHisMax[i]);

				d_HisTmp = storage.acquire(0,n_oHisSize);
				cudaMemcpy(  d_HisTmp, h_oHisArr[i],
							sizeof(Event) * h_oHisMax[i],
							cudaMemcpyDeviceToDevice );

				storage.replace(oWireSer[i]);
				h_oHisArr[i] = d_HisTmp;
				h_oHisMax[i] = n_oHisSize;
				finish = false;
			}
		}
	#ifdef GPU_DEBUG
		cout << "Done loop " << loop++ << endl;
	#endif
	} while (! finish);


	if (residence==1) {
#ifdef WAVE_PROFILE
        trace::check(cudaEventRecord(trace::begin_event));
#endif
        wave::activity<<<parallelSize,128>>>(d_oHisArr,d_oHisSize,dumpOn,dumpOff,d_activity);
        auto err=cudaGetLastError();
        if (err!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(err));
#ifdef WAVE_PROFILE
        trace::check(cudaEventRecord(trace::end_event));
        trace::check(cudaEventSynchronize(trace::end_event));
        float measuredMs;
        trace::check(cudaEventElapsedTime(&measuredMs,trace::begin_event,trace::end_event));
        activityMs+=measuredMs;
        ++activityBatches;
        activityWaves+=parallelSize;
#endif
        wave::transfer(compact.data(),d_activity,parallelSize*sizeof(Activity),cudaMemcpyDeviceToHost);
        for (size_t i=0; i<parallelSize; ++i) {
            const auto& a=compact[i];
            if (a.length<2 || a.length>h_oHisMax[i] || a.zero>dumpOff-dumpOn || a.one>dumpOff-dumpOn-a.zero)
                throw std::logic_error("invalid activity record");
            if (trim) {
                const size_t freed=storage.trim(oWireSer[i],a.length);
#ifdef WAVE_PROFILE
                trimmedBytes+=freed;
#else
                (void)freed;
#endif
            }
            h_oWireArr[i]->measured=a;
            h_oHisSize[i]=a.length;
#ifdef WAVE_PROFILE
            activityStates+=a.length-1;
#endif
        }
#ifdef WAVE_PROFILE
        if (!tiling) trace::batch(parallelSize,h_oHisSize);
#endif
#ifdef TRACE_WAVES
        // Diagnostic builds additionally materialize the histories for byte comparison.
        wave::collect(buffer,parallelSize,h_oWireArr,h_oHisArr,d_oHisArr,
                      h_oHisSize,d_oHisSize,d_oHisMax);
#endif
    } else {
    // Copy back output tHis
	cudaMemcpy( h_oHisSize, d_oHisSize,
				sizeof(size_t) * parallelSize,
				cudaMemcpyDeviceToHost );

#ifdef WAVE_PROFILE
    trace::batch(parallelSize,h_oHisSize);
#endif
    wave::collect(buffer,parallelSize,h_oWireArr,h_oHisArr,d_oHisArr,
                  h_oHisSize,d_oHisSize,d_oHisMax);
    }

}


void
Simulator::simulate(Gate* g) {
	// Gate info
	vector<tHistory*>	tList      = g->getPortTable();
	const tTable*		truthtable = g->getTruthTable();
	const dTable*		delaytable = g->getDelayTable();
	size_t				inLen      = g->getInputSize(),
						delayIdx;

	// Simulation cache
	short			iVcurr = 0,
					iVprev = 0;
	char			oVcurr = tList[inLen]->getValue(0),
					oVprev = valueX,
					i, iFrom, iTo;
	vector<size_t>	iSize (inLen, 0),
					iHead (inLen, 0);
	vector<tUnit>	iTnext(inLen, 0);
	tUnit	currTime = -1,
			delay    = -1,
			d;

	// Init input port trans len and first input pattern
	for(i=0;i<inLen;i++) {
		iVprev    = iVprev << 2;
		iVprev   |= tList[i]->getValue(0);
		iSize[i]  = tList[i]->size();
	}

	// Find first trans time
	for(i=0;i<inLen;++i) {
		if(1 < iSize[i]) {
			iTnext[i] = tList[i]->getTime(1);
			if(iTnext[i] < currTime)
				currTime = iTnext[i];
		}
	}

	// Simulation loop
	while (currTime != -1 && currTime <= dumpOff) {
		// Update newly coming input pattern and corresponding output
		for (i=0;i<inLen;++i) {
			if (iHead[i]+1 < iSize[i]) {
				if (iTnext[i] == currTime)
					++iHead[i];
			}

			iVcurr = iVcurr << 2;
			iVcurr |= tList[i]->getValue(iHead[i]);
		}

		oVcurr = truthtable->get(iVcurr);

		// Push back output port
		if (oVcurr != oVprev) {
			// Get minimum delay and next trans time
			switch (oVprev<<2 | oVcurr) {
				case  1: delayIdx = 0; break; // 01
				case  4: delayIdx = 1; break; // 10
				case  2: delayIdx = 2; break; // 0X
				case  9: delayIdx = 3; break; // X1
				case  6: delayIdx = 4; break; // 1X
				case  8: delayIdx = 5; break; // X0
			}

			for (i=0;i<inLen;++i) {
				iTo   = (iVcurr>>((inLen-i-1)<<1))&3,
				iFrom = (iVprev>>((inLen-i-1)<<1))&3;
				if ((iTo) != (iFrom)) {
					d = (iFrom==1 || iTo==0)?
						(*(delaytable + (MAX_DTUPLE*i) + delayIdx + 6)): // negedge
						(*(delaytable + (MAX_DTUPLE*i) + delayIdx));

					if (d < delay)
						delay = d;
				}
			}
			currTime += delay;

			tList[inLen]->push_back(currTime, oVcurr);
		}

		// Update cache
		iVprev = iVcurr;
		oVprev = oVcurr;
		iVcurr = 0;
		oVcurr = 0;
		currTime = delay = -1;

		// Find next trans time
		for(i=0;i<inLen;++i) {
			if(iHead[i]+1 < iSize[i]) {
				iTnext[i] = tList[i]->getTime(iHead[i]+1);
				if(iTnext[i] < currTime)
					currTime = iTnext[i];
			}
		}
	}
}

void
Simulator::simulateBlock(vector<Gate*>& gl) {
    if (tail.run(*this,gl)) return;
	vector<thread> threads;

	for (auto g: gl) {
		threads.push_back(thread(&Simulator::simulate, this, g));
	}

	for (size_t i=0;i<threads.size();++i) {
		threads[i].join();
	}
}
