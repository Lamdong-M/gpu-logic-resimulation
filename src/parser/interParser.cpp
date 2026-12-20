#include "interParser.h"
#include "getChar.h"

#include<algorithm>
using std::sort;

char*
interParser::parseHeader(char* c) {
    char* begin = c;
    parseInit(c, lineCounter);

    lineCounter = 0;
    while(lineCounter < EvalC)
        parseEval(c, lineCounter);
    // Upload the tables once input parsing is complete.

    lineCounter = 0;
    if (AssignedC) {
        std::vector<unsigned char> linked(TransC);
        for (; lineCounter<AssignedC; ++lineCounter) {
            const auto l=getSizeT(c,0), r=getSizeT(c,0);
            if (l<4 || l-4>=TransC || (r>=4 && r-4>=TransC) || l==r || linked[l-4])
                throw std::invalid_argument("invalid or non-flat IR assignment");
            linked[l-4]=1;
            if (r>=4) linked[r-4]=1;
            _wMgr->connectWire(l,r);
        }
    }

    lineCounter = 0;
    while (iWireC > 0) {
        parseIWire(c, lineCounter);
        --iWireC;
    }

    while (oWireC > 0) {
        parseOWire(c, lineCounter);
        --oWireC;
    }
    return c;
}

char*
interParser::parseInst(char* c, SAIFprinter* saif) {
    lineCounter = 0;
    _printer = saif;
    while(lineCounter < BlockC) {
        parseBlock(c, lineCounter);
    }

    for (auto& w: _wMgr->getsWireList()) {
        _printer->dump(w);
    }
    _printer->close();
    return c;
}

void
interParser::parseInit(char*& c, size_t& serial) {
    TransC    = getSizeT(c, 0);
    iWireC    = getSizeT(c, 0);
    oWireC    = getSizeT(c, 0);
    AssignedC = getSizeT(c, 0);
    EvalC     = getSizeT(c, 0);
    BlockC    = getSizeT(c, 0);
    StartCPU  = getSizeT(c, 0);
    if (_simulator->allDevice()) StartCPU=BlockC;

    _simulator->setSignals(TransC);
    _wMgr = new WireMgr(TransC, iWireC+oWireC, _simulator->allDevice());
    _gMgr = new GateMgr();
    _eMgr = new EvalMgr(EvalC,  0);

    size_t tableSize = EvalC*TRUTH_SIZE;
    h_eTable = new char[tableSize]();
    truth_iPortSize.reserve(EvalC);

    ++serial;
}

void
interParser::parseEval(char*& c, size_t& serial) {
    size_t is = getSizeT(c, 0);
    if (is>MAX_INPUT_PORT) throw std::invalid_argument("unsupported gate arity");
    const size_t entries=size_t(1)<<(2*is);
    for (size_t i=0; i<entries; ++i) {
        if (c[i]<'0' || c[i]>'2') throw std::invalid_argument("gate outputs must be 0, 1 or X");
    }
    if (c[entries]!='\n') throw std::invalid_argument("invalid truth table size");
    (*_eMgr)[serial] = new tTable(is, c);

    truth_iPortSize.push_back((char)is);

    size_t  head = serial*TRUTH_SIZE,
            counter = 0;

    // Parse truth into cache
    while (*c != '\n') {
        h_eTable[head + (counter>>2)] |= (((*c)-'0')<<(counter&3)*2);
        ++c, ++counter;
    }
    ++c;

    h_eTable[head+TRUTH_SIZE-1] = (char)is;

    ++serial;
}

void
interParser::parseIWire(char*& c, size_t& serial) {
    size_t size = getSizeT(c, 0);
    const char* begin=c;
    c=jump(c);
    string name(begin,size_t(c-begin-1));
    size_t msb, lsb;
    if (size > 1) {
        msb = getSizeT(c);
        lsb = getSizeT(c);
        _wMgr->addmWire(name, size, serial, msb, lsb, true);
    }
    else          _wMgr->addsWire(name, size, serial, true);

    serial += size;
}

void
interParser::parseOWire(char*& c, size_t& serial) {
    size_t size = getSizeT(c, 0);
    const char* begin=c;
    c=jump(c);
    string name(begin,size_t(c-begin-1));
    size_t msb, lsb;
    if (size > 1) {
        msb = getSizeT(c);
        lsb = getSizeT(c);
        _wMgr->addmWire(name, size, serial, msb, lsb, false);
    }
    else          _wMgr->addsWire(name, size, serial, false);

    serial += size;
}

void
interParser::parseAssign(char*& c, size_t& serial) {
    size_t l = getSizeT(c, 0);
    size_t r = getSizeT(c, 0);

    _wMgr->connectWire(l, r);
    ++serial;
}

void
interParser::parseBlock(char*& c, size_t& serial) {
    #ifdef DEBUG_LIB
    cout << "Block " << serial << endl;
    #endif
    if (serial == StartCPU)
        _simulator->cleanGPU();
    if (serial < StartCPU) {
        if (pipeline.active()) {
            // Bind only when all preceding GPU work has committed. Keep the serial
            // dispatcher's pop, snapshot, reclaim, upload order unchanged.
            const auto& batch=pipeline.front();
            c=batch.end;
            for (auto id:batch.pop) _simulator->popTrans(id);
            for (auto id:batch.drop) {
                auto wire=_wMgr->getsWire(id);
                _printer->dump(wire);
                toBeDel.push_back(wire);
            }
            for (auto wire:toBeDel) wire->remove();
            toBeDel.clear();
            for (auto id:batch.add) _simulator->addTrans((*_wMgr)[id],id);
            simulateSize=batch.gates;
            auto p=batch.words.data();
            for (size_t i=0;i<simulateSize;++i) {
                auto& gate=h_gate[i];
                gate.funcSer=*p++;
                unsigned n=truth_iPortSize[gate.funcSer];
                size_t capacity=2;
                for (unsigned j=0;j<n;++j) {
                    size_t wire=*p++;
                    gate.iPort[j]=_simulator->getTrans(wire);
                    size_t len=(*_wMgr)[wire]->deviceSize();
                    if (len<2 || len-2>0xffffffffu) throw std::length_error("input waveform size");
                    gate.changes[j]=unsigned(len-2);
                    capacity+=len;
                }
                std::fill(gate.changes+n,gate.changes+MAX_INPUT_PORT,0u);
                expArray[i][0]=capacity; // keep the original tile bounds
                oWireSer[i]=*p++;
                h_oWireArr[i]=(*_wMgr)[oWireSer[i]];
                std::memcpy(gate.dTable,p,n*MAX_DTUPLE*sizeof(dUnit));
                p+=n*MAX_DTUPLE;
            }
            pipeline.pop();
        } else {
            // Pop from Device
            popC = getSizeT(c, 0);
            while (popC) {
                wireSer = getSizeT(c, 0);
                _simulator->popTrans(wireSer);
                --popC;
            }

            // Delete from Host
            delC = getSizeT(c, 0);
            while (delC) {
                swire = _wMgr->getsWire(getSizeT(c, 0));
                _printer->dump(swire);
                toBeDel.push_back(swire);
                --delC;
            }
            for (size_t i=0;i < toBeDel.size();++i) {
                toBeDel[i]->remove();
            }
            toBeDel.clear();

            // Add to Device
            addC = getSizeT(c, 0);
            while (addC) {
                wireSer = getSizeT(c, 0);
                _simulator->addTrans((*_wMgr)[wireSer], wireSer);
                --addC;
            }

            // Parse Gate
            Gcounter = 0;
            simulateSize = 0;
            while(Gcounter < C_PARALLEL_LIMIT) {
                parseGate(c, Gcounter);
            }
        }
        _simulator->runBatch(h_gate, simulateSize, h_oWireArr, oWireSer, expArray);
    }
    else {
        _gMgr->reset();
        c = jumpline(c); // Pop from Device
        size_t delCounter = getSizeT(c, 0);
        for (size_t i=0;i<delCounter;++i) {
            swire = _wMgr->getsWire(getSizeT(c, 0));
            _printer->dump(swire);
            toBeDel.push_back(swire);
        }
        for (size_t i=0;i < toBeDel.size();++i) {
            toBeDel[i]->remove();
        }
        toBeDel.clear();

        c = jumpline(c); // Add to Device
        Gcounter = 0;
        while(Gcounter < gateC) {
            parseGate(c, Gcounter, false);
        }
        _simulator->simulateBlock(_gMgr->getList());
    }
    ++serial;
}

void
interParser::parseGate(char*& c, size_t& serial, bool useGPU) {
    size_t funcSer = getSizeT(c, 0);
    if (useGPU) {
        size_t inputSizeArr[MAX_INPUT_PORT] = {0};

        h_gate[serial].funcSer = funcSer;
        if (funcSer >= EvalC) { oWireSer[serial] = 0; ++serial; return ; }

        if (serial!=simulateSize) throw std::invalid_argument("non-trailing GPU padding");
        size_t iPortSize = truth_iPortSize[funcSer];
        for(unsigned short i=0;i < iPortSize; ++i) {
            wireSer = getSizeT(c, 0);
            h_gate[serial].iPort[i] = _simulator->getTrans(wireSer);
            inputSizeArr[i] = (*_wMgr)[wireSer]->deviceSize();
        }

        for (size_t pin=0; pin<iPortSize; ++pin) {
            size_t len=inputSizeArr[pin];
            if (len<2 || len-2>0xffffffffu) throw std::length_error("input waveform size");
            h_gate[serial].changes[pin]=unsigned(len-2);
        }
        for (size_t pin=iPortSize; pin<MAX_INPUT_PORT; ++pin)
            h_gate[serial].changes[pin]=0;
        sort(inputSizeArr, inputSizeArr + 6);
        expArray[serial][0] = inputSizeArr[5] + inputSizeArr[3] + inputSizeArr[2] + inputSizeArr[4] + inputSizeArr[1] + inputSizeArr[0] + 2;
        expArray[serial][1] = inputSizeArr[0];
        expArray[serial][2] = inputSizeArr[0] + 1;

        oWireSer[serial] = getSizeT(c, 0);
        h_oWireArr[serial] = (*_wMgr)[oWireSer[serial]];

        for(unsigned short i=0;i < iPortSize * MAX_DTUPLE; ++i)
            h_gate[serial].dTable[i] = getSizeT(c, 0);
        ++simulateSize;
    } else {
        if (funcSer >= EvalC)  { ++serial; return; }

        tTable* table     = (*_eMgr)[funcSer];
        size_t  inputSize = table->input_size();
        Gate* gate = new Gate(table, funcSer, inputSize);

        for(unsigned short i=0;i < inputSize+1; ++i)
            gate->insert_wire((*_wMgr)[getSizeT(c, 0)], i);

        for(unsigned short i=0;i < inputSize; ++i) {
            for(unsigned short d=0; d < MAX_DTUPLE; ++d) {
                gate->insert_delay(getSizeT(c), i, d);
            }
        }

        _gMgr->addGate(gate);
    }
    ++serial;
}

char*
interParser::jumpBlock(char* c) {
    size_t gateC = getSizeT(c, 0);
    return jumpline(c, gateC);
}
