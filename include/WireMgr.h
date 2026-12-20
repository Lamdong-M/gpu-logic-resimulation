#ifndef WIREMGR_H
#define WIREMGR_H

#include "Wire.h"
#include <cstdlib>
#include <cstring>
#include <stdexcept>

#include <unordered_map>
using std::unordered_map;


class WireMgr
{
private:
    unordered_map<string,Wire*> nameMapper;   // name -> signal *For searching the signal by name while parsing Netlist
    vector<Wire*>                 WireList;   // Contains all wire (bus and not bounded wire.)
    vector<sWire*>               sWireList;
    vector<tHistory*>            TransList;

public:
    // reserve() once. The VCD and SAIF workers retain pointers to these
    // objects. No vector is allowed to grow beyond its initial capacity.
    bool dense=false;
    vector<tHistory> histories;
    vector<sWire> scalars;
    vector<mWire> buses;
    sWire* scalar(string name,tHistory* history) {
        if (!dense) return new sWire(std::move(name),1,history);
        if (scalars.size()>=scalars.capacity()) throw std::length_error("scalar count");
        return &scalars.emplace_back(std::move(name),1,history);
    }
    WireMgr(size_t ts, size_t ws,bool gpuOnly=false)
        : nameMapper() {
            TransList.resize(ts); WireList.reserve(ws);
            const char* flag=std::getenv("WAVE_HOST");
            dense=gpuOnly && (!flag || !std::strcmp(flag,"1"));
            if (flag && std::strcmp(flag,"1") && std::strcmp(flag,"0"))
                throw std::invalid_argument("WAVE_HOST must be 0 or 1");
            if (dense) {
                scalars.reserve(ts);
                sWireList.reserve(ts);
                buses.reserve(ws);
                histories.reserve(ts);
                for(size_t i=0;i<ts;++i) TransList[i]=&histories.emplace_back(true);
            } else {
                for(size_t i=0;i<ts;++i) TransList[i]=new tHistory();
            }
        }

    void addsWire    (string&, size_t, size_t, bool);
    void addmWire    (string&, size_t, size_t, size_t, size_t, bool);
    void connectWire (size_t , size_t);


    inline tHistory*     operator[] (size_t i)     const { return TransList[i-4]; }
    inline Wire*         getWire    (string& name) const { return nameMapper.find(name)->second; }
    inline vector<Wire*>& getWireList()   { return WireList; }
    inline vector<sWire*>& getsWireList() { return sWireList; }
    inline sWire* getsWire(size_t i) { return sWireList[i-4]; }

#ifdef DEBUG
    friend ostream& operator<<(ostream& os, WireMgr& mgr) {
        for(auto w: mgr.WireList)
            cout << *w;
        return os;
    }
#endif
};

#endif
