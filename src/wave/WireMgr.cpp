#include "WireMgr.h"
using std::make_pair;

void
WireMgr::addsWire(string& name, size_t size, size_t serial, bool isInput) {
	if (serial>=TransList.size()) throw std::length_error("IR scalar range");
    sWire* wire = scalar(std::move(name), TransList[serial]);
    if (isInput) wire->getHis()->initializeInput();
	if (isInput) {
		nameMapper.insert(make_pair(wire->getName(), (Wire*)wire));
	}
	WireList.push_back((Wire*)wire);
	sWireList.push_back(wire);
}

void
WireMgr::addmWire(string& name, size_t size, size_t serial, size_t msb, size_t lsb, bool isInput) {
	if (serial>TransList.size() || size>TransList.size()-serial)
        throw std::length_error("IR bus range");
    if (dense && buses.size()==buses.capacity()) throw std::length_error("bus count");
    mWire* wire=dense ? &buses.emplace_back(name,size,msb,lsb)
                      : new mWire(name,size,msb,lsb);
	sWire* swire;

	for (size_t i=0;i<size;++i) {
		if (isInput) TransList[i+serial]->initializeInput();
        wire->push(i, TransList[i+serial]);
		swire = scalar(name +"\\[" + to_string(msb>lsb?msb-i:msb+i) + "\\]", TransList[i+serial]);
		sWireList.push_back(swire);
	}

	if (isInput) {
		nameMapper.insert(make_pair(wire->getName(), (Wire*)wire));
	}
	WireList.push_back((Wire*)wire);
}

void
WireMgr::connectWire(size_t l, size_t r) {
	if (r > 3) {
		if (!dense) delete TransList[l-4];
		TransList[l-4] = TransList[r-4];
	}
	else {
		TransList[l-4]->push_back(0, r);
	}
}
