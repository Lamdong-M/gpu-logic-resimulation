#include <climits>
#include "Signal.h"

const Event tHistory::dumb = {lastTick, valueZ};

void
tHistory::push_back(tUnit t, char v) {
    inputTotals.length=0;
	while (Size && (back().t >= t)) pop_back();
	if (Size && back().v == v) return;
	History.push_back({t, static_cast<tUnit>(v)});
	Size += 1;
}

void
tHistory::pop_back() {
    inputTotals.length=0;
	if (Size == 0) return;
	History.pop_back();
	Size -= 1;
}

const Event&
tHistory::operator[](const size_t i) const {
    if (i >= Size)
		return dumb;
	return History[i];
}

tUnit
tHistory::getTime   (const size_t i) const {
	if (i < Size && History[i].t!=lastTick) return History[i].t;
	else          return ~tUnit(0);
}

char
tHistory::getValue  (const size_t i) const {
	if (i < Size) return History[i].v;
	else          return dumb.v;
}
