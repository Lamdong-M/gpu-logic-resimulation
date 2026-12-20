// Preserve the upstream SAIF byte layout. Format all signal records in one
// contiguous string, avoiding small allocations for names, numbers and lines.
#pragma once
#include <charconv>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include "Wire.h"

namespace wave {
inline bool fastSaif() {
    static const char* option = std::getenv("WAVE_FAST_SAIF");
    return !option || std::strcmp(option, "0") != 0;
}

inline void appendDecimal(std::string& buffer, tUnit value) {
    char digits[24];
    const auto end=std::to_chars(digits, digits+sizeof(digits), value).ptr;
    buffer.append(digits, end);
}

inline Activity durations(tHistory& history,tUnit on,tUnit off) {
    if (!history.measured.length && history.inputTotals.length) return history.inputTotals;
    tUnit zero=history.measured.zero, one=history.measured.one;
    if (!history.measured.length) {
        // The host also owns primary inputs, constants and non-resident histories.
        // Unknown before the first event. An end marker cannot be in [on, off).
        tUnit counted[4]={};
        tUnit last=on;
        unsigned value=valueX;
        for (const auto& event: history) {
            if (event.t>=off) break;
            if (event.t>on) {
                counted[value]+=event.t-last;
                last=event.t;
            }
            value=event.v;
        }
        counted[value]+=off-last;
        zero=counted[0];
        one=counted[1];
    }
    return {1,zero,one};
}

inline void appendRow(std::string& out,const std::string& name,tUnit zero,tUnit one,tUnit off) {
    if (zero>off || one>off-zero) throw std::logic_error("SAIF duration");
    out+='(';
    out+=name;
    out+="\n(T0 ";
    appendDecimal(out, zero);
    out+=") (T1 ";
    appendDecimal(out, one);
    out+=") (TX ";
    appendDecimal(out, off-zero-one);
    out+=")\n(TC  0) (IG 0 )\n)\n";
}
inline void appendSignal(std::string& out,const std::string& name,
                         tHistory& h,tUnit on,tUnit off) {
    auto a=durations(h,on,off);
    appendRow(out,name,a.zero,a.one,off-on);
}
} // namespace wave
