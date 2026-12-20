// Fast path for the time blocks of cad20-tgls VCDs. Header and dumpvars
// parsing, wire updates and the slow path all remain in upstream code.
#pragma once
#include "vcdParser.h"
#include <cstdlib>
#include <cstring>

namespace wave::vcd {

inline bool enabled() {
    const char* opt = std::getenv("WAVE_FAST_VCD");
    return !opt || std::strcmp(opt, "0") != 0;
}

inline bool separator(char c) {
    return c == ' ' || c == '\n';  // same token boundaries as getChar.h
}

inline tUnit timestamp(char*& cursor) {
    char* p = cursor;
    tUnit value = 0;
    // Fold decimal pairs without an unaligned read past the delimiter.
    // Unsigned arithmetic gives the same wraparound as upstream getULL.
    while (static_cast<unsigned>(*p-'0') < 10) {
        unsigned a = *p++ - '0';
        unsigned b = *p - '0';
        if (b >= 10) {
            value = value*10 + a;
            break;
        }
        value = value*100 + a*10 + b;
        ++p;
    }
    if (!separator(*p)) return getULL(cursor, 0);
    cursor = p+1;
    return value;
}

// VCD printable ASCII identifiers. Row 0 holds one-character symbols,
// rows 1..94 hold two-character symbols grouped by the second character.
// Out-of-range or longer symbols stay in the original string map.
constexpr unsigned radix = 94;
inline unsigned digit(char c) {
    return static_cast<unsigned>(c-'!');
}

inline void body(char* cursor, vcdParser& parser,
                 const std::unordered_map<std::string, Wire*>& symbols, tUnit stop) {
    std::vector<Wire*> direct(radix*(radix+1), nullptr);
    for (const auto& [key, wire] : symbols) {
        if (key.empty() || key.size() > 2 || digit(key[0]) >= radix) continue;
        if (key.size() == 2 && digit(key[1]) >= radix) continue;
        unsigned row = key.size() == 1 ? 0 : 1+digit(key[1]);
        direct[row*radix+digit(key[0])] = wire;
    }
    while (*cursor) {
        const tUnit t = timestamp(cursor);
        if (t > stop) return;
        while (*cursor && *cursor != '#') {
            // Leave cursor at the beginning of the change until lookup
            // succeeds. The original parser can then consume it verbatim.
            const bool vector_value = *cursor == 'b';
            char* key = vector_value ? jump(cursor) : cursor+1;
            unsigned col = digit(key[0]);
            if (col < radix) {
                const bool single = separator(key[1]);
                unsigned row = single ? 0 : 1+digit(key[1]);
                if (single || (row && row <= radix && separator(key[2]))) {
                    if (Wire* wire = direct[row*radix+col]) {
                        wire->addSignal(cursor + vector_value, t);
                        cursor = key + (row ? 3 : 2);
                        continue;
                    }
                }
            }
            parser.parseDump(cursor, t);
        }
        if (*cursor) ++cursor;  // skip '#'
    }
}

}  // namespace wave::vcd
