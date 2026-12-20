#ifndef SIGNAL_H
#define SIGNAL_H

#include "util.h"

#include <vector>
using std::vector;

#define ULL unsigned long long
typedef unsigned long long tUnit;

// compact_event: internal x86_64/sm_70 representation. Never serialize the bit fields.
constexpr tUnit lastTick=(tUnit(1)<<62)-1;
struct Event {
    tUnit t:62;
    tUnit v:2;

#ifdef DEBUG_LIB
	bool operator== (const Event& e) {
		return t == e.t && v == e.v;
	}
#endif
};
static_assert(sizeof(Event)==8, "unsupported event layout");
typedef vector<Event> EventList;
struct Activity { size_t length; tUnit zero,one; };

typedef class TransitionHistory {
	private:
		EventList History;
		size_t Size;
		const static Event dumb;
		bool deleted;

	public:
		        Activity measured{0,0,0}, inputTotals{0,0,0};
        // Keep host vector size separate from device-resident waveform length.
        size_t deviceSize() const { return measured.length ? measured.length : Size; }
        void reserveInput(size_t n) { History.reserve(n); }
        void initializeInput() {
            if (!Size && !deleted) push_back(0,valueX);
        }
        explicit TransitionHistory(bool lazy=false): History(), Size(0), deleted(false) {
			if (lazy) return;
            History.reserve(1);
			this->push_back(0, valueX);
		};

		void push_back (tUnit, char);
        void appendInput(const EventList& src) {
            if (src.empty()) return;
            inputTotals.length=0;
            auto first = src.begin();
            // The only possible overlap with an earlier chunk is at its
            // last tick. Retain the last assignment, just like push_back.
            while (Size && History.back().t >= first->t) pop_back();
            if (Size && History.back().v == first->v) ++first;
            History.insert(History.end(), first, src.end());
            Size = History.size();
        }
		void pop_back  ();

		const Event& operator[] (const size_t) const;
		tUnit getTime    (const size_t) const;
		char getValue   (const size_t) const;

		inline const size_t& size () const { return Size; }
		inline       void clear()       { EventList().swap(History); Size = 0; deleted = true; }
		inline       void resize(size_t &s){ inputTotals.length=0; History.clear(); Size = s; History.resize(s); }
		inline const bool isDeleted()   { return deleted; }
		inline 		 void push_end()    { if ( History.back().t == lastTick ) return ; History.push_back(dumb); ++Size; }

		inline const Event& front() { return History[0]; }
		inline       Event* getHis() { return &History.front(); }
		inline const Event& back () { return History.back(); }
		inline EventList::iterator begin() { return History.begin(); }
		inline EventList::iterator end  () { return History.end();   }

} tHistory;

#endif
