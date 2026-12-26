// A search for the best plan (native/plan.cuh) while the host's frames run (DECISIONS D45, step 2). A prototype: off unless
// NR_SELFTUNE=1. Off, or with an engine without the nr_d3d12_tune_* entries, the feature behaves as it does without this file.
//
// One thread of ours makes a second engine with another plan beside the one that serves, in the quiet moments between frames.
// The candidate first repeats frames behind the serving engine's output fence and must give the same bytes, output and history
// (a plan cannot change the picture, D35). Then it makes at most one frame in eight in the serving engine's place, with its
// history and seed, and hands them back; its time is compared with the frames before and behind it. The first candidate has the
// serving engine's own plan: what it measures is the method's own error. A candidate that wins beyond the noise, against both
// neighbours, twice, serves from then on, and its plan is kept for the next start.
//
// What the frame's thread does for this: a few atomic loads and one call into the engine as before. It never waits for the search.
//
//   NR_SELFTUNE=1              on. Anything else, or absent: off
//   NR_SELFTUNE_STORE=<folder> where results are kept (default %LOCALAPPDATA%\compact-nr). A file STOP in it ends every search
//                              and keeps stored plans from being used
//   NR_SELFTUNE_MARGIN_MB      card memory that must stay free beside the second engine (1024)
// For tests: NR_SELFTUNE_PLANS=<plan>;<plan> (the candidates, switches of one plan separated by spaces), NR_SELFTUNE_DEFAULT=<plan>
// (what is served at first), NR_SELFTUNE_PAIRS=<n> (96), NR_SELFTUNE_WAIT=<frames before the search> (300).
#pragma once
#include "common.h"
#include <atomic>
#include <string>
#include <vector>

class SelfTune {
public:
    static bool wanted();                        // NR_SELFTUNE=1, and no plan of the user's own (compact_nr.plan, NR_PLAN)
    // The plan a feature of this size is to be made with, as text; empty: none (nothing stored, not readable, not usable).
    static std::string stored(ID3D12Device* device, uint32_t width, uint32_t height);
    // Behind the engine's creation. Null when there is nothing to search. `poisoned`: no call into the engine once it is set.
    static SelfTune* start(const EngineApi* api, void* bridge, ID3D12Device* device, uint32_t width, uint32_t height,
                           const std::atomic<bool>* poisoned);

    // The thread that enqueues, in place of nr_d3d12_enqueue.
    int enqueue(uint64_t serial, uint32_t reset, float scale_x, float scale_y);
    void abandon() { stop_ = 1; }                // a frame failed: no more search. Does not wait
    // Ends the search and gives back what it holds. False: its thread did not end in time and still uses the engine, which must
    // then be left as it is (and so must this object).
    bool finish();
    ~SelfTune();

private:
    enum Phase { IDLE, CHECK, RUN, ADOPT };
    enum State { QUIET, MAKING, DROPPING, CHECKING, RUNNING, STATES };
    enum Verdict { STOPPED, FAILED, DIFFERENT, SLOWER, BETTER, NO_MEMORY };
    struct Tally { std::vector<float> call, interval; };
    struct Result { Verdict verdict = STOPPED; double gain = 0, error = 0; int pairs = 0; };
    SelfTune() = default;
    void main();
    void search();
    Result judge(const std::string& plan, bool control, int pairs, void** keep);
    Result measure(void* candidate, bool control, int pairs);
    void collect();
    bool memory_allows(bool have_one);
    bool sleep(int ms);                          // false: asked to stop
    void retract();                              // the frame's thread does not touch the candidate behind this
    void drop(void* candidate);
    void journal(const char* what, const std::string& plan, const std::string& note = std::string());
    void keep(const std::string& plan, const char* state);
    void summary();

    const EngineApi* api_ = nullptr;
    void* bridge_ = nullptr;
    const std::atomic<bool>* poisoned_ = nullptr;
    uint32_t width_ = 0, height_ = 0;
    void* adapter_ = nullptr;                    // IDXGIAdapter3
    HANDLE thread_ = nullptr;
    volatile long stop_ = 0;
    std::wstring folder_, file_;
    std::string serving_, stale_;                // plans, switches separated by spaces
    std::string head_;                           // card, sms, build, driver as plan lines
    bool broken_ = false;                        // a structured exception came out of the making of an engine: no more calls

    // Between the two threads.
    std::atomic<int> phase_{IDLE}, state_{QUIET};
    struct Inside { std::atomic<bool>& flag; explicit Inside(std::atomic<bool>& f) : flag(f) { flag = true; } ~Inside() { flag = false; } };
    std::atomic<void*> candidate_{nullptr};
    std::atomic<bool> inside_{false}, allowed_{false}, adopted_{false}, over_{false};
    std::atomic<double> usual_{0.0};             // the median interval between frames, ms
    std::atomic<uint64_t> frames_{0};
    // The frame's thread's own.
    double last_ = 0;
    int since_ = 0;
    int left_from_ = 0;
    Tally tally_[STATES];
    struct Moment { uint64_t serial; uint32_t mode; int state; };
    std::vector<Moment> moments_;
    // The search's own.
    struct Time { uint64_t serial; uint32_t mode; float ms; double at; };
    std::vector<Time> times_;
    double network_ = 0, bias_ = 0, bias_error_ = 0;
    size_t used_times_ = 0;
    uint64_t engine_bytes_ = 0;
    std::vector<std::string> seen_, lost_;       // candidates the journal names; those it has no answer for
};
