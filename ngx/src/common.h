// Shared by the DLL's sources: the log, the engine binding, guarded parameter reads, the boundary guard.
#pragma once
#ifndef NOMINMAX
#define NOMINMAX
#endif
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <stdint.h>
#include <string>
#include <type_traits>
#include "ngx_abi.h"

// ---- log: OutputDebugString always, and a file: the one NR_NGX_LOG names, else compact_nr_ngx.log in the
// folder the host gives at init (NGX's "application data path", which is where NGX itself writes logs),
// else beside this DLL, else in %TEMP%. Lines written before the place is known are kept and written then.
void nrlog(const char* format, ...);
// The folder a host gives at init; null or not a folder: the places after it in the list above.
void nrlog_folder(const wchar_t* folder);

// ---- the engine: compact_nr.dll's Direct3D 12 adapter (native/vodka_bridge.h).
// Two-file build: bound by name at run time, so one engine binary serves the direct route and this one.
// One-file build (NR_ONE_FILE, build.ps1 -OneFile): the engine is linked into this DLL and called directly;
// NR_NGX_ENGINE still names another engine DLL to bind instead (to compare engines through one NGX file).
struct ModelParams {  // native/nr.h, NrParams
    uint32_t size, auto_mask;
    float style, tone, structure, skin, noise, blend, main_gain, full_skip, skip[5];
};
static_assert(sizeof(ModelParams) == 60, "ABI layout");
struct EngineApi {
    HMODULE module = nullptr;
    uint32_t (*abi)() = nullptr;
    const char* (*error)() = nullptr;
    int (*create)(const wchar_t*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void**) = nullptr;
    void (*destroy)(void*) = nullptr;
    void* (*input_fence)(void*) = nullptr;
    void* (*output_fence)(void*) = nullptr;
    int (*record_input)(void*, void*, void*, void*, uint32_t, uint32_t) = nullptr;
    int (*enqueue)(void*, uint64_t, uint32_t, float, float) = nullptr;
    int (*record_output)(void*, void*, void*) = nullptr;
    void (*set_intensity)(void*, float) = nullptr;  // round 3; absent in older engines
    int (*set_params)(void*, const ModelParams*) = nullptr;  // absent in older engines
    const char* (*engine_path)(void*) = nullptr;  // which rung of its chain the engine is on; absent in engines before 2026-12-25
    // What selftune.cpp needs (native/vodka_bridge.h, nr_d3d12_tune_*); all there, or tune_make is null.
    int (*create_plan)(const wchar_t*, void*, uint32_t, uint32_t, uint32_t, uint32_t, const char*, void**) = nullptr;
    int (*tune_card)(void*, void*) = nullptr;
    int (*tune_start)(void*) = nullptr;
    int (*tune_make)(void*, const wchar_t*, const char*, const volatile long*, void**) = nullptr;
    void (*tune_drop)(void*, void*, const volatile long*) = nullptr;
    void (*tune_stop)(void*, const volatile long*) = nullptr;
    int (*tune_enqueue)(void*, uint64_t, uint32_t, float, float, void*, uint32_t) = nullptr;
    int (*tune_times)(void*, void*, uint32_t, uint32_t*) = nullptr;
    int (*tune_checked)(void*, void*, uint32_t*, uint32_t*, uint32_t*) = nullptr;
    std::wstring path, weights;
    bool built_in = false;  // the engine inside this DLL
};
// Finds the engine and the weights once. Returns null and logs when one of them is not there.
const EngineApi* engine_api();
std::wstring module_folder();

// ---- parameter reads that cannot take the host down (a bad map pointer becomes "absent")
bool param_resource(const NVSDK_NGX_Parameter* p, const char* name, ID3D12Resource** out);
bool param_pointer(const NVSDK_NGX_Parameter* p, const char* name, void** out);
bool param_u32(const NVSDK_NGX_Parameter* p, const char* name, uint32_t* out);
bool param_f32(const NVSDK_NGX_Parameter* p, const char* name, float* out);
// A number whatever type the host gave it: a map may convert between the types or refuse the wrong one. `whole`: hosts
// give it as int or unsigned, so those are asked first, and a fraction is cut off. GIVEN_BAD: there, but not finite.
enum Given { GIVEN_NOT, GIVEN_OK, GIVEN_BAD };
Given param_number(const NVSDK_NGX_Parameter* p, const char* name, bool whole, float* out);
void param_set_i32(NVSDK_NGX_Parameter* p, const char* name, int value);
void param_set_u32(NVSDK_NGX_Parameter* p, const char* name, unsigned int value);

// ---- the boundary: nothing gets out of an export or of a thread of ours, neither a C++ exception nor a
// structured one (an access violation in a pointer the host gave, in the engine, in the driver). The DLL's
// sources are compiled with /EHa, so the locks and COM references of the frames in between are released on
// the way out (Microsoft's /EH page: /EHa "enables safe stack unwinding for both asynchronous exceptions and
// C++ exceptions"). The engine's own objects are compiled as the engine is (/EHsc): after a structured
// exception from inside it, the engine is not called again, not even to release it (Feature::poisoned).
struct Fault {
    unsigned long code = 0;   // 0: a C++ exception derived from std::exception (its text is in the log)
    void* address = nullptr;
};
namespace guard_detail {
int filter(EXCEPTION_POINTERS* info, Fault* fault);
void after(const char* where, const Fault& fault);       // logs; restores the guard page after a stack overflow
bool caught(const char* where, void (*call)(void*), void* context, Fault* fault);   // C++ exceptions
bool structured(const char* where, void (*call)(void*), void* context, Fault* fault);
}  // namespace guard_detail

// Runs `body`. False when it ended in an exception of either kind: logged with `where`, described in `*fault`.
template <class F> bool guarded(const char* where, F&& body, Fault* fault = nullptr) {
    typedef typename std::remove_reference<F>::type Body;
    Fault local;
    return guard_detail::structured(where, [](void* context) { (*static_cast<Body*>(context))(); }, (void*)&body,
                                    fault ? fault : &local);
}

// An export's body: its result, or `on_fault` when an exception came out of it.
template <class R, class F> R boundary(const char* where, R on_fault, F&& body) {
    R result = on_fault;
    auto run = [&] { result = body(); };
    return guarded(where, run) ? result : on_fault;
}

// ---- switches read once (see feature.cpp)
float env_float(const wchar_t* name, float fallback);
bool env_on(const wchar_t* name);
// NR_NGX_PASSTHROUGH=0: the answers of before this guard existed. A feature whose engine cannot be made is
// refused and a frame that fails is an error, instead of the picture being passed through.
bool passthrough_on_failure();
// NR_NGX_FAULT=<kind>[@n], for tests only: makes the n-th use of that place fail. Kinds: create-error,
// create-av, create-throw (making the engine), frame-error, frame-av, frame-throw (running the network),
// evaluate-av (in the evaluate call, with the feature's lock held), release-av, stall (the engine never
// signals its output fence). True when this call is the one to fail.
bool fault_now(const char* kind);
void fault_raise(const char* kind);   // the access violation or the C++ exception itself
