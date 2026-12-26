// The exported nr_d3d12_* entries: which engine serves an adapter, decided when a session is made.
//   nr_vulkan.dll        the Vulkan backend, always.
//   NR_WITH_CUDA         the product DLL. An NVIDIA adapter gets the CUDA engine, whose adapter is compiled under the names
//                        nr_cuda_d3d12_*, and nothing about it changes; any other adapter gets the Vulkan backend, and no CUDA
//                        call is made. NR_BACKEND=vulkan or cuda forces one, for tests.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <cstdlib>
#include <cstring>

#include "adapter.h"

#define NR_ROUTES(X) \
    X(const char*, error, (), ()) \
    X(int, create, (const wchar_t* weights, void* device, uint32_t w, uint32_t h, uint32_t gw, uint32_t gh, void** out), (weights, device, w, h, gw, gh, out)) \
    X(void, destroy, (void* b), (b)) \
    X(void*, input_fence, (void* b), (b)) \
    X(void*, output_fence, (void* b), (b)) \
    X(int, record_input, (void* b, void* list, void* proxy, void* motion, uint32_t mw, uint32_t mh), (b, list, proxy, motion, mw, mh)) \
    X(int, enqueue, (void* b, uint64_t serial, uint32_t reset, float sx, float sy), (b, serial, reset, sx, sy)) \
    X(int, record_output, (void* b, void* list, void* output), (b, list, output)) \
    X(int, record_input_copies, (void* b, void* list, void* color, void* motion, uint32_t mw, uint32_t mh), (b, list, color, motion, mw, mh)) \
    X(int, record_output_copy, (void* b, void* list, void* output, uint32_t left), (b, list, output, left)) \
    X(void, set_intensity, (void* b, float intensity), (b, intensity)) \
    X(int, set_params, (void* b, const NrParams* params), (b, params)) \
    X(void*, buffer, (void* b, uint32_t which, uint32_t* pitch), (b, which, pitch)) \
    X(int, engine_time, (void* b, float* mean_ms, uint32_t* frames), (b, mean_ms, frames)) \
    X(const char*, path, (void* b), (b))

#ifdef NR_WITH_CUDA
extern "C" {
#define X(result, name, params, args) result nr_cuda_d3d12_##name params;
NR_ROUTES(X)
#undef X
// The search of a plan while frames run (ngx/src/selftune.cpp): the CUDA engine's alone.
int nr_cuda_d3d12_create_plan(const wchar_t* weights, void* device, uint32_t w, uint32_t h, uint32_t gw, uint32_t gh, const char* plan, void** out);
int nr_cuda_d3d12_tune_card(void* b, NrTuneCard* card);
const char* nr_cuda_d3d12_tune_plan(void* b);
int nr_cuda_d3d12_tune_start(void* b);
int nr_cuda_d3d12_tune_make(void* b, const wchar_t* weights, const char* plan, const volatile long* stop, void** candidate);
void nr_cuda_d3d12_tune_drop(void* b, void* candidate, const volatile long* stop);
void nr_cuda_d3d12_tune_stop(void* b, const volatile long* stop);
int nr_cuda_d3d12_tune_enqueue(void* b, uint64_t serial, uint32_t reset, float sx, float sy, void* candidate, uint32_t mode);
int nr_cuda_d3d12_tune_times(void* b, NrTuneTime* times, uint32_t capacity, uint32_t* count);
int nr_cuda_d3d12_tune_checked(void* b, void* candidate, uint32_t* checks, uint32_t* different, uint32_t* failures);
}
#endif

namespace {
struct Table {
#define X(result, name, params, args) result (*name) params;
    NR_ROUTES(X)
#undef X
};
const Table vulkan = {
#define X(result, name, params, args) nrvk::d3d12_##name,
    NR_ROUTES(X)
#undef X
};
#ifdef NR_WITH_CUDA
const Table cuda = {
#define X(result, name, params, args) nr_cuda_d3d12_##name,
    NR_ROUTES(X)
#undef X
};
#endif

struct Session { const Table* table; void* bridge; };
const Table* of(void* s) { return static_cast<Session*>(s)->table; }
void* in(void* s) { return static_cast<Session*>(s)->bridge; }
thread_local const Table* last = nullptr;

const Table* choose(void* device) {
#ifdef NR_WITH_CUDA
    const char* forced = std::getenv("NR_BACKEND");
    if (forced && !std::strcmp(forced, "vulkan")) return &vulkan;
    if (forced && !std::strcmp(forced, "cuda")) return &cuda;
    using Microsoft::WRL::ComPtr;
    if (!device) return &cuda;
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter> adapter;
    DXGI_ADAPTER_DESC desc{};
    const LUID luid = static_cast<ID3D12Device*>(device)->GetAdapterLuid();
    // dxgi.dll is there already (Direct3D 12 loaded it); a null vendor means it could not be asked: the engine of before.
    HMODULE m = LoadLibraryExW(L"dxgi.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
    auto make = m ? reinterpret_cast<HRESULT(WINAPI*)(UINT, REFIID, void**)>(GetProcAddress(m, "CreateDXGIFactory2")) : nullptr;
    if (!make || FAILED(make(0, IID_PPV_ARGS(&factory))) || FAILED(factory->EnumAdapterByLuid(luid, IID_PPV_ARGS(&adapter))) || FAILED(adapter->GetDesc(&desc))) return &cuda;
    return desc.VendorId == 0x10de ? &cuda : &vulkan;
#else
    (void)device;
    return &vulkan;
#endif
}
}   // namespace

extern "C" {
uint32_t nr_d3d12_abi() { return 1; }
uint32_t nr_d3d12_features() { return 1u | 2u | 4u | 8u | 16u | 32u; }
const char* nr_d3d12_error() { return last ? last->error() : ""; }

int nr_d3d12_create(const wchar_t* weights, void* device, uint32_t w, uint32_t h, uint32_t gw, uint32_t gh, void** out) {
    if (out) *out = nullptr;
    last = choose(device);
    void* bridge = nullptr;
    const int status = last->create(weights, device, w, h, gw, gh, out ? &bridge : nullptr);
    if (!status && out) *out = new Session{last, bridge};
    return status;
}
void nr_d3d12_destroy(void* b) {
    if (!b) return;
    last = of(b);
    last->destroy(in(b));
    delete static_cast<Session*>(b);
}
void* nr_d3d12_input_fence(void* b) { return b ? of(b)->input_fence(in(b)) : nullptr; }
void* nr_d3d12_output_fence(void* b) { return b ? of(b)->output_fence(in(b)) : nullptr; }
// A null session goes to the last engine used, which answers with an error of its own.
#define NR_TABLE (last = b ? of(b) : last ? last : &vulkan)
#define NR_INNER (b ? in(b) : nullptr)
int nr_d3d12_record_input(void* b, void* list, void* proxy, void* motion, uint32_t mw, uint32_t mh) { return NR_TABLE->record_input(NR_INNER, list, proxy, motion, mw, mh); }
int nr_d3d12_enqueue(void* b, uint64_t serial, uint32_t reset, float sx, float sy) { return NR_TABLE->enqueue(NR_INNER, serial, reset, sx, sy); }
int nr_d3d12_record_output(void* b, void* list, void* output) { return NR_TABLE->record_output(NR_INNER, list, output); }
int nr_d3d12_record_input_copies(void* b, void* list, void* color, void* motion, uint32_t mw, uint32_t mh) { return NR_TABLE->record_input_copies(NR_INNER, list, color, motion, mw, mh); }
int nr_d3d12_record_output_copy(void* b, void* list, void* output, uint32_t left) { return NR_TABLE->record_output_copy(NR_INNER, list, output, left); }
int nr_d3d12_set_params(void* b, const NrParams* params) { return NR_TABLE->set_params(NR_INNER, params); }
int nr_d3d12_engine_time(void* b, float* mean_ms, uint32_t* frames) { return NR_TABLE->engine_time(NR_INNER, mean_ms, frames); }
void nr_d3d12_set_intensity(void* b, float intensity) { if (b) of(b)->set_intensity(in(b), intensity); }
void* nr_d3d12_buffer(void* b, uint32_t which, uint32_t* pitch) {
    if (pitch) *pitch = 0;
    return b ? of(b)->buffer(in(b), which, pitch) : nullptr;
}
const char* nr_d3d12_path(void* b) { return b ? of(b)->path(in(b)) : ""; }

#ifdef NR_WITH_CUDA
// A plan and its search exist for the CUDA engine only. On another adapter these refuse with a message, and the NGX layer goes on
// without them. `candidate` is the CUDA engine's own handle, never a Session.
static bool tunable(void* b) {
    static const Table refusal = [] { Table t = vulkan; t.error = [] { return "no plan and no search of one on the Vulkan backend"; }; return t; }();
    const bool yes = b && of(b) == &cuda;
    last = yes ? &cuda : &refusal;
    return yes;
}
int nr_d3d12_create_plan(const wchar_t* weights, void* device, uint32_t w, uint32_t h, uint32_t gw, uint32_t gh, const char* plan, void** out) {
    if (!plan) return nr_d3d12_create(weights, device, w, h, gw, gh, out);
    if (out) *out = nullptr;
    if (choose(device) != &cuda) { tunable(nullptr); return 1; }
    last = &cuda;
    void* bridge = nullptr;
    const int status = nr_cuda_d3d12_create_plan(weights, device, w, h, gw, gh, plan, out ? &bridge : nullptr);
    if (!status && out) *out = new Session{&cuda, bridge};
    return status;
}
int nr_d3d12_tune_card(void* b, NrTuneCard* card) { return tunable(b) ? nr_cuda_d3d12_tune_card(in(b), card) : 1; }
const char* nr_d3d12_tune_plan(void* b) { return tunable(b) ? nr_cuda_d3d12_tune_plan(in(b)) : ""; }
int nr_d3d12_tune_start(void* b) { return tunable(b) ? nr_cuda_d3d12_tune_start(in(b)) : 1; }
int nr_d3d12_tune_make(void* b, const wchar_t* weights, const char* plan, const volatile long* stop, void** candidate) {
    if (candidate) *candidate = nullptr;
    return tunable(b) ? nr_cuda_d3d12_tune_make(in(b), weights, plan, stop, candidate) : 1;
}
void nr_d3d12_tune_drop(void* b, void* candidate, const volatile long* stop) { if (tunable(b)) nr_cuda_d3d12_tune_drop(in(b), candidate, stop); }
void nr_d3d12_tune_stop(void* b, const volatile long* stop) { if (tunable(b)) nr_cuda_d3d12_tune_stop(in(b), stop); }
int nr_d3d12_tune_enqueue(void* b, uint64_t serial, uint32_t reset, float sx, float sy, void* candidate, uint32_t mode) {
    return tunable(b) ? nr_cuda_d3d12_tune_enqueue(in(b), serial, reset, sx, sy, candidate, mode) : 1;
}
int nr_d3d12_tune_times(void* b, NrTuneTime* times, uint32_t capacity, uint32_t* count) {
    if (count) *count = 0;
    return tunable(b) ? nr_cuda_d3d12_tune_times(in(b), times, capacity, count) : 1;
}
int nr_d3d12_tune_checked(void* b, void* candidate, uint32_t* checks, uint32_t* different, uint32_t* failures) {
    return tunable(b) ? nr_cuda_d3d12_tune_checked(in(b), candidate, checks, different, failures) : 1;
}
#endif
}
