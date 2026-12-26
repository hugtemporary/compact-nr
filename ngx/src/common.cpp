#include "common.h"
#include <malloc.h>
#include <atomic>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <stdexcept>
#ifdef NR_ONE_FILE
#include "vodka_bridge.h"   // the engine linked into this DLL (native/)
#endif

extern HMODULE g_self;

namespace {
std::mutex log_mutex;
std::wstring log_path;
bool log_resolved = false;
std::string log_pending;   // lines written before the place of the file is known

std::wstring env(const wchar_t* name) {
    wchar_t buffer[1024];
    DWORD n = GetEnvironmentVariableW(name, buffer, 1024);
    return (n > 0 && n < 1024) ? std::wstring(buffer, n) : std::wstring();
}

bool exists(const std::wstring& path) {
    DWORD a = GetFileAttributesW(path.c_str());
    return a != INVALID_FILE_ATTRIBUTES && !(a & FILE_ATTRIBUTE_DIRECTORY);
}

bool is_folder(const wchar_t* path) {
    if (!path || !*path) return false;
    DWORD a = GetFileAttributesW(path);
    return a != INVALID_FILE_ATTRIBUTES && (a & FILE_ATTRIBUTE_DIRECTORY);
}

bool can_append(const std::wstring& path) {
    FILE* f = nullptr;
    if (_wfopen_s(&f, path.c_str(), L"ab") != 0 || !f) return false;
    fclose(f);
    return true;
}

// With log_mutex held. `folder`: what the host gave at init, or null.
void resolve_log(const wchar_t* folder) {
    const std::wstring named = env(L"NR_NGX_LOG");
    if (!named.empty()) {
        log_path = named == L"0" ? std::wstring() : named;
    } else if (is_folder(folder)) {
        log_path = std::wstring(folder);
        if (log_path.back() != L'\\' && log_path.back() != L'/') log_path += L'\\';
        log_path += L"compact_nr_ngx.log";
    } else if (!log_resolved) {
        // No folder from the host: beside this DLL, as the engine's own log; a folder that cannot be written: %TEMP%.
        log_path = module_folder() + L"\\compact_nr_ngx.log";
        if (!can_append(log_path)) {
            const std::wstring temp = env(L"TEMP");
            log_path = temp.empty() ? std::wstring() : temp + L"\\compact_nr_ngx.log";
        }
    }
    log_resolved = true;
}

// With log_mutex held: what is pending goes into the file.
void flush_log() {
    if (log_pending.empty()) return;
    if (log_path.empty()) {
        log_pending.clear();
        return;
    }
    FILE* f = nullptr;
    if (_wfopen_s(&f, log_path.c_str(), L"ab") == 0 && f) {
        fwrite(log_pending.data(), 1, log_pending.size(), f);
        fclose(f);
        log_pending.clear();
    } else if (log_pending.size() > 65536) {
        log_pending.clear();   // the file cannot be written: do not grow
    }
}
}  // namespace

std::wstring module_folder() {
    wchar_t buffer[1024];
    DWORD n = GetModuleFileNameW(g_self, buffer, 1024);
    std::wstring p(buffer, n < 1024 ? n : 0);
    size_t cut = p.find_last_of(L"\\/");
    return cut == std::wstring::npos ? L"." : p.substr(0, cut);
}

void nrlog_folder(const wchar_t* folder) {
    std::lock_guard<std::mutex> lock(log_mutex);
    if (log_resolved && !is_folder(folder)) return;
    resolve_log(folder);
    flush_log();
}

void nrlog(const char* format, ...) {
    char text[1024];
    va_list args;
    va_start(args, format);
    _vsnprintf_s(text, sizeof(text), _TRUNCATE, format, args);
    va_end(args);
    OutputDebugStringA("[compact-nr ngx] ");
    OutputDebugStringA(text);
    OutputDebugStringA("\n");
    std::lock_guard<std::mutex> lock(log_mutex);
    if (!log_resolved && !env(L"NR_NGX_LOG").empty()) resolve_log(nullptr);
    if (log_resolved && log_path.empty()) return;
    SYSTEMTIME t;
    GetLocalTime(&t);
    char line[1100];
    _snprintf_s(line, sizeof(line), _TRUNCATE, "%02d:%02d:%02d.%03d %s\r\n", t.wHour, t.wMinute, t.wSecond,
                t.wMilliseconds, text);
    if (log_pending.size() < 65536) log_pending += line;
    if (log_resolved) flush_log();
}

const EngineApi* engine_api() {
    static std::once_flag once;
    static EngineApi api;
    static bool ok = false;
    std::call_once(once, [] {
        // NR_NGX_ENGINE: an engine DLL's full path. Else, in the one-file build, the engine inside this DLL;
        // in the two-file build, compact_nr.dll beside this DLL.
        api.path = env(L"NR_NGX_ENGINE");
#ifdef NR_ONE_FILE
        api.built_in = api.path.empty();
#endif
        std::wstring folder = module_folder();
        if (api.built_in) {
            wchar_t self[1024];
            const DWORD n = GetModuleFileNameW(g_self, self, 1024);
            api.path = std::wstring(self, n < 1024 ? n : 0);
        } else {
            if (api.path.empty()) api.path = folder + L"\\compact_nr.dll";
            size_t cut = api.path.find_last_of(L"\\/");
            folder = cut == std::wstring::npos ? L"." : api.path.substr(0, cut);
        }
        // NR_NGX_WEIGHTS: the weight file. Else model_dwconv.fp16 beside the engine, which in the one-file
        // build is beside this DLL (its .qcal and .gcal are read from beside it by the engine).
        api.weights = env(L"NR_NGX_WEIGHTS");
        if (api.weights.empty()) api.weights = folder + L"\\model_dwconv.fp16";
        if (!api.built_in && !exists(api.path)) {
            nrlog("engine not found: %ls", api.path.c_str());
            return;
        }
        // A DLL built with the model inside (build.ps1 -OneFile -Weights) needs no file: the engine reads its
        // resource NR_MODEL when there is no file at this path (native/embed.cuh).
        if (!exists(api.weights) && api.built_in && FindResourceW(g_self, L"NR_MODEL", RT_RCDATA)) {
            nrlog("weights: no file %ls, the model inside this DLL is used", api.weights.c_str());
        } else if (!exists(api.weights)) {
            nrlog("weights not found: %ls (the weights file goes beside %s, or NR_NGX_WEIGHTS names it)", api.weights.c_str(),
                  api.built_in ? "this DLL" : "the engine");
            return;
        }
#ifdef NR_ONE_FILE
        if (api.built_in) {
            api.abi = nr_d3d12_abi;
            api.error = nr_d3d12_error;
            api.create = nr_d3d12_create;
            api.destroy = nr_d3d12_destroy;
            api.input_fence = nr_d3d12_input_fence;
            api.output_fence = nr_d3d12_output_fence;
            api.record_input = nr_d3d12_record_input;
            api.enqueue = nr_d3d12_enqueue;
            api.record_output = nr_d3d12_record_output;
            api.set_intensity = nr_d3d12_set_intensity;
            api.set_params = [](void* bridge, const ModelParams* params) {
                static_assert(sizeof(ModelParams) == sizeof(NrParams), "one layout");
                return nr_d3d12_set_params(bridge, reinterpret_cast<const NrParams*>(params));
            };
            api.engine_path = nr_d3d12_path;
            api.create_plan = nr_d3d12_create_plan;
            api.tune_card = [](void* bridge, void* card) { return nr_d3d12_tune_card(bridge, static_cast<NrTuneCard*>(card)); };
            api.tune_start = nr_d3d12_tune_start;
            api.tune_make = nr_d3d12_tune_make;
            api.tune_drop = nr_d3d12_tune_drop;
            api.tune_stop = nr_d3d12_tune_stop;
            api.tune_enqueue = nr_d3d12_tune_enqueue;
            api.tune_times = [](void* bridge, void* times, uint32_t capacity, uint32_t* count) { return nr_d3d12_tune_times(bridge, static_cast<NrTuneTime*>(times), capacity, count); };
            api.tune_checked = nr_d3d12_tune_checked;
        }
#endif
        if (!api.built_in) {
            // The engine's own dependencies (cuBLAS, when a path of its asks for it) are beside it.
            api.module = LoadLibraryExW(api.path.c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            if (!api.module) {
                nrlog("engine did not load (%lu): %ls", GetLastError(), api.path.c_str());
                return;
            }
            auto find = [](const char* name) { return (void*)GetProcAddress(api.module, name); };
            api.abi = (uint32_t (*)())find("nr_d3d12_abi");
            api.error = (const char* (*)())find("nr_d3d12_error");
            api.create = (int (*)(const wchar_t*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void**))find("nr_d3d12_create");
            api.destroy = (void (*)(void*))find("nr_d3d12_destroy");
            api.input_fence = (void* (*)(void*))find("nr_d3d12_input_fence");
            api.output_fence = (void* (*)(void*))find("nr_d3d12_output_fence");
            api.record_input = (int (*)(void*, void*, void*, void*, uint32_t, uint32_t))find("nr_d3d12_record_input");
            api.enqueue = (int (*)(void*, uint64_t, uint32_t, float, float))find("nr_d3d12_enqueue");
            api.record_output = (int (*)(void*, void*, void*))find("nr_d3d12_record_output");
            api.set_intensity = (void (*)(void*, float))find("nr_d3d12_set_intensity");
            api.set_params = (int (*)(void*, const ModelParams*))find("nr_d3d12_set_params");
            api.engine_path = (const char* (*)(void*))find("nr_d3d12_path");
            api.create_plan = (decltype(api.create_plan))find("nr_d3d12_create_plan");
            api.tune_card = (decltype(api.tune_card))find("nr_d3d12_tune_card");
            api.tune_start = (decltype(api.tune_start))find("nr_d3d12_tune_start");
            api.tune_make = (decltype(api.tune_make))find("nr_d3d12_tune_make");
            api.tune_drop = (decltype(api.tune_drop))find("nr_d3d12_tune_drop");
            api.tune_stop = (decltype(api.tune_stop))find("nr_d3d12_tune_stop");
            api.tune_enqueue = (decltype(api.tune_enqueue))find("nr_d3d12_tune_enqueue");
            api.tune_times = (decltype(api.tune_times))find("nr_d3d12_tune_times");
            api.tune_checked = (decltype(api.tune_checked))find("nr_d3d12_tune_checked");
            if (!api.create_plan || !api.tune_card || !api.tune_start || !api.tune_drop || !api.tune_stop || !api.tune_enqueue ||
                !api.tune_times || !api.tune_checked) api.tune_make = nullptr;
        }
        if (!api.abi || !api.error || !api.create || !api.destroy || !api.input_fence || !api.output_fence ||
            !api.record_input || !api.enqueue || !api.record_output) {
            nrlog("engine lacks the nr_d3d12_* entries: %ls", api.path.c_str());
            return;
        }
        if (api.abi() != 1) {
            nrlog("engine adapter ABI %u, expected 1", api.abi());
            return;
        }
        nrlog("engine %s%ls, weights %ls, intensity entry %s, model parameters %s, path entry %s", api.built_in ? "inside this DLL, " : "",
              api.path.c_str(), api.weights.c_str(), api.set_intensity ? "present" : "absent (blend in the resolve pass)",
              api.set_params ? "present" : "absent (not used)", api.engine_path ? "present" : "absent (the path is not known)");
        ok = true;
    });
    return ok ? &api : nullptr;
}

// ---------------------------------------------------------------- the boundary guard

namespace guard_detail {

int filter(EXCEPTION_POINTERS* info, Fault* fault) {
    const DWORD code = info->ExceptionRecord->ExceptionCode;
    // A debugger's own exceptions go on to it.
    if (code == EXCEPTION_BREAKPOINT || code == EXCEPTION_SINGLE_STEP) return EXCEPTION_CONTINUE_SEARCH;
    fault->code = code;
    fault->address = info->ExceptionRecord->ExceptionAddress;
    return EXCEPTION_EXECUTE_HANDLER;
}

void after(const char* where, const Fault& fault) {
    // Microsoft, _resetstkoflw: "Call _resetstkoflw to restore the guard page whenever recovery is done after a
    // stack overflow exception", from the body of the __except block, which is where this is called.
    const bool overflow = fault.code == EXCEPTION_STACK_OVERFLOW;
    const int restored = overflow ? _resetstkoflw() : 1;
    const char* name = fault.code == EXCEPTION_ACCESS_VIOLATION ? "access violation"
                     : overflow ? "stack overflow"
                     : fault.code == 0xE06D7363ul ? "a C++ exception that is not a std::exception"
                     : fault.code == 0xC06D007Eul ? "a delay-loaded DLL is missing"
                     : fault.code == 0xC06D007Ful ? "a delay-loaded entry is missing"
                     : "structured exception";
    nrlog("%s: %s (0x%08lx) at %p, kept from the host%s", where, name, fault.code, fault.address,
          restored ? "" : "; the stack's guard page could not be restored");
}

bool caught(const char* where, void (*call)(void*), void* context, Fault* fault) {
    try {
        call(context);
        return true;
    } catch (const std::exception& error) {
        fault->code = 0;
        nrlog("%s: exception kept from the host: %s", where, error.what());
        return false;
    }
}

bool structured(const char* where, void (*call)(void*), void* context, Fault* fault) {
    __try {
        return caught(where, call, context, fault);
    } __except (filter(GetExceptionInformation(), fault)) {
        after(where, *fault);
        return false;
    }
}

}  // namespace guard_detail

bool passthrough_on_failure() {
    static const bool on = env(L"NR_NGX_PASSTHROUGH") != L"0";
    return on;
}

bool fault_now(const char* kind) {
    static std::once_flag once;
    static std::string wanted;
    static long at = 1;
    static std::atomic<long> count{0};
    std::call_once(once, [] {
        char text[64];
        const DWORD n = GetEnvironmentVariableA("NR_NGX_FAULT", text, sizeof(text));
        if (n == 0 || n >= sizeof(text)) return;
        wanted = text;
        const size_t mark = wanted.find('@');
        if (mark != std::string::npos) {
            at = atol(wanted.c_str() + mark + 1);
            wanted.resize(mark);
        }
        nrlog("NR_NGX_FAULT: %s at its use number %ld (a test's switch)", wanted.c_str(), at);
    });
    return !wanted.empty() && wanted == kind && ++count == at;
}

void fault_raise(const char* kind) {
    nrlog("NR_NGX_FAULT: %s now", kind);
    if (strstr(kind, "-throw")) throw std::runtime_error("NR_NGX_FAULT");
    volatile int* nowhere = nullptr;
    *nowhere = 1;
}

// Each helper holds one guarded call and no C++ object, so a wild map pointer reads as "absent".
static bool raw_resource(const NVSDK_NGX_Parameter* p, const char* name, ID3D12Resource** out) {
    __try {
        ID3D12Resource* v = nullptr;
        if (ngx_ok(p->Get(name, &v))) { *out = v; return true; }
    } __except (EXCEPTION_EXECUTE_HANDLER) {}
    return false;
}
static bool raw_pointer(const NVSDK_NGX_Parameter* p, const char* name, void** out) {
    __try {
        void* v = nullptr;
        if (ngx_ok(p->Get(name, &v))) { *out = v; return true; }
    } __except (EXCEPTION_EXECUTE_HANDLER) {}
    return false;
}
static bool raw_u32(const NVSDK_NGX_Parameter* p, const char* name, uint32_t* out) {
    __try {
        unsigned int v = 0;
        if (ngx_ok(p->Get(name, &v))) { *out = v; return true; }
    } __except (EXCEPTION_EXECUTE_HANDLER) {}
    return false;
}
static bool raw_i32(const NVSDK_NGX_Parameter* p, const char* name, int* out) {
    __try {
        int v = 0;
        if (ngx_ok(p->Get(name, &v))) { *out = v; return true; }
    } __except (EXCEPTION_EXECUTE_HANDLER) {}
    return false;
}
static bool raw_f32(const NVSDK_NGX_Parameter* p, const char* name, float* out) {
    __try {
        float v = 0;
        if (ngx_ok(p->Get(name, &v))) { *out = v; return true; }
    } __except (EXCEPTION_EXECUTE_HANDLER) {}
    return false;
}

bool param_resource(const NVSDK_NGX_Parameter* p, const char* name, ID3D12Resource** out) {
    if (!p) return false;
    if (raw_resource(p, name, out)) return true;
    void* v = nullptr;
    if (raw_pointer(p, name, &v)) { *out = (ID3D12Resource*)v; return true; }
    return false;
}
bool param_pointer(const NVSDK_NGX_Parameter* p, const char* name, void** out) {
    return p && raw_pointer(p, name, out);
}
bool param_u32(const NVSDK_NGX_Parameter* p, const char* name, uint32_t* out) {
    if (!p) return false;
    if (raw_u32(p, name, out)) return true;
    int i = 0;
    if (raw_i32(p, name, &i)) { *out = (uint32_t)i; return true; }
    float f = 0;
    if (raw_f32(p, name, &f)) { *out = (uint32_t)f; return true; }
    return false;
}
bool param_f32(const NVSDK_NGX_Parameter* p, const char* name, float* out) {
    return p && raw_f32(p, name, out);
}
Given param_number(const NVSDK_NGX_Parameter* p, const char* name, bool whole, float* out) {
    if (!p) return GIVEN_NOT;
    float f = 0;
    // Asked first in both cases: a map that converts makes an ordinary integer out of a NaN.
    const bool real = raw_f32(p, name, &f);
    if (real && !std::isfinite(f)) return GIVEN_BAD;
    if (real && !whole) { *out = f; return GIVEN_OK; }
    int i = 0;
    if (raw_i32(p, name, &i)) { *out = (float)i; return GIVEN_OK; }
    uint32_t u = 0;
    if (raw_u32(p, name, &u)) { *out = (float)u; return GIVEN_OK; }
    if (real) { *out = std::trunc(f); return GIVEN_OK; }
    return GIVEN_NOT;
}
void param_set_i32(NVSDK_NGX_Parameter* p, const char* name, int value) {
    if (!p) return;
    __try { p->Set(name, value); } __except (EXCEPTION_EXECUTE_HANDLER) {}
}
void param_set_u32(NVSDK_NGX_Parameter* p, const char* name, unsigned int value) {
    if (!p) return;
    __try { p->Set(name, value); } __except (EXCEPTION_EXECUTE_HANDLER) {}
}
