// The 55 exports of nvngx_dlssnr.dll (names and ordinals: nvngx_dlssnr.def).
//
// Signatures: where the public SDK header declares the function for a feature DLL (NGX_SNIPPET_BUILD in
// nvsdk_ngx.h and nvsdk_ngx_vk.h) the signature is that one, marked [sdk]. The rest are not public and
// are marked [inferred]: they take no more than they are known to be given and touch no memory they
// are not sure of (ANALYSIS.md part 1 has the table).
//
// Direct3D 12 is implemented on the engine. Direct3D 11, Vulkan and CUDA answer "not supported".
//
// Every export's body runs under the boundary guard (common.h): an exception of either kind, from our code,
// the engine or a pointer the host gave, ends as an error code (NGX_FAIL, or 0 from the version queries), never
// in the host.
#include <stdlib.h>
#include "feature.h"
#include <dxgi.h>
#include <set>

HMODULE g_self = nullptr;

namespace {
std::mutex g_mutex;
ID3D12Device* g_device = nullptr;  // the device of the last init, with a reference
unsigned long long g_app = 0;
std::set<Feature*> g_live;
unsigned int g_next_id = 1;

void drop_all() {
    std::set<Feature*> gone;
    {
        std::lock_guard<std::mutex> lock(g_mutex);
        gone.swap(g_live);
    }
    for (Feature* f : gone) delete f;
    std::lock_guard<std::mutex> lock(g_mutex);
    if (g_device) {
        g_device->Release();
        g_device = nullptr;
    }
}

// The first call of each export is logged: which ones a caller really uses, and in which order.
#define TRACE(name) do { static bool once_ = false; if (!once_) { once_ = true; nrlog("called: %s", name); } } while (0)

template <typename T> bool writable(T* p) {
    __try {
        volatile T probe = *p;
        *p = probe;
        return true;
    } __except (EXCEPTION_EXECUTE_HANDLER) {
        return false;
    }
}

NgxResult not_supported(const char* what) {
    static bool said = false;
    if (!said) nrlog("%s: this build runs on Direct3D 12 only (said once for all such calls)", what);
    said = true;
    return NGX_FAIL_FEATURE_NOT_SUPPORTED;
}

NgxResult requirement(NgxFeatureRequirement* out, uint32_t supported) {
    if (!out || !writable(&out->FeatureSupported)) return NGX_FAIL_INVALID_PARAMETER;
    out->FeatureSupported = supported;
    out->MinHWArchitecture = 0;
    out->MinOSVersion[0] = 0;
    return NGX_OK;
}

void populate(NVSDK_NGX_Parameter* p, bool available, NgxResult init) {
    param_set_i32(p, NR_P_AVAILABLE, available ? 1 : 0);
    param_set_i32(p, NR_P_NEEDS_DRIVER, 0);
    param_set_i32(p, NR_P_INIT_RESULT, (int)init);
}
}  // namespace

BOOL WINAPI DllMain(HINSTANCE instance, DWORD reason, LPVOID) {
    if (reason == DLL_PROCESS_ATTACH) {
        g_self = instance;
        DisableThreadLibraryCalls(instance);
#ifdef NR_ONE_FILE
        // The product's default (DECISIONS D43): the card's best path, else FP16, else the picture untouched. The engine
        // inside reads it from this DLL's own C runtime; NR_FALLBACK set from outside wins (0: no chain).
        if (!getenv("NR_FALLBACK")) _putenv_s("NR_FALLBACK", "1");
#endif
    }
    return TRUE;
}

extern "C" {

// ---------------------------------------------------------------- Direct3D 12

// [sdk] (application id, data path, device, SDK version, parameters)
NgxResult __cdecl NVSDK_NGX_D3D12_Init_Ext(unsigned long long app, const wchar_t* data_path, ID3D12Device* device,
                                           uint32_t version, const NVSDK_NGX_Parameter*) {
    return boundary<NgxResult>("NVSDK_NGX_D3D12_Init_Ext", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D12_Init_Ext");
        nrlog_folder(data_path);
        if (!device) return NGX_FAIL_INVALID_PARAMETER;
        std::lock_guard<std::mutex> lock(g_mutex);
        device->AddRef();
        if (g_device) g_device->Release();
        g_device = device;
        g_app = app;
        // The program that loads us. The ANSI call is on purpose: Vodka's direct loader refuses a DLL whose import
        // table lacks GetModuleFileNameA or GetModuleFileNameW (INTEGRATION I17); it answers "nvngx.dll" here.
        char program[MAX_PATH] = "";
        const DWORD length = GetModuleFileNameA(nullptr, program, MAX_PATH);
        const char* slash = length && length < MAX_PATH ? strrchr(program, '\\') : nullptr;
        nrlog("init: Direct3D 12, application 0x%llx, API version 0x%x, loaded by %s", app, version, slash ? slash + 1 : program);
        return NGX_OK;
    });
}

// [sdk] the same without the parameters
NgxResult __cdecl NVSDK_NGX_D3D12_Init(unsigned long long app, const wchar_t* data_path, ID3D12Device* device,
                                       uint32_t version) {
    return boundary<NgxResult>("NVSDK_NGX_D3D12_Init", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D12_Init");
        return NVSDK_NGX_D3D12_Init_Ext(app, data_path, device, version, nullptr);
    });
}

// [sdk]
NgxResult __cdecl NVSDK_NGX_D3D12_Shutdown1(ID3D12Device*) {
    return boundary<NgxResult>("NVSDK_NGX_D3D12_Shutdown1", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D12_Shutdown1");
        drop_all();
        nrlog("shutdown");
        return NGX_OK;
    });
}

// [sdk]
NgxResult __cdecl NVSDK_NGX_D3D12_Shutdown(void) {
    return boundary<NgxResult>("NVSDK_NGX_D3D12_Shutdown", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D12_Shutdown");
        return NVSDK_NGX_D3D12_Shutdown1(nullptr);
    });
}

// [sdk] No scratch buffer: the engine allocates its own memory.
NgxResult __cdecl NVSDK_NGX_D3D12_GetScratchBufferSize(int, const NVSDK_NGX_Parameter*, size_t* bytes) {
    return boundary<NgxResult>("NVSDK_NGX_D3D12_GetScratchBufferSize", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D12_GetScratchBufferSize");
        if (!bytes || !writable(bytes)) return NGX_FAIL_INVALID_PARAMETER;
        *bytes = 0;
        return NGX_OK;
    });
}

// [sdk] Without the Vulkan backend the engine is a CUDA program: an NVIDIA adapter, or "adapter unsupported".
NgxResult __cdecl NVSDK_NGX_D3D12_GetFeatureRequirements(IDXGIAdapter* adapter, const void*,
                                                         NgxFeatureRequirement* out) {
    return boundary<NgxResult>("NVSDK_NGX_D3D12_GetFeatureRequirements", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D12_GetFeatureRequirements");
        uint32_t supported = 0;
        if (adapter) {
            DXGI_ADAPTER_DESC desc{};
#ifndef NR_WITH_VULKAN   // with the Vulkan backend inside, every adapter is taken; one it cannot run on gets its picture back
            if (SUCCEEDED(adapter->GetDesc(&desc)) && desc.VendorId != 0x10DE) supported = 4;
#else
            (void)desc;
#endif
        }
        return requirement(out, supported);
    });
}

// [inferred] One parameter: the capability map the core fills for the host. The three values are the
// ones hosts read (LarpMoreBetter nr.rs, query_capabilities).
NgxResult __cdecl NVSDK_NGX_D3D12_PopulateParameters_Impl(NVSDK_NGX_Parameter* params) {
    return boundary<NgxResult>("NVSDK_NGX_D3D12_PopulateParameters_Impl", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D12_PopulateParameters_Impl");
        if (!params) return NGX_FAIL_INVALID_PARAMETER;
        const bool there = engine_api() != nullptr;
        populate(params, there, there ? NGX_OK : NGX_FAIL_UNABLE_TO_INIT_FEATURE);
        return NGX_OK;
    });
}

// [sdk]
NgxResult __cdecl NVSDK_NGX_D3D12_CreateFeature(ID3D12GraphicsCommandList* list, int feature,
                                                const NVSDK_NGX_Parameter* params, NVSDK_NGX_Handle** handle) {
    return boundary<NgxResult>("NVSDK_NGX_D3D12_CreateFeature", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D12_CreateFeature");
        nrlog_folder(nullptr);
        if (!handle || !writable(handle)) return NGX_FAIL_INVALID_PARAMETER;
        *handle = nullptr;
        if (feature != NGX_FEATURE_NEURAL_RENDERING) return NGX_FAIL_FEATURE_NOT_SUPPORTED;
        uint32_t w = 0, h = 0;
        if (!param_u32(params, NR_P_WIDTH, &w) || !w) param_u32(params, "Width", &w);
        if (!param_u32(params, NR_P_HEIGHT, &h) || !h) param_u32(params, "Height", &h);
        if (!w || !h) {
            nrlog("create: no " NR_P_WIDTH " / " NR_P_HEIGHT);
            return NGX_FAIL_INVALID_PARAMETER;
        }
        ComPtr<ID3D12Device> device;
        {
            std::lock_guard<std::mutex> lock(g_mutex);
            device = g_device;
        }
        if (!device && list) list->GetDevice(IID_PPV_ARGS(&device));
        if (!device) return NGX_FAIL_NOT_INITIALIZED;
        NgxResult result = NGX_OK;
        Feature* made = Feature::create(device.Get(), w, h, &result);
        if (!made) return result;
        made->report(params);
        std::lock_guard<std::mutex> lock(g_mutex);
        made->handle.Id = g_next_id++;
        g_live.insert(made);
        *handle = &made->handle;
        return NGX_OK;
    });
}

// [sdk]
NgxResult __cdecl NVSDK_NGX_D3D12_EvaluateFeature(ID3D12GraphicsCommandList* list, const NVSDK_NGX_Handle* handle,
                                                  const NVSDK_NGX_Parameter* params, NgxProgressCallback) {
    return boundary<NgxResult>("NVSDK_NGX_D3D12_EvaluateFeature", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D12_EvaluateFeature");
        if (!handle || !params) return NGX_FAIL_INVALID_PARAMETER;
        Feature* f = (Feature*)handle;
        {
            std::lock_guard<std::mutex> lock(g_mutex);
            if (!g_live.count(f)) return NGX_FAIL_FEATURE_NOT_FOUND;
        }
        const NgxResult result = f->evaluate(list, params);
        f->report(params);
        return result;
    });
}

// [sdk]
NgxResult __cdecl NVSDK_NGX_D3D12_ReleaseFeature(NVSDK_NGX_Handle* handle) {
    return boundary<NgxResult>("NVSDK_NGX_D3D12_ReleaseFeature", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D12_ReleaseFeature");
        Feature* f = (Feature*)handle;
        {
            std::lock_guard<std::mutex> lock(g_mutex);
            if (!f || !g_live.erase(f)) return NGX_FAIL_FEATURE_NOT_FOUND;
        }
        delete f;
        return NGX_OK;
    });
}

// ---------------------------------------------------------------- common [inferred]
// None of these is in the public header. They take no argument here that they would have to trust.

uint32_t __cdecl NVSDK_NGX_GetAPIVersion(void) {
    return boundary<uint32_t>("NVSDK_NGX_GetAPIVersion", 0, [&]() -> uint32_t {
        TRACE("NVSDK_NGX_GetAPIVersion");
        return NGX_SNIPPET_API_VERSION;
    });
}
unsigned long long __cdecl NVSDK_NGX_GetApplicationId(void) {
    return boundary<unsigned long long>("NVSDK_NGX_GetApplicationId", 0, [&]() -> unsigned long long {
        TRACE("NVSDK_NGX_GetApplicationId");
        return g_app;
    });
}
uint32_t __cdecl NVSDK_NGX_GetGPUArchitecture(void) {
    return boundary<uint32_t>("NVSDK_NGX_GetGPUArchitecture", 0, [&]() -> uint32_t {
        TRACE("NVSDK_NGX_GetGPUArchitecture");
        return 0;
    });
}
// Our own version, 1.0.0, in the major.minor.patch bytes other feature DLLs are reported to use.
uint32_t __cdecl NVSDK_NGX_GetSnippetVersion(void) {
    return boundary<uint32_t>("NVSDK_NGX_GetSnippetVersion", 0, [&]() -> uint32_t {
        TRACE("NVSDK_NGX_GetSnippetVersion");
        return 0x00010000u;
    });
}
// The arguments are not known; nothing is read or written.
NgxResult __cdecl NVSDK_NGX_GetDriverVersionEx(void*, uint32_t, void*) {
    return boundary<NgxResult>("NVSDK_NGX_GetDriverVersionEx", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_GetDriverVersionEx");
        return NGX_FAIL_NOT_IMPLEMENTED;
    });
}
NgxResult __cdecl NVSDK_NGX_SetOverrideStatusCallback(void*) {
    return boundary<NgxResult>("NVSDK_NGX_SetOverrideStatusCallback", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_SetOverrideStatusCallback");
        return NGX_OK;
    });
}
NgxResult __cdecl NVSDK_NGX_SetRuntimeParamsCallback(void*) {
    return boundary<NgxResult>("NVSDK_NGX_SetRuntimeParamsCallback", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_SetRuntimeParamsCallback");
        return NGX_OK;
    });
}
NgxResult __cdecl NVSDK_NGX_SetTelemetryEvaluateCallback(void*) {
    return boundary<NgxResult>("NVSDK_NGX_SetTelemetryEvaluateCallback", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_SetTelemetryEvaluateCallback");
        return NGX_OK;
    });
}

// ---------------------------------------------------------------- Direct3D 11: not supported
// [sdk] signatures; the device and context are never used.

NgxResult __cdecl NVSDK_NGX_D3D11_Init(unsigned long long, const wchar_t*, void*, uint32_t) {
    return boundary<NgxResult>("NVSDK_NGX_D3D11_Init", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D11_Init");
        return not_supported("Direct3D 11 init");
    });
}
NgxResult __cdecl NVSDK_NGX_D3D11_Init_Ext(unsigned long long, const wchar_t*, void*, uint32_t,
                                           const NVSDK_NGX_Parameter*) {
    return boundary<NgxResult>("NVSDK_NGX_D3D11_Init_Ext", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D11_Init_Ext");
        return not_supported("Direct3D 11 init");
    });
}
NgxResult __cdecl NVSDK_NGX_D3D11_Shutdown(void) {
    return boundary<NgxResult>("NVSDK_NGX_D3D11_Shutdown", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D11_Shutdown");
        return NGX_OK;
    });
}
NgxResult __cdecl NVSDK_NGX_D3D11_Shutdown1(void*) {
    return boundary<NgxResult>("NVSDK_NGX_D3D11_Shutdown1", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D11_Shutdown1");
        return NGX_OK;
    });
}
NgxResult __cdecl NVSDK_NGX_D3D11_GetScratchBufferSize(int, const NVSDK_NGX_Parameter*, size_t* bytes) {
    return boundary<NgxResult>("NVSDK_NGX_D3D11_GetScratchBufferSize", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D11_GetScratchBufferSize");
        if (bytes && writable(bytes)) *bytes = 0;
        return NGX_FAIL_FEATURE_NOT_SUPPORTED;
    });
}
NgxResult __cdecl NVSDK_NGX_D3D11_GetFeatureRequirements(IDXGIAdapter*, const void*, NgxFeatureRequirement* out) {
    return boundary<NgxResult>("NVSDK_NGX_D3D11_GetFeatureRequirements", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D11_GetFeatureRequirements");
        return requirement(out, 16);
    });
}
NgxResult __cdecl NVSDK_NGX_D3D11_PopulateParameters_Impl(NVSDK_NGX_Parameter* params) {
    return boundary<NgxResult>("NVSDK_NGX_D3D11_PopulateParameters_Impl", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D11_PopulateParameters_Impl");
        if (!params) return NGX_FAIL_INVALID_PARAMETER;
        populate(params, false, NGX_FAIL_FEATURE_NOT_SUPPORTED);
        return NGX_OK;
    });
}
NgxResult __cdecl NVSDK_NGX_D3D11_CreateFeature(void*, int, const NVSDK_NGX_Parameter*, NVSDK_NGX_Handle** handle) {
    return boundary<NgxResult>("NVSDK_NGX_D3D11_CreateFeature", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D11_CreateFeature");
        if (handle && writable(handle)) *handle = nullptr;
        return not_supported("Direct3D 11 create");
    });
}
NgxResult __cdecl NVSDK_NGX_D3D11_EvaluateFeature(void*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*,
                                                  NgxProgressCallback) {
    return boundary<NgxResult>("NVSDK_NGX_D3D11_EvaluateFeature", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D11_EvaluateFeature");
        return NGX_FAIL_FEATURE_NOT_SUPPORTED;
    });
}
NgxResult __cdecl NVSDK_NGX_D3D11_ReleaseFeature(NVSDK_NGX_Handle*) {
    return boundary<NgxResult>("NVSDK_NGX_D3D11_ReleaseFeature", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_D3D11_ReleaseFeature");
        return NGX_FAIL_FEATURE_NOT_FOUND;
    });
}

// ---------------------------------------------------------------- Vulkan: not supported
// [sdk] signatures (nvsdk_ngx_vk.h); Vulkan handles are pointers here and never used.

NgxResult __cdecl NVSDK_NGX_VULKAN_Init(unsigned long long, const wchar_t*, void*, void*, void*, uint32_t) {
    return boundary<NgxResult>("NVSDK_NGX_VULKAN_Init", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_VULKAN_Init");
        return not_supported("Vulkan init");
    });
}
NgxResult __cdecl NVSDK_NGX_VULKAN_Init_Ext(unsigned long long, const wchar_t*, void*, void*, void*, uint32_t,
                                            const NVSDK_NGX_Parameter*) {
    return boundary<NgxResult>("NVSDK_NGX_VULKAN_Init_Ext", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_VULKAN_Init_Ext");
        return not_supported("Vulkan init");
    });
}
NgxResult __cdecl NVSDK_NGX_VULKAN_Init_Ext2(unsigned long long, const wchar_t*, void*, void*, void*, void*, void*,
                                             uint32_t, const NVSDK_NGX_Parameter*) {
    return boundary<NgxResult>("NVSDK_NGX_VULKAN_Init_Ext2", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_VULKAN_Init_Ext2");
        return not_supported("Vulkan init");
    });
}
NgxResult __cdecl NVSDK_NGX_VULKAN_Shutdown(void) {
    return boundary<NgxResult>("NVSDK_NGX_VULKAN_Shutdown", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_VULKAN_Shutdown");
        return NGX_OK;
    });
}
NgxResult __cdecl NVSDK_NGX_VULKAN_Shutdown1(void*) {
    return boundary<NgxResult>("NVSDK_NGX_VULKAN_Shutdown1", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_VULKAN_Shutdown1");
        return NGX_OK;
    });
}
NgxResult __cdecl NVSDK_NGX_VULKAN_GetScratchBufferSize(int, const NVSDK_NGX_Parameter*, size_t* bytes) {
    return boundary<NgxResult>("NVSDK_NGX_VULKAN_GetScratchBufferSize", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_VULKAN_GetScratchBufferSize");
        if (bytes && writable(bytes)) *bytes = 0;
        return NGX_FAIL_FEATURE_NOT_SUPPORTED;
    });
}
NgxResult __cdecl NVSDK_NGX_VULKAN_GetFeatureRequirements(void*, void*, const void*, NgxFeatureRequirement* out) {
    return boundary<NgxResult>("NVSDK_NGX_VULKAN_GetFeatureRequirements", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_VULKAN_GetFeatureRequirements");
        return requirement(out, 16);
    });
}
NgxResult __cdecl NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements(const void*, uint32_t* count,
                                                                           void** properties) {
    return boundary<NgxResult>("NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_VULKAN_GetFeatureInstanceExtensionRequirements");
        if (count && writable(count)) *count = 0;
        if (properties && writable(properties)) *properties = nullptr;
        return NGX_OK;
    });
}
NgxResult __cdecl NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements(void*, void*, const void*, uint32_t* count,
                                                                         void** properties) {
    return boundary<NgxResult>("NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_VULKAN_GetFeatureDeviceExtensionRequirements");
        if (count && writable(count)) *count = 0;
        if (properties && writable(properties)) *properties = nullptr;
        return NGX_OK;
    });
}
NgxResult __cdecl NVSDK_NGX_VULKAN_PopulateParameters_Impl(NVSDK_NGX_Parameter* params) {
    return boundary<NgxResult>("NVSDK_NGX_VULKAN_PopulateParameters_Impl", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_VULKAN_PopulateParameters_Impl");
        if (!params) return NGX_FAIL_INVALID_PARAMETER;
        populate(params, false, NGX_FAIL_FEATURE_NOT_SUPPORTED);
        return NGX_OK;
    });
}
NgxResult __cdecl NVSDK_NGX_VULKAN_CreateFeature(void*, int, const NVSDK_NGX_Parameter*, NVSDK_NGX_Handle** handle) {
    return boundary<NgxResult>("NVSDK_NGX_VULKAN_CreateFeature", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_VULKAN_CreateFeature");
        if (handle && writable(handle)) *handle = nullptr;
        return not_supported("Vulkan create");
    });
}
NgxResult __cdecl NVSDK_NGX_VULKAN_CreateFeature1(void*, void*, int, const NVSDK_NGX_Parameter*,
                                                  NVSDK_NGX_Handle** handle) {
    return boundary<NgxResult>("NVSDK_NGX_VULKAN_CreateFeature1", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_VULKAN_CreateFeature1");
        if (handle && writable(handle)) *handle = nullptr;
        return not_supported("Vulkan create");
    });
}
NgxResult __cdecl NVSDK_NGX_VULKAN_EvaluateFeature(void*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*,
                                                   NgxProgressCallback) {
    return boundary<NgxResult>("NVSDK_NGX_VULKAN_EvaluateFeature", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_VULKAN_EvaluateFeature");
        return NGX_FAIL_FEATURE_NOT_SUPPORTED;
    });
}
NgxResult __cdecl NVSDK_NGX_VULKAN_ReleaseFeature(NVSDK_NGX_Handle*) {
    return boundary<NgxResult>("NVSDK_NGX_VULKAN_ReleaseFeature", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_VULKAN_ReleaseFeature");
        return NGX_FAIL_FEATURE_NOT_FOUND;
    });
}

// ---------------------------------------------------------------- CUDA: not supported in this build
// [sdk] signatures. The engine's nr_* interface (CUDA addresses) is the natural base for these; no
// host on this machine uses them (ANALYSIS.md part 1).

NgxResult __cdecl NVSDK_NGX_CUDA_Init(unsigned long long, const wchar_t*, uint32_t) {
    return boundary<NgxResult>("NVSDK_NGX_CUDA_Init", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_CUDA_Init");
        return not_supported("CUDA init");
    });
}
NgxResult __cdecl NVSDK_NGX_CUDA_Init_Ext(unsigned long long, const wchar_t*, uint32_t, const NVSDK_NGX_Parameter*) {
    return boundary<NgxResult>("NVSDK_NGX_CUDA_Init_Ext", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_CUDA_Init_Ext");
        return not_supported("CUDA init");
    });
}
// [inferred] Exported by the feature DLL although the header gives it to the application side only:
// taken as Init_Ext1 without the parameters.
NgxResult __cdecl NVSDK_NGX_CUDA_Init1(unsigned long long, const wchar_t*, NgxCudaDevice*, uint32_t) {
    return boundary<NgxResult>("NVSDK_NGX_CUDA_Init1", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_CUDA_Init1");
        return not_supported("CUDA init");
    });
}
NgxResult __cdecl NVSDK_NGX_CUDA_Init_Ext1(unsigned long long, const wchar_t*, NgxCudaDevice*, uint32_t,
                                           const NVSDK_NGX_Parameter*) {
    return boundary<NgxResult>("NVSDK_NGX_CUDA_Init_Ext1", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_CUDA_Init_Ext1");
        return not_supported("CUDA init");
    });
}
NgxResult __cdecl NVSDK_NGX_CUDA_Shutdown(void) {
    return boundary<NgxResult>("NVSDK_NGX_CUDA_Shutdown", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_CUDA_Shutdown");
        return NGX_OK;
    });
}
NgxResult __cdecl NVSDK_NGX_CUDA_Shutdown1(NgxCudaDevice*) {
    return boundary<NgxResult>("NVSDK_NGX_CUDA_Shutdown1", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_CUDA_Shutdown1");
        return NGX_OK;
    });
}
NgxResult __cdecl NVSDK_NGX_CUDA_GetScratchBufferSize(int, const NVSDK_NGX_Parameter*, size_t* bytes) {
    return boundary<NgxResult>("NVSDK_NGX_CUDA_GetScratchBufferSize", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_CUDA_GetScratchBufferSize");
        if (bytes && writable(bytes)) *bytes = 0;
        return NGX_FAIL_FEATURE_NOT_SUPPORTED;
    });
}
NgxResult __cdecl NVSDK_NGX_CUDA_GetFeatureRequirements(int, const void*, NgxFeatureRequirement* out) {
    return boundary<NgxResult>("NVSDK_NGX_CUDA_GetFeatureRequirements", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_CUDA_GetFeatureRequirements");
        return requirement(out, 16);
    });
}
NgxResult __cdecl NVSDK_NGX_CUDA_PopulateParameters_Impl(NVSDK_NGX_Parameter* params) {
    return boundary<NgxResult>("NVSDK_NGX_CUDA_PopulateParameters_Impl", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_CUDA_PopulateParameters_Impl");
        if (!params) return NGX_FAIL_INVALID_PARAMETER;
        populate(params, false, NGX_FAIL_FEATURE_NOT_SUPPORTED);
        return NGX_OK;
    });
}
NgxResult __cdecl NVSDK_NGX_CUDA_CreateFeature(int, const NVSDK_NGX_Parameter*, NVSDK_NGX_Handle** handle) {
    return boundary<NgxResult>("NVSDK_NGX_CUDA_CreateFeature", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_CUDA_CreateFeature");
        if (handle && writable(handle)) *handle = nullptr;
        return not_supported("CUDA create");
    });
}
NgxResult __cdecl NVSDK_NGX_CUDA_CreateFeature1(NgxCudaDevice*, int, const NVSDK_NGX_Parameter*,
                                                NVSDK_NGX_Handle** handle) {
    return boundary<NgxResult>("NVSDK_NGX_CUDA_CreateFeature1", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_CUDA_CreateFeature1");
        if (handle && writable(handle)) *handle = nullptr;
        return not_supported("CUDA create");
    });
}
NgxResult __cdecl NVSDK_NGX_CUDA_EvaluateFeature(const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*,
                                                 NgxProgressCallback) {
    return boundary<NgxResult>("NVSDK_NGX_CUDA_EvaluateFeature", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_CUDA_EvaluateFeature");
        return NGX_FAIL_FEATURE_NOT_SUPPORTED;
    });
}
NgxResult __cdecl NVSDK_NGX_CUDA_ReleaseFeature(NVSDK_NGX_Handle*) {
    return boundary<NgxResult>("NVSDK_NGX_CUDA_ReleaseFeature", NGX_FAIL, [&]() -> NgxResult {
        TRACE("NVSDK_NGX_CUDA_ReleaseFeature");
        return NGX_FAIL_FEATURE_NOT_FOUND;
    });
}

}  // extern "C"
