// The Direct3D 12 feature on top of the engine's adapter (nr_d3d12_*).
//
// NGX's evaluate call records into the caller's command list; the engine runs on a CUDA stream and
// cannot be recorded into a list. Two ways out, both here (ANALYSIS.md part 2):
//
//  list mode (the plain NGX protocol, any host): the call records two compute passes of ours into the
//    host's list. "encode" reads Color and MVec as shader resources and writes them into textures of
//    ours; "resolve" writes the newest finished network picture into Output. A marker value copied
//    into a readback buffer at the end tells our worker thread that the host's list has executed; the
//    worker then runs the network on a queue of its own. So the picture a frame shows is the network's
//    picture of the frame before (the first frames pass through).
//
//  queue mode (a host that sets DLSSNR.Queue and has already submitted what makes Color): the same
//    passes on lists of ours, executed on the host's queue around the engine's fences. Same frame.
//
// The host's textures are only ever read as shader resources and written as unordered access, the
// states NGX hosts keep them in (legacy NON_PIXEL_SHADER_RESOURCE / UNORDERED_ACCESS, or the matching
// enhanced-barrier layouts): no barrier of ours touches them.
//
// The host never pays for a failure of ours (nr-dropin's rule: "anything unexpected ends in a plain copy of
// the input, never in a crash"). A feature whose engine cannot be made (no weights, no CUDA device, a path the
// build does not carry) is still made: it passes every picture through with the resolve pass. A frame the
// network cannot run turns the network off for the rest of the feature's life and is passed through, and so
// is every frame after it. Engine calls are made under a guard (common.h); after a structured exception from
// inside the engine it is not called again. NR_NGX_PASSTHROUGH=0 gives the answers of before: creation
// refused, the frame an error.
#include "feature.h"
#include "selftune.h"
#include <d3dcompiler.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <string>

namespace {

const char shader_source[] = R"hlsl(
cbuffer C : register(b0) {
    uint2 colorBase; uint2 size;
    uint2 mvBase; uint2 mvSize;
    uint2 outBase; uint mode; uint encoding;
    float intensity; float exposure; uint hasMv; uint outEncoding;
};
Texture2D<float4> Color : register(t0);
Texture2D<float4> MVec : register(t1);
Texture2D<float4> ShownIn : register(t2);
Texture2D<float4> ShownOut : register(t3);
RWTexture2D<float4> In : register(u0);
RWTexture2D<float2> MV : register(u1);
RWTexture2D<float4> Output : register(u2);

float3 oetf(float3 x) {
    x = saturate(x);
    return lerp(x * 12.92, 1.055 * pow(x, 1.0 / 2.4) - 0.055, step(0.0031308, x));
}
float3 eotf(float3 x) {
    return lerp(x / 12.92, pow((x + 0.055) / 1.055, 2.4), step(0.04045, x));
}
// encoding 0: display-referred codes, kept as they are. 1: a view that decodes sRGB. 2: scene-linear.
float3 to_proxy(float3 c) {
    if (encoding == 0) return c;
    if (encoding == 1) return oetf(c);
    float3 x = max(c, 0.0) * exposure;
    float m = max(x.r, max(x.g, x.b));
    return oetf(x / (1.0 + m));
}
float3 from_proxy(float3 p) {
    if (outEncoding == 0) return p;
    if (outEncoding == 1) return eotf(p);
    float3 y = eotf(p);
    float m = min(max(y.r, max(y.g, y.b)), 0.996);
    return y / (1.0 - m) / exposure;
}

[numthreads(8, 8, 1)]
void encode(uint3 id : SV_DispatchThreadID) {
    if (id.x < size.x && id.y < size.y) {
        float4 c = Color.Load(int3(colorBase + id.xy, 0));
        In[id.xy] = float4(to_proxy(c.rgb), c.a);
    }
    if (hasMv != 0 && id.x < mvSize.x && id.y < mvSize.y)
        MV[id.xy] = MVec.Load(int3(mvBase + id.xy, 0)).xy;
}

// mode 0: the picture as it came. 1: the network's picture. 2: the same, blended by intensity here.
[numthreads(8, 8, 1)]
void resolve(uint3 id : SV_DispatchThreadID) {
    if (id.x >= size.x || id.y >= size.y) return;
    if (mode == 0) {
        float4 c = Color.Load(int3(colorBase + id.xy, 0));
        if (encoding != outEncoding) c.rgb = from_proxy(to_proxy(c.rgb));
        Output[outBase + id.xy] = c;
        return;
    }
    float4 n = ShownOut.Load(int3(id.xy, 0));
    if (mode == 2) {
        float4 i = ShownIn.Load(int3(id.xy, 0));
        n.rgb = saturate(i.rgb + (n.rgb - i.rgb) * intensity);
    }
    Output[outBase + id.xy] = float4(from_proxy(n.rgb), n.a);
}
)hlsl";

struct Constants {
    uint32_t color_base[2], size[2];
    uint32_t mv_base[2], mv_size[2];
    uint32_t out_base[2], mode, encoding;
    float intensity, exposure;
    uint32_t has_mv, out_encoding;
};
static_assert(sizeof(Constants) == 64, "sixteen root constants");

struct FormatInfo {
    DXGI_FORMAT view;
    int encoding;  // -1: not taken
};

FormatInfo color_format(DXGI_FORMAT f, bool writable) {
    switch (f) {
    case DXGI_FORMAT_R8G8B8A8_TYPELESS:
    case DXGI_FORMAT_R8G8B8A8_UNORM: return {DXGI_FORMAT_R8G8B8A8_UNORM, 0};
    case DXGI_FORMAT_B8G8R8A8_TYPELESS:
    case DXGI_FORMAT_B8G8R8A8_UNORM: return {DXGI_FORMAT_B8G8R8A8_UNORM, 0};
    case DXGI_FORMAT_R8G8B8A8_UNORM_SRGB: return {f, writable ? -1 : 1};
    case DXGI_FORMAT_B8G8R8A8_UNORM_SRGB: return {f, writable ? -1 : 1};
    case DXGI_FORMAT_R16G16B16A16_TYPELESS:
    case DXGI_FORMAT_R16G16B16A16_FLOAT: return {DXGI_FORMAT_R16G16B16A16_FLOAT, 2};
    case DXGI_FORMAT_R32G32B32A32_FLOAT: return {f, 2};
    case DXGI_FORMAT_R11G11B10_FLOAT: return {f, 2};
    default: return {DXGI_FORMAT_UNKNOWN, -1};
    }
}

DXGI_FORMAT motion_format(DXGI_FORMAT f) {
    switch (f) {
    case DXGI_FORMAT_R16G16_TYPELESS:
    case DXGI_FORMAT_R16G16_FLOAT: return DXGI_FORMAT_R16G16_FLOAT;
    case DXGI_FORMAT_R32G32_TYPELESS:
    case DXGI_FORMAT_R32G32_FLOAT: return DXGI_FORMAT_R32G32_FLOAT;
    case DXGI_FORMAT_R16G16B16A16_FLOAT:
    case DXGI_FORMAT_R32G32B32A32_FLOAT: return f;
    default: return DXGI_FORMAT_UNKNOWN;
    }
}

D3D12_RESOURCE_BARRIER transition(ID3D12Resource* r, D3D12_RESOURCE_STATES before, D3D12_RESOURCE_STATES after) {
    D3D12_RESOURCE_BARRIER b{};
    b.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    b.Transition.pResource = r;
    b.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    b.Transition.StateBefore = before;
    b.Transition.StateAfter = after;
    return b;
}

const D3D12_RESOURCE_STATES SRV_STATE = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
const D3D12_RESOURCE_STATES UAV_STATE = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

bool make_texture(ID3D12Device* device, uint32_t w, uint32_t h, DXGI_FORMAT format, D3D12_RESOURCE_STATES state,
                  ComPtr<ID3D12Resource>& out) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = D3D12_HEAP_TYPE_DEFAULT;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    desc.Width = w;
    desc.Height = h;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.Format = format;
    desc.SampleDesc.Count = 1;
    // Simultaneous access: in list mode the worker's queue reads a slot the host's list wrote while the
    // rest of that list is still running (the marker says the writes themselves have executed).
    desc.Flags = D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS | D3D12_RESOURCE_FLAG_ALLOW_SIMULTANEOUS_ACCESS;
    return SUCCEEDED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                                     IID_PPV_ARGS(&out)));
}

bool make_buffer(ID3D12Device* device, D3D12_HEAP_TYPE type, uint64_t bytes, D3D12_RESOURCE_STATES state,
                 ComPtr<ID3D12Resource>& out) {
    D3D12_HEAP_PROPERTIES heap{};
    heap.Type = type;
    D3D12_RESOURCE_DESC desc{};
    desc.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    desc.Width = bytes;
    desc.Height = 1;
    desc.DepthOrArraySize = 1;
    desc.MipLevels = 1;
    desc.SampleDesc.Count = 1;
    desc.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return SUCCEEDED(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &desc, state, nullptr,
                                                     IID_PPV_ARGS(&out)));
}

typedef HRESULT(WINAPI* CompileFn)(LPCVOID, SIZE_T, LPCSTR, const D3D_SHADER_MACRO*, ID3DInclude*, LPCSTR, LPCSTR,
                                   UINT, UINT, ID3DBlob**, ID3DBlob**);

bool compile(const char* entry, ComPtr<ID3DBlob>& code) {
    static CompileFn fn = [] {
        HMODULE m = LoadLibraryExW(L"d3dcompiler_47.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
        return m ? (CompileFn)GetProcAddress(m, "D3DCompile") : nullptr;
    }();
    if (!fn) {
        nrlog("d3dcompiler_47.dll is not there");
        return false;
    }
    ComPtr<ID3DBlob> errors;
    HRESULT hr = fn(shader_source, sizeof(shader_source) - 1, "compact_nr_ngx", nullptr, nullptr, entry, "cs_5_0",
                    D3DCOMPILE_OPTIMIZATION_LEVEL3, 0, &code, &errors);
    if (FAILED(hr)) {
        nrlog("shader %s: %s", entry, errors ? (const char*)errors->GetBufferPointer() : "compile failed");
        return false;
    }
    return true;
}

double now_ms() {
    static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }();
    LARGE_INTEGER t;
    QueryPerformanceCounter(&t);
    return 1000.0 * double(t.QuadPart) / double(f.QuadPart);
}

}  // namespace

float env_float(const wchar_t* name, float fallback) {
    wchar_t buffer[64];
    DWORD n = GetEnvironmentVariableW(name, buffer, 64);
    if (n == 0 || n >= 64) return fallback;
    wchar_t* end = nullptr;
    double v = wcstod(buffer, &end);
    return end == buffer ? fallback : (float)v;
}

bool env_on(const wchar_t* name) {
    wchar_t buffer[16];
    DWORD n = GetEnvironmentVariableW(name, buffer, 16);
    return n > 0 && n < 16 && buffer[0] != L'0';
}

void Feature::fail(const char* what) {
    if (!failed.exchange(true)) nrlog("given up: %s", what);
    if (tune) tune->abandon();
}

uint64_t Feature::marker_seen() const { return marker_now ? *marker_now : 0; }

// The text is nr_path's (native/nr.h): "V1, FP8 E4M3 (m16n8k32)", "V2, FP16 (...)" with ", INT8 products (...)" on an RTX 30, either with ", network at half
// resolution" behind it, or "none: every frame is a copy of the input (<why>)" for the last rung of the engine's chain.
void Feature::read_path() {
    if (!api || !bridge || poisoned) return;
    if (!api->engine_path) {
        if (rung.exchange(RUNG_UNKNOWN) != RUNG_UNKNOWN) nrlog("engine path: not known (this engine has no nr_d3d12_path)");
        return;
    }
    const char* text = nullptr;
    Fault fault;
    if (!guarded("engine path", [&] { text = api->engine_path(bridge); }, &fault)) {
        if (fault.code) poisoned = true;
        return;
    }
    if (!text || path_text == text) return;
    path_text = text;
    const bool none = strncmp(text, "none", 4) == 0;
    rung = none ? RUNG_NONE : strstr(text, "FP8") ? RUNG_FP8 : strstr(text, "FP16") ? RUNG_FP16 : RUNG_UNKNOWN;
    half = !none && strstr(text, "half resolution") != nullptr;
    nrlog("engine path: %s", text);
    if (none && !copying.exchange(true))
        nrlog("the engine runs no network (its chain ended in a copy): reported as not running; pictures are passed "
              "through here from the next frame on");
}

void Feature::report(const NVSDK_NGX_Parameter* params) {
    static const bool on = [] {
        wchar_t buffer[8];
        const DWORD n = GetEnvironmentVariableW(L"NR_NGX_REPORT", buffer, 8);
        return !(n > 0 && n < 8 && buffer[0] == L'0');
    }();
    if (!on || !params) return;
    const bool running = bridge && !failed && !copying;
    const int path = running ? rung.load() : (int)RUNG_NONE;
    const int is_half = running && half ? 1 : 0;
    // The map is the host's own, handed in as an input; NGX features write their answers into it the same way. Written
    // behind every call, not on a change only: a host may clear its map between two frames.
    NVSDK_NGX_Parameter* map = const_cast<NVSDK_NGX_Parameter*>(params);
    param_set_i32(map, NR_P_RUNNING, running ? 1 : 0);
    param_set_i32(map, NR_P_PATH, path);
    param_set_i32(map, NR_P_HALF, is_half);
}

Feature* Feature::create(ID3D12Device* device, uint32_t width, uint32_t height, NgxResult* result) {
    Feature* f = new (std::nothrow) Feature();
    if (!f) {
        *result = NGX_FAIL;
        return nullptr;
    }
    *result = NGX_OK;
    bool built = false;
    if (!guarded("feature create", [&] { built = f->build(device, width, height, result); })) {
        built = false;
        if (ngx_ok(*result)) *result = NGX_FAIL;
    }
    if (!built) {
        delete f;
        return nullptr;
    }
    return f;
}

bool Feature::build(ID3D12Device* dev, uint32_t w, uint32_t h, NgxResult* result) {
    device = dev;
    width = w;
    height = h;
    double t0 = now_ms();
    *result = NGX_FAIL_PLATFORM_ERROR;

    // The two passes. They come before the engine: without it they still pass the picture through.
    ComPtr<ID3DBlob> cs_encode, cs_resolve;
    if (!compile("encode", cs_encode) || !compile("resolve", cs_resolve)) return false;
    D3D12_DESCRIPTOR_RANGE ranges[2]{};
    ranges[0].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_SRV;
    ranges[0].NumDescriptors = 4;
    ranges[0].OffsetInDescriptorsFromTableStart = 0;
    ranges[1].RangeType = D3D12_DESCRIPTOR_RANGE_TYPE_UAV;
    ranges[1].NumDescriptors = 3;
    ranges[1].OffsetInDescriptorsFromTableStart = 4;
    D3D12_ROOT_PARAMETER params[2]{};
    params[0].ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS;
    params[0].Constants.Num32BitValues = 16;
    params[1].ParameterType = D3D12_ROOT_PARAMETER_TYPE_DESCRIPTOR_TABLE;
    params[1].DescriptorTable.NumDescriptorRanges = 2;
    params[1].DescriptorTable.pDescriptorRanges = ranges;
    D3D12_ROOT_SIGNATURE_DESC rs{};
    rs.NumParameters = 2;
    rs.pParameters = params;
    ComPtr<ID3DBlob> blob, errors;
    if (FAILED(D3D12SerializeRootSignature(&rs, D3D_ROOT_SIGNATURE_VERSION_1, &blob, &errors)) ||
        FAILED(dev->CreateRootSignature(0, blob->GetBufferPointer(), blob->GetBufferSize(), IID_PPV_ARGS(&root))))
        return false;
    D3D12_COMPUTE_PIPELINE_STATE_DESC pd{};
    pd.pRootSignature = root.Get();
    pd.CS = {cs_encode->GetBufferPointer(), cs_encode->GetBufferSize()};
    if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso_encode)))) return false;
    pd.CS = {cs_resolve->GetBufferPointer(), cs_resolve->GetBufferSize()};
    if (FAILED(dev->CreateComputePipelineState(&pd, IID_PPV_ARGS(&pso_resolve)))) return false;
    D3D12_DESCRIPTOR_HEAP_DESC hd{};
    hd.Type = D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV;
    hd.NumDescriptors = RING * TABLE;
    hd.Flags = D3D12_DESCRIPTOR_HEAP_FLAG_SHADER_VISIBLE;
    if (FAILED(dev->CreateDescriptorHeap(&hd, IID_PPV_ARGS(&heap)))) return false;
    descriptor_step = dev->GetDescriptorHandleIncrementSize(D3D12_DESCRIPTOR_HEAP_TYPE_CBV_SRV_UAV);

    if (!make_buffer(dev, D3D12_HEAP_TYPE_UPLOAD, 8 * RING, D3D12_RESOURCE_STATE_GENERIC_READ, marker_upload) ||
        !make_buffer(dev, D3D12_HEAP_TYPE_READBACK, 8, D3D12_RESOURCE_STATE_COPY_DEST, marker_readback))
        return false;
    void* p = nullptr;
    D3D12_RANGE none{0, 0};
    if (FAILED(marker_upload->Map(0, &none, &p))) return false;
    marker_values = (uint64_t*)p;
    if (FAILED(marker_readback->Map(0, nullptr, &p))) return false;
    marker_now = (const volatile uint64_t*)p;

    // The worker's queue and lists (list mode), and the lists of queue mode.
    D3D12_COMMAND_QUEUE_DESC qd{};
    qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
    auto make_list = [&](ComPtr<ID3D12CommandAllocator>& a, ComPtr<ID3D12GraphicsCommandList>& l) {
        return SUCCEEDED(dev->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&a))) &&
               SUCCEEDED(dev->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, a.Get(), nullptr, IID_PPV_ARGS(&l))) &&
               SUCCEEDED(l->Close());
    };
    if (FAILED(dev->CreateCommandQueue(&qd, IID_PPV_ARGS(&own_queue))) || !make_list(alloc_a, list_a) ||
        !make_list(alloc_b, list_b) || FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&own_fence))) ||
        FAILED(dev->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&sync_fence))))
        return false;
    for (SyncPair& pair : sync)
        if (!make_list(pair.alloc_a, pair.list_a) || !make_list(pair.alloc_b, pair.list_b)) return false;
    own_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    watch_event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    if (!own_event || !watch_event) return false;
    own_queue->SetName(L"compact-nr worker queue");

    // The engine, and what only the network needs.
    std::string why;
    if (!make_engine(result, &why)) {
        if (!passthrough_on_failure()) return false;
        failed = true;
        nrlog("feature %ux%u: the network cannot run (%s); every picture is passed through unchanged", w, h, why.c_str());
        *result = NGX_OK;
        return true;
    }
    if (env_float(L"NR_NGX_WATCHDOG_MS", 10000.0f) > 0.0f) watchdog = std::thread([this] { watchdog_main(); });
    worker = std::thread([this] { worker_main(); });
    nrlog("feature %ux%u ready in %.0f ms", w, h, now_ms() - t0);
    *result = NGX_OK;
    return true;
}

bool Feature::make_engine(NgxResult* result, std::string* why) {
    *result = NGX_FAIL_UNABLE_TO_INIT_FEATURE;
    api = engine_api();
    if (!api) {
        *why = "the engine or its weights were not found";
        return false;
    }
    int status = 1;
    Fault fault;
    // Motion vectors of any size up to the picture's.
    const bool returned = guarded("engine create", [&] {
        if (fault_now("create-av")) fault_raise("create-av");
        if (fault_now("create-throw")) fault_raise("create-throw");
        // Self-tuning (selftune.h): the plan an earlier run found. One the engine cannot be made with never stops creation.
        const std::string plan = SelfTune::wanted() ? SelfTune::stored(device.Get(), width, height) : std::string();
        if (!plan.empty() && api->create_plan(api->weights.c_str(), device.Get(), width, height, width, height, plan.c_str(), &bridge) == 0) {
            status = 0;
            return;
        }
        status = fault_now("create-error") ? 1
                 : api->create(api->weights.c_str(), device.Get(), width, height, width, height, &bridge);
    }, &fault);
    if (!returned) {
        if (fault.code) poisoned = true;
        bridge = nullptr;   // what was made of it is left where it is
        *why = "an exception came out of the engine's creation";
        return false;
    }
    if (status || !bridge) {
        const char* text = api->error();
        nrlog("engine create %ux%u failed: %s", width, height, text ? text : "");
        *why = text && *text ? text : "the engine refused";
        bridge = nullptr;
        return false;
    }
    in_fence = (ID3D12Fence*)api->input_fence(bridge);
    out_fence = (ID3D12Fence*)api->output_fence(bridge);
    read_path();
    for (int i = 0; i < SLOTS; ++i) {
        Slot& s = slots[i];
        if (!make_texture(device.Get(), width, height, DXGI_FORMAT_R8G8B8A8_UNORM, SRV_STATE, s.in) ||
            !make_texture(device.Get(), width, height, DXGI_FORMAT_R16G16_FLOAT, SRV_STATE, s.mv) ||
            !make_texture(device.Get(), width, height, DXGI_FORMAT_R8G8B8A8_UNORM, UAV_STATE, s.out)) {
            *result = NGX_FAIL_OUT_OF_GPU_MEMORY;
            *why = "no card memory for the feature's own textures";
            release_engine();
            return false;
        }
        wchar_t name[48];
        swprintf_s(name, L"compact-nr slot %d input", i);
        s.in->SetName(name);
        swprintf_s(name, L"compact-nr slot %d vectors", i);
        s.mv->SetName(name);
        swprintf_s(name, L"compact-nr slot %d output", i);
        s.out->SetName(name);
    }
    if (SelfTune::wanted()) tune = SelfTune::start(api, bridge, device.Get(), width, height, &poisoned);
    return true;
}

void Feature::release_engine() {
    if (!bridge || !api) return;
    void* gone = bridge;
    bridge = nullptr;
    in_fence = out_fence = nullptr;
    if (poisoned) {
        nrlog("the engine is left as it is: a structured exception came out of it");
        return;
    }
    guarded("engine release", [&] {
        if (fault_now("release-av")) fault_raise("release-av");
        api->destroy(gone);
    });
}

Feature::~Feature() {
    stop = true;
    for (int attempt = 0; attempt < 2 && (worker.joinable() || watchdog.joinable()); ++attempt) {
        guarded("feature release (threads)", [&] {
            wake.notify_all();
            {
                std::lock_guard<std::mutex> lock(watch_mutex);
                watch_wake.notify_all();
            }
            if (worker.joinable()) worker.join();
            if (watchdog.joinable()) watchdog.join();
        });
    }
    // A thread that could not be joined must not end the process with the object.
    if (worker.joinable()) worker.detach();
    if (watchdog.joinable()) watchdog.detach();
    // The search ends ahead of the engine. If its thread hangs in the driver, both are left as they are.
    if (tune) {
        SelfTune* const gone = tune;
        if (gone->finish()) { tune = nullptr; delete gone; }
        else poisoned = true;
    }
    guarded("feature release", [&] {
        // A queue may still wait for the engine's output fence (ours in list mode, the host's in queue mode). The
        // engine gets two seconds to signal it; then it is signalled from here, so that nothing waits for ever.
        if (out_fence && bridge_serial) {
            for (int i = 0; i < 40 && out_fence->GetCompletedValue() < bridge_serial; ++i) Sleep(50);
            if (out_fence->GetCompletedValue() < bridge_serial) {
                stalled = true;
                nrlog("release: the engine never signalled frame %llu; its output fence is signalled from here", bridge_serial);
                out_fence->Signal(bridge_serial + (1ull << 40));
            }
        }
        // Nothing of ours may still be executing: the worker's queue, and queue mode's lists.
        if (own_queue && own_fence && own_event) {
            uint64_t v = ++own_serial;
            if (SUCCEEDED(own_queue->Signal(own_fence.Get(), v)) &&
                SUCCEEDED(own_fence->SetEventOnCompletion(v, own_event)))
                WaitForSingleObject(own_event, 5000);
        }
        if (sync_fence && own_event && sync_serial && sync_fence->GetCompletedValue() < sync_serial &&
            SUCCEEDED(sync_fence->SetEventOnCompletion(sync_serial, own_event)))
            WaitForSingleObject(own_event, 5000);
    });
    release_engine();
    if (own_event) CloseHandle(own_event);
    if (watch_event) CloseHandle(watch_event);
    // The time around a frame (copies, engine, fences) is measured by list mode's worker only; in queue mode the call
    // returns before the frame is done, and there is no such number (the engine's own log has the network's time).
    // The counts move when a frame is handed to the engine. If the engine never finished the last one, say so:
    // that frame is counted, and what was shown for it is whatever the engine's buffer held.
    const char* const note = stalled ? "; the last frame handed to the engine never finished and is counted" : "";
    if (done_jobs && job_ms_sum > 0)
        nrlog("feature released: %llu frames through the network (%.2f ms each around it), %llu not taken, "
              "%llu shown with a network picture, %llu passed through%s",
              done_jobs, job_ms_sum / double(done_jobs), dropped, shown_fresh, shown_passthrough, note);
    else if (done_jobs)
        nrlog("feature released: %llu frames through the network, %llu shown with a network picture, %llu passed through%s",
              done_jobs, shown_fresh, shown_passthrough, note);
    else if (shown_passthrough)
        nrlog("feature released: no frame through the network, %llu passed through", shown_passthrough);
}

bool Feature::read_inputs(const NVSDK_NGX_Parameter* params, Inputs& in, NgxResult* result) {
    *result = NGX_FAIL_MISSING_INPUT;
    if (!param_resource(params, NR_P_COLOR, &in.color) || !in.color ||
        !param_resource(params, NR_P_OUTPUT, &in.output) || !in.output) {
        if (!said_format) nrlog("evaluate: " NR_P_COLOR " or " NR_P_OUTPUT " is missing");
        said_format = true;
        return false;
    }
    param_resource(params, NR_P_MVEC, &in.mvec);
    void* q = nullptr;
    if (param_pointer(params, NR_P_QUEUE, &q)) in.queue = (ID3D12CommandQueue*)q;

    auto rect = [&](const char* name, uint32_t base[2], uint32_t* w, uint32_t* h) {
        char key[96];
        uint32_t v;
        _snprintf_s(key, sizeof(key), _TRUNCATE, "DLSSNR.%sSubrectBaseX", name);
        if (param_u32(params, key, &v)) base[0] = v;
        _snprintf_s(key, sizeof(key), _TRUNCATE, "DLSSNR.%sSubrectBaseY", name);
        if (param_u32(params, key, &v)) base[1] = v;
        _snprintf_s(key, sizeof(key), _TRUNCATE, "DLSSNR.%sSubrectWidth", name);
        if (param_u32(params, key, &v) && v) *w = v;
        _snprintf_s(key, sizeof(key), _TRUNCATE, "DLSSNR.%sSubrectHeight", name);
        if (param_u32(params, key, &v) && v) *h = v;
    };

    const D3D12_RESOURCE_DESC cd = in.color->GetDesc(), od = in.output->GetDesc();
    uint32_t cw = width, ch = height, ow = width, oh = height;
    rect("Color", in.color_base, &cw, &ch);
    rect("Output", in.out_base, &ow, &oh);
    const FormatInfo cf = color_format(cd.Format, false), of = color_format(od.Format, true);
    *result = NGX_FAIL_UNSUPPORTED_INPUT_FORMAT;
    bool hdr = cf.encoding == 2 || of.encoding == 2;
    // The network is not for a scene-linear picture unless NR_NGX_HDR says so: such a frame is passed through
    // (refused with NR_NGX_PASSTHROUGH=0, as before).
    const bool hdr_off = hdr && !env_on(L"NR_NGX_HDR");
    if (cf.encoding < 0 || of.encoding < 0 || cd.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D ||
        od.Dimension != D3D12_RESOURCE_DIMENSION_TEXTURE2D || cd.SampleDesc.Count != 1 || od.SampleDesc.Count != 1 ||
        (hdr_off && !passthrough_on_failure())) {
        if (!said_format)
            nrlog("evaluate: Color format %d, Output format %d not taken%s", (int)cd.Format, (int)od.Format,
                  hdr ? " (a scene-linear picture: NR_NGX_HDR=1 turns on the untested tone-mapped proxy)" : "");
        said_format = true;
        return false;
    }
    if (cw != width || ch != height || ow != width || oh != height || in.color_base[0] + width > cd.Width ||
        in.color_base[1] + height > cd.Height || in.out_base[0] + width > od.Width ||
        in.out_base[1] + height > od.Height) {
        if (!said_format)
            nrlog("evaluate: the picture is not the feature's %ux%u (Color %ux%u in %llux%u, Output %ux%u in %llux%u)",
                  width, height, cw, ch, cd.Width, cd.Height, ow, oh, od.Width, od.Height);
        said_format = true;
        *result = NGX_FAIL_INVALID_PARAMETER;
        return false;
    }
    if (!(od.Flags & D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS)) {
        if (!said_format) nrlog("evaluate: Output lacks ALLOW_UNORDERED_ACCESS");
        said_format = true;
        *result = NGX_FAIL_RW_FLAG_MISSING;
        return false;
    }
    if (hdr_off) {
        if (!said_format)
            nrlog("evaluate: Color format %d, Output format %d: a scene-linear picture is passed through, the network "
                  "does not see it (NR_NGX_HDR=1 turns on the untested tone-mapped proxy)", (int)cd.Format, (int)od.Format);
        said_format = true;
        in.pass_only = true;
    }
    in.color_view = cf.view;
    in.output_view = of.view;
    in.encoding = (uint32_t)cf.encoding;
    in.out_encoding = (uint32_t)of.encoding;

    // Motion vectors: render pixels from a pixel to where it was, times MVecScale (the DLSS convention
    // the hosts forward); divided by the used region's size that is the UV offset the engine takes.
    if (in.mvec) {
        const D3D12_RESOURCE_DESC md = in.mvec->GetDesc();
        uint32_t mw = (uint32_t)md.Width, mh = md.Height;
        rect("MVec", in.mv_base, &mw, &mh);
        in.mv_view = motion_format(md.Format);
        float sx = 1.0f, sy = 1.0f;
        param_f32(params, NR_P_MVSCALE_X, &sx);
        param_f32(params, NR_P_MVSCALE_Y, &sy);
        if (sx == 0.0f) sx = 1.0f;
        if (sy == 0.0f) sy = 1.0f;
        if (in.mv_view != DXGI_FORMAT_UNKNOWN && md.Dimension == D3D12_RESOURCE_DIMENSION_TEXTURE2D &&
            md.SampleDesc.Count == 1 && mw && mh && mw <= width && mh <= height &&
            in.mv_base[0] + mw <= md.Width && in.mv_base[1] + mh <= md.Height) {
            in.has_mv = true;
            in.mv_width = mw;
            in.mv_height = mh;
            in.scale_x = sx / float(mw);
            in.scale_y = sy / float(mh);
        }
    }
    uint32_t v = 0;
    in.reset = param_u32(params, NR_P_RESET, &v) && v != 0;
    v = 1;
    in.enabled = !param_u32(params, NR_P_ENABLED, &v) || v != 0;
    // DLSSNR.Intensity times NR_NGX_INTENSITY_SCALE (1.0) is the engine's intensity, 0 to 2, where 1.0
    // is the network as trained (DECISIONS O5: the mapping is the user's to settle).
    float intensity = 1.0f;
    if (param_f32(params, NR_P_INTENSITY, &intensity) && !(intensity == intensity)) intensity = 1.0f;
    static const float scale = env_float(L"NR_NGX_INTENSITY_SCALE", 1.0f);
    in.intensity = std::min(2.0f, std::max(0.0f, intensity * scale));
    // The model's parameters: what is not given keeps the shipped model's value (native/nr.h).
    in.model = {sizeof(ModelParams), 1, 2.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, {1.0f, 1.0f, 1.0f, 1.0f, 1.0f}};
    float mask = 1.0f;
    struct { const char* name; float* to; } const model[] = {
        {NR_P_MODEL "Style", &in.model.style}, {NR_P_MODEL "Tone", &in.model.tone}, {NR_P_MODEL "Structure", &in.model.structure},
        {NR_P_MODEL "Skin", &in.model.skin}, {NR_P_MODEL "AutoMask", &mask}, {NR_P_MODEL "Noise", &in.model.noise},
        {NR_P_MODEL "Blend", &in.model.blend}, {NR_P_MODEL "MainGain", &in.model.main_gain}, {NR_P_MODEL "FullSkip", &in.model.full_skip},
        {NR_P_MODEL "Skip0", &in.model.skip[0]}, {NR_P_MODEL "Skip1", &in.model.skip[1]}, {NR_P_MODEL "Skip2", &in.model.skip[2]},
        {NR_P_MODEL "Skip3", &in.model.skip[3]}, {NR_P_MODEL "Skip4", &in.model.skip[4]}};
    uint32_t compact = 0;   // which of the first five are given, in HostControls' order
    for (const auto& p : model) {
        float v = 0.0f;
        if (param_f32(params, p.name, &v) && v == v) {
            *p.to = v;
            in.has_model = true;
            if (&p - model < HostControls::COUNT) compact |= 1u << (&p - model);
        }
    }
    in.model.auto_mask = mask != 0.0f;
    read_controls(params, compact, in);
    *result = NGX_OK;
    return true;
}

// The original's controls onto the engine's parameters. The ranges are the network's own (set_controls of the PyTorch
// definition): a value outside is brought to the nearest end. A control that is not given leaves the model's own value.
void Feature::read_controls(const NVSDK_NGX_Parameter* params, uint32_t compact, Inputs& in) {
    static const bool act = env_on(L"NR_NGX_CONTROLS");
    // For the log alone the host's map is not asked at every frame.
    if (!act && logged_controls_lines && (logged_controls_lines >= 200 || now_ms() - asked_controls_ms < 1000.0)) return;
    asked_controls_ms = now_ms();
    static const struct { const char* name; bool whole; float low, high; } controls[HostControls::COUNT] = {
        {NR_P_STYLE, true, 0.0f, 2.0f}, {NR_P_TONE, false, 0.0f, 2.0f}, {NR_P_STRUCTURE, false, 0.0f, 2.0f},
        {NR_P_SKIN, false, -1.0f, 2.0f}, {NR_P_AUTO_MASK, true, 0.0f, 1.0f}};
    HostControls now;
    for (int i = 0; i < HostControls::COUNT; ++i) {
        const uint32_t bit = 1u << i;
        float v = 0.0f;
        const Given given = param_number(params, controls[i].name, controls[i].whole, &v);
        if (given == GIVEN_NOT) continue;
        now.given |= bit;
        if (given == GIVEN_BAD) { now.bad |= bit; continue; }
        now.value[i] = v;
        if (compact & bit) { now.beaten |= bit; continue; }
        if (!act) continue;
        if (i == HostControls::AUTO_MASK) v = v != 0.0f ? 1.0f : 0.0f;
        v = std::min(controls[i].high, std::max(controls[i].low, v));
        switch (i) {
        case HostControls::STYLE: in.model.style = v; break;
        case HostControls::TONE: in.model.tone = v; break;
        case HostControls::STRUCTURE: in.model.structure = v; break;
        case HostControls::SKIN: in.model.skin = v < 0.0f ? -1.0f : v; break;   // negative: follows the structure
        case HostControls::AUTO_MASK: in.model.auto_mask = v != 0.0f; break;
        }
        in.has_model = true;
    }
    log_controls(now, act, in.model);
}

// What the host sends and whether it acts: at the first frame, and when it changes, at most one line a second (the
// newest values, a slider in motion is not written step by step) and 200 lines in all.
void Feature::log_controls(const HostControls& now, bool act, const ModelParams& model) {
    static_assert(sizeof(HostControls) == 32, "compared as bytes");
    if (logged_controls_lines && !memcmp(&now, &logged_controls, sizeof(now))) return;
    if (logged_controls_lines >= 200 || (logged_controls_lines && now_ms() - logged_controls_ms < 1000.0)) return;
    static const char* const names[HostControls::COUNT] = {"Style", "LocalToneStrength", "LocalStructureStrength",
                                                           "SkinStructureStrength", "UseAutoMask"};
    std::string sent;
    for (int i = 0; i < HostControls::COUNT; ++i) {
        const uint32_t bit = 1u << i;
        char text[96];
        if (!(now.given & bit)) snprintf(text, sizeof(text), "%s absent", names[i]);
        else if (now.bad & bit) snprintf(text, sizeof(text), "%s not a number", names[i]);
        else snprintf(text, sizeof(text), "%s %.3g%s", names[i], now.value[i], now.beaten & bit ? " (CompactNR.* wins)" : "");
        sent += (i ? ", " : "") + std::string(text);
    }
    if (!now.given) nrlog("host controls: the host sends none of the DLSSNR.* look controls");
    else if (!act) nrlog("host controls: %s; they do not act (NR_NGX_CONTROLS=1 makes them)", sent.c_str());
    else if (!api || !api->set_params) nrlog("host controls: %s; they do not act (the engine takes no parameters)", sent.c_str());
    else if (!(now.given & ~now.bad & ~now.beaten)) nrlog("host controls: %s; none of them acts", sent.c_str());
    else nrlog("host controls: %s; in effect: style %.3g, tone %.3g, structure %.3g, skin %.3g, auto mask %u", sent.c_str(),
               model.style, model.tone, model.structure, model.skin, model.auto_mask);
    logged_controls = now;
    logged_controls_ms = now_ms();
    if (++logged_controls_lines == 200) nrlog("host controls: 200 lines written, no more of them");
}

D3D12_GPU_DESCRIPTOR_HANDLE Feature::write_table(uint64_t entry, const Inputs& in, int capture, int shown) {
    const uint32_t first = uint32_t(entry % RING) * TABLE;
    D3D12_CPU_DESCRIPTOR_HANDLE cpu = heap->GetCPUDescriptorHandleForHeapStart();
    cpu.ptr += SIZE_T(first) * descriptor_step;
    auto at = [&](uint32_t i) { D3D12_CPU_DESCRIPTOR_HANDLE h = cpu; h.ptr += SIZE_T(i) * descriptor_step; return h; };
    auto srv = [&](uint32_t i, ID3D12Resource* r, DXGI_FORMAT f) {
        D3D12_SHADER_RESOURCE_VIEW_DESC d{};
        d.Format = f;
        d.ViewDimension = D3D12_SRV_DIMENSION_TEXTURE2D;
        d.Shader4ComponentMapping = D3D12_DEFAULT_SHADER_4_COMPONENT_MAPPING;
        d.Texture2D.MipLevels = 1;
        device->CreateShaderResourceView(r, &d, at(i));
    };
    auto uav = [&](uint32_t i, ID3D12Resource* r, DXGI_FORMAT f) {
        D3D12_UNORDERED_ACCESS_VIEW_DESC d{};
        d.Format = f;
        d.ViewDimension = D3D12_UAV_DIMENSION_TEXTURE2D;
        device->CreateUnorderedAccessView(r, nullptr, &d, at(i));
    };
    const DXGI_FORMAT rgba = DXGI_FORMAT_R8G8B8A8_UNORM, rg = DXGI_FORMAT_R16G16_FLOAT;
    srv(0, in.color, in.color_view);
    srv(1, in.has_mv ? in.mvec : nullptr, in.has_mv ? in.mv_view : rg);
    srv(2, shown >= 0 ? slots[shown].in.Get() : nullptr, rgba);
    srv(3, shown >= 0 ? slots[shown].out.Get() : nullptr, rgba);
    uav(4, capture >= 0 ? slots[capture].in.Get() : nullptr, rgba);
    uav(5, capture >= 0 ? slots[capture].mv.Get() : nullptr, rg);
    uav(6, in.output, in.output_view);
    D3D12_GPU_DESCRIPTOR_HANDLE gpu = heap->GetGPUDescriptorHandleForHeapStart();
    gpu.ptr += UINT64(first) * descriptor_step;
    return gpu;
}

static void bind(ID3D12GraphicsCommandList* list, ID3D12DescriptorHeap* heap, ID3D12RootSignature* root,
                 ID3D12PipelineState* pso, D3D12_GPU_DESCRIPTOR_HANDLE table, const Constants& c) {
    ID3D12DescriptorHeap* heaps[] = {heap};
    list->SetDescriptorHeaps(1, heaps);
    list->SetComputeRootSignature(root);
    list->SetPipelineState(pso);
    list->SetComputeRoot32BitConstants(0, 16, &c, 0);
    list->SetComputeRootDescriptorTable(1, table);
}

static Constants constants(const Inputs& in, uint32_t w, uint32_t h, uint32_t mode) {
    static const float exposure = env_float(L"NR_NGX_HDR_EXPOSURE", 1.0f);
    Constants c{};
    c.color_base[0] = in.color_base[0];
    c.color_base[1] = in.color_base[1];
    c.size[0] = w;
    c.size[1] = h;
    c.mv_base[0] = in.mv_base[0];
    c.mv_base[1] = in.mv_base[1];
    c.mv_size[0] = in.mv_width;
    c.mv_size[1] = in.mv_height;
    c.out_base[0] = in.out_base[0];
    c.out_base[1] = in.out_base[1];
    c.mode = mode;
    c.encoding = in.encoding;
    c.intensity = in.intensity;
    c.exposure = exposure;
    c.has_mv = in.has_mv ? 1u : 0u;
    c.out_encoding = in.out_encoding;
    return c;
}

void Feature::record_encode(ID3D12GraphicsCommandList* list, D3D12_GPU_DESCRIPTOR_HANDLE table, const Inputs& in,
                            int slot) {
    Slot& s = slots[slot];
    D3D12_RESOURCE_BARRIER b[2] = {transition(s.in.Get(), SRV_STATE, UAV_STATE),
                                   transition(s.mv.Get(), SRV_STATE, UAV_STATE)};
    list->ResourceBarrier(2, b);
    bind(list, heap.Get(), root.Get(), pso_encode.Get(), table, constants(in, width, height, 0));
    list->Dispatch((std::max(width, in.mv_width) + 7) / 8, (std::max(height, in.mv_height) + 7) / 8, 1);
    for (auto& x : b) std::swap(x.Transition.StateBefore, x.Transition.StateAfter);
    list->ResourceBarrier(2, b);
}

void Feature::record_resolve(ID3D12GraphicsCommandList* list, D3D12_GPU_DESCRIPTOR_HANDLE table, const Inputs& in,
                             int shown, uint32_t mode) {
    D3D12_RESOURCE_BARRIER b = {};
    if (shown >= 0) {
        b = transition(slots[shown].out.Get(), UAV_STATE, SRV_STATE);
        list->ResourceBarrier(1, &b);
    }
    bind(list, heap.Get(), root.Get(), pso_resolve.Get(), table, constants(in, width, height, mode));
    list->Dispatch((width + 7) / 8, (height + 7) / 8, 1);
    if (shown >= 0) {
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        list->ResourceBarrier(1, &b);
    }
}

NgxResult Feature::evaluate(ID3D12GraphicsCommandList* list, const NVSDK_NGX_Parameter* params) {
    NgxResult result = NGX_FAIL;
    if (guarded("evaluate", [&] { result = evaluate_frame(list, params, false); })) return result;
    // An exception came out of the frame's work (the locks it held are released). The network is off from
    // here on, and this frame's picture is passed through if that can still be done.
    fail("an exception came out of an evaluate call");
    if (!passthrough_on_failure()) return NGX_FAIL;
    result = NGX_FAIL;
    guarded("evaluate (passing the picture through)", [&] { result = evaluate_frame(list, params, true); });
    return result;
}

NgxResult Feature::evaluate_frame(ID3D12GraphicsCommandList* list, const NVSDK_NGX_Parameter* params, bool pass_only) {
    std::unique_lock<std::mutex> lock(mutex);
    if (failed && !passthrough_on_failure()) return NGX_FAIL;
    Inputs in;
    NgxResult result = NGX_OK;
    if (!read_inputs(params, in, &result)) return result;
    if (!pass_only && fault_now("evaluate-av")) fault_raise("evaluate-av");
    const int wanted = in.queue ? 2 : 1;
    if (pass_only || failed || copying) {
        // The network is off: the frame goes out as it came, by the route it came (nothing of the network's is used).
        if (!said_pass) nrlog("evaluate: the network is off (see above); pictures are passed through from here on");
        said_pass = true;
        in.pass_only = true;
        return wanted == 2 ? evaluate_sync(in) : evaluate_list(list, in);
    }
    if (mode == 0) {
        mode = wanted;
        nrlog("first evaluate: %s; Color format %d, Output format %d, vectors %s %ux%u, intensity %.3f",
              mode == 2 ? "queue mode (same frame)" : "list mode (the network's picture is one frame late)",
              (int)in.color_view, (int)in.output_view, in.has_mv ? "given" : "not usable", in.mv_width,
              in.mv_height, in.intensity);
    } else if (mode != wanted) {
        if (!said_stale)
            nrlog("evaluate: " NR_P_QUEUE " came or went after the first frame; %s",
                  passthrough_on_failure() ? "such a frame is passed through" : "not taken");
        said_stale = true;
        if (!passthrough_on_failure()) return NGX_FAIL_INVALID_PARAMETER;
        in.pass_only = true;
    }
    return wanted == 2 ? evaluate_sync(in) : evaluate_list(list, in);
}

NgxResult Feature::evaluate_list(ID3D12GraphicsCommandList* list, const Inputs& in) {
    if (!list) return NGX_FAIL_INVALID_PARAMETER;
    const uint64_t seen = marker_seen();
    const uint64_t n = ++evaluations;
    const bool run = in.enabled && in.intensity > 0.0f && !in.pass_only;
    int capture = -1;
    if (run) {
        for (int i = 0; i < SLOTS; ++i)
            if (slots[i].state == FREE && slots[i].pinned_until <= seen) {
                capture = i;
                break;
            }
        if (capture < 0) ++dropped;
    }
    const int shown = run ? newest : -1;
    const D3D12_GPU_DESCRIPTOR_HANDLE table = write_table(n, in, capture, shown);
    if (capture >= 0) {
        record_encode(list, table, in, capture);
        slots[capture].state = RECORDED;
        jobs.push_back({capture, n, in.reset || gap, in.has_mv, in.mv_width, in.mv_height, in.scale_x, in.scale_y,
                        in.intensity, in.has_model, in.model});
        gap = false;
    } else {
        gap = true;  // the vectors of the next frame taken do not lead back to the last one taken
    }
    // With the engine's own intensity entry the picture is already scaled; without it, blend here.
    const uint32_t how = shown < 0 ? 0u : (api->set_intensity || in.intensity == 1.0f) ? 1u : 2u;
    record_resolve(list, table, in, shown, how);
    if (shown >= 0) {
        slots[shown].pinned_until = n;
        ++shown_fresh;
    } else {
        ++shown_passthrough;
    }
    // The marker: when this value shows in the readback buffer, everything above has executed.
    marker_values[n % RING] = n;
    list->CopyBufferRegion(marker_readback.Get(), 0, marker_upload.Get(), 8 * (n % RING), 8);
    if (capture >= 0) wake.notify_all();
    return NGX_OK;
}

bool Feature::run_network(ID3D12CommandQueue* queue, ID3D12GraphicsCommandList* list_in, int slot, bool has_mv,
                          uint32_t mvw, uint32_t mvh, bool reset, float sx, float sy, float intensity, const ModelParams* model) {
    // `list_in` is open and may already hold the encode pass; the adapter's input copies go behind it.
    // It is closed when this returns, whatever happened.
    bool ok = false, closed = false;
    Fault fault;
    if (!guarded("network frame", [&] {
            ok = run_network_calls(queue, list_in, &closed, slot, has_mv, mvw, mvh, reset, sx, sy, intensity, model);
        }, &fault)) {
        ok = false;
        if (fault.code) poisoned = true;
    }
    if (!closed) guarded("network frame (closing its list)", [&] { list_in->Close(); });
    if (ok) watch(bridge_serial);
    return ok;
}

bool Feature::run_network_calls(ID3D12CommandQueue* queue, ID3D12GraphicsCommandList* list_in, bool* closed, int slot,
                                bool has_mv, uint32_t mvw, uint32_t mvh, bool reset, float sx, float sy, float intensity,
                                const ModelParams* model) {
    Slot& s = slots[slot];
    if (fault_now("frame-av")) fault_raise("frame-av");
    if (fault_now("frame-throw")) fault_raise("frame-throw");
    if (fault_now("frame-error")) {
        nrlog("record_input: NR_NGX_FAULT");
        return false;
    }
    if (api->record_input(bridge, list_in, s.in.Get(), has_mv ? s.mv.Get() : nullptr, mvw, mvh)) {
        nrlog("record_input: %s", api->error());
        return false;
    }
    *closed = true;
    if (FAILED(list_in->Close())) return false;
    ID3D12CommandList* lists[] = {list_in};
    queue->ExecuteCommandLists(1, lists);
    const uint64_t serial = ++bridge_serial;
    if (FAILED(queue->Signal(in_fence, serial))) return false;
    if (api->set_intensity) api->set_intensity(bridge, intensity);
    if (api->set_params && api->set_params(bridge, model) && !said_model) {   // null: the model as it is
        nrlog("model parameters refused: %s", api->error());
        said_model = true;
    }
    // NR_NGX_FAULT=stall: the engine is not given the frame, so its output fence never comes (the watchdog's case).
    if (!fault_now("stall") && (tune ? tune->enqueue(serial, reset ? 1u : 0u, sx, sy) : api->enqueue(bridge, serial, reset ? 1u : 0u, sx, sy))) {
        nrlog("enqueue: %s", api->error());
        return false;
    }
    // A frame that failed inside the engine's chain (NR_FALLBACK) came back as a copy, and the engine may have left its
    // path for good: one call and a comparison of two short texts.
    read_path();
    return SUCCEEDED(queue->Wait(out_fence, serial));
}

// A queue now waits for the engine's output fence to reach `serial`.
void Feature::watch(uint64_t serial) {
    if (!watchdog.joinable()) return;
    std::lock_guard<std::mutex> lock(watch_mutex);
    watch_serial = serial;
    watch_wake.notify_all();
}

// If the engine never signals its output fence, the queue that waits for it (the host's, in queue mode) would
// wait for ever. After the limit the fence is signalled from here, the network is off, and pictures pass through.
// Only time really waited counts (slices), so a machine that slept does not trip it.
void Feature::watchdog_main() {
    const DWORD slice = 50;
    const DWORD limit = (DWORD)env_float(L"NR_NGX_WATCHDOG_MS", 10000.0f);
    ID3D12Fence* const fence = out_fence;
    for (;;) {
        uint64_t serial = 0;
        {
            std::unique_lock<std::mutex> lock(watch_mutex);
            watch_wake.wait(lock, [&] { return stop || watch_serial != 0; });
            if (stop) return;
            serial = watch_serial;
            watch_serial = 0;
        }
        bool late = false;
        guarded("watchdog", [&] {
            DWORD waited = 0;
            while (!stop && fence->GetCompletedValue() < serial) {
                if (waited >= limit) {
                    late = true;
                    break;
                }
                if (FAILED(fence->SetEventOnCompletion(serial, watch_event))) break;
                if (WaitForSingleObject(watch_event, slice) == WAIT_TIMEOUT) waited += slice;
            }
            if (!late) return;
            stalled = true;
            fail("the engine did not finish a frame in time; its output fence is signalled from here so that the "
                 "queue waiting for it goes on (one picture may be stale)");
            // Far above any frame still waiting: the engine is not used again.
            fence->Signal(serial + (1ull << 40));
        });
    }
}

void Feature::worker_main() {
    HANDLE timer = CreateWaitableTimerExW(nullptr, nullptr, 0x00000002 /* high resolution */, TIMER_ALL_ACCESS);
    if (!timer) timer = CreateWaitableTimerW(nullptr, FALSE, nullptr);
    for (;;) {
        Job job;
        {
            std::unique_lock<std::mutex> lock(mutex);
            running_job = false;
            wake.notify_all();
            wake.wait(lock, [&] { return stop || !jobs.empty(); });
            if (stop) break;
            job = jobs.front();
            jobs.pop_front();
            running_job = true;
        }
        // 0: the host's list never executed; 1: the picture is in the slot; 2: the network did not run.
        int outcome = 2;
        double ms = 0;
        Fault fault;
        if (!guarded("network frame (worker)", [&] { outcome = worker_job(job, timer, &ms); }, &fault)) {
            outcome = 2;
            if (fault.code) poisoned = true;
        }
        std::lock_guard<std::mutex> lock(mutex);
        if (outcome == 0) {
            slots[job.slot].state = FREE;
            gap = true;
            continue;
        }
        if (outcome != 1) {
            fail("the network did not run (see the lines above)");
            slots[job.slot].state = FREE;
            continue;
        }
        slots[job.slot].state = DONE;
        if (newest >= 0 && newest != job.slot) slots[newest].state = FREE;
        newest = job.slot;
        job_ms_sum += ms;
        if (++done_jobs % 600 == 0)
            nrlog("%llu frames through the network, %.2f ms each around it (copies, engine, fences); %llu not taken",
                  done_jobs, job_ms_sum / double(done_jobs), dropped);
    }
    if (timer) CloseHandle(timer);
}

int Feature::worker_job(const Job& job, HANDLE timer, double* ms) {
    auto nap = [&] {
        LARGE_INTEGER due;
        due.QuadPart = -2000;  // 0.2 ms
        if (timer && SetWaitableTimer(timer, &due, 0, nullptr, nullptr, FALSE)) WaitForSingleObject(timer, 5);
        else Sleep(1);
    };
    // Until the host's list has executed (a list that is never executed frees the slot again).
    const double t_wait = now_ms();
    while (marker_seen() < job.marker) {
        if (stop || failed || now_ms() - t_wait > 3000.0) return 0;
        nap();
    }
    const double t0 = now_ms();
    bool ok = SUCCEEDED(alloc_a->Reset()) && SUCCEEDED(list_a->Reset(alloc_a.Get(), nullptr)) &&
              run_network(own_queue.Get(), list_a.Get(), job.slot, job.has_mv, job.mv_width, job.mv_height,
                          job.reset, job.scale_x, job.scale_y, job.intensity, job.has_model ? &job.model : nullptr);
    if (ok) {
        ok = SUCCEEDED(alloc_b->Reset()) && SUCCEEDED(list_b->Reset(alloc_b.Get(), nullptr));
        if (ok && api->record_output(bridge, list_b.Get(), slots[job.slot].out.Get())) {
            nrlog("record_output: %s", api->error());
            ok = false;
        }
        if (ok) ok = SUCCEEDED(list_b->Close());
        if (ok) {
            ID3D12CommandList* lists[] = {list_b.Get()};
            own_queue->ExecuteCommandLists(1, lists);
            const uint64_t v = ++own_serial;
            ok = SUCCEEDED(own_queue->Signal(own_fence.Get(), v)) &&
                 SUCCEEDED(own_fence->SetEventOnCompletion(v, own_event));
            if (ok) {
                // In slices: a release of the feature does not wait for a frame that never ends.
                ok = false;
                for (DWORD waited = 0; waited < 10000; waited += 100) {
                    if (WaitForSingleObject(own_event, 100) == WAIT_OBJECT_0) {
                        ok = true;
                        break;
                    }
                    if (stop) return 0;
                }
            }
        }
    }
    *ms = now_ms() - t0;
    return ok ? 1 : 2;
}

NgxResult Feature::evaluate_sync(const Inputs& in) {
    // The host has submitted what makes Color; our lists go on its queue, in order.
    ID3D12CommandQueue* queue = in.queue;
    const uint64_t n = ++evaluations;
    const bool run = in.enabled && in.intensity > 0.0f && !in.pass_only;
    SyncPair& pair = sync[n % 4];
    if (pair.last && sync_fence->GetCompletedValue() < pair.last) {
        if (FAILED(sync_fence->SetEventOnCompletion(pair.last, own_event)) ||
            WaitForSingleObject(own_event, 10000) != WAIT_OBJECT_0) {
            fail("queue mode: an earlier frame of ours never finished");
            return NGX_FAIL;
        }
    }
    Inputs frame = in;
    const D3D12_GPU_DESCRIPTOR_HANDLE table = write_table(n, frame, 0, 0);
    bool ok = SUCCEEDED(pair.alloc_a->Reset()) && SUCCEEDED(pair.list_a->Reset(pair.alloc_a.Get(), nullptr)) &&
              SUCCEEDED(pair.alloc_b->Reset()) && SUCCEEDED(pair.list_b->Reset(pair.alloc_b.Get(), nullptr));
    if (!ok) {
        fail("queue mode: a list did not reset");
        return NGX_FAIL;
    }
    uint32_t how = 0;
    bool ran = false;
    if (run) {
        record_encode(pair.list_a.Get(), table, frame, 0);
        ran = run_network(queue, pair.list_a.Get(), 0, frame.has_mv, frame.mv_width, frame.mv_height,
                          frame.reset || gap, frame.scale_x, frame.scale_y, frame.intensity,
                          frame.has_model ? &frame.model : nullptr);
        if (!ran) {
            fail("queue mode: the network did not run");
        } else {
            int refused = 1;
            Fault fault;
            if (!guarded("network frame (output copy)", [&] {
                    refused = api->record_output(bridge, pair.list_b.Get(), slots[0].out.Get());
                }, &fault)) {
                if (fault.code) poisoned = true;
            } else if (refused) {
                nrlog("record_output: %s", api->error());
            }
            if (refused) {
                fail("queue mode: the output copy was refused");
                ran = false;
            }
        }
        if (!ran && !passthrough_on_failure()) {
            pair.list_b->Close();
            return NGX_FAIL;
        }
    } else {
        pair.list_a->Close();
    }
    if (ran) {
        gap = false;
        how = (api->set_intensity || frame.intensity == 1.0f) ? 1u : 2u;
        ++shown_fresh;
        ++done_jobs;
    } else {
        // Not run, or the network failed just now: the picture goes out as it came.
        gap = true;
        ++shown_passthrough;
    }
    record_resolve(pair.list_b.Get(), table, frame, ran ? 0 : -1, how);
    if (FAILED(pair.list_b->Close())) return NGX_FAIL;
    ID3D12CommandList* lists[] = {pair.list_b.Get()};
    queue->ExecuteCommandLists(1, lists);
    pair.last = ++sync_serial;
    if (FAILED(queue->Signal(sync_fence.Get(), pair.last))) return NGX_FAIL;
    return NGX_OK;
}
