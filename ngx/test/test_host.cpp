// Test host for our nvngx_dlssnr.dll.
//
// It plays the part of what calls a neural-rendering feature DLL on Direct3D 12, with a real device:
//   - the calls and their order are those of a host that drives the feature DLL itself (Vodka's direct
//     path, as recorded in the earlier drop-in project's SPEC: Init_Ext, CreateFeature, EvaluateFeature,
//     ReleaseFeature, Shutdown1), preceded by the queries an NGX core can make (version, requirements,
//     capability parameters, scratch size);
//   - the parameter names, types and the list protocol are LarpMoreBetter's (crates/larp-gpu/src/nr.rs):
//     the picture is made and the feature evaluated in ONE command list, executed afterwards;
//   - the parameter map is ours with NGX's layout (src/param_map.h).
// It feeds a captured in-game sequence (tools/replay/seqio.py layout) and compares what comes back in
// DLSSNR.Output with the engine driven directly through nr_d3d12_* on the same frames.
//
//   test_host --dll <nvngx_dlssnr.dll> --engine <compact_nr.dll> --seq <folder> [--frames n]
//             [--mode list|queue|hdr|direct] [--pace ms] [--out folder] [--intensity x] [--no-reference] [--model]
// For the one-file DLL (engine inside, build.ps1 -OneFile):
//   --onefile            the DLL is not told where an engine is (NR_NGX_ENGINE is not set): it uses its own.
//                        --engine is then only the reference the pictures are compared with.
//   --weights <file>     the weights for the DLL under test (NR_NGX_WEIGHTS). Not given: the DLL's own rule (beside it).
//   --ref-weights <file> the weights of the reference engine. Not given: model_dwconv.fp16 beside it.
//   --mode direct        no NGX: the DLL's own nr_d3d12_* exports are driven, and compared with --engine's.
//   --expect passthrough every Output must be the Color it was given (weights missing, engine not made).
//   --expect create-fails  (--mode direct) nr_d3d12_create must refuse, with a message, and nothing else happen.
//   --expect refused     CreateFeature must answer an error and give no handle (NR_NGX_PASSTHROUGH=0).
//   --ref-frames r       only the first r frames are compared with the reference (a fault is injected after them).
//   --pass-from p        from evaluation p on, Output must be the Color it was given.
//   --expect-path a[,b]  what the DLL writes for the host to read (CompactNR.Path: 1 FP8, 2 FP16, 0 no network, -1 an
//                        engine that does not say; CompactNR.Running must agree) must be a behind CreateFeature and b
//                        behind the last evaluation of the sequence (not given: a).
//   --expect-half        CompactNR.HalfResolution must be 1 (not given: 0).
//   --expect-path-old    when the --engine DLL has no nr_d3d12_path entry (an engine of before it), the DLL must say -1
//                        where a path was expected.
//   --expect-unsaid      the three parameters must not be written at all (NR_NGX_REPORT=0).
//   --alone              the DLL's folder holds nothing but it, weights and logs, and no module was loaded from
//                        outside the Windows folder besides this program and the DLL.
//   --abuse              before anything else, every export is called with null and wild arguments.
//   --controls <plan>    the DLSSNR.* look controls to send, instead of LarpMoreBetter's defaults. A plan is steps
//                        "frame:Name=value,Name=value" with a semicolon between them, each from its frame on; names Style,
//                        Tone, Structure, Skin, AutoMask; a value is a type letter and a number (i int, u unsigned, f float,
//                        d double: f0.16, i2, fnan, finf), or x: not in the map (any more). "none": none is ever sent.
//   --compact <plan>     the same for the CompactNR.* parameters (hosts send them as f).
//   --direct <plan>      the same for the engine driven directly: what the DLL must be equal to (all as f; not named: the
//                        model's own value).
//   --strict             the parameter map gives a number only as the type it was set with.
//   Every run prints one hash over all pictures the DLL gave, to compare two runs or two DLLs.
//   --no-data-path       init is given no folder (a host that has none): the DLL's log then goes beside the DLL.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <psapi.h>
#include <d3d12.h>
#include <dxgi1_6.h>
#include <wrl/client.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "../src/param_map.h"

using Microsoft::WRL::ComPtr;

static const char* const export_names[] = {
#include "../src/export_names.inc"
};

static void die(const char* what) {
    fprintf(stderr, "FAILED: %s\n", what);
    fflush(stderr);
    ExitProcess(2);
}
#define CHECK(x) do { if (!(x)) die(#x); } while (0)
#define HR(x) do { HRESULT hr_ = (x); if (FAILED(hr_)) { fprintf(stderr, "HRESULT 0x%08lx: ", hr_); die(#x); } } while (0)

static std::vector<uint8_t> read_file(const std::string& path, bool must = true) {
    std::vector<uint8_t> data;
    FILE* f = nullptr;
    if (fopen_s(&f, path.c_str(), "rb") || !f) {
        if (must) { fprintf(stderr, "cannot read %s\n", path.c_str()); die("read"); }
        return data;
    }
    fseek(f, 0, SEEK_END);
    long n = ftell(f);
    fseek(f, 0, SEEK_SET);
    data.resize(n);
    if (n) fread(data.data(), 1, n, f);
    fclose(f);
    return data;
}

static void write_file(const std::string& path, const void* data, size_t n) {
    FILE* f = nullptr;
    if (fopen_s(&f, path.c_str(), "wb") || !f) return;
    fwrite(data, 1, n, f);
    fclose(f);
}

static double json_number(const std::string& text, const char* key, double fallback) {
    std::string k = std::string("\"") + key + "\":";
    size_t at = text.find(k);
    if (at == std::string::npos) return fallback;
    const char* p = text.c_str() + at + k.size();
    while (*p == ' ') ++p;
    if (!strncmp(p, "true", 4)) return 1;
    if (!strncmp(p, "false", 5)) return 0;
    return atof(p);
}

struct SeqFrame {
    bool skipped, reset, motion;
    float sx, sy;
};

struct Sequence {
    std::string folder;
    uint32_t width = 0, height = 0, mv_width = 0, mv_height = 0;
    std::vector<SeqFrame> frames;
    std::string name(size_t i, const char* suffix) const {
        char b[64];
        snprintf(b, sizeof(b), "\\f%04zu.%s", i, suffix);
        return folder + b;
    }
};

static Sequence load_sequence(const std::string& folder, size_t limit) {
    Sequence s;
    s.folder = folder;
    auto meta_bytes = read_file(folder + "\\meta.json");
    std::string meta(meta_bytes.begin(), meta_bytes.end());
    s.width = (uint32_t)json_number(meta, "width", 0);
    s.height = (uint32_t)json_number(meta, "height", 0);
    s.mv_width = (uint32_t)json_number(meta, "mv_width", 0);
    s.mv_height = (uint32_t)json_number(meta, "mv_height", 0);
    CHECK(meta.find("rg16f") != std::string::npos);
    auto lines_bytes = read_file(folder + "\\frames.jsonl");
    std::string lines(lines_bytes.begin(), lines_bytes.end());
    size_t at = 0;
    while (at < lines.size() && s.frames.size() < limit) {
        size_t end = lines.find('\n', at);
        if (end == std::string::npos) end = lines.size();
        std::string line = lines.substr(at, end - at);
        at = end + 1;
        if (line.find('{') == std::string::npos) continue;
        SeqFrame f{};
        f.skipped = json_number(line, "skipped", 0) != 0;
        f.reset = json_number(line, "reset", 0) != 0;
        f.motion = json_number(line, "motion", 0) != 0;
        uint32_t bx = (uint32_t)json_number(line, "motion_scale_x_bits", 0);
        uint32_t by = (uint32_t)json_number(line, "motion_scale_y_bits", 0);
        memcpy(&f.sx, &bx, 4);
        memcpy(&f.sy, &by, 4);
        if (!bx) f.sx = (float)json_number(line, "motion_scale_x", 0);
        if (!by) f.sy = (float)json_number(line, "motion_scale_y", 0);
        s.frames.push_back(f);
    }
    return s;
}

// ------------------------------------------------------------------ Direct3D 12

struct Gpu {
    ComPtr<IDXGIAdapter1> adapter;
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12CommandAllocator> alloc;
    ComPtr<ID3D12GraphicsCommandList> list;
    ComPtr<ID3D12Fence> fence;
    HANDLE event = nullptr;
    uint64_t fence_value = 0;

    void init() {
        ComPtr<IDXGIFactory6> factory;
        HR(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
        // NR_TEST_VENDOR=8086 or 1002: an adapter of that vendor instead of NVIDIA's (the DLL's Vulkan backend; --no-reference,
        // since the reference engine is CUDA's).
        const char* asked = getenv("NR_TEST_VENDOR");
        const UINT vendor = asked ? UINT(strtoul(asked, nullptr, 16)) : 0x10DE;
        for (UINT i = 0; factory->EnumAdapters1(i, &adapter) != DXGI_ERROR_NOT_FOUND; ++i) {
            DXGI_ADAPTER_DESC1 d{};
            adapter->GetDesc1(&d);
            if (d.VendorId == vendor && !(d.Flags & DXGI_ADAPTER_FLAG_SOFTWARE)) {
                printf("adapter: %ls\n", d.Description);
                break;
            }
            adapter.Reset();
        }
        CHECK(adapter);
        if (GetEnvironmentVariableA("NR_TEST_DEBUG_LAYER", nullptr, 0)) {
            ComPtr<ID3D12Debug> debug;
            if (SUCCEEDED(D3D12GetDebugInterface(IID_PPV_ARGS(&debug)))) {
                debug->EnableDebugLayer();
                printf("Direct3D 12 debug layer on\n");
            } else {
                printf("Direct3D 12 debug layer asked for but not installed\n");
            }
        }
        HR(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&device)));
        D3D12_COMMAND_QUEUE_DESC qd{};
        qd.Type = D3D12_COMMAND_LIST_TYPE_DIRECT;
        HR(device->CreateCommandQueue(&qd, IID_PPV_ARGS(&queue)));
        HR(device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc)));
        HR(device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc.Get(), nullptr, IID_PPV_ARGS(&list)));
        HR(list->Close());
        HR(device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&fence)));
        event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    }
    // With the debug layer on: how many messages of severity error or corruption it has stored.
    int debug_errors(bool print) {
        ComPtr<ID3D12InfoQueue> q;
        if (FAILED(device.As(&q))) return -1;
        int errors = 0;
        UINT64 count = q->GetNumStoredMessages();
        for (UINT64 i = 0; i < count; ++i) {
            SIZE_T bytes = 0;
            q->GetMessage(i, nullptr, &bytes);
            std::vector<uint8_t> raw(bytes);
            D3D12_MESSAGE* m = (D3D12_MESSAGE*)raw.data();
            if (FAILED(q->GetMessage(i, m, &bytes))) continue;
            if (m->Severity <= D3D12_MESSAGE_SEVERITY_ERROR) {
                ++errors;
                if (print && errors <= 12) printf("  debug layer: %s\n", m->pDescription);
            }
        }
        return errors;
    }
    void begin() {
        HR(alloc->Reset());
        HR(list->Reset(alloc.Get(), nullptr));
    }
    void submit() {
        HR(list->Close());
        ID3D12CommandList* lists[] = {list.Get()};
        queue->ExecuteCommandLists(1, lists);
    }
    void wait() {
        HR(queue->Signal(fence.Get(), ++fence_value));
        HR(fence->SetEventOnCompletion(fence_value, event));
        CHECK(WaitForSingleObject(event, 30000) == WAIT_OBJECT_0);
        HRESULT removed = device->GetDeviceRemovedReason();
        if (FAILED(removed)) { fprintf(stderr, "device removed 0x%08lx\n", removed); die("device removed"); }
    }
    ComPtr<ID3D12Resource> texture(uint32_t w, uint32_t h, DXGI_FORMAT f, D3D12_RESOURCE_FLAGS flags,
                                   D3D12_RESOURCE_STATES state) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = D3D12_HEAP_TYPE_DEFAULT;
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
        d.Width = w;
        d.Height = h;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.Format = f;
        d.SampleDesc.Count = 1;
        d.Flags = flags;
        ComPtr<ID3D12Resource> r;
        HR(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r)));
        return r;
    }
    ComPtr<ID3D12Resource> buffer(uint64_t bytes, D3D12_HEAP_TYPE type, D3D12_RESOURCE_STATES state) {
        D3D12_HEAP_PROPERTIES heap{};
        heap.Type = type;
        D3D12_RESOURCE_DESC d{};
        d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
        d.Width = bytes;
        d.Height = 1;
        d.DepthOrArraySize = 1;
        d.MipLevels = 1;
        d.SampleDesc.Count = 1;
        d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
        ComPtr<ID3D12Resource> r;
        HR(device->CreateCommittedResource(&heap, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&r)));
        return r;
    }
};

static D3D12_RESOURCE_BARRIER transition(ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
    D3D12_RESOURCE_BARRIER x{};
    x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
    x.Transition.pResource = r;
    x.Transition.Subresource = D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES;
    x.Transition.StateBefore = a;
    x.Transition.StateAfter = b;
    return x;
}

static uint32_t pitch_of(uint32_t w, uint32_t bytes) { return (w * bytes + 255) & ~255u; }

// The pictures the "title" hands over, in the states NGX hosts keep them in.
struct Surfaces {
    Gpu* gpu;
    uint32_t w, h, mw, mh;
    ComPtr<ID3D12Resource> color, output, mvec, depth, up_color, up_mv, back;
    uint8_t *map_color = nullptr, *map_mv = nullptr, *map_back = nullptr;
    const D3D12_RESOURCE_STATES SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE;
    const D3D12_RESOURCE_STATES UAV = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;

    void init(Gpu& g, const Sequence& s) {
        gpu = &g;
        w = s.width; h = s.height; mw = s.mv_width; mh = s.mv_height;
        color = g.texture(w, h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, SRV);
        output = g.texture(w, h, DXGI_FORMAT_R8G8B8A8_UNORM, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, UAV);
        mvec = g.texture(mw, mh, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, SRV);
        depth = g.texture(mw, mh, DXGI_FORMAT_R32_FLOAT, D3D12_RESOURCE_FLAG_NONE, SRV);
        up_color = g.buffer(uint64_t(pitch_of(w, 4)) * h, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        up_mv = g.buffer(uint64_t(pitch_of(mw, 4)) * mh, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
        back = g.buffer(uint64_t(pitch_of(w, 4)) * h, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
        D3D12_RANGE none{0, 0};
        color->SetName(L"host Color");
        output->SetName(L"host Output");
        mvec->SetName(L"host MVec");
        depth->SetName(L"host Depth");
        g.queue->SetName(L"host queue");
        HR(up_color->Map(0, &none, (void**)&map_color));
        HR(up_mv->Map(0, &none, (void**)&map_mv));
        HR(back->Map(0, nullptr, (void**)&map_back));
    }
    static D3D12_TEXTURE_COPY_LOCATION placed(ID3D12Resource* b, DXGI_FORMAT f, uint32_t w, uint32_t h, uint32_t bytes) {
        D3D12_TEXTURE_COPY_LOCATION l{};
        l.pResource = b;
        l.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        l.PlacedFootprint.Footprint = {f, w, h, 1, pitch_of(w, bytes)};
        return l;
    }
    static D3D12_TEXTURE_COPY_LOCATION sub(ID3D12Resource* t) {
        D3D12_TEXTURE_COPY_LOCATION l{};
        l.pResource = t;
        l.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        return l;
    }
    // Records "the title draws its picture and its motion vectors" into the open list.
    void record_frame(const std::vector<uint8_t>& rgba, const std::vector<uint8_t>& mv) {
        CHECK(rgba.size() == size_t(w) * h * 4);
        for (uint32_t y = 0; y < h; ++y) memcpy(map_color + size_t(y) * pitch_of(w, 4), &rgba[size_t(y) * w * 4], w * 4);
        ID3D12GraphicsCommandList* l = gpu->list.Get();
        D3D12_RESOURCE_BARRIER b[2] = {transition(color.Get(), SRV, D3D12_RESOURCE_STATE_COPY_DEST),
                                       transition(mvec.Get(), SRV, D3D12_RESOURCE_STATE_COPY_DEST)};
        l->ResourceBarrier(2, b);
        auto from = placed(up_color.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, w, h, 4);
        auto to = sub(color.Get());
        l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        if (!mv.empty()) {
            CHECK(mv.size() == size_t(mw) * mh * 4);
            for (uint32_t y = 0; y < mh; ++y) memcpy(map_mv + size_t(y) * pitch_of(mw, 4), &mv[size_t(y) * mw * 4], mw * 4);
            auto mfrom = placed(up_mv.Get(), DXGI_FORMAT_R16G16_FLOAT, mw, mh, 4);
            auto mto = sub(mvec.Get());
            l->CopyTextureRegion(&mto, 0, 0, 0, &mfrom, nullptr);
        }
        for (auto& x : b) std::swap(x.Transition.StateBefore, x.Transition.StateAfter);
        l->ResourceBarrier(2, b);
    }
    // Records "the host goes on with Output" into the open list: a copy for us to look at.
    void record_readback() {
        ID3D12GraphicsCommandList* l = gpu->list.Get();
        D3D12_RESOURCE_BARRIER b = transition(output.Get(), UAV, D3D12_RESOURCE_STATE_COPY_SOURCE);
        l->ResourceBarrier(1, &b);
        auto to = placed(back.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, w, h, 4);
        auto from = sub(output.Get());
        l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        std::swap(b.Transition.StateBefore, b.Transition.StateAfter);
        l->ResourceBarrier(1, &b);
    }
    std::vector<uint8_t> take() {
        std::vector<uint8_t> out(size_t(w) * h * 4);
        for (uint32_t y = 0; y < h; ++y) memcpy(&out[size_t(y) * w * 4], map_back + size_t(y) * pitch_of(w, 4), w * 4);
        return out;
    }
};

// ------------------------------------------------------------------ comparison

struct Diff {
    double mse = 0;      // RGB, values 0 to 1
    int max_abs = 0;     // codes
    size_t differing = 0;  // pixels with any RGB difference
};

static Diff compare(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b) {
    Diff d;
    CHECK(a.size() == b.size() && !a.empty());
    double sum = 0;
    for (size_t i = 0; i < a.size(); i += 4) {
        bool any = false;
        for (int c = 0; c < 3; ++c) {
            int e = int(a[i + c]) - int(b[i + c]);
            if (e) any = true;
            if (abs(e) > d.max_abs) d.max_abs = abs(e);
            sum += double(e) * e;
        }
        d.differing += any;
    }
    d.mse = sum / (double(a.size() / 4) * 3.0 * 255.0 * 255.0);
    return d;
}

// ------------------------------------------------------------------ the feature DLL

typedef NgxResult (__cdecl* InitExtFn)(unsigned long long, const wchar_t*, ID3D12Device*, uint32_t, const NVSDK_NGX_Parameter*);
typedef NgxResult (__cdecl* CreateFn)(ID3D12GraphicsCommandList*, int, const NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
typedef NgxResult (__cdecl* EvaluateFn)(ID3D12GraphicsCommandList*, const NVSDK_NGX_Handle*, const NVSDK_NGX_Parameter*, void*);
typedef NgxResult (__cdecl* ReleaseFn)(NVSDK_NGX_Handle*);
typedef NgxResult (__cdecl* ShutdownFn)(ID3D12Device*);
typedef NgxResult (__cdecl* PopulateFn)(NVSDK_NGX_Parameter*);
typedef NgxResult (__cdecl* RequirementsFn)(IDXGIAdapter*, const void*, NgxFeatureRequirement*);
typedef NgxResult (__cdecl* ScratchFn)(int, const NVSDK_NGX_Parameter*, size_t*);
typedef uint32_t (__cdecl* U32Fn)(void);

// --controls, --compact, --direct.
static const char* const CONTROL_NAMES[] = {"Style", "Tone", "Structure", "Skin", "AutoMask"};
static const char* const HOST_NAMES[] = {"DLSSNR.Style", "DLSSNR.LocalToneStrength", "DLSSNR.LocalStructureStrength", "DLSSNR.SkinStructureStrength", "DLSSNR.UseAutoMask"};
struct Step { size_t frame; int control; char type; double value; };
struct Plan {
    bool given = false;
    std::vector<Step> steps;
    void parse(const std::string& text) {
        given = true;
        if (text == "none") return;
        size_t frame = 0;
        for (size_t at = 0; at < text.size();) {
            const size_t end = text.find_first_of(",;", at);
            std::string part = text.substr(at, end == std::string::npos ? end : end - at);
            const size_t colon = part.find(':');
            if (colon != std::string::npos) { frame = (size_t)atoi(part.c_str()); part = part.substr(colon + 1); }
            const size_t equal = part.find('=');
            CHECK(equal != std::string::npos && equal + 1 < part.size());
            Step s{frame, -1, part[equal + 1], atof(part.c_str() + equal + 2)};
            for (int i = 0; i < 5; ++i) if (part.substr(0, equal) == CONTROL_NAMES[i]) s.control = i;
            CHECK(s.control >= 0 && strchr("iufdx", s.type));
            steps.push_back(s);
            at = end == std::string::npos ? text.size() : end + 1;
        }
    }
    // What changes at `frame`, into a map, under `names` (or "CompactNR." and the short name).
    void apply(ParamMap& p, size_t frame, bool host) const {
        for (const Step& s : steps) {
            if (s.frame != frame) continue;
            const std::string name = host ? HOST_NAMES[s.control] : std::string("CompactNR.") + CONTROL_NAMES[s.control];
            if (s.type == 'i') p.Set(name.c_str(), (int)s.value);
            else if (s.type == 'u') p.Set(name.c_str(), (unsigned)(long long)s.value);
            else if (s.type == 'f') p.Set(name.c_str(), (float)s.value);
            else if (s.type == 'd') p.Set(name.c_str(), s.value);
            else p.erase(name.c_str());
        }
    }
};

struct Options {
    Plan controls, compact, direct;
    bool strict = false;
    std::string dll, engine, seq, out, mode = "list";
    size_t frames = 60;
    uint32_t pace = 40;
    float intensity = 1.0f;
    bool reference = true;
    // --model: finalist E of the parameter study through CompactNR.*, against the engine given the same NrParams.
    bool model = false;
    bool onefile = false, alone = false, abuse = false, no_data_path = false;
    std::string weights, ref_weights, expect;
    bool check_path = false, expect_half = false, path_old = false, unsaid = false;
    int path_first = 0, path_last = 0;
    long ref_frames = -1, pass_from = -1;
};
struct ModelParams { uint32_t size, auto_mask; float v[13]; };
static const ModelParams MODEL_E = {sizeof(ModelParams), 1, {2.0f, 1.0f, 0.5f, -1.0f, 0.5f, 1.0f, 0.85f, 1.3f, 0.7f, 0.7f, 1.0f, 1.0f, 1.0f}};

static std::wstring wide(const std::string& s) { return std::wstring(s.begin(), s.end()); }

// Evaluate parameters, named and typed as LarpMoreBetter's nr.rs sets them.
static void set_evaluate(ParamMap& p, Surfaces& t, float vectors_scale_x, float vectors_scale_y, bool reset,
                         float intensity, bool model, bool look = true) {
    if (model) {
        static const char* const names[] = {"Style", "Tone", "Structure", "Skin", "Noise", "Blend", "MainGain", "FullSkip", "Skip0", "Skip1", "Skip2", "Skip3", "Skip4"};
        for (int i = 0; i < 13; ++i) p.Set((std::string("CompactNR.") + names[i]).c_str(), MODEL_E.v[i]);
        p.Set("CompactNR.AutoMask", 1.0f);
    }
    p.Set("DLSSNR.Color", t.color.Get());
    p.Set("DLSSNR.Output", t.output.Get());
    p.Set("DLSSNR.MVec", t.mvec.Get());
    p.Set("DLSSNR.Depth", t.depth.Get());
    struct R { const char* name; uint32_t w, h; } rects[] = {{"Color", t.w, t.h}, {"Output", t.w, t.h}, {"MVec", t.mw, t.mh}, {"Depth", t.mw, t.mh}};
    for (auto& r : rects) {
        std::string k = std::string("DLSSNR.") + r.name + "Subrect";
        p.Set((k + "BaseX").c_str(), 0u);
        p.Set((k + "BaseY").c_str(), 0u);
        p.Set((k + "Width").c_str(), r.w);
        p.Set((k + "Height").c_str(), r.h);
    }
    p.Set("DLSSNR.MVecScaleX", vectors_scale_x);
    p.Set("DLSSNR.MVecScaleY", vectors_scale_y);
    p.Set("Jitter.Offset.X", 0.0f);
    p.Set("Jitter.Offset.Y", 0.0f);
    p.Set("DLSSNR.Reset", reset ? 1 : 0);
    p.Set("DLSSNR.DepthInverted", 1);
    p.Set("DLSSNR.Enabled", 1);
    p.Set("DLSSNR.Intensity", intensity);
    if (!look) return;
    p.Set("DLSSNR.LocalStructureStrength", 0.26f);
    p.Set("DLSSNR.LocalToneStrength", 0.16f);
    p.Set("DLSSNR.SkinStructureStrength", 0.18f);
    p.Set("DLSSNR.Style", 2);
    p.Set("DLSSNR.UseAutoMask", 1);
}

// ------------------------------------------------------------------ scene-linear smoke run (--mode hdr)
// LarpMoreBetter's own NGX path hands the upscaler's output, scene-linear in a float format. The DLL's
// answer to that (a tone-mapped 8-bit proxy, NR_NGX_HDR=1) has never seen real content; this run only
// shows that the path executes: float Color and Output, the picture decoded to linear, list mode.

static uint16_t to_half(float f) {
    uint32_t x;
    memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int exp = int((x >> 23) & 0xff) - 127 + 15;
    uint32_t man = x & 0x7fffffu;
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign;
        man |= 0x800000u;
        uint32_t shift = uint32_t(14 - exp);
        return (uint16_t)(sign | ((man + (1u << (shift - 1))) >> shift));
    }
    if (exp >= 31) return (uint16_t)(sign | 0x7c00u);
    uint32_t h = sign | (uint32_t(exp) << 10) | ((man + 0x1000u) >> 13);
    return (uint16_t)h;
}
static float from_half(uint16_t h) {
    uint32_t sign = (h & 0x8000u) << 16, exp = (h >> 10) & 0x1f, man = h & 0x3ffu, x;
    if (exp == 0) {
        if (!man) x = sign;
        else {
            int e = -1;
            do { ++e; man <<= 1; } while (!(man & 0x400u));
            x = sign | (uint32_t(127 - 15 - e) << 23) | ((man & 0x3ffu) << 13);
        }
    } else if (exp == 31) x = sign | 0x7f800000u | (man << 13);
    else x = sign | ((exp - 15 + 127) << 23) | (man << 13);
    float f;
    memcpy(&f, &x, 4);
    return f;
}
static float srgb_to_linear(float v) { return v <= 0.04045f ? v / 12.92f : powf((v + 0.055f) / 1.055f, 2.4f); }
static float linear_to_srgb(float v) {
    v = v < 0 ? 0 : (v > 1 ? 1 : v);
    return v <= 0.0031308f ? v * 12.92f : 1.055f * powf(v, 1.0f / 2.4f) - 0.055f;
}

static int hdr_smoke(Gpu& gpu, const Sequence& seq, const std::vector<std::vector<uint8_t>>& inputs,
                     const std::vector<std::vector<uint8_t>>& motions, HMODULE dll, uint32_t pace) {
    const uint32_t w = seq.width, h = seq.height, mw = seq.mv_width, mh = seq.mv_height;
    const DXGI_FORMAT F = DXGI_FORMAT_R16G16B16A16_FLOAT;
    const auto SRV = D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE, UAV = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
    auto color = gpu.texture(w, h, F, D3D12_RESOURCE_FLAG_NONE, SRV);
    auto output = gpu.texture(w, h, F, D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS, UAV);
    auto mvec = gpu.texture(mw, mh, DXGI_FORMAT_R16G16_FLOAT, D3D12_RESOURCE_FLAG_NONE, SRV);
    const uint32_t pitch = pitch_of(w, 8), mpitch = pitch_of(mw, 4);
    auto up = gpu.buffer(uint64_t(pitch) * h, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    auto upm = gpu.buffer(uint64_t(mpitch) * mh, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);
    auto back = gpu.buffer(uint64_t(pitch) * h, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);
    uint8_t *mu = nullptr, *mm = nullptr, *mb = nullptr;
    D3D12_RANGE none{0, 0};
    HR(up->Map(0, &none, (void**)&mu));
    HR(upm->Map(0, &none, (void**)&mm));
    HR(back->Map(0, nullptr, (void**)&mb));
    uint16_t lut[256];
    for (int i = 0; i < 256; ++i) lut[i] = to_half(srgb_to_linear(float(i) / 255.0f));

    auto init_ext = (InitExtFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_Init_Ext");
    auto create = (CreateFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_CreateFeature");
    auto evaluate = (EvaluateFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_EvaluateFeature");
    auto release = (ReleaseFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_ReleaseFeature");
    auto shutdown1 = (ShutdownFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_Shutdown1");
    wchar_t temp[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    CHECK(ngx_ok(init_ext(1, temp, gpu.device.Get(), NGX_API_VERSION, nullptr)));
    ParamMap p;
    p.Set("DLSSNR.Width", w);
    p.Set("DLSSNR.Height", h);
    NVSDK_NGX_Handle* handle = nullptr;
    gpu.begin();
    CHECK(ngx_ok(create(gpu.list.Get(), NGX_FEATURE_NEURAL_RENDERING, &p, &handle)) && handle);
    gpu.submit();
    gpu.wait();

    const size_t n = inputs.size();
    int result = 0;
    for (size_t i = 0; i <= n; ++i) {
        const size_t k = i < n ? i : n - 1;
        for (uint32_t y = 0; y < h; ++y) {
            uint16_t* row = (uint16_t*)(mu + size_t(y) * pitch);
            const uint8_t* src = &inputs[k][size_t(y) * w * 4];
            for (uint32_t x = 0; x < w; ++x) {
                row[4 * x] = lut[src[4 * x]];
                row[4 * x + 1] = lut[src[4 * x + 1]];
                row[4 * x + 2] = lut[src[4 * x + 2]];
                row[4 * x + 3] = 0x3c00;
            }
        }
        for (uint32_t y = 0; y < mh; ++y) memcpy(mm + size_t(y) * mpitch, &motions[k][size_t(y) * mw * 4], mw * 4);
        p.Set("DLSSNR.Color", color.Get());
        p.Set("DLSSNR.Output", output.Get());
        p.Set("DLSSNR.MVec", mvec.Get());
        p.Set("DLSSNR.MVecScaleX", seq.frames[k].sx * float(mw));
        p.Set("DLSSNR.MVecScaleY", seq.frames[k].sy * float(mh));
        p.Set("DLSSNR.Reset", i == 0 ? 1 : 0);
        p.Set("DLSSNR.Intensity", 1.0f);
        gpu.begin();
        ID3D12GraphicsCommandList* l = gpu.list.Get();
        D3D12_RESOURCE_BARRIER b[2] = {transition(color.Get(), SRV, D3D12_RESOURCE_STATE_COPY_DEST),
                                       transition(mvec.Get(), SRV, D3D12_RESOURCE_STATE_COPY_DEST)};
        l->ResourceBarrier(2, b);
        D3D12_TEXTURE_COPY_LOCATION from{}, to{};
        from.pResource = up.Get();
        from.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        from.PlacedFootprint.Footprint = {F, w, h, 1, pitch};
        to.pResource = color.Get();
        l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        from.pResource = upm.Get();
        from.PlacedFootprint.Footprint = {DXGI_FORMAT_R16G16_FLOAT, mw, mh, 1, mpitch};
        to.pResource = mvec.Get();
        l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        for (auto& x : b) std::swap(x.Transition.StateBefore, x.Transition.StateAfter);
        l->ResourceBarrier(2, b);
        NgxResult r = evaluate(l, handle, &p, nullptr);
        if (!ngx_ok(r)) {
            printf("RESULT hdr: EvaluateFeature -> 0x%x (without NR_NGX_HDR=1 the answer is 0xbad00008)\n", r);
            l->Close();
            result = 3;
            break;
        }
        D3D12_RESOURCE_BARRIER ob = transition(output.Get(), UAV, D3D12_RESOURCE_STATE_COPY_SOURCE);
        l->ResourceBarrier(1, &ob);
        from.pResource = output.Get();
        from.Type = D3D12_TEXTURE_COPY_TYPE_SUBRESOURCE_INDEX;
        from.SubresourceIndex = 0;
        to.pResource = back.Get();
        to.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT;
        to.PlacedFootprint.Footprint = {F, w, h, 1, pitch};
        l->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        std::swap(ob.Transition.StateBefore, ob.Transition.StateAfter);
        l->ResourceBarrier(1, &ob);
        gpu.submit();
        gpu.wait();
        // Output against the frame it belongs to (frame 0 passes through; frame i shows frame i - 1), as
        // 8-bit sRGB codes.
        const size_t of = i == 0 ? 0 : i - 1;
        double sum = 0;
        size_t bad = 0;
        int worst = 0;
        for (uint32_t y = 0; y < h; y += 2) {
            const uint16_t* row = (const uint16_t*)(mb + size_t(y) * pitch);
            const uint8_t* src = &inputs[of][size_t(y) * w * 4];
            for (uint32_t x = 0; x < w; x += 2)
                for (int c = 0; c < 3; ++c) {
                    float v = from_half(row[4 * x + c]);
                    if (!(v == v) || v < -1e-3f || v > 64.0f) { ++bad; continue; }
                    int e = int(lroundf(linear_to_srgb(v) * 255.0f)) - int(src[4 * x + c]);
                    if (abs(e) > worst) worst = abs(e);
                    sum += double(e) * e;
                }
        }
        const double mse = sum / (double(w / 2) * (h / 2) * 3.0 * 255.0 * 255.0);
        if (i < 3 || i == n)
            printf("  hdr frame %zu: Output (as sRGB codes) against the input of frame %zu: MSE %.3g, max %d codes, %zu values out of range\n",
                   i, of, mse, worst, bad);
        if (i == 0 && worst > 0) result = 1;
        if (bad) result = 1;
        if (pace) Sleep(pace);
    }
    release(handle);
    shutdown1(gpu.device.Get());
    const int layer = gpu.debug_errors(true);
    if (layer > 0) result = 1;
    printf("RESULT hdr smoke run: %s\n", result == 0 ? "executed, first frame passed through unchanged, values in range" : "see above");
    printf("%s\n", result == 0 ? "PASS" : "DIFFERENT (see the numbers above)");
    return result;
}

// What Vodka's direct loader asks of a DLL before it calls it (its caller.rs, Imports::install): both
// GetModuleFileNameA and GetModuleFileNameW resolved in the import address table.
bool vodka_imports(HMODULE dll) {
    const uint8_t* base = (const uint8_t*)dll;
    const auto* nt = (const IMAGE_NT_HEADERS64*)(base + ((const IMAGE_DOS_HEADER*)base)->e_lfanew);
    const IMAGE_DATA_DIRECTORY iat = nt->OptionalHeader.DataDirectory[IMAGE_DIRECTORY_ENTRY_IAT];
    if (!iat.VirtualAddress || iat.Size % sizeof(void*)) return false;
    HMODULE kernel = GetModuleHandleW(L"kernel32.dll");
    for (const char* name : {"GetModuleFileNameW", "GetModuleFileNameA"}) {
        const void* wanted = (const void*)GetProcAddress(kernel, name);
        bool found = false;
        for (size_t i = 0; i < iat.Size / sizeof(void*); ++i)
            found |= ((const void* const*)(base + iat.VirtualAddress))[i] == wanted;
        if (!found) {
            printf("  Vodka would refuse this DLL: %s is not in its import table\n", name);
            return false;
        }
    }
    return true;
}

static double now_ms() {
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&t);
    return 1000.0 * double(t.QuadPart) / double(f.QuadPart);
}

static long long file_size(const std::string& path) {
    WIN32_FILE_ATTRIBUTE_DATA d{};
    if (!GetFileAttributesExA(path.c_str(), GetFileExInfoStandard, &d)) return -1;
    return (long long)((unsigned long long)d.nFileSizeHigh << 32 | d.nFileSizeLow);
}

static std::string folder_of(const std::string& path) {
    const size_t cut = path.find_last_of("\\/");
    return cut == std::string::npos ? "." : path.substr(0, cut);
}

// The engine's own interface (nr_d3d12_*) of `module`, driven as compactnr.rs does: same frames, same flags, same
// scales as the NGX run. False when the engine cannot be made; `error` then holds its message.
static bool direct_run(Gpu& gpu, Surfaces& tex, const Sequence& seq, const std::vector<std::vector<uint8_t>>& inputs,
                       const std::vector<std::vector<uint8_t>>& motions, HMODULE engine, const std::string& weights,
                       float intensity, bool model, std::vector<std::vector<uint8_t>>& out, std::string* error,
                       double* create_ms, const Plan* plan = nullptr) {
    auto e_error = (const char* (*)())GetProcAddress(engine, "nr_d3d12_error");
    auto e_create = (int (*)(const wchar_t*, void*, uint32_t, uint32_t, uint32_t, uint32_t, void**))GetProcAddress(engine, "nr_d3d12_create");
    auto e_destroy = (void (*)(void*))GetProcAddress(engine, "nr_d3d12_destroy");
    auto e_in = (void* (*)(void*))GetProcAddress(engine, "nr_d3d12_input_fence");
    auto e_out = (void* (*)(void*))GetProcAddress(engine, "nr_d3d12_output_fence");
    auto e_rin = (int (*)(void*, void*, void*, void*, uint32_t, uint32_t))GetProcAddress(engine, "nr_d3d12_record_input");
    auto e_enq = (int (*)(void*, uint64_t, uint32_t, float, float))GetProcAddress(engine, "nr_d3d12_enqueue");
    auto e_rout = (int (*)(void*, void*, void*))GetProcAddress(engine, "nr_d3d12_record_output");
    auto e_intensity = (void (*)(void*, float))GetProcAddress(engine, "nr_d3d12_set_intensity");
    CHECK(e_error && e_create && e_destroy && e_in && e_out && e_rin && e_enq && e_rout);
    const size_t n = seq.frames.size();
    out.assign(n, std::vector<uint8_t>());
    void* bridge = nullptr;
    const double t0 = now_ms();
    const int refused = e_create(wide(weights).c_str(), gpu.device.Get(), seq.width, seq.height, seq.width, seq.height, &bridge);
    if (create_ms) *create_ms = now_ms() - t0;
    if (refused || !bridge) {
        const char* text = e_error();
        if (error) *error = text ? text : "";
        return false;
    }
    ID3D12Fence* fin = (ID3D12Fence*)e_in(bridge);
    ID3D12Fence* fout = (ID3D12Fence*)e_out(bridge);
    if (e_intensity && intensity != 1.0f) e_intensity(bridge, intensity);
    if (model) {
        auto e_params = (int (*)(void*, const ModelParams*))GetProcAddress(engine, "nr_d3d12_set_params");
        CHECK(e_params && !e_params(bridge, &MODEL_E));
    }
    auto e_set = (int (*)(void*, const ModelParams*))GetProcAddress(engine, "nr_d3d12_set_params");
    ModelParams now = {sizeof(ModelParams), 1, {2.0f, 1.0f, 1.0f, -1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f}};
    for (size_t k = 0; k < n; ++k) {
        const float vx = seq.frames[k].sx * float(seq.mv_width), vy = seq.frames[k].sy * float(seq.mv_height);
        const bool reset = k == 0 || seq.frames[k].reset;
        if (plan && plan->given)
            for (const Step& s : plan->steps) {
                if (s.frame != k) continue;
                if (s.control == 4) now.auto_mask = s.value != 0;
                else now.v[s.control] = (float)s.value;
                CHECK(e_set && !e_set(bridge, &now));
            }
        gpu.begin();
        tex.record_frame(inputs[k], motions[k]);
        if (e_rin(bridge, gpu.list.Get(), tex.color.Get(), motions[k].empty() ? nullptr : tex.mvec.Get(), seq.mv_width, seq.mv_height)) die(e_error());
        gpu.submit();
        HR(gpu.queue->Signal(fin, k + 1));
        if (e_enq(bridge, k + 1, reset ? 1u : 0u, vx / float(seq.mv_width), vy / float(seq.mv_height))) die(e_error());
        HR(gpu.queue->Wait(fout, k + 1));
        gpu.wait();
        gpu.begin();
        if (e_rout(bridge, gpu.list.Get(), tex.output.Get())) die(e_error());
        tex.record_readback();
        gpu.submit();
        gpu.wait();
        out[k] = tex.take();
    }
    e_destroy(bridge);
    return true;
}

// Every export with arguments no caller should give: all null, all 1, all an address that is not mapped, all the
// address of a zeroed page (an "object" whose virtual table is null, a writable place for results). What matters
// is that each call returns. The exports are __cdecl on x64: a callee takes the arguments it declares and ignores
// the rest.
static size_t abuse_exports(HMODULE dll) {
    typedef uint64_t (__cdecl* AnyFn)(void*, void*, void*, void*, void*, void*, void*, void*, void*);
    void* page = VirtualAlloc(nullptr, 65536, MEM_COMMIT | MEM_RESERVE, PAGE_READWRITE);
    CHECK(page);
    void* const patterns[] = {nullptr, (void*)1, (void*)0x0000700000000010ull, page};
    size_t calls = 0, said_ok = 0;
    for (const char* name : export_names) {
        AnyFn fn = (AnyFn)GetProcAddress(dll, name);
        CHECK(fn);
        char which[8] = "";   // n: all null, 1: all 1, u: unmapped, z: a zeroed page
        size_t ok_here = 0;
        for (size_t i = 0; i < 4; ++i) {
            void* a = patterns[i];
            memset(page, 0, 65536);
            const uint64_t r = fn(a, a, a, a, a, a, a, a, a);
            ++calls;
            if ((uint32_t)r == NGX_OK) {
                ++said_ok;
                which[ok_here++] = "n1uz"[i];
            }
        }
        // Which exports answer success to such arguments, and to which of them: for a reader to judge.
        if (ok_here) printf("  abuse: %s said success for [%s]\n", name, which);
    }
    VirtualFree(page, 0, MEM_RELEASE);
    printf("abuse: %zu calls of the %zu exports with null and wild arguments returned (%zu of them said success)\n",
           calls, sizeof(export_names) / sizeof(*export_names), said_ok);
    return calls;
}

// With --alone: nothing but the DLL, weights and logs in its folder, and no module from outside the Windows folder
// other than this program and the DLL. Returns the number of things that should not be there.
static int alone_check(const std::string& dll_path, HMODULE dll) {
    int bad = 0;
    const std::string folder = folder_of(dll_path);
    WIN32_FIND_DATAA found{};
    HANDLE find = FindFirstFileA((folder + "\\*").c_str(), &found);
    if (find != INVALID_HANDLE_VALUE) {
        do {
            const std::string name = found.cFileName;
            if (name == "." || name == "..") continue;
            const bool allowed = name == dll_path.substr(folder.size() + 1) || name.find(".fp16") != std::string::npos ||
                                 name.size() > 4 && name.substr(name.size() - 4) == ".log";
            printf("  beside the DLL: %s%s\n", name.c_str(), allowed ? "" : "   <- not the DLL, weights or a log");
            bad += !allowed;
        } while (FindNextFileA(find, &found));
        FindClose(find);
    }
    wchar_t windows[MAX_PATH] = L"", self[MAX_PATH] = L"", tested[MAX_PATH] = L"";
    GetWindowsDirectoryW(windows, MAX_PATH);
    GetModuleFileNameW(nullptr, self, MAX_PATH);
    GetModuleFileNameW(dll, tested, MAX_PATH);
    const size_t wn = wcslen(windows);
    HMODULE modules[2048];
    DWORD bytes = 0;
    size_t count = 0, system = 0;
    if (EnumProcessModules(GetCurrentProcess(), modules, sizeof(modules), &bytes)) {
        count = bytes / sizeof(HMODULE);
        for (size_t i = 0; i < count && i < 2048; ++i) {
            wchar_t path[MAX_PATH] = L"";
            GetModuleFileNameW(modules[i], path, MAX_PATH);
            if (!_wcsnicmp(path, windows, wn)) { ++system; continue; }
            if (!_wcsicmp(path, self) || !_wcsicmp(path, tested)) continue;
            const wchar_t* base = wcsrchr(path, L'\\');
            printf("  loaded from outside the Windows folder: %ls\n", base ? base + 1 : path);
            ++bad;
        }
    }
    printf("alone: %zu modules loaded, %zu of them from the Windows folder (the driver's are there), %d things that should not be there\n",
           count, system, bad);
    return bad;
}

int main(int argc, char** argv) {
    Options o;
    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        auto next = [&]() -> std::string { CHECK(i + 1 < argc); return argv[++i]; };
        if (a == "--dll") o.dll = next();
        else if (a == "--engine") o.engine = next();
        else if (a == "--seq") o.seq = next();
        else if (a == "--out") o.out = next();
        else if (a == "--mode") o.mode = next();
        else if (a == "--frames") o.frames = (size_t)atoi(next().c_str());
        else if (a == "--pace") o.pace = (uint32_t)atoi(next().c_str());
        else if (a == "--intensity") o.intensity = (float)atof(next().c_str());
        else if (a == "--no-reference") o.reference = false;
        else if (a == "--model") o.model = true;
        else if (a == "--controls") o.controls.parse(next());
        else if (a == "--compact") o.compact.parse(next());
        else if (a == "--direct") o.direct.parse(next());
        else if (a == "--strict") o.strict = true;
        else if (a == "--onefile") o.onefile = true;
        else if (a == "--alone") o.alone = true;
        else if (a == "--abuse") o.abuse = true;
        else if (a == "--no-data-path") o.no_data_path = true;
        else if (a == "--weights") o.weights = next();
        else if (a == "--ref-weights") o.ref_weights = next();
        else if (a == "--expect") o.expect = next();
        else if (a == "--ref-frames") o.ref_frames = atol(next().c_str());
        else if (a == "--pass-from") o.pass_from = atol(next().c_str());
        else if (a == "--expect-path") {
            const std::string v = next();
            o.check_path = true;
            o.path_first = o.path_last = atoi(v.c_str());
            if (v.find(',') != std::string::npos) o.path_last = atoi(v.c_str() + v.find(',') + 1);
        } else if (a == "--expect-half") o.expect_half = true;
        else if (a == "--expect-path-old") o.path_old = true;
        else if (a == "--expect-unsaid") o.check_path = o.unsaid = true;
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    const bool expect_pass = o.expect == "passthrough", expect_refusal = o.expect == "create-fails", expect_refused = o.expect == "refused";
    CHECK(o.expect.empty() || expect_pass || expect_refusal || expect_refused);
    if (expect_pass || expect_refusal || expect_refused) o.reference = false;
    CHECK(!o.dll.empty() && !o.seq.empty() && (!o.engine.empty() || (o.onefile && !o.reference)));
    const bool queue_mode = o.mode == "queue";
    setvbuf(stdout, nullptr, _IONBF, 0);

    Sequence seq = load_sequence(o.seq, o.frames);
    printf("sequence %s: %ux%u, vectors %ux%u, %zu frames\n", o.seq.c_str(), seq.width, seq.height, seq.mv_width,
           seq.mv_height, seq.frames.size());
    CHECK(seq.frames.size() >= 2);
    std::vector<std::vector<uint8_t>> inputs, motions, game;
    for (size_t i = 0; i < seq.frames.size(); ++i) {
        CHECK(!seq.frames[i].skipped);
        inputs.push_back(read_file(seq.name(i, "in.rgba")));
        motions.push_back(seq.frames[i].motion ? read_file(seq.name(i, "mv")) : std::vector<uint8_t>());
        game.push_back(read_file(seq.name(i, "out.rgba"), false));
    }

    // The engine's place is told to the DLL the way a deployment would not need: beside the DLL is the
    // default; here the engine and weights stay in native/out. The one-file DLL has its engine inside.
    if (!o.onefile) SetEnvironmentVariableW(L"NR_NGX_ENGINE", wide(o.engine).c_str());
    if (!o.weights.empty() && o.mode != "direct") SetEnvironmentVariableW(L"NR_NGX_WEIGHTS", wide(o.weights).c_str());
    if (!o.out.empty()) {
        CreateDirectoryA(o.out.c_str(), nullptr);
        SetEnvironmentVariableW(L"NR_NGX_LOG", wide(o.out + "\\dll_" + o.mode + ".log").c_str());
        DeleteFileA((o.out + "\\dll_" + o.mode + ".log").c_str());
    }

    Gpu gpu;
    gpu.init();
    Surfaces tex;
    tex.init(gpu, seq);

    // ---- 1. load, and the whole export table by name
    const double load_t0 = now_ms();
    HMODULE dll = LoadLibraryExW(wide(o.dll).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!dll) { fprintf(stderr, "LoadLibrary %s: %lu\n", o.dll.c_str(), GetLastError()); return 2; }
    printf("loaded in %.1f ms: the DLL is %lld bytes%s\n", now_ms() - load_t0, file_size(o.dll),
           o.onefile ? " (engine inside)" : "");
    if (!o.onefile && !o.engine.empty()) printf("the engine it binds is %lld bytes\n", file_size(o.engine));
    size_t found = 0;
    for (const char* name : export_names) {
        if (GetProcAddress(dll, name)) ++found;
        else printf("  missing export %s\n", name);
    }
    printf("exports: %zu of %zu present\n", found, sizeof(export_names) / sizeof(*export_names));
    CHECK(found == 55);
    CHECK(vodka_imports(dll));
    printf("imports: as Vodka's direct loader wants them\n");
    auto init_ext = (InitExtFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_Init_Ext");
    auto create = (CreateFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_CreateFeature");
    auto evaluate = (EvaluateFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_EvaluateFeature");
    auto release = (ReleaseFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_ReleaseFeature");
    auto shutdown1 = (ShutdownFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_Shutdown1");
    auto populate = (PopulateFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_PopulateParameters_Impl");
    auto requirements = (RequirementsFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_GetFeatureRequirements");
    auto scratch = (ScratchFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_GetScratchBufferSize");

    if (o.mode == "hdr") return hdr_smoke(gpu, seq, inputs, motions, dll, o.pace);

    // ---- the direct route through the DLL's own nr_d3d12_* exports (the one-file DLL carries them)
    if (o.mode == "direct") {
        const size_t n = seq.frames.size();
        const std::string weights = !o.weights.empty() ? o.weights : folder_of(o.dll) + "\\model_dwconv.fp16";
        std::vector<std::vector<uint8_t>> mine, theirs;
        std::string error;
        double create_ms = 0;
        const bool made = direct_run(gpu, tex, seq, inputs, motions, dll, weights, o.intensity, o.model, mine, &error, &create_ms);
        printf("nr_d3d12_create through the DLL: %s in %.0f ms%s%s\n", made ? "made" : "refused", create_ms,
               made ? "" : ": ", made ? "" : error.c_str());
        int bad = o.alone ? alone_check(o.dll, dll) : 0;
        if (expect_refusal) {
            const bool pass = !made && !error.empty() && !bad;
            printf("RESULT mode=direct: creation without weights %s\n", !made ? "is refused with a message, the host goes on" : "was NOT refused");
            printf("%s\n", pass ? "PASS" : "DIFFERENT (see the numbers above)");
            return pass ? 0 : 1;
        }
        if (!made) die("nr_d3d12_create");
        size_t identical = 0, most = 0;
        if (o.reference) {
            HMODULE engine = LoadLibraryExW(wide(o.engine).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
            CHECK(engine);
            const std::string ref_weights = !o.ref_weights.empty() ? o.ref_weights : folder_of(o.engine) + "\\model_dwconv.fp16";
            if (!direct_run(gpu, tex, seq, inputs, motions, engine, ref_weights, o.intensity, o.model, theirs, &error, nullptr)) {
                fprintf(stderr, "reference engine: %s\n", error.c_str());
                die("nr_d3d12_create");
            }
            for (size_t k = 0; k < n; ++k) {
                const Diff d = compare(mine[k], theirs[k]);
                identical += d.differing == 0;
                if (d.differing > most) most = d.differing;
                if (k < 3 || k + 1 == n || d.differing)
                    printf("  frame %2zu: the DLL's engine against the reference engine: MSE %.3g, max %d codes, %zu pixels differ\n",
                           k, d.mse, d.max_abs, d.differing);
            }
        }
        printf("RESULT mode=direct frames=%zu\n", n);
        if (o.reference)
            printf("RESULT the DLL's nr_d3d12_* against the reference engine: %zu of %zu frames identical, most differing pixels %zu\n",
                   identical, n, most);
        const int layer = gpu.debug_errors(true);
        const bool pass = (!o.reference || identical == n) && layer <= 0 && !bad;
        printf("%s\n", pass ? "PASS" : "DIFFERENT (see the numbers above)");
        return pass ? 0 : 1;
    }

    // ---- every export with arguments no caller should give; the run goes on afterwards
    if (o.abuse) abuse_exports(dll);

    // ---- 2. the queries a core can make before anything is created
    printf("GetAPIVersion 0x%x, GetSnippetVersion 0x%x\n", ((U32Fn)GetProcAddress(dll, "NVSDK_NGX_GetAPIVersion"))(),
           ((U32Fn)GetProcAddress(dll, "NVSDK_NGX_GetSnippetVersion"))());
    NgxFeatureRequirement req{};
    req.FeatureSupported = 99;
    NgxResult r = requirements(gpu.adapter.Get(), nullptr, &req);
    printf("GetFeatureRequirements -> 0x%x, FeatureSupported %u\n", r, req.FeatureSupported);
    CHECK(ngx_ok(r) && req.FeatureSupported == 0);
    wchar_t temp[MAX_PATH];
    GetTempPathW(MAX_PATH, temp);
    ParamMap init_params;
    r = init_ext(0x6e0c1f52ull, o.no_data_path ? nullptr : temp, gpu.device.Get(), NGX_API_VERSION, &init_params);
    printf("D3D12_Init_Ext -> 0x%x\n", r);
    CHECK(ngx_ok(r));
    ParamMap caps;
    r = populate(&caps);
    int available = -1, needs_driver = -1, init_result = 0;
    caps.Get("DLSSNR.Available", &available);
    caps.Get("DLSSNR.NeedsUpdatedDriver", &needs_driver);
    caps.Get("DLSSNR.FeatureInitResult", &init_result);
    printf("PopulateParameters_Impl -> 0x%x: Available %d, NeedsUpdatedDriver %d, FeatureInitResult 0x%x\n", r,
           available, needs_driver, init_result);
    // Without weights the DLL says "not available"; a host that creates the feature all the same gets its picture back.
    CHECK(ngx_ok(r) && needs_driver == 0 && (available == 1 || ((expect_pass || expect_refused) && available == 0)));
    size_t scratch_bytes = 1;
    r = scratch(NGX_FEATURE_NEURAL_RENDERING, &caps, &scratch_bytes);
    printf("GetScratchBufferSize -> 0x%x, %zu bytes\n", r, scratch_bytes);

    // ---- 3. calls that must be refused without harm
    {
        NVSDK_NGX_Handle* h = (NVSDK_NGX_Handle*)1;
        ParamMap p;
        gpu.begin();
        NgxResult a = create(gpu.list.Get(), 1 /* super sampling */, &p, &h);
        NgxResult b = create(gpu.list.Get(), NGX_FEATURE_NEURAL_RENDERING, &p, &h);  // no size
        NVSDK_NGX_Handle bogus{7};
        NgxResult c = evaluate(gpu.list.Get(), &bogus, &p, nullptr);
        NgxResult d = release(&bogus);
        typedef NgxResult (__cdecl* VkInitFn)(unsigned long long, const wchar_t*, void*, void*, void*, uint32_t, const NVSDK_NGX_Parameter*);
        NgxResult e = ((VkInitFn)GetProcAddress(dll, "NVSDK_NGX_VULKAN_Init_Ext"))(1, temp, nullptr, nullptr, nullptr, NGX_API_VERSION, &p);
        typedef NgxResult (__cdecl* CudaCreateFn)(int, const NVSDK_NGX_Parameter*, NVSDK_NGX_Handle**);
        NgxResult f = ((CudaCreateFn)GetProcAddress(dll, "NVSDK_NGX_CUDA_CreateFeature"))(NGX_FEATURE_NEURAL_RENDERING, &p, &h);
        gpu.submit();
        gpu.wait();
        printf("refusals: other feature 0x%x, no size 0x%x, unknown handle 0x%x / 0x%x, Vulkan init 0x%x, CUDA create 0x%x\n",
               a, b, c, d, e, f);
        CHECK(!ngx_ok(a) && !ngx_ok(b) && !ngx_ok(c) && !ngx_ok(d) && !ngx_ok(e) && !ngx_ok(f));
    }

    // ---- 4. create, as nr.rs `make` does: on an open list of the host's
    ParamMap params;
    params.strict = o.strict;
    params.Set("CreationNodeMask", 1u);
    params.Set("VisibilityNodeMask", 1u);
    params.Set("Width", seq.width);
    params.Set("Height", seq.height);
    params.Set("DLSSNR.Width", seq.width);
    params.Set("DLSSNR.Height", seq.height);
    params.Set("DLSSNR.Hint.Render.Preset", 2);
    params.Set("FreeMemOnReleaseFeature", 1);
    NVSDK_NGX_Handle* handle = nullptr;
    gpu.begin();
    LARGE_INTEGER qf, q0, q1;
    QueryPerformanceFrequency(&qf);
    QueryPerformanceCounter(&q0);
    r = create(gpu.list.Get(), NGX_FEATURE_NEURAL_RENDERING, &params, &handle);
    QueryPerformanceCounter(&q1);
    printf("D3D12_CreateFeature(18) -> 0x%x, handle %p, %.0f ms\n", r, (void*)handle,
           1000.0 * double(q1.QuadPart - q0.QuadPart) / double(qf.QuadPart));
    if (expect_refused) {
        // NR_NGX_PASSTHROUGH=0: a feature that cannot run its network is refused, as before the pass-through rule.
        gpu.submit();
        gpu.wait();
        const NgxResult down = ((ShutdownFn)GetProcAddress(dll, "NVSDK_NGX_D3D12_Shutdown1"))(gpu.device.Get());
        const bool pass = !ngx_ok(r) && !handle && ngx_ok(down);
        printf("RESULT mode=%s: creation %s\n", o.mode.c_str(), pass ? "is refused with an error code, the host goes on" : "was NOT refused");
        printf("%s\n", pass ? "PASS" : "DIFFERENT (see the numbers above)");
        return pass ? 0 : 1;
    }
    CHECK(ngx_ok(r) && handle);
    gpu.submit();
    gpu.wait();
    // What the DLL says it runs, for a host to read: behind the creation, and behind every evaluation.
    struct Said { int running = -9, path = -9, half = -9; };
    auto said = [&] {
        Said s;
        params.Get("CompactNR.Running", &s.running);
        params.Get("CompactNR.Path", &s.path);
        params.Get("CompactNR.HalfResolution", &s.half);
        return s;
    };
    const Said said_first = said();
    Said said_last = said_first;
    long said_changed_at = -1;

    // The host's vectors scale: the capture recorded scale / render size; give the scale back.
    auto host_scale = [&](size_t i, float* x, float* y) {
        *x = seq.frames[i].sx * float(seq.mv_width);
        *y = seq.frames[i].sy * float(seq.mv_height);
    };

    // ---- 5. the frames
    const size_t n = seq.frames.size();
    std::vector<std::vector<uint8_t>> shown;  // what Output held after each frame's list
    double evaluate_ms = 0;
    for (size_t i = 0; i <= n; ++i) {
        // One more frame than the sequence in list mode, to see the network's picture of the last one.
        if (i == n && queue_mode) break;
        const size_t k = i < n ? i : n - 1;
        float vx, vy;
        host_scale(k, &vx, &vy);
        const bool reset = i == 0 || seq.frames[k].reset;
        set_evaluate(params, tex, vx, vy, reset, o.intensity, o.model, !o.controls.given);
        if (i < n) {
            o.controls.apply(params, i, true);
            o.compact.apply(params, i, false);
        }
        gpu.begin();
        tex.record_frame(inputs[k], motions[k]);
        if (queue_mode) {
            // A host that owns its queue: what makes Color is submitted, then the feature is evaluated.
            gpu.submit();
            params.Set("DLSSNR.Queue", (void*)gpu.queue.Get());
            gpu.wait();  // so the list and its allocator can be used again; the DLL needs no such wait
            gpu.begin();
        }
        QueryPerformanceCounter(&q0);
        r = evaluate(gpu.list.Get(), handle, &params, nullptr);
        QueryPerformanceCounter(&q1);
        evaluate_ms += 1000.0 * double(q1.QuadPart - q0.QuadPart) / double(qf.QuadPart);
        if (!ngx_ok(r)) { fprintf(stderr, "frame %zu: EvaluateFeature -> 0x%x\n", i, r); die("evaluate"); }
        {
            const Said now = said();
            if ((now.path != said_last.path || now.running != said_last.running) && said_changed_at < 0) said_changed_at = (long)i;
            said_last = now;
        }
        tex.record_readback();
        gpu.submit();
        gpu.wait();
        shown.push_back(tex.take());
        if (o.pace) Sleep(o.pace);
    }
    printf("%zu evaluations, the call itself %.3f ms each on the host's thread\n", shown.size(),
           evaluate_ms / double(shown.size()));
    bool path_bad = false;
    {
        char changed[64] = "no change";
        if (said_changed_at >= 0) snprintf(changed, sizeof(changed), "first change behind evaluation %ld", said_changed_at);
        printf("RESULT path for the host: behind CreateFeature Running %d Path %d HalfResolution %d; behind the last evaluation "
               "Running %d Path %d HalfResolution %d (%s)\n", said_first.running, said_first.path, said_first.half,
               said_last.running, said_last.path, said_last.half, changed);
        if (o.unsaid) {
            path_bad = params.has("CompactNR.Running") || params.has("CompactNR.Path") || params.has("CompactNR.HalfResolution");
            printf("RESULT path: nothing was to be written: %s\n", path_bad ? "something WAS" : "nothing was");
        } else if (o.check_path) {
            if (o.path_old) {
                HMODULE engine = LoadLibraryExW(wide(o.engine).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
                if (engine && !GetProcAddress(engine, "nr_d3d12_path")) {
                    if (o.path_first) o.path_first = -1;
                    if (o.path_last) o.path_last = -1;
                    printf("the engine has no nr_d3d12_path entry: -1 is expected where it runs\n");
                }
            }
            const int half = o.expect_half ? 1 : 0;
            path_bad = said_first.path != o.path_first || said_first.running != (o.path_first != 0) ||
                       said_last.path != o.path_last || said_last.running != (o.path_last != 0) ||
                       said_first.half != (o.path_first != 0 ? half : 0) || said_last.half != (o.path_last != 0 ? half : 0);
            printf("RESULT path expected %d then %d, half %d: %s\n", o.path_first, o.path_last, half, path_bad ? "NOT what the DLL said" : "as said");
        }
    }

    // ---- 6. intensity 0 passes the picture through (list mode shows it in the same frame)
    {
        float vx, vy;
        host_scale(0, &vx, &vy);
        set_evaluate(params, tex, vx, vy, true, 0.0f, o.model, !o.controls.given);
        if (queue_mode) params.Set("DLSSNR.Queue", (void*)gpu.queue.Get());
        gpu.begin();
        tex.record_frame(inputs[0], motions[0]);
        if (queue_mode) { gpu.submit(); gpu.wait(); gpu.begin(); }
        r = evaluate(gpu.list.Get(), handle, &params, nullptr);
        CHECK(ngx_ok(r));
        tex.record_readback();
        gpu.submit();
        gpu.wait();
        Diff d = compare(tex.take(), inputs[0]);
        printf("intensity 0: Output against Color: %zu pixels differ (max %d)\n", d.differing, d.max_abs);
        CHECK(d.differing == 0);
    }

    // ---- 7. release and shut down
    r = release(handle);
    NgxResult again = release(handle);
    NgxResult down = shutdown1(gpu.device.Get());
    printf("ReleaseFeature -> 0x%x, a second time 0x%x, Shutdown1 -> 0x%x\n", r, again, down);
    CHECK(ngx_ok(r) && !ngx_ok(again) && ngx_ok(down));

    // What the DLL showed for frame k: in list mode it is in the Output of frame k + 1.
    std::vector<std::vector<uint8_t>> dll_out(n);
    if (queue_mode) {
        for (size_t k = 0; k < n; ++k) dll_out[k] = shown[k];
    } else {
        Diff first = compare(shown[0], inputs[0]);
        printf("list mode, frame 0: Output against Color: %zu pixels differ (it passes through)\n", first.differing);
        CHECK(first.differing == 0);
        for (size_t k = 0; k < n; ++k) dll_out[k] = shown[k + 1];
    }

    // ---- 7b. a feature that cannot run its network: every Output is the Color it was given
    if (expect_pass) {
        size_t same = 0;
        for (size_t i = 0; i < shown.size(); ++i) same += compare(shown[i], inputs[i < n ? i : n - 1]).differing == 0;
        const int layer = gpu.debug_errors(true);
        const int bad = o.alone ? alone_check(o.dll, dll) : 0;
        printf("RESULT mode=%s frames=%zu\n", o.mode.c_str(), n);
        printf("RESULT pass-through: %zu of %zu Outputs are the Color they were given\n", same, shown.size());
        if (layer >= 0) printf("RESULT Direct3D 12 debug layer: %d errors stored\n", layer);
        const bool pass = same == shown.size() && layer <= 0 && !bad && !path_bad;
        printf("%s\n", pass ? "PASS" : "DIFFERENT (see the numbers above)");
        return pass ? 0 : 1;
    }
    // From evaluation --pass-from on (a fault was injected before it), the same.
    size_t passed_wrong = 0;
    if (o.pass_from >= 0) {
        size_t checked = 0;
        for (size_t i = (size_t)o.pass_from; i < shown.size(); ++i, ++checked)
            passed_wrong += compare(shown[i], inputs[i < n ? i : n - 1]).differing != 0;
        printf("RESULT pass-through from evaluation %ld on: %zu of %zu Outputs are the Color they were given\n", o.pass_from,
               checked - passed_wrong, checked);
        CHECK(checked > 0);
        // What the evaluations between the last one compared with the reference and --pass-from showed is not
        // asserted (the failure lands there, beside the host in list mode); it is printed, for the report to say.
        const size_t first_free = o.ref_frames >= 0 ? (size_t)o.ref_frames + (queue_mode ? 0 : 1) : 0;
        for (size_t i = first_free; i < (size_t)o.pass_from && i < shown.size(); ++i)
            printf("  evaluation %zu (not asserted): Output %s the Color it was given\n", i,
                   compare(shown[i], inputs[i < n ? i : n - 1]).differing == 0 ? "is" : "is NOT");
    }
    const size_t compared = o.ref_frames >= 0 && (size_t)o.ref_frames < n ? (size_t)o.ref_frames : n;
    // The census of --alone is taken here, before the reference engine is loaded: the process then holds this
    // program, the DLL under test and what that DLL pulled in. At the end it would count the reference itself.
    const int bad = o.alone ? alone_check(o.dll, dll) : 0;

    // ---- 8. the engine driven directly, same frames, same flags, same scales
    std::vector<std::vector<uint8_t>> ref_out(n);
    if (o.reference) {
        HMODULE engine = LoadLibraryExW(wide(o.engine).c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
        CHECK(engine);
        const std::string weights = !o.ref_weights.empty() ? o.ref_weights : folder_of(o.engine) + "\\model_dwconv.fp16";
        std::string error;
        if (!direct_run(gpu, tex, seq, inputs, motions, engine, weights, o.intensity, o.model, ref_out, &error, nullptr, &o.direct)) {
            fprintf(stderr, "reference engine: %s\n", error.c_str());
            die("nr_d3d12_create");
        }
    }

    // ---- 9. compare
    {
        unsigned long long hash = 14695981039346656037ull;   // FNV-1a
        for (const auto& picture : dll_out)
            for (const uint8_t b : picture) hash = (hash ^ b) * 1099511628211ull;
        printf("RESULT hash of the DLL's %zu pictures: %016llx\n", n, hash);
    }
    double worst_mse = 0, sum_mse = 0, game_mse = 0, change_mse = 0;
    int worst_max = 0;
    size_t worst_differing = 0, identical = 0, game_n = 0;
    for (size_t k = 0; k < n; ++k) {
        change_mse += compare(dll_out[k], inputs[k]).mse;
        if (!game[k].empty()) { game_mse += compare(dll_out[k], game[k]).mse; ++game_n; }
        if (!o.reference || k >= compared) continue;
        Diff d = compare(dll_out[k], ref_out[k]);
        sum_mse += d.mse;
        if (d.mse > worst_mse) worst_mse = d.mse;
        if (d.max_abs > worst_max) worst_max = d.max_abs;
        if (d.differing > worst_differing) worst_differing = d.differing;
        identical += d.differing == 0;
        if (k < 3 || k + 1 == n || d.differing)
            printf("  frame %2zu: DLL against direct engine: MSE %.3g, max %d codes, %zu pixels differ\n", k, d.mse,
                   d.max_abs, d.differing);
    }
    printf("RESULT mode=%s frames=%zu\n", o.mode.c_str(), n);
    printf("RESULT the network changed the picture: mean MSE DLL output against input %.3g\n", change_mse / double(n));
    if (o.reference)
        printf("RESULT DLL against the engine driven directly: %zu of %zu frames identical, worst MSE %.3g, worst max %d codes, most differing pixels %zu, mean MSE %.3g\n",
               identical, compared, worst_mse, worst_max, worst_differing, sum_mse / double(compared ? compared : 1));
    if (game_n)
        printf("RESULT DLL against what the game's own run gave back (other history, other noise): mean MSE %.3g over %zu frames\n",
               game_mse / double(game_n), game_n);
    if (!o.out.empty()) {
        for (size_t k : {size_t(1), n / 2, n - 1}) {
            char b[96];
            snprintf(b, sizeof(b), "\\%s_f%04zu.dll.rgba", o.mode.c_str(), k);
            write_file(o.out + b, dll_out[k].data(), dll_out[k].size());
            if (o.reference) {
                snprintf(b, sizeof(b), "\\%s_f%04zu.direct.rgba", o.mode.c_str(), k);
                write_file(o.out + b, ref_out[k].data(), ref_out[k].size());
            }
        }
    }
    const int layer = gpu.debug_errors(true);
    if (layer >= 0) printf("RESULT Direct3D 12 debug layer: %d errors stored\n", layer);
    const bool pass = (!o.reference || (worst_max <= 0 && identical == compared)) && layer <= 0 && !passed_wrong && !bad && !path_bad;
    printf("%s\n", pass ? "PASS" : "DIFFERENT (see the numbers above)");
    return pass ? 0 : 1;
}
