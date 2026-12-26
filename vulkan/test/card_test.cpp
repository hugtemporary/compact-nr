// vulkan_card_test.exe: what a tester with an AMD card runs and sends back. One program with the model inside, no installation, no
// game, no network access: it writes vulkan_card_result.txt beside itself.
//
//   vulkan_card_test.exe [--quick] [--device n] [--only name,name] [--list]
//
// It lists every Vulkan device with what its driver offers (matrix shapes, subgroup sizes), picks the AMD card (else --device, else the
// first discrete one), and runs each setting in a process of its own, so that a driver that fails takes one line with it and not
// the test. Per setting: how the path was chosen and its self-check, the time of a 1920x1080 frame on the card, the distance of its
// picture from the plain shaders' on the same frames, for some the time of every pass. Then the way through Direct3D 12.
// No name of a user or of a folder goes into the file.
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <d3d12.h>
#include <dxgi1_4.h>
#include <wrl/client.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "../src/adapter.h"
#include "../src/api.h"
#include "../src/vk.h"

using Microsoft::WRL::ComPtr;

namespace {
constexpr uint32_t W = 1920, H = 1080, FRAMES = 4;
typedef std::vector<uint32_t> Picture;

struct Run {
    const char* name;
    const char* env;        // A=1 B=2
    const char* what;
    bool quick, passes;
};
const Run runs[] = {
    {"plain", "NR_VK_PATH=plain", "plain FP16 shaders, the driver's subgroup size", true, true},
    {"plain32", "NR_VK_PATH=plain NR_VK_SUBGROUP=32", "plain, subgroups of 32", false, false},
    {"plain64", "NR_VK_PATH=plain NR_VK_SUBGROUP=64", "plain, subgroups of 64", true, false},
    {"half", "NR_VK_PATH=plain NR_RESOLUTION=half", "plain, the network at half resolution", true, false},
    {"fp16", "NR_VK_PATH=matrix16", "FP16 cooperative matrices", true, true},
    {"fp16w64", "NR_VK_PATH=matrix16 NR_VK_SUBGROUP=64", "FP16 matrices, subgroups of 64", false, false},
    {"fp16half", "NR_VK_PATH=matrix16 NR_RESOLUTION=half", "FP16 matrices, half resolution", false, false},
    {"fp8", "NR_VK_PATH=matrix8", "FP8 cooperative matrices", true, true},
    {"fp8w64", "NR_VK_PATH=matrix8 NR_VK_SUBGROUP=64", "FP8 matrices, subgroups of 64", false, false},
    {"fp8edges", "NR_VK_PATH=matrix8 NR_VK_EDGES=fp16", "FP8 matrices, the 32-channel blocks in FP16", true, false},
    {"fp8emul", "NR_VK_PATH=matrix8-emulated", "the FP8 arithmetic on FP16 matrices: the picture fp8 should give", false, false},
    {"fp8half", "NR_VK_PATH=matrix8 NR_RESOLUTION=half", "FP8 matrices, half resolution", false, false},
    {"auto", "", "what the DLL chooses by itself", true, false},
    {"graphicsqueue", "NR_VK_QUEUE=graphics", "the same on the graphics queue", false, false},
    {"d3d12", "NR_VK_SHARE=buffer", "through Direct3D 12, shared buffers", true, false},
    {"d3d12heap", "NR_VK_SHARE=heap", "through Direct3D 12, buffers in shared heaps", false, false},
    {"d3d12texture", "NR_VK_SHARE=texture", "through Direct3D 12, shared textures", true, false},
};

// A moving picture with gradients, edges, discs and texture. The same bytes on every machine: integers only.
Picture scene(uint32_t w, uint32_t h, uint32_t frame) {
    Picture p(size_t(w) * h);
    for (uint32_t y = 0; y < h; ++y) for (uint32_t x = 0; x < w; ++x) {
        const int u = int(x) + 4 * int(frame), v = int(y);
        int r = 30 + v * 90 / int(h), g = 50 + v * 70 / int(h), b = 110 - v * 60 / int(h);                    // sky to ground
        const int cx = (u / 160) * 160 + 80, cy = (v / 135) * 135 + 67, dx = u - cx, dy = v - cy, d = dx * dx + dy * dy, kind = (cx / 160 * 7 + cy / 135 * 3) % 5;
        if (kind == 0 && d < 2500) { r += 90 - d / 40; g += 60 - d / 50; b += 20; }                             // lit discs
        if (kind == 1 && std::abs(dx) < 45 && std::abs(dy) < 40) { r = g = b = ((u / 9 + v / 9) & 1) ? 150 : 45; }   // checks
        if (kind == 2 && (u + 2 * v) % 23 < 3) { r += 50; g += 80; b += 30; }                                   // thin lines
        const uint32_t hash = (uint32_t(u) * 2654435761u ^ uint32_t(v) * 1597334677u) >> 16;
        const int grain = int(hash % 13) - 6;
        auto byte = [&](int c) { return uint32_t(std::min(255, std::max(0, c + grain))); };
        p[size_t(y) * w + x] = byte(r) | byte(g) << 8 | byte(b) << 16 | 255u << 24;
    }
    return p;
}

// Mean colour of 16 x 9 tiles of the last frame of `scene` behind the CUDA engine's FP16 path (RTX 5060), the released weights.
#include "expected.inc"

std::string say(const char* format, ...) {
    char text[2048];
    va_list a;
    va_start(a, format);
    std::vsnprintf(text, sizeof(text), format, a);
    va_end(a);
    return text;
}

struct Distance { double mse = 0; int most = 0; };
Distance distance(const Picture& a, const Picture& b) {
    Distance d;
    for (size_t i = 0; i < a.size(); ++i) for (int c = 0; c < 24; c += 8) {
        const int e = int(a[i] >> c & 255) - int(b[i] >> c & 255);
        d.mse += double(e) * e;
        d.most = std::max(d.most, std::abs(e));
    }
    d.mse /= double(a.size()) * 3 * 65025;
    return d;
}

bool save(const std::wstring& path, const Picture& p) {
    FILE* f = _wfopen(path.c_str(), L"wb");
    if (!f) return false;
    const bool ok = std::fwrite(p.data(), 4, p.size(), f) == p.size();
    std::fclose(f);
    return ok;
}
bool load(const std::wstring& path, Picture& p) {
    p.assign(size_t(W) * H, 0);
    FILE* f = _wfopen(path.c_str(), L"rb");
    if (!f) return false;
    const bool ok = std::fread(p.data(), 4, p.size(), f) == p.size();
    std::fclose(f);
    return ok;
}

std::string text_of(uint32_t (*call)(void*, char*, uint32_t), void* engine) {
    std::string t(call(engine, nullptr, 0), '\0');
    call(engine, &t[0], uint32_t(t.size()));
    t.resize(std::strlen(t.c_str()));
    return t;
}
void indent(const std::string& text) {
    for (size_t at = 0; at < text.size();) {
        const size_t end = std::min(text.find('\n', at), text.size());
        std::printf("    %s\n", text.substr(at, end - at).c_str());
        at = end + 1;
    }
}

// ---- one setting, in its own process ---------------------------------------------------------------------------------

const float field[2] = {-4.0f, 0.0f};   // every pixel was four to the right: the scene moves to the left

int child_network(const std::wstring& picture, bool passes) {
    const auto begun = std::chrono::steady_clock::now();
    void* engine = nullptr;
    if (nr_vk_create(L"model_dwconv.fp16", W, H, 1, 1, &engine)) { std::printf("  NOT MADE: %s\n", nr_vk_error()); return 3; }
    std::printf("  made in %.1f s: %s\n", std::chrono::duration<double>(std::chrono::steady_clock::now() - begun).count(), nr_vk_path(engine));
    indent(text_of(nr_vk_log, engine));
    Picture out(size_t(W) * H);
    for (uint32_t i = 0; i < FRAMES; ++i) {
        const Picture in = scene(W, H, i);
        NrVkFrame f{};
        f.size = sizeof(f);
        f.flags = i ? NR_MOTION : NR_RESET;
        f.input_rgba8 = in.data(); f.output_rgba8 = out.data();
        f.motion_xy = field; f.motion_width = f.motion_height = 1;
        f.motion_scale_x = -1.0f / W; f.motion_scale_y = 1.0f / H;
        if (nr_vk_frame(engine, &f)) { std::printf("  FRAME FAILED: %s\n", nr_vk_error()); return 4; }
        if (i == 0) std::printf("  first frame %.2f ms\n", f.gpu_ms);
    }
    if (!nr_vk_history_ok(engine)) std::printf("  HISTORY: values that are not numbers in [0, 1]\n");
    save(picture, out);
    // Two seconds of frames, 20 to 200 of them; the first ten are the warm-up.
    std::vector<float> all;
    const auto start = std::chrono::steady_clock::now();
    while (all.size() < 200 && (all.size() < 20 || std::chrono::steady_clock::now() - start < std::chrono::seconds(2))) {
        float ms[10];
        if (nr_vk_bench(engine, 10, ms)) { std::printf("  FRAMES FAILED: %s\n", nr_vk_error()); return 5; }
        all.insert(all.end(), ms, ms + 10);
    }
    std::vector<float> t(all.begin() + 10, all.end());
    std::sort(t.begin(), t.end());
    std::printf("  TIME median %.2f ms, minimum %.2f, 95 %% under %.2f (%u frames on the card, 1920x1080, network with input and output)\n",
                t[t.size() / 2], t.front(), t[t.size() * 95 / 100], unsigned(t.size()));
    nr_vk_destroy(engine);
    if (passes) {
        // Not NR_VK_STATS here: the device is open already. The parent sets it for the runs with passes.
        _putenv_s("NR_VK_PROFILE", "1");
        if (!nr_vk_create(L"model_dwconv.fp16", W, H, 1, 1, &engine)) {
            const Picture in = scene(W, H, 0);
            NrVkFrame f{};
            f.size = sizeof(f); f.flags = NR_RESET; f.input_rgba8 = in.data(); f.output_rgba8 = out.data();
            std::map<std::string, std::pair<int, std::vector<double>>> kinds;
            std::vector<std::string> order;
            constexpr int rounds = 5;
            for (int r = 0; r < rounds && !nr_vk_frame(engine, &f); ++r) {
                std::map<std::string, std::pair<int, double>> sum;
                const std::string text = text_of(nr_vk_profile, engine);
                for (size_t at = 0; at < text.size();) {
                    const size_t bar = text.find('|', at), tab = text.find('\t', at), end = text.find('\n', at);
                    auto& s = sum[text.substr(bar + 1, tab - bar - 1)];
                    ++s.first;
                    s.second += std::atof(text.c_str() + tab + 1);
                    at = end + 1;
                }
                for (auto& s : sum) { kinds[s.first].first = s.second.first; kinds[s.first].second.push_back(s.second.second); }
            }
            std::printf("  time by shader (passes, median ms of %d frames):\n", rounds);
            for (auto& k : kinds) { std::sort(k.second.second.begin(), k.second.second.end()); order.push_back(k.first); }
            std::sort(order.begin(), order.end(), [&](const std::string& a, const std::string& b) { return kinds[a].second[kinds[a].second.size() / 2] > kinds[b].second[kinds[b].second.size() / 2]; });
            for (auto& name : order) std::printf("    %-24s %3d  %8.3f\n", name.c_str(), kinds[name].first, kinds[name].second[kinds[name].second.size() / 2]);
            nr_vk_destroy(engine);
        }
    }
    return 0;
}

#define HR(call) do { const HRESULT hr_ = (call); if (FAILED(hr_)) { std::printf("  DIRECT3D 12 FAILED: %s: 0x%08lx\n", #call, (unsigned long)hr_); return 6; } } while (0)

struct D3D {
    ComPtr<ID3D12Device> device;
    ComPtr<ID3D12CommandQueue> queue;
    ComPtr<ID3D12Fence> fence;
    uint64_t value = 0;
    HANDLE event = CreateEventW(nullptr, FALSE, FALSE, nullptr);
    bool wait() {
        queue->Signal(fence.Get(), ++value);
        fence->SetEventOnCompletion(value, event);
        return WaitForSingleObject(event, 10000) == WAIT_OBJECT_0;
    }
    HRESULT resource(D3D12_HEAP_TYPE heap, D3D12_RESOURCE_DESC d, D3D12_RESOURCE_STATES state, ComPtr<ID3D12Resource>& out) {
        D3D12_HEAP_PROPERTIES p{};
        p.Type = heap;
        return device->CreateCommittedResource(&p, D3D12_HEAP_FLAG_NONE, &d, state, nullptr, IID_PPV_ARGS(&out));
    }
};
D3D12_RESOURCE_DESC texture(uint32_t w, uint32_t h, DXGI_FORMAT f) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_TEXTURE2D;
    d.Width = w; d.Height = h; d.DepthOrArraySize = 1; d.MipLevels = 1; d.Format = f; d.SampleDesc.Count = 1;
    return d;
}
D3D12_RESOURCE_DESC bytes(uint64_t n) {
    D3D12_RESOURCE_DESC d{};
    d.Dimension = D3D12_RESOURCE_DIMENSION_BUFFER;
    d.Width = n; d.Height = 1; d.DepthOrArraySize = 1; d.MipLevels = 1; d.SampleDesc.Count = 1; d.Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR;
    return d;
}

// The frames of child_network by the way a game's go: textures of a Direct3D 12 device, fences, the shared memory.
int child_d3d12(const std::wstring& picture, const uint8_t* luid) {
    D3D d;
    ComPtr<IDXGIFactory4> factory;
    ComPtr<IDXGIAdapter1> adapter;
    HR(CreateDXGIFactory1(IID_PPV_ARGS(&factory)));
    LUID id;
    std::memcpy(&id, luid, 8);
    HR(factory->EnumAdapterByLuid(id, IID_PPV_ARGS(&adapter)));
    HR(D3D12CreateDevice(adapter.Get(), D3D_FEATURE_LEVEL_12_0, IID_PPV_ARGS(&d.device)));
    D3D12_COMMAND_QUEUE_DESC qd{};
    HR(d.device->CreateCommandQueue(&qd, IID_PPV_ARGS(&d.queue)));
    HR(d.device->CreateFence(0, D3D12_FENCE_FLAG_NONE, IID_PPV_ARGS(&d.fence)));
    void* bridge = nullptr;
    if (nr_d3d12_create(L"model_dwconv.fp16", d.device.Get(), W, H, 1, 1, &bridge)) { std::printf("  NOT MADE: %s\n", nr_d3d12_error()); return 3; }
    std::printf("  made: %s\n", nr_d3d12_path(bridge));
    auto* ready = static_cast<ID3D12Fence*>(nr_d3d12_input_fence(bridge));
    auto* done = static_cast<ID3D12Fence*>(nr_d3d12_output_fence(bridge));
    ComPtr<ID3D12Resource> color, motion, up, up_motion, back;
    constexpr uint32_t pitch = (W * 4 + 255) & ~255u;
    HR(d.resource(D3D12_HEAP_TYPE_DEFAULT, texture(W, H, DXGI_FORMAT_R8G8B8A8_UNORM), D3D12_RESOURCE_STATE_COMMON, color));
    HR(d.resource(D3D12_HEAP_TYPE_DEFAULT, texture(1, 1, DXGI_FORMAT_R16G16_FLOAT), D3D12_RESOURCE_STATE_COMMON, motion));
    HR(d.resource(D3D12_HEAP_TYPE_UPLOAD, bytes(uint64_t(pitch) * H), D3D12_RESOURCE_STATE_GENERIC_READ, up));
    HR(d.resource(D3D12_HEAP_TYPE_UPLOAD, bytes(256), D3D12_RESOURCE_STATE_GENERIC_READ, up_motion));
    HR(d.resource(D3D12_HEAP_TYPE_READBACK, bytes(uint64_t(pitch) * H), D3D12_RESOURCE_STATE_COPY_DEST, back));
    void* mapped = nullptr;
    HR(up_motion->Map(0, nullptr, &mapped));
    const uint16_t half[2] = {0xc400, 0};      // -4, 0 in FP16
    std::memcpy(mapped, half, 4);
    up_motion->Unmap(0, nullptr);
    ComPtr<ID3D12CommandAllocator> alloc[2];
    ComPtr<ID3D12GraphicsCommandList> list[2];
    for (int i = 0; i < 2; ++i) {
        HR(d.device->CreateCommandAllocator(D3D12_COMMAND_LIST_TYPE_DIRECT, IID_PPV_ARGS(&alloc[i])));
        HR(d.device->CreateCommandList(0, D3D12_COMMAND_LIST_TYPE_DIRECT, alloc[i].Get(), nullptr, IID_PPV_ARGS(&list[i])));
        HR(list[i]->Close());
    }
    auto change = [](ID3D12GraphicsCommandList* l, ID3D12Resource* r, D3D12_RESOURCE_STATES a, D3D12_RESOURCE_STATES b) {
        D3D12_RESOURCE_BARRIER x{};
        x.Type = D3D12_RESOURCE_BARRIER_TYPE_TRANSITION;
        x.Transition = {r, D3D12_RESOURCE_BARRIER_ALL_SUBRESOURCES, a, b};
        l->ResourceBarrier(1, &x);
    };
    auto place = [](ID3D12Resource* r, DXGI_FORMAT f, uint32_t w, uint32_t h, uint32_t p) {
        D3D12_TEXTURE_COPY_LOCATION l{};
        l.pResource = r;
        if (p) { l.Type = D3D12_TEXTURE_COPY_TYPE_PLACED_FOOTPRINT; l.PlacedFootprint.Footprint = {f, w, h, 1, p}; }
        return l;
    };
    Picture out(size_t(W) * H);
    float total = 0;
    for (uint32_t i = 0; i < FRAMES; ++i) {
        const Picture in = scene(W, H, i);
        HR(up->Map(0, nullptr, &mapped));
        for (uint32_t y = 0; y < H; ++y) std::memcpy(static_cast<uint8_t*>(mapped) + size_t(y) * pitch, &in[size_t(y) * W], W * 4);
        up->Unmap(0, nullptr);
        for (int k = 0; k < 2; ++k) { HR(alloc[k]->Reset()); HR(list[k]->Reset(alloc[k].Get(), nullptr)); }
        auto* a = list[0].Get();
        auto to = place(color.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0), from = place(up.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, pitch);
        change(a, color.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        a->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        change(a, color.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
        to = place(motion.Get(), DXGI_FORMAT_R16G16_FLOAT, 0, 0, 0); from = place(up_motion.Get(), DXGI_FORMAT_R16G16_FLOAT, 1, 1, 256);
        change(a, motion.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        a->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        change(a, motion.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
        int bad = nr_d3d12_record_input_copies(bridge, a, color.Get(), i ? motion.Get() : nullptr, 1, 1);
        change(a, motion.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        change(a, color.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        HR(a->Close());
        auto* b = list[1].Get();
        change(b, color.Get(), D3D12_RESOURCE_STATE_COMMON, D3D12_RESOURCE_STATE_COPY_DEST);
        bad |= nr_d3d12_record_output_copy(bridge, b, color.Get(), 0);
        change(b, color.Get(), D3D12_RESOURCE_STATE_COPY_DEST, D3D12_RESOURCE_STATE_COPY_SOURCE);
        to = place(back.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, W, H, pitch); from = place(color.Get(), DXGI_FORMAT_R8G8B8A8_UNORM, 0, 0, 0);
        b->CopyTextureRegion(&to, 0, 0, 0, &from, nullptr);
        change(b, color.Get(), D3D12_RESOURCE_STATE_COPY_SOURCE, D3D12_RESOURCE_STATE_COMMON);
        HR(b->Close());
        if (bad) { std::printf("  COPIES REFUSED: %s\n", nr_d3d12_error()); return 7; }
        ID3D12CommandList* l = a;
        d.queue->ExecuteCommandLists(1, &l);
        d.queue->Signal(ready, i + 1);
        if (nr_d3d12_enqueue(bridge, i + 1, i ? 0 : 1, -1.0f / W, 1.0f / H)) { std::printf("  FRAME REFUSED: %s\n", nr_d3d12_error()); return 4; }
        d.queue->Wait(done, i + 1);
        l = b;
        d.queue->ExecuteCommandLists(1, &l);
        if (!d.wait()) { std::printf("  FRAME %u DID NOT COME BACK in 10 s (output fence at %llu)\n", i, (unsigned long long)done->GetCompletedValue()); return 8; }
    }
    uint32_t count = 0;
    nr_d3d12_engine_time(bridge, &total, &count);
    HR(back->Map(0, nullptr, &mapped));
    for (uint32_t y = 0; y < H; ++y) std::memcpy(&out[size_t(y) * W], static_cast<uint8_t*>(mapped) + size_t(y) * pitch, W * 4);
    back->Unmap(0, nullptr);
    save(picture, out);
    std::printf("  %u frames went through and came back; mean %.2f ms on the card over %u of them\n", FRAMES, total, count);
    nr_d3d12_destroy(bridge);
    return 0;
}

// ---- the parent ------------------------------------------------------------------------------------------------------

FILE* result = nullptr;
void tell(const std::string& text) {
    std::fputs(text.c_str(), stdout);
    std::fflush(stdout);
    if (result) { std::fputs(text.c_str(), result); std::fflush(result); }
}

std::string start(std::wstring command, DWORD limit, DWORD* code) {
    SECURITY_ATTRIBUTES sa{sizeof(sa), nullptr, TRUE};
    HANDLE read = nullptr, write = nullptr;
    CreatePipe(&read, &write, &sa, 1 << 20);
    SetHandleInformation(read, HANDLE_FLAG_INHERIT, 0);
    STARTUPINFOW si{};
    si.cb = sizeof(si);
    si.dwFlags = STARTF_USESTDHANDLES;
    si.hStdOutput = si.hStdError = write;
    PROCESS_INFORMATION pi{};
    std::string text;
    if (!CreateProcessW(nullptr, &command[0], nullptr, nullptr, TRUE, 0, nullptr, nullptr, &si, &pi)) { *code = 99; CloseHandle(read); CloseHandle(write); return "  process not started\n"; }
    CloseHandle(write);
    const ULONGLONG end = GetTickCount64() + limit;
    char block[4096];
    for (;;) {
        DWORD there = 0, got = 0;
        if (!PeekNamedPipe(read, nullptr, 0, nullptr, &there, nullptr)) break;
        if (there) { if (ReadFile(read, block, sizeof(block), &got, nullptr)) text.append(block, got); continue; }
        if (WaitForSingleObject(pi.hProcess, 20) == WAIT_OBJECT_0) {
            if (PeekNamedPipe(read, nullptr, 0, nullptr, &there, nullptr) && there) continue;
            break;
        }
        if (GetTickCount64() > end) { TerminateProcess(pi.hProcess, 98); text += say("  STOPPED: not done in %lu s\n", limit / 1000); WaitForSingleObject(pi.hProcess, 5000); break; }
    }
    WaitForSingleObject(pi.hProcess, 5000);
    GetExitCodeProcess(pi.hProcess, code);
    CloseHandle(pi.hThread); CloseHandle(pi.hProcess); CloseHandle(read);
    return text;
}

std::wstring wide(const std::string& s) { return std::wstring(s.begin(), s.end()); }

void environment(const Run& r, bool set) {
    std::string env = r.env;
    for (size_t at = 0; at < env.size();) {
        const size_t end = std::min(env.find(' ', at), env.size()), eq = env.find('=', at);
        SetEnvironmentVariableA(env.substr(at, eq - at).c_str(), set ? env.substr(eq + 1, end - eq - 1).c_str() : nullptr);
        at = end + 1;
    }
}

const char* ended(DWORD code) {
    switch (code) {
        case 0: return "";
        case 3: return "not on this card, or not made";
        case 98: return "stopped at its time limit";
        case 0xC0000005: return "the process died of an access violation, most likely inside the driver";
        case 0xC0000409: return "the process was ended by a stack check, most likely inside the driver";
        case 0xC00000FD: return "the process ran out of stack, most likely inside the driver's compiler";
        default: return "failed";
    }
}
}   // namespace

int main(int argc, char** argv) {
    std::setvbuf(stdout, nullptr, _IONBF, 0);
    bool quick = false;
    int wanted = -1;
    std::string only, child;
    std::wstring picture;
    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--quick") quick = true;
        else if (a == "--device" && i + 1 < argc) wanted = std::atoi(argv[++i]);
        else if (a == "--only" && i + 1 < argc) only = "," + std::string(argv[++i]) + ",";
        else if (a == "--child" && i + 1 < argc) child = argv[++i];
        else if (a == "--scene" && i + 1 < argc) {                   // the frames as files, to make expected.inc
            for (uint32_t f = 0; f < FRAMES; ++f) save(wide(argv[i + 1]) + L"\\" + std::to_wstring(f) + L".rgba", scene(W, H, f));
            return 0;
        } else if (a == "--list") { for (const auto& r : runs) std::printf("%-14s %s\n", r.name, r.what); return 0; }
        else { std::printf("vulkan_card_test.exe [--quick] [--device n] [--only name,name] [--list]\n"); return 2; }
    }
    wchar_t self[1024], temp[1024];
    GetModuleFileNameW(nullptr, self, 1024);
    GetTempPathW(1024, temp);
    const std::wstring folder = std::wstring(self).substr(0, std::wstring(self).find_last_of(L"\\/") + 1);
    auto file_of = [&](const std::string& name) { return std::wstring(temp) + L"nr_vulkan_test_" + wide(name) + L".raw"; };
    std::string problem;

    if (!child.empty()) {
        SetErrorMode(SEM_FAILCRITICALERRORS | SEM_NOGPFAULTERRORBOX);
        const auto devices = nrvk::survey(problem);
        const char* index = std::getenv("NR_VK_DEVICE");
        for (const auto& r : runs) if (child == r.name) {
            if (child.rfind("d3d12", 0) != 0) return child_network(file_of(child), r.passes);
            const size_t n = index ? size_t(std::atoi(index)) : 0;
            if (n >= devices.size() || !devices[n].luid_valid) { std::printf("  no Direct3D adapter is known for this device\n"); return 3; }
            return child_d3d12(file_of(child), devices[n].luid);
        }
        return 2;
    }

    result = _wfopen((folder + L"vulkan_card_result.txt").c_str(), L"w");
    if (!result) { std::printf("cannot write vulkan_card_result.txt here: unzip the folder somewhere you may write\n"); return 1; }
    for (const char* name : {"NR_VK_PATH", "NR_VK_SUBGROUP", "NR_VK_SHARE", "NR_VK_EDGES", "NR_VK_QUEUE", "NR_VK_PROFILE", "NR_VK_CHECK", "NR_VK_FAULT", "NR_VK_STATS", "NR_RESOLUTION"}) SetEnvironmentVariableA(name, nullptr);
    SetEnvironmentVariableA("NR_LOG", "0");
    tell(say("DLSS5 Vulkan card test, built %s. Leave the PC alone while it runs: about %s.\n\n", __DATE__, quick ? "two minutes" : "five minutes"));
    typedef LONG(WINAPI* Version)(OSVERSIONINFOW*);
    OSVERSIONINFOW os{sizeof(os)};
    if (auto get = reinterpret_cast<Version>(GetProcAddress(GetModuleHandleW(L"ntdll.dll"), "RtlGetVersion"))) get(&os);
    tell(say("Windows %lu.%lu.%lu\n", os.dwMajorVersion, os.dwMinorVersion, os.dwBuildNumber));
    const auto devices = nrvk::survey(problem);
    if (!problem.empty()) tell("PROBLEM: " + problem + "\n");
    int chosen = -1;
    for (size_t i = 0; i < devices.size(); ++i) {
        tell("\n[" + std::to_string(i) + "]\n" + nrvk::describe(devices[i]));
        if (devices[i].vendor == 0x1002 && (chosen < 0 || devices[size_t(chosen)].vram < devices[i].vram)) chosen = int(i);
    }
    if (chosen < 0 && !devices.empty()) chosen = 0;
    if (wanted >= 0) chosen = wanted;
    if (chosen < 0 || size_t(chosen) >= devices.size()) { tell("\nNo device to test. Please send this file all the same.\n"); return 1; }
    const auto& card = devices[size_t(chosen)];
    if (card.vendor != 0x1002) tell("\n(No AMD card found.)\n");
    tell("\nextensions of [" + std::to_string(chosen) + "]:");
    for (const auto& e : card.extensions) tell(" " + e.substr(3));
    tell("\n\nTesting [" + std::to_string(chosen) + "] " + card.name + "\n");
    SetEnvironmentVariableA("NR_VK_DEVICE", std::to_string(chosen).c_str());

    struct Line { std::string name, time, picture; };
    std::vector<Line> lines;
    std::map<std::string, Picture> pictures;
    for (const auto& r : runs) {
        if (!only.empty() ? only.find("," + std::string(r.name) + ",") == std::string::npos : quick && !r.quick) continue;
        tell(say("\n== %s: %s\n", r.name, r.what));
        DeleteFileW(file_of(r.name).c_str());
        environment(r, true);
        SetEnvironmentVariableA("NR_VK_STATS", r.passes ? "1" : nullptr);
        DWORD code = 0;
        const std::string text = start(L"\"" + std::wstring(self) + L"\" --child " + wide(r.name), 240000, &code);
        environment(r, false);
        tell(text);
        Line line{r.name, "", ""};
        const size_t at = text.find("TIME median ");
        if (at != std::string::npos) line.time = text.substr(at + 12, text.find(" ms", at) - at - 12) + " ms";
        if (code) { line.picture = say("%s (code 0x%lx)", ended(code), code); tell("  " + line.picture + "\n"); }
        Picture p;
        if (load(file_of(r.name), p)) {
            // Against the plain shaders at the same resolution, and the plain ones against what an NVIDIA card gave.
            const bool half = std::strstr(r.env, "=half") != nullptr;
            const std::string base = half ? "half" : "plain";
            if (r.name != base && pictures.count(base)) {
                const Distance d = distance(p, pictures[base]);
                line.picture += say("MSE %.1e from %s, at most %d codes", d.mse, base.c_str(), d.most);
            }
            if (std::string(r.name) == "plain") {
                double worst = 0;
                for (int t = 0; t < 144; ++t) for (int c = 0; c < 3; ++c) {
                    double sum = 0;
                    for (uint32_t y = t / 16 * 120; y < t / 16 * 120u + 120; ++y) for (uint32_t x = t % 16 * 120; x < t % 16 * 120u + 120; ++x) sum += p[size_t(y) * W + x] >> (8 * c) & 255;
                    worst = std::max(worst, std::fabs(sum / 14400 - expected[t * 3 + c] / 100.0));
                }
                line.picture = say("within %.2f codes of an RTX 5060's picture, tile by tile%s", worst, worst < 0.5 ? "" : ": WRONG PICTURE");
            }
            tell("  picture: " + line.picture + "\n");
            pictures[r.name] = std::move(p);
            DeleteFileW(file_of(r.name).c_str());
        }
        lines.push_back(line);
    }
    tell("\n\nSUMMARY, " + card.name + ", " + card.driver + ", 1920x1080\n");
    for (const auto& l : lines) tell(say("%-14s %-10s %s\n", l.name.c_str(), l.time.c_str(), l.picture.c_str()));
    tell("\nDone. Please send back vulkan_card_result.txt (it is beside this program), also when something failed.\n");
    std::fclose(result);
    if (argc == 1) { std::printf("Press Enter to close.\n"); std::getchar(); }
    return 0;
}
