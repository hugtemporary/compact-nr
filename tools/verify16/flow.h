// Host-side bench of parts of the engine's captured graph (track flow). Links cuda.lib only; the engine DLL is loaded and
// must export nr_debug_graph. Everything is timed with CUDA events on the engine's stream, variants in rotation.
#pragma once
#define NOMINMAX
#include <windows.h>
#include <cuda.h>
#include <nvml.h>
#include <atomic>
#include <thread>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <unordered_map>
#include <vector>
#include "../../native/nr.h"
#define OK(x) do { CUresult r_ = (x); if (r_ != CUDA_SUCCESS) { const char* s_ = ""; cuGetErrorName(r_, &s_); std::printf("%s:%d %s -> %s\n", __FILE__, __LINE__, #x, s_); std::exit(1); } } while (0)
using Seq = std::vector<int>;
inline double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
inline float median(std::vector<float> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0.f : v[v.size() / 2]; }
inline float quant(std::vector<float> v, float q) { std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, size_t(q * v.size()))]; }

// SM clock, power and temperature sampled by a thread while something runs.
struct Clocks {
    std::atomic<bool> on{false}, quit{false}; std::vector<float> mhz, mem, watt; unsigned temp = 0; nvmlDevice_t d{}; std::thread t; std::string reasons; unsigned long long why = 0;
    Clocks() { nvmlInit_v2(); nvmlDeviceGetHandleByIndex_v2(0, &d); t = std::thread([this] { while (!quit) { if (on) { unsigned c = 0, m = 0, p = 0; nvmlDeviceGetClockInfo(d, NVML_CLOCK_SM, &c); nvmlDeviceGetClockInfo(d, NVML_CLOCK_MEM, &m); nvmlDeviceGetPowerUsage(d, &p); nvmlDeviceGetTemperature(d, NVML_TEMPERATURE_GPU, &temp); unsigned long long w = 0; nvmlDeviceGetCurrentClocksEventReasons(d, &w); why |= w; if (on) { mhz.push_back(float(c)); mem.push_back(float(m)); watt.push_back(p / 1000.f); } } Sleep(3); } }); }
    ~Clocks() { quit = true; t.join(); }
    void start() { mhz.clear(); mem.clear(); watt.clear(); why = 0; on = true; }
    std::string stop() { on = false; Sleep(5); char s[200]; auto md = [](std::vector<float> v) { if (v.empty()) return 0.f; std::sort(v.begin(), v.end()); return v[v.size() / 2]; }; auto lo = [](const std::vector<float>& v) { return v.empty() ? 0.f : *std::min_element(v.begin(), v.end()); }; std::snprintf(s, sizeof s, "SM %.0f MHz (min %.0f), mem %.0f, %.0f W, %u C, limits 0x%llx", md(mhz), lo(mhz), md(mem), md(watt), temp, why); return s; }
};
struct Node { CUgraphNodeType type; std::string name; CUDA_KERNEL_NODE_PARAMS k{}; float alone = 0; };

struct Bench {
    HMODULE dll{}; void* engine{}; CUstream stream{}; CUcontext ctx{}; CUdevice dev{}; CUgraph graph{};
    std::vector<Node> nodes; int W = 1920, H = 1080; CUevent ev[2]; NrFrame frame{}; CUdeviceptr img[3];
    decltype(&nr_enqueue) enqueue{}; decltype(&nr_error) error{}; decltype(&nr_destroy) destroy{};
    void open(const char* path, int w, int h) {
        W = w; H = h; SetDllDirectoryA("native\\out"); AddDllDirectory(L"native\\out");
        std::string bin = std::string(getenv("CUDA_PATH") ? getenv("CUDA_PATH") : "") + "\\bin\\x64;" + getenv("PATH"); SetEnvironmentVariableA("PATH", bin.c_str());
        char full[1024]; GetFullPathNameA(path, 1024, full, nullptr); char out[1024]; GetFullPathNameA("native\\out", 1024, out, nullptr); SetDllDirectoryA(out); dll = LoadLibraryExA(full, nullptr, LOAD_WITH_ALTERED_SEARCH_PATH); if (!dll) { std::printf("cannot load %s (%lu)\n", path, GetLastError()); std::exit(1); }
        auto get = [&](const char* n) { return GetProcAddress(dll, n); };
        auto create = (decltype(&nr_create))get("nr_create"); enqueue = (decltype(&nr_enqueue))get("nr_enqueue");
        error = (decltype(&nr_error))get("nr_error"); destroy = (decltype(&nr_destroy))get("nr_destroy");
        auto dbg = (void* (*)(void*, void**))get("nr_debug_graph");
        OK(cuInit(0)); OK(cuDeviceGet(&dev, 0)); OK(cuDevicePrimaryCtxRetain(&ctx, dev)); OK(cuCtxSetCurrent(ctx));
        if (create(L"native/out/model_dwconv.fp16", 0, W, H, &engine)) { std::printf("%s\n", error()); std::exit(1); }
        stream = (CUstream)((decltype(&nr_stream))get("nr_stream"))(engine);
        if (dbg) graph = (CUgraph)dbg(engine, nullptr);
        for (auto& e : ev) OK(cuEventCreate(&e, 0));
        std::vector<unsigned char> a(size_t(W) * H * 4); std::vector<float> m(size_t((W + 1) / 2) * ((H + 1) / 2) * 2);
        for (int y = 0; y < H; ++y) for (int x = 0; x < W; ++x) { unsigned char* p = &a[(size_t(y) * W + x) * 4]; p[0] = x * 3 + 48; p[1] = y * 5 + 80; p[2] = (x + y) * 2 + 96; p[3] = 255; }
        for (size_t i = 0; i < m.size(); i += 2) m[i] = 1.f;
        OK(cuMemAlloc(&img[0], a.size())); OK(cuMemAlloc(&img[1], a.size())); OK(cuMemAlloc(&img[2], m.size() * 4));
        OK(cuMemcpyHtoD(img[0], a.data(), a.size())); OK(cuMemcpyHtoD(img[2], m.data(), m.size() * 4));
        frame = NrFrame{sizeof(NrFrame), NR_RESET, img[0], img[1], img[2], uint32_t(W * 4), uint32_t(W * 4), uint32_t((W + 1) / 2), uint32_t((H + 1) / 2), uint32_t((W + 1) / 2 * 8), 1.f / W, 1.f / H, 0};
        for (int i = 0; i < 4; ++i) { send(); frame.flags = NR_MOTION; }
        OK(cuStreamSynchronize(stream));
        if (graph) list();
    }
    void send() { if (enqueue(engine, &frame)) { std::printf("%s\n", error()); std::exit(1); } }
    void list() {
        size_t n = 0; OK(cuGraphGetNodes(graph, nullptr, &n)); std::vector<CUgraphNode> raw(n); OK(cuGraphGetNodes(graph, raw.data(), &n));
        std::unordered_map<CUgraphNode, CUgraphNode> next; CUgraphNode head{};
        for (auto x : raw) { size_t d = 0; OK(cuGraphNodeGetDependencies(x, nullptr, nullptr, &d)); if (!d) { head = x; continue; } CUgraphNode b{}; CUgraphEdgeData e{}; d = 1; OK(cuGraphNodeGetDependencies(x, &b, &e, &d)); next[b] = x; }
        for (CUgraphNode at = head; at; at = next.count(at) ? next[at] : nullptr) {
            Node e; OK(cuGraphNodeGetType(at, &e.type));
            if (e.type != CU_GRAPH_NODE_TYPE_KERNEL) { std::printf("node of type %d\n", e.type); std::exit(1); }
            OK(cuGraphKernelNodeGetParams(at, &e.k)); const char* s = nullptr; cuFuncGetName(&s, e.k.func); e.name = s ? s : "?";
            size_t cut = e.name.find("_cu_"); (void)cut;
            for (const char* key : {"features_h16", "onepass32_hI", "onepass32_iI", "window_pair16I", "window_front16I", "window_back16I", "dw16I", "warp_features", "onepass32_e4I", "first32_e4I", "last32_e4I", "duo32_e4I", "narrow16_e4I", "last16_e4I", "enc16_e4I", "narrow16_hI", "dw_bI", "level_e4I", "window_pair_e4I", "global_dense_e4I", "global_attention_fmI", "global_pool_fm", "dw_gI", "compose4", "features", "window_duo16aI", "window_duo16bI", "window_pair_i8I", "dw_i8I", "enc16_hI", "warp_hEPK", "global_dense_hI", "global_attention_hI"}) { size_t p = e.name.find(key); if (p != std::string::npos) { e.name = e.name.substr(p); break; } }
            size_t ev_ = e.name.find("EvP"); if (ev_ != std::string::npos) e.name.resize(ev_); if (e.name.size() > 44) e.name.resize(44);
            nodes.push_back(e);
        }
        if (nodes.size() != raw.size()) { std::printf("not a chain\n"); std::exit(1); }
    }
    CUgraphNode add(CUgraph g, CUgraphNode last, int i) { CUgraphNode n{}; OK(cuGraphAddKernelNode(&n, g, last ? &last : nullptr, last ? 1 : 0, &nodes[i].k)); return n; }
    CUgraphExec make(const Seq& s, int copies = 1) {
        CUgraph g{}; OK(cuGraphCreate(&g, 0)); CUgraphNode last{};
        for (int c = 0; c < copies; ++c) for (int i : s) last = add(g, last, i);
        CUgraphExec x{}; OK(cuGraphInstantiate(&x, g, 0)); OK(cuGraphDestroy(g)); return x;
    }
    void launch(int i) { auto& k = nodes[i].k; OK(cuLaunchKernel(k.func, k.gridDimX, k.gridDimY, k.gridDimZ, k.blockDimX, k.blockDimY, k.blockDimZ, k.sharedMemBytes, stream, k.kernelParams, k.extra)); }
    void go(CUgraphExec x) { OK(cuGraphLaunch(x, stream)); }
    Seq range(int a, int b) { Seq s; for (int i = a; i < b; ++i) s.push_back(i); return s; }
    Seq all() { return range(0, int(nodes.size())); }
};
struct Variant { std::string name; std::function<void()> run; std::vector<float> gpu, host; };
// Rotation over the variants; `plug` (may be null) runs before the first event so that the host is ahead of the card.
inline void rotate(Bench& b, std::vector<Variant>& v, int rounds, std::function<void()> plug = nullptr, int gap_ms = 0) {
    for (int r = 0; r < rounds + 1; ++r) for (auto& x : v) {
        if (gap_ms) Sleep(gap_ms);
        if (plug) plug();
        OK(cuEventRecord(b.ev[0], b.stream)); double t = now_ms(); x.run(); double h = now_ms() - t; OK(cuEventRecord(b.ev[1], b.stream)); OK(cuEventSynchronize(b.ev[1]));
        float ms = 0; OK(cuEventElapsedTime(&ms, b.ev[0], b.ev[1])); if (r) { x.gpu.push_back(ms); x.host.push_back(float(h)); }
    }
}
inline void show(std::vector<Variant>& v) { const float base = median(v[0].gpu); std::vector<float> ref = v[0].gpu; for (auto& x : v) { std::vector<float> d; for (size_t i = 0; i < std::min(ref.size(), x.gpu.size()); ++i) d.push_back(x.gpu[i] - ref[i]); std::printf("  %-58s %7.3f ms (q %.3f %.3f, min %.3f, %+.3f) host %.3f\n", x.name.c_str(), median(x.gpu), quant(x.gpu, .25f), quant(x.gpu, .75f), quant(x.gpu, 0), base ? median(d) : 0.f, median(x.host)); x.gpu.clear(); x.host.clear(); } std::fflush(stdout); }
