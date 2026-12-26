// What a second engine made beside a running one costs the thread that enqueues frames (track selftune, round 5).
//   stall <engine.dll> <weights> [width height fps cycles]
// One thread enqueues a frame every 1/fps s; another makes and releases engines with nr_create_ex, with pauses. Printed per
// state of the second thread (idle, creating, releasing): how long nr_enqueue took on the frame's thread, and the frame's
// time on the card (events around it on the engine's stream). Run it under the card's lock.
#include <cuda_runtime.h>
#include <windows.h>
#include <timeapi.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <thread>
#include <vector>
#include "../../native/nr.h"
static double now() { static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }(); LARGE_INTEGER t; QueryPerformanceCounter(&t); return 1e3 * t.QuadPart / f.QuadPart; }
static void ck(cudaError_t e, const char* w) { if (e) { printf("%s: %s\n", w, cudaGetErrorString(e)); exit(1); } }
struct Rec { double call; float gpu; int state; double at; };
static void show(const char* name, std::vector<double> v) {
    if (v.empty()) { printf("  %-22s none\n", name); return; }
    std::sort(v.begin(), v.end());
    auto p = [&](double q) { return v[std::min(v.size() - 1, size_t(q * v.size()))]; };
    printf("  %-22s n %5zu  median %7.3f  p90 %7.3f  p99 %7.3f  max %7.3f\n", name, v.size(), p(.5), p(.9), p(.99), v.back());
}
int main(int argc, char** argv) {
    const int w = argc > 3 ? atoi(argv[3]) : 1920, h = argc > 4 ? atoi(argv[4]) : 1080;
    const double fps = argc > 5 ? atof(argv[5]) : 60; const int cycles = argc > 6 ? atoi(argv[6]) : 6;
    HMODULE m = LoadLibraryA(argv[1]); if (!m) { printf("no dll\n"); return 1; }
    auto create = (int (*)(const wchar_t*, int, uint32_t, uint32_t, const NrCreate*, void**))GetProcAddress(m, "nr_create_ex");
    auto enqueue = (int (*)(void*, const NrFrame*))GetProcAddress(m, "nr_enqueue");
    auto stream_of = (void* (*)(void*))GetProcAddress(m, "nr_stream");
    auto destroy = (void (*)(void*))GetProcAddress(m, "nr_destroy");
    auto error = (const char* (*)())GetProcAddress(m, "nr_error");
    std::wstring weights; for (char* c = argv[2]; *c; ++c) weights += (wchar_t)*c;
    size_t f0, f1, f2, f3, total;
    ck(cudaSetDevice(0), "device"); cudaMemGetInfo(&f0, &total);
    NrCreate opt{sizeof(NrCreate), 0, ""}; void* a = nullptr;
    if (create(weights.c_str(), 0, w, h, &opt, &a)) { printf("create: %s\n", error()); return 1; }
    cudaMemGetInfo(&f1, &total);
    cudaStream_t s = (cudaStream_t)stream_of(a);
    uint8_t *in, *out; ck(cudaMalloc(&in, size_t(w) * h * 4), "in"); ck(cudaMalloc(&out, size_t(w) * h * 4), "out");
    std::vector<uint8_t> pic(size_t(w) * h * 4); for (size_t i = 0; i < pic.size(); ++i) pic[i] = uint8_t(i * 2654435761u >> 24); ck(cudaMemcpy(in, pic.data(), pic.size(), cudaMemcpyHostToDevice), "copy");
    float2* mv; ck(cudaMalloc(&mv, 8), "mv"); ck(cudaMemset(mv, 0, 8), "mv"); ck(cudaDeviceSynchronize(), "sync");
    std::atomic<int> state{0}; std::atomic<double> since{0}; std::atomic<bool> done{false};
    std::vector<double> made, gone;
    std::thread other([&] {
        cudaSetDevice(0); Sleep(4000);
        const char* plans[] = {"NR_FLOW=5\n", "NR_LEVEL=0\n", "NR_DUO=0\n"};
        for (int c = 0; c < cycles; ++c) {
            NrCreate o{sizeof(NrCreate), 0, plans[c % 3]}; void* b = nullptr;
            double t = now(); since = t; state = 1; if (create(weights.c_str(), 0, w, h, &o, &b)) printf("second: %s\n", error()); made.push_back(now() - t); state = 0;
            if (c == 0) cudaMemGetInfo(&f2, &total);
            Sleep(400); t = now(); since = t; state = 2; destroy(b); gone.push_back(now() - t); state = 0;
            if (c == 0) cudaMemGetInfo(&f3, &total);
            Sleep(300);
        }
        done = true;
    });
    const int R = 64; cudaEvent_t e0[R], e1[R]; for (int i = 0; i < R; ++i) { cudaEventCreate(&e0[i]); cudaEventCreate(&e1[i]); }
    std::vector<Rec> rec; timeBeginPeriod(1);
    double next = now();
    for (int n = 0; !done; ++n) {
        while (now() < next) { if (next - now() > 1.5) Sleep(1); }
        next = std::max(next + 1000 / fps, now());
        if (n >= R) { float ms = -1; if (cudaEventElapsedTime(&ms, e0[n % R], e1[n % R]) == cudaSuccess) rec[n - R].gpu = ms; }
        NrFrame f{}; f.size = sizeof f; f.flags = n ? NR_MOTION : NR_RESET; f.input_rgba8 = (uint64_t)in; f.output_rgba8 = (uint64_t)out; f.input_pitch = f.output_pitch = w * 4;
        f.motion_xy = (uint64_t)mv; f.motion_width = f.motion_height = 1; f.motion_pitch = 8; f.motion_scale_x = f.motion_scale_y = 1;
        const int st = state; const double t = now();
        cudaEventRecord(e0[n % R], s); if (enqueue(a, &f)) printf("frame: %s\n", error()); cudaEventRecord(e1[n % R], s);
        const double c = now() - t; rec.push_back({c, -1, st ? st : state.load(), t - since.load()});
    }
    other.join();
    const char* names[] = {"second engine: idle", "being made", "being released"};
    printf("%dx%d at %.0f/s, %d cycles. Memory: first engine %zu MiB (with the context), second %zu MiB, given back %zu MiB\n", w, h, fps, cycles, (f0 - f1) >> 20, (f1 - f2) >> 20, (f3 - f2) >> 20);
    show("make (ms)", made); show("release (ms)", gone);
    for (int k = 0; k < 3; ++k) { std::vector<double> c, g; for (auto& r : rec) if (r.state == k) { c.push_back(r.call); if (r.gpu >= 0) g.push_back(r.gpu); } printf(" %s\n", names[k]); show("call (ms)", c); show("on the card (ms)", g); }
    printf(" calls over 2 ms: state, ms after its begin, ms long:");
    for (auto& r : rec) if (r.call > 2) printf(" %s+%.0f:%.1f", r.state == 1 ? "make" : r.state == 2 ? "release" : "idle", r.at, r.call);
    printf("\n"); destroy(a); return 0;
}
