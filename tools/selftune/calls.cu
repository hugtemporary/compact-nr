// Which CUDA calls of one thread hold up another thread's launches (track selftune, round 5): calls <seconds per kind>
// The frame's thread launches about 6 ms of work on its stream every 8.3 ms; the other thread repeats one kind of call.
#include <cuda_runtime.h>
#include <windows.h>
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <thread>
#include <vector>
static double now() { static LARGE_INTEGER f = [] { LARGE_INTEGER x; QueryPerformanceFrequency(&x); return x; }(); LARGE_INTEGER t; QueryPerformanceCounter(&t); return 1e3 * t.QuadPart / f.QuadPart; }
static void ck(cudaError_t e, const char* w) { if (e) { printf("%s: %s\n", w, cudaGetErrorString(e)); exit(1); } }
__global__ void work(float* p, int n) { float x = p[blockIdx.x]; for (int i = 0; i < n; ++i) x = x * 1.0001f + 0.5f; p[blockIdx.x * 256 + threadIdx.x] = x; }
int main(int argc, char** argv) {
    const double secs = argc > 1 ? atof(argv[1]) : 2; cudaSetDevice(0);
    cudaStream_t s, o; cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking); cudaStreamCreateWithFlags(&o, cudaStreamNonBlocking);
    float* p; ck(cudaMalloc(&p, 4096 * 256 * 4), "m"); cudaMemset(p, 0, 4096 * 256 * 4);
    int n = 20000; for (int k = 0; k < 8; ++k) { cudaStreamSynchronize(s); double t = now(); work<<<4096, 256, 0, s>>>(p, n); cudaStreamSynchronize(s); t = now() - t; n = int(n * std::min(8.0, 6.0 / t)); }
    float* q; ck(cudaMalloc(&q, 4096 * 256 * 4), "m"); std::vector<char> host(32 << 20);
    const char* names[] = {"nothing", "malloc 1 MB, freed later", "malloc 128 MB, freed later", "free 1 MB", "free 128 MB", "free 128 MB, frame's stream idle", "upload 1 MB + device sync", "upload 32 MB", "upload 32 MB, 1 MB pieces", "graph of 150 nodes: instantiate", "graph exec destroyed", "stream create + destroy", "own stream synchronize, 3 ms"};
    for (int kind = 0; kind < 13; ++kind) {
        std::atomic<bool> stop{false}; std::vector<double> own, call;
        std::thread other([&] {
            cudaSetDevice(0); std::vector<void*> keep;
            auto timed = [&](auto f) { double t = now(); f(); own.push_back(now() - t); };
            while (!stop) {
                void* a = nullptr; char* d; 
                switch (kind) {
                case 1: case 2: timed([&] { ck(cudaMalloc(&a, kind == 1 ? 1 << 20 : 128 << 20), "malloc"); }); keep.push_back(a); if (keep.size() == 8) { for (void* x : keep) { while (cudaStreamQuery(s) != cudaSuccess) Sleep(0); cudaFree(x); } keep.clear(); } break;
                case 3: case 4: case 5: ck(cudaMalloc(&a, kind == 3 ? 1 << 20 : 128 << 20), "malloc"); Sleep(20); if (kind == 5) while (cudaStreamQuery(s) != cudaSuccess) Sleep(0); timed([&] { cudaFree(a); }); break;
                case 6: timed([&] { cudaMemcpy(q, host.data(), 1 << 20, cudaMemcpyHostToDevice); cudaDeviceSynchronize(); }); break;
                case 7: case 8: cudaMalloc((void**)&d, 32 << 20); Sleep(20); timed([&] { if (kind == 7) cudaMemcpy(d, host.data(), 32 << 20, cudaMemcpyHostToDevice); else for (int i = 0; i < 32; ++i) cudaMemcpy(d + (i << 20), host.data() + (i << 20), 1 << 20, cudaMemcpyHostToDevice); }); Sleep(10); cudaFree(d); break;
                case 9: case 10: { cudaGraph_t g; cudaGraphExec_t e; cudaStreamBeginCapture(o, cudaStreamCaptureModeThreadLocal); for (int i = 0; i < 150; ++i) work<<<16, 256, 0, o>>>(q, 10); cudaStreamEndCapture(o, &g);
                    if (kind == 9) timed([&] { cudaGraphInstantiate(&e, g, nullptr, nullptr, 0); }); else cudaGraphInstantiate(&e, g, nullptr, nullptr, 0);
                    cudaGraphLaunch(e, o); cudaStreamSynchronize(o); Sleep(20); if (kind == 10) timed([&] { cudaGraphExecDestroy(e); }); else cudaGraphExecDestroy(e); cudaGraphDestroy(g); break; }
                case 11: timed([&] { cudaStream_t x; cudaStreamCreateWithFlags(&x, cudaStreamNonBlocking); cudaStreamDestroy(x); }); break;
                case 12: work<<<4096, 256, 0, o>>>(q, n / 2); timed([&] { cudaStreamSynchronize(o); }); break;
                }
                Sleep(15);
            }
            for (void* x : keep) cudaFree(x);
        });
        const double begin = now(); double next = begin;
        while (now() - begin < secs * 1000) { while (now() < next) if (next - now() > 1.5) Sleep(1); next = std::max(next + 8.33, now()); double t = now(); work<<<4096, 256, 0, s>>>(p, n); call.push_back(now() - t); }
        stop = true; other.join(); cudaStreamSynchronize(s);
        std::sort(call.begin(), call.end()); std::sort(own.begin(), own.end()); int over = 0; for (double c : call) over += c > 1;
        printf("%-34s its own time: median %7.3f max %7.3f (n %zu) | launch: median %6.3f p99 %6.3f max %6.3f, over 1 ms: %d of %zu\n", names[kind], own.empty() ? 0 : own[own.size() / 2], own.empty() ? 0 : own.back(), own.size(), call[call.size() / 2], call[call.size() * 99 / 100], call.back(), over, call.size());
    }
}
