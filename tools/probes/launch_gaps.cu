// What programmatic dependent launch (PDL) can take out of a chain of kernels in a captured graph, and the L2 access policy limits.
// Build: nvcc -std=c++17 -O3 -arch=sm_120 launch_gaps.cu      (PDL overlaps kernels from compute capability 9.0: CUDA Programming Guide
// 4.5; in a graph through stream capture, 4.5.3; L2 windows: 4.15.7, cudaDeviceProp::persistingL2CacheMaxSize, accessPolicyMaxWindowSize)
//
// A chain of LINKS kernels, each block reads 4 KB that another block of the kernel before wrote, reads 8 KB of its own constants ("weights"),
// works, and writes 4 KB. Blocks have 4 warps; `work` sets their length and every eighth block is `skew` times longer (the drain at the end).
//   plain    captured chain, full dependency
//   pdl      the kernel triggers at its start, the next one begins with cudaGridDependencySynchronize()
//   pdl+pre  the same, with the constants read before the synchronize
//   none     PDL without the synchronize: wrong data by construction, the lower bound (nothing waits)
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
enum { PLAIN, PDL, PDL_PRE, NONE, MODES };
template<int MODE> __global__ __launch_bounds__(128) void link_(const unsigned* in, const unsigned* w, unsigned* out, int blocks, int work, int skew) {
    int b = blockIdx.x, t = threadIdx.x;
    if (MODE != PLAIN) cudaTriggerProgrammaticLaunchCompletion();
    unsigned k[16];
    if (MODE == PDL) cudaGridDependencySynchronize();
    #pragma unroll
    for (int i = 0; i < 16; i++) k[i] = w[(size_t)b * 2048 + i * 128 + t];
    if (MODE == PDL_PRE) {                                                   // the loads must have landed before the wait
        #pragma unroll
        for (int i = 0; i < 16; i++) asm volatile("" :: "r"(k[i]));
        cudaGridDependencySynchronize();
    }
    int from = (int)((b * 37u + 11) % blocks);
    unsigned x[8];
    #pragma unroll
    for (int i = 0; i < 8; i++) x[i] = in[(size_t)from * 1024 + i * 128 + t];
    int n = b % 8 ? work : work * skew;
    for (int r = 0; r < n; r++)
        #pragma unroll
        for (int i = 0; i < 8; i++) x[i] = x[i] * k[i] + k[i + 8] + (x[(i + 1) & 7] >> 7);
    #pragma unroll
    for (int i = 0; i < 8; i++) out[(size_t)b * 1024 + i * 128 + t] = x[i];
}
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("cuda error %d %s, line %d\n", (int)e_, cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
enum { LINKS = 40 };
template<int MODE> cudaGraphExec_t capture(cudaStream_t s, unsigned* a, unsigned* b, const unsigned* w, int blocks, int work, int skew) {
    CK(cudaStreamBeginCapture(s, cudaStreamCaptureModeGlobal));
    for (int l = 0; l < LINKS; l++) {
        cudaLaunchConfig_t c = {}; c.gridDim = dim3(blocks); c.blockDim = dim3(128); c.stream = s;
        cudaLaunchAttribute at; at.id = cudaLaunchAttributeProgrammaticStreamSerialization; at.val.programmaticStreamSerializationAllowed = 1;
        c.attrs = &at; c.numAttrs = MODE != PLAIN && l ? 1 : 0;
        CK(cudaLaunchKernelEx(&c, link_<MODE>, (const unsigned*)(l & 1 ? b : a), w, l & 1 ? a : b, blocks, work, skew));
    }
    cudaGraph_t g; CK(cudaStreamEndCapture(s, &g)); cudaGraphExec_t run; CK(cudaGraphInstantiate(&run, g, 0)); return run;
}
int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("%s: L2 %d KB, persistingL2CacheMaxSize %d, accessPolicyMaxWindowSize %d\n", p.name, (int)(p.l2CacheSize / 1024), (int)p.persistingL2CacheMaxSize, (int)p.accessPolicyMaxWindowSize);
    int v = -1; cudaError_t e1 = cudaDeviceGetAttribute(&v, cudaDevAttrMaxPersistingL2CacheSize, 0); printf("attributes: MaxPersistingL2CacheSize %d (%d)", v, (int)e1);
    e1 = cudaDeviceGetAttribute(&v, cudaDevAttrMaxAccessPolicyWindowSize, 0); printf(", MaxAccessPolicyWindowSize %d (%d)", v, (int)e1);
    size_t lim = 0; e1 = cudaDeviceGetLimit(&lim, cudaLimitPersistingL2CacheSize); printf(", limit %zu (%s)", lim, cudaGetErrorName(e1));
    e1 = cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, 4 << 20); printf(", set to 4 MB: %s\n", cudaGetErrorName(e1));
    cudaStream_t s; CK(cudaStreamCreate(&s)); cudaEvent_t e0, e2; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e2));
    const int most = 832; std::vector<unsigned> init((size_t)most * 2048); unsigned r = 1; for (auto& x : init) { r = r * 1664525u + 1013904223u; x = r | 1; }
    unsigned *a, *b, *w; CK(cudaMalloc(&a, most * 4096)); CK(cudaMalloc(&b, most * 4096)); CK(cudaMalloc(&w, (size_t)most * 8192));
    CK(cudaMemcpy(w, init.data(), init.size() * 4, cudaMemcpyHostToDevice));
    struct Shape { int blocks, work, skew; } shapes[] = { { 208, 60, 1 }, { 208, 400, 1 }, { 208, 400, 2 }, { 832, 400, 1 }, { 832, 400, 2 } };
    printf("chain of %d kernels in a graph, median ms of 60 interleaved (min); us per link saved against plain\n", (int)LINKS);
    for (auto q : shapes) {
        cudaGraphExec_t g[MODES] = { capture<PLAIN>(s, a, b, w, q.blocks, q.work, q.skew), capture<PDL>(s, a, b, w, q.blocks, q.work, q.skew),
                                     capture<PDL_PRE>(s, a, b, w, q.blocks, q.work, q.skew), capture<NONE>(s, a, b, w, q.blocks, q.work, q.skew) };
        std::vector<float> t[MODES]; std::vector<unsigned> ref, got((size_t)q.blocks * 1024); bool same[MODES];
        for (int i = 0; i < 63; i++) for (int m = 0; m < MODES; m++) {
            if (i < 3) CK(cudaMemcpy(a, init.data(), (size_t)q.blocks * 4096, cudaMemcpyHostToDevice));
            CK(cudaEventRecord(e0, s)); CK(cudaGraphLaunch(g[m], s)); CK(cudaEventRecord(e2, s)); CK(cudaEventSynchronize(e2));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e2)); if (i >= 3) t[m].push_back(ms);
            if (i < 3) { CK(cudaMemcpy(got.data(), a, got.size() * 4, cudaMemcpyDeviceToHost)); if (!i && !m) ref = got; same[m] = (i ? same[m] : true) && got == ref; }
        }
        const char* name[] = { "plain", "pdl", "pdl+pre", "none" }; float base = 0;
        printf("%4d blocks work %3d skew %d:", q.blocks, q.work, q.skew);
        for (int m = 0; m < MODES; m++) { std::sort(t[m].begin(), t[m].end()); float med = t[m][30]; if (!m) base = med;
            printf("  %s %.3f (%.3f) %+.2f us%s", name[m], med, t[m][0], (base - med) * 1000 / LINKS, same[m] ? "" : " DIFFERS"); }
        printf("\n"); for (auto x : g) CK(cudaGraphExecDestroy(x));
    }
}
