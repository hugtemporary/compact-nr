// What "recompute only when the input has drifted" costs when the card decides by itself (a conditional graph node, no copy to
// the CPU), against the CPU deciding (wait, read 4 bytes, launch one of two graphs). A stand-in frame: 60 kernels in a chain, 40 of
// them the part that may be skipped. State: 540 x 1024 halves, the bottleneck's input at 1080p.
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <chrono>
#include <cstdio>
#include <vector>
#include <algorithm>
#include <functional>
#define OK(x) do { cudaError_t e = (x); if (e) { printf("%s: %s\n", #x, cudaGetErrorString(e)); exit(1); } } while (0)
constexpr int N = 540 * 1024;
__global__ void work(const __half* a, __half* b, int spin) {       // about 20 us
    int i = blockIdx.x * blockDim.x + threadIdx.x; if (i >= N) return;
    float x = __half2float(a[i]); for (int k = 0; k < spin; ++k) x = x * 0.999f + 0.001f; b[i] = __float2half(x);
}
__global__ void drift(const __half* now, const __half* old, float2* sums) {   // two sums over the state, one atomic a block
    __shared__ float2 part[256]; int t = threadIdx.x; float d = 0, s = 0;
    for (int i = blockIdx.x * 256 + t; i < N; i += gridDim.x * 256) { float a = __half2float(now[i]), e = a - __half2float(old[i]); d += e * e; s += a * a; }
    for (int w = 1; w < 32; w *= 2) { d += __shfl_xor_sync(~0u, d, w); s += __shfl_xor_sync(~0u, s, w); }
    if (t % 32 == 0) { atomicAdd(&sums->x, d); atomicAdd(&sums->y, s); }
}
__global__ void decide(float2* sums, float limit, cudaGraphConditionalHandle h, unsigned* out, int use) {
    unsigned go = sums->x > limit * limit * sums->y; *out = go; *sums = make_float2(0, 0); if (use) cudaGraphSetConditional(h, go);
}
int main() {
    cudaStream_t s; OK(cudaStreamCreate(&s)); __half *a, *b, *o; float2* sums; unsigned *flag, *host;
    OK(cudaMalloc(&a, N * 2)); OK(cudaMalloc(&b, N * 2)); OK(cudaMalloc(&o, N * 2)); OK(cudaMalloc(&sums, 8)); OK(cudaMalloc(&flag, 4)); OK(cudaMallocHost(&host, 4));
    std::vector<__half> v(N); for (int i = 0; i < N; ++i) v[i] = __float2half(1 + (i % 7) * .1f);
    OK(cudaMemcpy(a, v.data(), N * 2, cudaMemcpyHostToDevice)); OK(cudaMemcpy(o, v.data(), N * 2, cudaMemcpyHostToDevice)); OK(cudaMemset(sums, 0, 8));
    const int spin = 600; auto grid = (N + 255) / 256;
    auto add = [&](cudaGraph_t g, cudaGraphNode_t* last, std::function<void()>) {}; (void)add;
    auto kernel = [&](cudaGraph_t g, cudaGraphNode_t* last, void* f, dim3 gr, dim3 bl, void** args) {
        cudaKernelNodeParams p{}; p.func = f; p.gridDim = gr; p.blockDim = bl; p.kernelParams = args; cudaGraphNode_t n;
        OK(cudaGraphAddKernelNode(&n, g, *last ? last : nullptr, *last ? 1 : 0, &p)); *last = n; };
    auto chain = [&](cudaGraph_t g, cudaGraphNode_t* last, int count) { for (int i = 0; i < count; ++i) { const __half* x = a; __half* y = b; int sp = spin; void* args[] = {&x, &y, &sp}; kernel(g, last, (void*)work, grid, 256, args); } };
    // kind 0: all 60; 1: the 20 only; 2: drift and decision on the card, IF node around the 40; 3: 20 + drift + decision, no IF (what the CPU way needs)
    auto make = [&](int kind, float limit) {
        cudaGraph_t g; OK(cudaGraphCreate(&g, 0)); cudaGraphNode_t last = nullptr; chain(g, &last, 10);
        if (kind >= 2) {
            cudaGraphConditionalHandle h = 0; if (kind == 2) OK(cudaGraphConditionalHandleCreate(&h, g, 0, cudaGraphCondAssignDefault));
            const __half *x = a, *y = o; void* d[] = {&x, &y, &sums}; kernel(g, &last, (void*)drift, 64, 256, d);
            int use = kind == 2; void* e[] = {&sums, &limit, &h, &flag, &use}; kernel(g, &last, (void*)decide, 1, 1, e);
            if (kind == 2) {
                cudaGraphNodeParams c{}; c.type = cudaGraphNodeTypeConditional; c.conditional.handle = h; c.conditional.type = cudaGraphCondTypeIf; c.conditional.size = 1;
                cudaGraphNode_t n; OK(cudaGraphAddNode(&n, g, &last, nullptr, 1, &c)); cudaGraphNode_t in = nullptr; chain(c.conditional.phGraph_out[0], &in, 40); last = n;
            }
        }
        if (kind == 0) chain(g, &last, 40);
        chain(g, &last, 10); cudaGraphExec_t x; OK(cudaGraphInstantiate(&x, g, nullptr, nullptr, 0)); return x; };
    cudaGraphExec_t all = make(0, 0), few = make(1, 0), skip = make(2, 0.4f), take = make(2, -1.f * 0), test = make(3, 0.4f);
    // "take": limit 0 and a changed old state would be needed; make them differ
    OK(cudaMemset(o, 0, 2 * 1024)); (void)take;
    cudaGraph_t gf; OK(cudaGraphCreate(&gf, 0)); { cudaGraphNode_t l = nullptr; chain(gf, &l, 10); } cudaGraphExec_t tail; OK(cudaGraphInstantiate(&tail, gf, nullptr, nullptr, 0));
    auto frame = [&](int k) {
        switch (k) { case 0: OK(cudaGraphLaunch(all, s)); break; case 1: OK(cudaGraphLaunch(few, s)); break; case 2: OK(cudaGraphLaunch(skip, s)); break; case 3: OK(cudaGraphLaunch(take, s)); break;
        case 4: OK(cudaGraphLaunch(test, s)); break;                                   // drift computed, nobody waits: read for the next frame
        case 5: OK(cudaGraphLaunch(test, s)); OK(cudaMemcpyAsync(host, flag, 4, cudaMemcpyDeviceToHost, s)); OK(cudaStreamSynchronize(s)); if (*host == 77) OK(cudaGraphLaunch(tail, s)); break; } };
    const char* name[] = {"all 60 kernels", "20 kernels, nothing asked", "card decides: skipped", "card decides: computed", "20 + drift, not waited for", "20 + drift, copied to the CPU, CPU waits"};
    std::vector<std::vector<double>> t(6);
    for (int r = 0; r < 60; ++r) for (int k = 0; k < 6; ++k) {
        OK(cudaStreamSynchronize(s)); auto t0 = std::chrono::steady_clock::now(); for (int i = 0; i < 8; ++i) frame(k); OK(cudaStreamSynchronize(s));
        if (r > 5) t[k].push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 8); }
    unsigned f; OK(cudaMemcpy(&f, flag, 4, cudaMemcpyDeviceToHost));
    for (int k = 0; k < 6; ++k) { std::sort(t[k].begin(), t[k].end()); printf("%-44s median %8.1f us  (p10 %.1f, p90 %.1f)\n", name[k], t[k][t[k].size() / 2], t[k][t[k].size() / 10], t[k][t[k].size() * 9 / 10]); }
}
