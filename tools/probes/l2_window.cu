// Do L2 access policy windows on the kernels that read the global blocks' weights keep the rest of the frame in the L2?
// Build: nvcc -std=c++17 -O3 -arch=sm_120 l2_window.cu     (CUDA Programming Guide 4.15; per launch: cudaLaunchAttributeAccessPolicyWindow,
// which stream capture turns into the kernel node's attribute cudaKernelNodeAttributeAccessPolicyWindow)
//
// The frame's pattern: a skip field is written (what encoder 1 to 4 leave: 16.6 MB in E4M3), then 32 kernels read 100 MB (FP8) or 200 MB
// (FP16) of weights once, each part by seven warps, and read and write a 0.55 or 1.1 MB state; then the skip is read back. Policies:
//   none | weights streaming | skip persisting (written and read with the window) | both
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <vector>
#include <algorithm>
#define CK(x) do { cudaError_t e_ = (x); if (e_) { printf("cuda error %d %s, line %d\n", (int)e_, cudaGetErrorString(e_), __LINE__); exit(1); } } while (0)
__global__ void fill(uint4* p, size_t n, unsigned v) { size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; for (; i < n; i += (size_t)gridDim.x * blockDim.x) p[i] = make_uint4(v, i, v, i); }
__global__ void sum(const uint4* p, size_t n, unsigned* out) {
    unsigned s = 0; for (size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) { uint4 v = p[i]; s += v.x ^ v.y ^ v.z ^ v.w; }
    out[threadIdx.x] = s;
}
// one global linear: `parts` weight parts, each read by seven warps side by side with a state of `st` 16-byte cells
__global__ void layer(const uint4* w, size_t cells, uint4* state, size_t st, int parts) {
    int warp = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, part = warp / 7; if (part >= parts) return;
    size_t per = cells / parts, at = part * per; uint4 a = make_uint4(0, 0, 0, 0);
    for (size_t i = lane; i < per; i += 32) { uint4 v = w[at + i], s = state[(warp * 97 + i) % st]; a.x = a.x * v.x + s.x; a.y = a.y * v.y + s.y; a.z = a.z * v.z + s.z; a.w = a.w * v.w + s.w; }
    state[(size_t)(warp * 32 + lane) % st] = a;
}
template<class... P, class... Q> void launch(cudaStream_t s, int grid, cudaAccessPolicyWindow* win, void (*k)(P...), Q... q) {
    cudaLaunchConfig_t c = {}; c.gridDim = dim3(grid); c.blockDim = dim3(128); c.stream = s;
    cudaLaunchAttribute at; at.id = cudaLaunchAttributeAccessPolicyWindow; if (win) at.val.accessPolicyWindow = *win; c.attrs = &at; c.numAttrs = win ? 1 : 0;
    CK(cudaLaunchKernelEx(&c, k, P(q)...));
}
static cudaAccessPolicyWindow window(void* p, size_t n, cudaAccessProperty hit) { cudaAccessPolicyWindow w = {}; w.base_ptr = p; w.num_bytes = n; w.hitRatio = 1.f; w.hitProp = hit; w.missProp = cudaAccessPropertyNormal; return w; }
int main() {
    cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, 0));
    printf("%s: L2 %d MB, persisting at most %d MB, window at most %d MB\n", p.name, (int)(p.l2CacheSize >> 20), (int)(p.persistingL2CacheMaxSize >> 20), (int)(p.accessPolicyMaxWindowSize >> 20));
    CK(cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize, p.persistingL2CacheMaxSize));
    cudaStream_t s; CK(cudaStreamCreate(&s)); cudaEvent_t e[4]; for (auto& x : e) CK(cudaEventCreate(&x));
    const size_t WMAX = (size_t)200 << 20; uint4 *w, *skip, *state; unsigned* out;
    CK(cudaMalloc(&w, WMAX)); CK(cudaMalloc(&skip, 40 << 20)); CK(cudaMalloc(&state, 4 << 20)); CK(cudaMalloc(&out, 4096));
    fill<<<4096, 128>>>(w, WMAX / 16, 3); fill<<<512, 128>>>(state, (4 << 20) / 16, 5); CK(cudaDeviceSynchronize());
    struct Row { const char* name; size_t weights, skip, state; } rows[] = { { "V1", (size_t)100 << 20, 17409024, 552960 }, { "V2", (size_t)200 << 20, 34818048, 1105920 }, { "small skip", (size_t)100 << 20, 8 << 20, 552960 } };
    for (auto r : rows) {
        std::vector<float> t[4][2];
        for (int i = 0; i < 44; i++) for (int m = 0; m < 4; m++) {
            CK(cudaCtxResetPersistingL2Cache());
            cudaAccessPolicyWindow ws, sk = window(skip, r.skip, cudaAccessPropertyPersisting); bool stream = m & 1, keep = m & 2;
            CK(cudaEventRecord(e[0], s));
            launch(s, 1024, keep ? &sk : nullptr, fill, skip, r.skip / 16, 7u);
            CK(cudaEventRecord(e[1], s));
            size_t each = r.weights / 32; int parts = 128;
            for (int l = 0; l < 32; l++) { ws = window((char*)w + l * each, each, cudaAccessPropertyStreaming); launch(s, 224, stream ? &ws : nullptr, layer, w + l * each / 16, each / 16, state, r.state / 16, parts); }
            CK(cudaEventRecord(e[2], s));
            launch(s, 1024, keep ? &sk : nullptr, sum, skip, r.skip / 16, out);
            CK(cudaEventRecord(e[3], s)); CK(cudaEventSynchronize(e[3]));
            float a, b; CK(cudaEventElapsedTime(&a, e[1], e[2])); CK(cudaEventElapsedTime(&b, e[2], e[3])); if (i >= 4) { t[m][0].push_back(a); t[m][1].push_back(b); }
        }
        const char* name[4] = { "none", "weights streaming", "skip persisting", "both" };
        printf("%s: weights %d MB in 32 kernels, skip %.1f MB\n", r.name, (int)(r.weights >> 20), r.skip / 1048576.);
        for (int m = 0; m < 4; m++) { for (auto& x : t[m]) std::sort(x.begin(), x.end()); printf("  %-18s weights kernels %.4f ms   skip read back %.4f ms\n", name[m], t[m][0][20], t[m][1][20]); }
    }
}
