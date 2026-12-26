// The widest matrix product of the network (global expand: tokens x 1024 -> 4096, with SiLU) in FP16, INT8 and E4M3 with one
// kernel structure: what the operand format is worth in a kernel, weight and state traffic and epilogue included.
// Build: nvcc -std=c++17 -O3 -arch=sm_120 dense_int8.cu ;  -arch=sm_80 leaves E4M3 out.        Run: dense_int8 [tokens=540]
// PTX ISA 9.7.16.5.14 (mma): m16n8k16 f16 and m16n8k32 s8 need sm_80, m16n8k8 f16 sm_75, m16n8k32 e4m3 sm_89.
//
// Structure (global16.cuh, global_fm.cuh): a warp owns MT row tiles of 16 tokens by one block of 32 output columns; weights and
// activations lie in the order of the MMA fragments (512 contiguous bytes per 16-byte load of a warp), operands are read one k
// step ahead. The output is written as the A fragments of the next layer. In INT8 and E4M3 an accumulator pair of two
// column tiles packs into one A word: the K axis of the next layer is permuted, (8n + 2j, +1, 8n + 8 + 2j, +1) in lane j, which
// only changes how its weights are stored. INT8: s8 per-tensor activations, s8 per-column weights, s32 sums, and the epilogue
// is  round(silu(sum * scale[column]) * 1 / output scale).
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <vector>
#include <algorithm>
enum { F16_16, F16_8, S8, E4 };
__host__ __device__ constexpr int bytes_of(int F) { return F <= F16_8 ? 2 : 1; }
__host__ __device__ constexpr int step_of(int F) { return F <= F16_8 ? 16 : 32; }       // k of one 16-byte A fragment per lane
__host__ __device__ constexpr int acc_of(int F) { return F == S8 ? 4 : 2; }

template<int F> __device__ __forceinline__ void mma(unsigned* d, const uint4& a, unsigned b0, unsigned b1) {
    if constexpr (F == F16_16) asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};" : "+r"(d[0]), "+r"(d[1]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
    else if constexpr (F == F16_8) {
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3},{%4},{%0,%1};" : "+r"(d[0]), "+r"(d[1]) : "r"(a.x), "r"(a.y), "r"(b0));
        asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3},{%4},{%0,%1};" : "+r"(d[0]), "+r"(d[1]) : "r"(a.z), "r"(a.w), "r"(b1)); }
    else if constexpr (F == S8) asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};" : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#ifndef NO_E4
    else asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};" : "+r"(d[0]), "+r"(d[1]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
#endif
}
__device__ __forceinline__ __half2 h2(unsigned w) { return *reinterpret_cast<__half2*>(&w); }
__device__ __forceinline__ unsigned bits(__half2 h) { return *reinterpret_cast<unsigned*>(&h); }
__device__ __forceinline__ __half2 silu2(__half2 h) {
    __half2 t = __hmin2(__hmax2(h, __float2half2_rn(-4)), __float2half2_rn(4));
    return __hmul2(h, __hfma2(t, __hsub2(__float2half2_rn(0.447265625f), __hmul2(__float2half2_rn(0.055908203125f), __habs2(t))), __float2half2_rn(0.89453125f)));
}
__device__ __forceinline__ float silu1(float h) { float t = fminf(fmaxf(h, -4.f), 4.f); return h * (0.89453125f + t * (0.447265625f - 0.055908203125f * fabsf(t))); }
__device__ __forceinline__ int byte_of(int d, float s, float inv) {
    int r; asm("cvt.rni.s32.f32 %0, %1;" : "=r"(r) : "f"(silu1(d * s) * inv));       // R3 is about the sums: these are the epilogue
    return max(-127, min(127, r)) & 255;
}

// a: [k step][row tile][lane] uint4;  w: [column block][k step][lane] 2 x uint4;  out: [output k step][row tile][lane] uint4
template<int F, int MT> __global__ __launch_bounds__(128) void expand(const uint4* a, const uint4* w, uint4* out, const float* scale, float inv, int tiles, int K) {
    int warp = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x % 32, groups = (tiles + MT - 1) / MT;
    int block = warp / groups, first = warp % groups * MT;      // the row groups of one weight block run side by side
    if (block >= 128) return;
    int steps = K / step_of(F);
    const uint4* wp = w + (size_t)block * steps * 64 + 2 * lane;
    unsigned d[MT][4][acc_of(F)];
    #pragma unroll
    for (int m = 0; m < MT; m++) for (int n = 0; n < 4; n++) for (int i = 0; i < acc_of(F); i++) d[m][n][i] = 0;
    uint4 x[MT], b0 = wp[0], b1 = wp[1];
    #pragma unroll
    for (int m = 0; m < MT; m++) x[m] = first + m < tiles ? a[(first + m) * 32 + lane] : make_uint4(0, 0, 0, 0);
    for (int s = 0; s < steps; s++) {
        uint4 y[MT], c0 = b0, c1 = b1;
        #pragma unroll
        for (int m = 0; m < MT; m++) y[m] = x[m];
        if (s + 1 < steps) {
            c0 = wp[(s + 1) * 64]; c1 = wp[(s + 1) * 64 + 1];
            #pragma unroll
            for (int m = 0; m < MT; m++) if (first + m < tiles) y[m] = a[((s + 1) * tiles + first + m) * 32 + lane];
        }
        #pragma unroll
        for (int m = 0; m < MT; m++) { mma<F>(d[m][0], x[m], b0.x, b0.y); mma<F>(d[m][1], x[m], b0.z, b0.w); mma<F>(d[m][2], x[m], b1.x, b1.y); mma<F>(d[m][3], x[m], b1.z, b1.w); }
        b0 = c0; b1 = c1;
        #pragma unroll
        for (int m = 0; m < MT; m++) x[m] = y[m];
    }
    [[maybe_unused]] int j = lane % 4;
    #pragma unroll
    for (int m = 0; m < MT; m++) {
        if (first + m >= tiles) break;
        if constexpr (F <= F16_8) {
            #pragma unroll
            for (int e = 0; e < 2; e++)
                out[((2 * block + e) * tiles + first + m) * 32 + lane] = make_uint4(bits(silu2(h2(d[m][2 * e][0]))), bits(silu2(h2(d[m][2 * e][1]))),
                    bits(silu2(h2(d[m][2 * e + 1][0]))), bits(silu2(h2(d[m][2 * e + 1][1]))));
        } else {
            unsigned v[4];
            #pragma unroll
            for (int e = 0; e < 2; e++) {                         // words (row g, row g + 8) of column tiles 2e, 2e + 1
                if constexpr (F == S8) {
                    const float* sc = scale + 32 * block + 16 * e + 2 * j;
                    float s0 = sc[0], s1 = sc[1], s2 = sc[8], s3 = sc[9];
                    #pragma unroll
                    for (int r = 0; r < 2; r++)
                        v[2 * e + r] = byte_of(d[m][2 * e][2 * r], s0, inv) | byte_of(d[m][2 * e][2 * r + 1], s1, inv) << 8
                                     | byte_of(d[m][2 * e + 1][2 * r], s2, inv) << 16 | byte_of(d[m][2 * e + 1][2 * r + 1], s3, inv) << 24;
                }
#ifndef NO_E4
                else {
                    #pragma unroll
                    for (int r = 0; r < 2; r++) {
                        unsigned short p, q;
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(p) : "r"(bits(silu2(h2(d[m][2 * e][r])))));
                        asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(q) : "r"(bits(silu2(h2(d[m][2 * e + 1][r])))));
                        v[2 * e + r] = p | (unsigned)q << 16;
                    }
                }
#endif
            }
            out[(block * tiles + first + m) * 32 + lane] = make_uint4(v[0], v[1], v[2], v[3]);
        }
    }
}

#define CK(x) do { cudaError_t e = (x); if (e) { printf("cuda error %d %s, line %d\n", (int)e, cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
static int tokens = 540, tiles, K = 1024, N = 4096;
static std::vector<float> X, W;                                    // [tokens][K], [N][K]
static unsigned rnd() { static unsigned r = 1; r = r * 1664525u + 1013904223u; return r >> 8; }
static unsigned char e4(float v) { float a = std::min(fabsf(v), 448.f); int s = v < 0 ? 128 : 0; if (a < 0.015625f) return s | (int)lrintf(a * 512);
    int e; frexpf(a, &e); int m = (int)lrintf(ldexpf(a, 4 - e)); if (m == 16) { m = 8; e++; } return s | (e + 6) << 3 | (m - 8); }
static float e4f(unsigned char c) { int e = c >> 3 & 15, m = c & 7; float v = e ? ldexpf(8 + m, e - 10) : m / 512.f; return c & 128 ? -v : v; }
template<int F> void put(void* p, size_t at, float v, float inv) {
    if (F <= F16_8) ((__half*)p)[at] = __float2half(v); else if (F == S8) ((signed char*)p)[at] = (signed char)std::max(-127.f, std::min(127.f, rintf(v * inv)));
    else ((unsigned char*)p)[at] = e4(v);
}

struct Case { const char* name; void (*go)(Case&); uint4 *a, *w, *out; float *scale, inv; std::vector<double> ms; double error; int grid; };
template<int F, int MT> void go(Case& c) { expand<F, MT><<<c.grid, 128>>>(c.a, c.w, c.out, c.scale, c.inv, tiles, K); }
static float ax; static std::vector<float> peak;

template<int F, int MT> Case make(const char* name) {
    Case c; c.name = name; c.go = go<F, MT>; c.grid = ((tiles + MT - 1) / MT * (N / 32) + 3) / 4;
    int kk = step_of(F), sub = kk / 8, half = kk / 2, z = bytes_of(F), per = 16 / z;      // sub: values per word; half: k of the second word pair
    std::vector<unsigned char> a((size_t)tiles * 16 * K * z, 0), w((size_t)N * K * z);
    float act = ax / 127, out_scale = ax / 127;                                           // INT8 scales: input peak, output peak (same range here)
    for (int s = 0; s < K / kk; s++) for (int m = 0; m < tiles; m++) for (int l = 0; l < 32; l++) for (int q = 0; q < 4; q++) for (int i = 0; i < sub; i++) {
        int row = 16 * m + l / 4 + 8 * (q & 1), k = kk * s + half * (q >> 1) + (l % 4) * (half / 4) + i;
        if (F <= F16_8) k = kk * s + 8 * (q >> 1) + 2 * (l % 4) + i;
        if (row < tokens) put<F>(a.data(), ((size_t)(s * tiles + m) * 32 + l) * per + q * sub + i, X[(size_t)row * K + k], 1 / act);
    }
    std::vector<float> scale(N);
    for (int n = 0; n < N; n++) scale[n] = act * peak[n] / 127;
    for (int b = 0; b < N / 32; b++) for (int s = 0; s < K / kk; s++) for (int l = 0; l < 32; l++) for (int t = 0; t < 4; t++) for (int e = 0; e < 2; e++) for (int i = 0; i < sub; i++) {
        int n = 32 * b + 8 * t + l / 4, k = kk * s + half * e + (l % 4) * (half / 4) + i;
        put<F>(w.data(), (((size_t)b * (K / kk) + s) * 64 + 2 * l) * per + (2 * t + e) * sub + i, W[(size_t)n * K + k], 127 / peak[n]);
    }
    CK(cudaMalloc(&c.a, a.size())); CK(cudaMalloc(&c.w, w.size())); CK(cudaMalloc(&c.out, (size_t)tiles * 16 * N * z)); CK(cudaMalloc(&c.scale, N * 4));
    CK(cudaMemcpy(c.a, a.data(), a.size(), cudaMemcpyHostToDevice)); CK(cudaMemcpy(c.w, w.data(), w.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(c.scale, scale.data(), N * 4, cudaMemcpyHostToDevice)); c.inv = 1 / out_scale;
    c.go(c); CK(cudaDeviceSynchronize());                                                 // check against the exact product, tokens 0, 9 and 531
    std::vector<unsigned char> o((size_t)tiles * 16 * N * z); CK(cudaMemcpy(o.data(), c.out, o.size(), cudaMemcpyDeviceToHost));
    double err = 0, ref = 0;
    for (int row : { 0, 9, tokens - 9 }) for (int n = 0; n < N; n++) {
        double y = 0; for (int k = 0; k < K; k++) y += (double)X[(size_t)row * K + k] * W[(size_t)n * K + k];
        double t = std::max(-4., std::min(4., y)); y *= 0.89453125 + t * (0.447265625 - 0.055908203125 * fabs(t));
        int m = row / 16, g = row % 8, r = row / 8 % 2, in = n % 32; float v;
        if (F <= F16_8) v = __half2float(((__half*)o.data())[((size_t)(n / 16 * tiles + m) * 32 + 4 * g + in % 8 / 2) * 8 + (2 * (in / 8 % 2) + r) * 2 + in % 2]);
        else { size_t at = ((size_t)(n / 32 * tiles + m) * 32 + 4 * g + in % 8 / 2) * 16 + (2 * (in / 16) + r) * 4 + 2 * (in / 8 % 2) + in % 2;
            v = F == S8 ? ((signed char*)o.data())[at] * out_scale : e4f(o[at]); }
        err += (v - y) * (v - y); ref += y * y;
    }
    c.error = sqrt(err / ref);
    return c;
}

int main(int argc, char** argv) {
    if (argc > 1) tokens = atoi(argv[1]);
    tiles = (tokens + 15) / 16; X.resize((size_t)tokens * K); W.resize((size_t)N * K); peak.assign(N, 0);
    auto normal = [] { float s = 0; for (int i = 0; i < 6; i++) s += rnd() / 16777216.f - 0.5f; return s * 1.414f; };
    for (auto& v : X) { v = normal(); ax = std::max(ax, fabsf(v)); }
    for (int n = 0; n < N; n++) for (int k = 0; k < K; k++) { float& v = W[(size_t)n * K + k]; v = normal() / 32; peak[n] = std::max(peak[n], fabsf(v)); }
    std::vector<Case> c;
    c.push_back(make<F16_16, 5>("f16 m16n8k16 MT5")); c.push_back(make<F16_16, 3>("f16 m16n8k16 MT3")); c.push_back(make<F16_8, 5>("f16 m16n8k8  MT5"));
    c.push_back(make<S8, 5>("s8  m16n8k32 MT5")); c.push_back(make<S8, 4>("s8  m16n8k32 MT4")); c.push_back(make<S8, 3>("s8  m16n8k32 MT3"));
#ifndef NO_E4
    c.push_back(make<E4, 5>("e4m3 m16n8k32 MT5")); c.push_back(make<E4, 3>("e4m3 m16n8k32 MT3"));
#endif
    cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
    for (int r = 0; r < 210; r++) for (auto& x : c) {               // interleaved; eight in a row, one event pair
        CK(cudaEventRecord(e0)); for (int i = 0; i < 8; i++) x.go(x); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
        float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); if (r >= 10) x.ms.push_back(ms / 8);
    }
    printf("%d tokens x %d -> %d, %.2f GMAC; error: relative RMS against the exact product with SiLU\n", tokens, K, N, tokens / 1e9 * K * N);
    for (auto& x : c) { std::sort(x.ms.begin(), x.ms.end()); printf("  %-18s min %.4f median %.4f ms   error %.2e\n", x.name, x.ms[0], x.ms[x.ms.size() / 2], x.error); }
}
