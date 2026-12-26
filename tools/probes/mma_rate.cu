// Rate of the mma.sync / mma.sp kinds with operands in registers: which instruction is worth a kernel.
// Build:  nvcc -std=c++17 -O3 -gencode arch=compute_120a,code=sm_120a mma_rate.cu   (sm_120a: the FP6, FP4 and block-scaled kinds need it; an
//         image for sm_120a runs on SM 12.0 only; nvcc needs -gencode arch=compute_120a,code=sm_120a, `-arch=sm_120a` alone
//         gives .target sm_120). -DBASE_ONLY=1 for sm_80, =2 for sm_89: only what those images have.
// PTX ISA 9.5: 9.7.16.5.14 (mma), 9.7.16.3 (block scaling), 9.7.16.6.3 (mma.sp).
//
// Every warp runs CHAINS independent accumulators over SETS operand pairs read from global memory (values the compiler
// cannot know), so neither the latency of one chain nor a constant operand sets the rate. The count is per SM clock
// (clock64 of the SM, first start to last end), which the power cap does not change; the wall time stands beside it.
// "ones" is the check: A = B = 1 everywhere, one pass, and every accumulator must read K x (steps), or half for 2:4 sparse.
#include <cuda_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <algorithm>
#include <string>

enum { CHAINS = 8, SETS = 2 };
struct Stamp { long long begin, end; int sm; };

#define D2 "{%0,%1}"
#define D4 "{%0,%1,%2,%3}"
#define KIND(NAME, ND, NA, NB, TEXT)                                                                    \
struct NAME { enum { D = ND, A = NA, B = NB };                                                          \
    static __device__ __forceinline__ void mma(unsigned* d, const unsigned* a, const unsigned* b, unsigned m) { TEXT; } };
#define A2 "r"(a[0]),"r"(a[1])
#define A4 "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3])
#define B1 "r"(b[0])
#define B2 "r"(b[0]),"r"(b[1])
#define B4 "r"(b[0]),"r"(b[1]),"r"(b[2]),"r"(b[3])
#define O2 "+r"(d[0]),"+r"(d[1])
#define O4 "+r"(d[0]),"+r"(d[1]),"+r"(d[2]),"+r"(d[3])

KIND(F16_k8,    2,2,1, asm volatile("mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3},{%4},{%0,%1};":O2:A2,B1))
KIND(F16_k16,   2,4,2, asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};":O2:A4,B2))
KIND(S8_m8k16,  2,1,1, asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1},{%2},{%3},{%0,%1};":O2:"r"(a[0]),B1))
#if !defined(BASE_ONLY) || BASE_ONLY >= 1
KIND(S8_k16,    4,2,1, asm volatile("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5},{%6},{%0,%1,%2,%3};":O4:A2,B1))
KIND(S8_k32,    4,4,2, asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":O4:A4,B2))
KIND(S4_k64,    4,4,2, asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.s4.s4.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":O4:A4,B2))
KIND(F16_k16_f32,4,4,2, asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":O4:A4,B2))
KIND(SP_F16_k32,2,4,4, asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k32.row.col.f16.f16.f16.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7,%8,%9},{%0,%1},%10,0;":O2:A4,B4,"r"(m)))
KIND(SP_S8_k64, 4,4,4, asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},{%0,%1,%2,%3},%12,0;":O4:A4,B4,"r"(m)))
#endif
#if !defined(BASE_ONLY) || BASE_ONLY >= 2
KIND(E4_k32,    2,4,2, asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};":O2:A4,B2))
KIND(E4_k32_f32,4,4,2, asm volatile("mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":O4:A4,B2))
#endif
#if !defined(BASE_ONLY)
KIND(SP_E4_k64, 2,4,4, asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k64.row.col.kind::f8f6f4.f16.e4m3.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7,%8,%9},{%0,%1},%10,0;":O2:A4,B4,"r"(m)))
KIND(E3M2_k32,  2,4,2, asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f16.e3m2.e3m2.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};":O2:A4,B2))
KIND(E2M1_k32,  2,4,2, asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f16.e2m1.e2m1.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};":O2:A4,B2))
KIND(E4E2_k32,  2,4,2, asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f16.e4m3.e2m1.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};":O2:A4,B2))
KIND(E2E4_k32,  2,4,2, asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f16.e2m1.e4m3.f16 {%0,%1},{%2,%3,%4,%5},{%6,%7},{%0,%1};":O2:A4,B2))
KIND(E3M2_k32_f32,4,4,2, asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::f8f6f4.f32.e3m2.e3m2.f32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};":O4:A4,B2))
KIND(MXF6_k32,  4,4,2, asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e3m2.e3m2.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%10,{0,0};":O4:A4,B2,"r"(m)))
KIND(MXF8_k32,  4,4,2, asm volatile("mma.sync.aligned.m16n8k32.row.col.kind::mxf8f6f4.block_scale.scale_vec::1X.f32.e4m3.e4m3.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%10,{0,0};":O4:A4,B2,"r"(m)))
KIND(MXF4_k64,  4,4,2, asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4.block_scale.scale_vec::2X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%10,{0,0};":O4:A4,B2,"r"(m)))
KIND(NVF4_k64,  4,4,2, asm volatile("mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3},%10,{0,0},%10,{0,0};":O4:A4,B2,"r"(m)))
KIND(SP_NVF4_k128,4,4,4, asm volatile("mma.sp::ordered_metadata.sync.aligned.m16n8k128.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue8m0 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9,%10,%11},{%0,%1,%2,%3},%12,0,%13,{0,0},%13,{0,0};":O4:A4,B4,"r"(0xE4E4E4E4u&0x44444444u),"r"(m)))
#endif

template<class K> __global__ __launch_bounds__(128) void rate(const unsigned* in, unsigned meta, int loops, unsigned* out, Stamp* stamp) {
    unsigned a[SETS][4], b[SETS][4], d[CHAINS][4];
    int t = threadIdx.x;
    for (int s = 0; s < SETS; s++) for (int i = 0; i < 4; i++) {
        a[s][i] = in[(t * 8 + s * 1024 + i) & 4095];
        b[s][i] = in[(t * 8 + s * 1024 + i + 4) & 4095];
    }
    #pragma unroll
    for (int c = 0; c < CHAINS; c++) for (int i = 0; i < 4; i++) d[c][i] = 0;
    __syncthreads();
    long long begin = clock64();
    for (int l = 0; l < loops; l++) {
        #pragma unroll
        for (int s = 0; s < SETS; s++)
            #pragma unroll
            for (int c = 0; c < CHAINS; c++) K::mma(d[c], a[s], b[(s + c) % SETS], meta);   // A kept over a run of 8, as the kernels do
    }
    __syncthreads();
    long long end = clock64();
    unsigned x = 0, first = d[0][0];
    #pragma unroll
    for (int c = 0; c < CHAINS; c++)
        #pragma unroll
        for (int i = 0; i < K::D; i++) x |= d[c][i] ^ d[0][i % K::D] , first = d[0][0];
    out[blockIdx.x * 128 + t] = loops > 1 ? (x ^ first) : first;
    if (!t) { int sm; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm)); stamp[blockIdx.x] = { begin, end, sm }; }
}

#define CK(x) do { cudaError_t e = (x); if (e) { printf("cuda error %d %s, line %d\n", (int)e, cudaGetErrorString(e), __LINE__); exit(1); } } while (0)
static unsigned *device_in, *device_out; static Stamp* device_stamp; static int sms;

static float half_value(unsigned h) { int e = (h >> 10) & 31, m = h & 1023; float v = e ? ldexpf(1 + m / 1024.f, e - 15) : ldexpf(m / 1024.f, -14); return h & 0x8000 ? -v : v; }

// one, one_b: the bit pattern of a register full of 1.0 (or integer 1) in A's and in B's type; fill: 0 random bytes under `mask`; meta: sparsity or scales
template<class K> void run(const char* name, int macs, unsigned one, unsigned one_b, unsigned mask, unsigned meta, char acc, int expect) {
    std::vector<unsigned> in(4096); for (int i = 0; i < 4096; i++) in[i] = i & 4 ? one_b : one;
    CK(cudaMemcpy(device_in, in.data(), 16384, cudaMemcpyHostToDevice));
    rate<K><<<1, 128>>>(device_in, meta, 1, device_out, device_stamp); CK(cudaDeviceSynchronize());
    unsigned v; CK(cudaMemcpy(&v, device_out, 4, cudaMemcpyDeviceToHost));
    float got = acc == 'h' ? half_value(v & 0xffff) : acc == 'f' ? *(float*)&v : (float)(int)v;
    bool ok = got == (float)(expect * SETS);
    unsigned r = 12345; for (auto& w : in) { r = r * 1664525u + 1013904223u; w = (r ^ (r >> 13)) & mask; }
    CK(cudaMemcpy(device_in, in.data(), 16384, cudaMemcpyHostToDevice));
    printf("%-14s ones %s (%g)", name, ok ? "ok  " : "BAD ", got);
    for (int per : { 1, 2, 4 }) {                         // CTAs of 4 warps on each SM: 4, 8, 16 warps
        int grid = sms * per, loops = 1500 / per; double best = 1e9, wall = 0;
        for (int rep = 0; rep < 5; rep++) {
            cudaEvent_t e0, e1; CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
            CK(cudaEventRecord(e0)); rate<K><<<grid, 128>>>(device_in, meta, loops, device_out, device_stamp); CK(cudaEventRecord(e1)); CK(cudaEventSynchronize(e1));
            float ms; CK(cudaEventElapsedTime(&ms, e0, e1)); CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1));
            std::vector<Stamp> st(grid); CK(cudaMemcpy(st.data(), device_stamp, grid * sizeof(Stamp), cudaMemcpyDeviceToHost));
            std::vector<long long> lo(1024, 1LL << 62), hi(1024, 0); std::vector<int> n(1024, 0);
            for (auto& s : st) { lo[s.sm] = std::min(lo[s.sm], s.begin); hi[s.sm] = std::max(hi[s.sm], s.end); n[s.sm]++; }
            double cycles = 0, mma = 0; for (int i = 0; i < 1024; i++) if (n[i]) { cycles += hi[i] - lo[i]; mma += 4.0 * n[i] * loops * CHAINS * SETS; }
            double c = cycles / mma; if (c < best) { best = c; wall = 4.0 * grid * loops * CHAINS * SETS / ms / 1e6; }
        }
        printf(" | %2d warps %5.2f clk %5.1f M/ms %4.0f MAC/clk", per * 4, best, wall, macs / best);
    }
    printf("\n");
}
#define RUN(K, ...) run<K>(#K, __VA_ARGS__)

int main() {
    int dev = 0; cudaDeviceProp p; CK(cudaGetDeviceProperties(&p, dev)); sms = p.multiProcessorCount;
    printf("%s, SM %d.%d, %d SMs; clk = SM clocks per MMA on one SM\n", p.name, p.major, p.minor, sms);
    CK(cudaMalloc(&device_in, 16384)); CK(cudaMalloc(&device_out, sms * 4 * 128 * 4)); CK(cudaMalloc(&device_stamp, sms * 4 * sizeof(Stamp)));
    // the metadata 0x44444444 names elements 0 and 1 of every four (0b0100); scales 0x7f7f7f7f are 1.0 in ue8m0
    unsigned sp = 0x44444444u, sc = 0x7f7f7f7fu;
    RUN(F16_k8, 16*8*8, 0x3c003c00u, 0x3c003c00u, 0xbbffbbffu, 0, 'h', 8);
    RUN(F16_k16, 16*8*16, 0x3c003c00u, 0x3c003c00u, 0xbbffbbffu, 0, 'h', 16);
    RUN(S8_m8k16, 8*8*16, 0x01010101u, 0x01010101u, 0xffffffffu, 0, 'i', 16);
#if !defined(BASE_ONLY) || BASE_ONLY >= 1
    RUN(F16_k16_f32, 16*8*16, 0x3c003c00u, 0x3c003c00u, 0xbbffbbffu, 0, 'f', 16);
    RUN(S8_k16, 16*8*16, 0x01010101u, 0x01010101u, 0xffffffffu, 0, 'i', 16);
    RUN(S8_k32, 16*8*32, 0x01010101u, 0x01010101u, 0xffffffffu, 0, 'i', 32);
    RUN(S4_k64, 16*8*64, 0x11111111u, 0x11111111u, 0xffffffffu, 0, 'i', 64);
    RUN(SP_F16_k32, 16*8*32, 0x3c003c00u, 0x3c003c00u, 0xbbffbbffu, sp, 'h', 16);
    RUN(SP_S8_k64, 16*8*64, 0x01010101u, 0x01010101u, 0xffffffffu, sp, 'i', 32);
#endif
#if !defined(BASE_ONLY) || BASE_ONLY >= 2
    RUN(E4_k32, 16*8*32, 0x38383838u, 0x38383838u, 0xbfbfbfbfu, 0, 'h', 32);
    RUN(E4_k32_f32, 16*8*32, 0x38383838u, 0x38383838u, 0xbfbfbfbfu, 0, 'f', 32);
#endif
#if !defined(BASE_ONLY)
    RUN(SP_E4_k64, 16*8*64, 0x38383838u, 0x38383838u, 0xbfbfbfbfu, sp, 'h', 32);
    RUN(E3M2_k32, 16*8*32, 0x0c0c0c0cu, 0x0c0c0c0cu, 0x3b3b3b3bu, 0, 'h', 32);      // low 6 bits; exponent bias 3
    RUN(E3M2_k32_f32, 16*8*32, 0x0c0c0c0cu, 0x0c0c0c0cu, 0x3b3b3b3bu, 0, 'f', 32);
    RUN(MXF6_k32, 16*8*32, 0x0c0c0c0cu, 0x0c0c0c0cu, 0x3b3b3b3bu, sc, 'f', 32);
    RUN(E2M1_k32, 16*8*32, 0x08080808u, 0x08080808u, 0x3c3c3c3cu, 0, 'h', 32);      // central 4 bits of the byte; bias 1
    RUN(E4E2_k32, 16*8*32, 0x38383838u, 0x08080808u, 0xbcbcbcbcu, 0, 'h', 32);
    RUN(E2E4_k32, 16*8*32, 0x08080808u, 0x38383838u, 0xbcbcbcbcu, 0, 'h', 32);
    RUN(MXF8_k32, 16*8*32, 0x38383838u, 0x38383838u, 0xbfbfbfbfu, sc, 'f', 32);
    RUN(MXF4_k64, 16*8*64, 0x22222222u, 0x22222222u, 0xffffffffu, sc, 'f', 64);
    RUN(NVF4_k64, 16*8*64, 0x22222222u, 0x22222222u, 0xffffffffu, sc, 'f', 64);
    RUN(SP_NVF4_k128, 16*8*128, 0x22222222u, 0x22222222u, 0xffffffffu, sc, 'f', 64);
#endif
    return 0;
}
