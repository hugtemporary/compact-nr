// Stand-alone bench of `first32_e4` (60 pixels a strip) against `first62_e4` (62): same random operands, output compared
// byte for byte, launches timed in alternation. Track v1, round 5.
//   probe.cmd tools\bench\v1\first62.cu out.exe -Inative ; out.exe [rounds]
#include "nr.h"
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>
#include "log.cuh"
namespace {
#include "kernels.cuh"
#include "attention.cuh"
#include "fused32.cuh"
#include "int8_32.cuh"
#include "dwconv.cuh"
#include "fused.cuh"
#include "fp8.cuh"
#include "onepass32.cuh"
#include "duo32.cuh"
#include "resample.cuh"
#include "features16.cuh"
#include "feat32.cuh"
#include "edges32.cuh"
#include "first62.cuh"
}
#define OK(x) do { const cudaError_t rc_ = (x); if (rc_ != cudaSuccess) { std::printf("%s: %s\n", #x, cudaGetErrorString(rc_)); return 1; } } while (0)
int main(int argc, char** argv) {
    const int rounds = argc > 1 ? std::atoi(argv[1]) : 200, w = 1920, h = 1152;
    std::mt19937 rng(5);
    auto upload = [&](size_t bytes, auto make) { std::vector<unsigned char> v(bytes); make(v); void* p; cudaMalloc(&p, bytes); cudaMemcpy(p, v.data(), bytes, cudaMemcpyHostToDevice); return p; };
    auto codes = [&](std::vector<unsigned char>& v) { for (auto& b : v) b = static_cast<unsigned char>((rng() & 0x80) | (8 + rng() % 56)); };   // E4M3 below 1.9
    auto halves = [&](std::vector<unsigned char>& v) { auto* p = reinterpret_cast<__half*>(v.data()); for (size_t i = 0; i < v.size() / 2; ++i) p[i] = __float2half((static_cast<int>(rng() % 2001) - 1000) / 1000.f); };
    void* field = upload(size_t(w) * h * 16, codes);
    Block32 b{};
    b.table = static_cast<unsigned*>(upload(40 * 64 * 4, codes));
    b.lift_table = static_cast<unsigned*>(upload(1024 * 4, codes));
    b.ffn_gain = static_cast<__half*>(upload(64, halves));
    b.attention_gain = static_cast<__half*>(upload(64, halves));
    b.contract_inverse = b.project_inverse = b.lift_inverse = __float2half(0.02f);
    b.silu[1] = __float2half(4.f); b.silu[2] = __float2half(-0.0625f); b.silu[3] = __float2half(0.5f);
    Taps32 taps;
    for (auto& t : taps.v) for (auto& q : t) for (auto& x : q.v) { __half2 v = __floats2half2_rn((int(rng() % 201) - 100) / 300.f, (int(rng() % 201) - 100) / 300.f); std::memcpy(&x, &v, 4); }
    cudaResourceDesc r{}; r.resType = cudaResourceTypeLinear; r.res.linear.devPtr = field; r.res.linear.desc = cudaCreateChannelDesc<unsigned>(); r.res.linear.sizeInBytes = size_t(w) * h * 16;
    cudaTextureDesc td{}; td.readMode = cudaReadModeElementType;
    cudaTextureObject_t tex; OK(cudaCreateTextureObject(&tex, &r, &td, nullptr));
    const size_t full = size_t(w) * h * 32, low = size_t(w) * h * 16;
    __half* pool[2]; Byte* skip[2];
    for (int i = 0; i < 2; ++i) { OK(cudaMalloc(&skip[i], full)); OK(cudaMalloc(&pool[i], low)); OK(cudaMemset(skip[i], 0xAA, full)); OK(cudaMemset(pool[i], 0xAA, low)); }
    const int bands[] = {72, 80, 86};
    for (int band : bands) {
        const int n = (h + band - 1) / band;
        auto run = [&](int which) {
            if (which) first62_e4<4><<<dim3((w + 61) / 62, n), 128>>>(tex, skip[1], pool[1], w, h, 0, band, b, taps);
            else first32_e4<4><<<dim3((w + 59) / 60, n), 128>>>(tex, skip[0], pool[0], w, h, 0, band, b, taps);
        };
        run(0); run(1); OK(cudaDeviceSynchronize());
        std::vector<unsigned char> x(full), y(full);
        size_t bad = 0, badlow = 0, distinct = 0;
        OK(cudaMemcpy(x.data(), skip[0], full, cudaMemcpyDeviceToHost)); OK(cudaMemcpy(y.data(), skip[1], full, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < full; ++i) bad += x[i] != y[i];
        bool seen[256] = {}; for (auto c : x) seen[c] = true; for (bool s : seen) distinct += s;
        x.resize(low); y.resize(low);
        OK(cudaMemcpy(x.data(), pool[0], low, cudaMemcpyDeviceToHost)); OK(cudaMemcpy(y.data(), pool[1], low, cudaMemcpyDeviceToHost));
        for (size_t i = 0; i < low; ++i) badlow += x[i] != y[i];
        cudaEvent_t e0, e1; cudaEventCreate(&e0); cudaEventCreate(&e1);
        std::vector<float> t[2], d;
        for (int k = 0; k < rounds; ++k) {
            float ms[2];
            for (int q = 0; q < 2; ++q) {
                const int i = (q + k) % 2;
                cudaEventRecord(e0); for (int a = 0; a < 4; ++a) run(i); cudaEventRecord(e1); OK(cudaEventSynchronize(e1));
                cudaEventElapsedTime(&ms[i], e0, e1); ms[i] /= 4; t[i].push_back(ms[i]);
            }
            d.push_back(ms[1] - ms[0]);
        }
        auto mid = [](std::vector<float> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; };
        std::printf("band %d: skip bytes that differ %zu, pooled %zu (distinct codes %zu); 60: %.4f ms, 62: %.4f ms, paired %+.4f\n", band, bad, badlow, distinct, mid(t[0]), mid(t[1]), mid(d));
    }
}
