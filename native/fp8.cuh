// V1 kernels: FP8 E4M3 operands, FP16 accumulation (KERNELS Â§K2, Â§K3), for the SM89+ images.
//   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16
// Same register-chained design as fused.cuh, with a k step of 32 (32 bytes of A and of B, as there).
//
// Formats (NATIVE Â§N9):
// - State of the 64 to 512 channel levels, value field and window-ordered attention result are E4M3 bytes in
//   global memory, [row][C]. The state of the 32-channel levels is FP16 (KERNELS §K3: measured, an E4M3 residual
//   stream there visibly degrades the image); those kernels convert it to E4M3 for the MMA.
// - Weights are E4M3, [N][K] bytes, quantized from FP16 with one power-of-two scale per tensor (QW); the FP16
//   accumulator is multiplied by the inverse scale. Without the scale half of the weights would be subnormal.
// - An accumulator holds two adjacent columns per lane and an E4M3 A fragment four adjacent k per lane. Converting
//   two neighbouring column tiles gives a register whose k order within each 16 is the fixed permutation
//   0 1 8 9 | 2 3 10 11 | 4 5 12 13 | 6 7 14 15. Layers fed from registers get their weights' K axis permuted
//   to match on the host, so chaining stays free of shuffles.

struct QW {
    const Byte* w;
    Half inverse;        // 2^-s: accumulator of the scaled weights -> true value
    const Byte* second;  // optional second term: E4M3 of (weight - first term) * 16 * 2^s, same layout
};
// Two-term weights (TERMS = 2): W ~ (Q1 + Q2 / 16) * 2^-s, two MMAs per step on the same A fragment. Measured
// on real frames: one 3-bit-mantissa term in the first 32-channel blocks washes the image out (NATIVE §N9).

__device__ __forceinline__ void mma32(unsigned& d0, unsigned& d1, unsigned a0, unsigned a1,
                                      unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if NR_HAS_E4
    asm volatile("mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(d0), "+r"(d1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#endif
}

__device__ __forceinline__ __half2 both(Half v) { return __halves2half2(v, v); }
__device__ __forceinline__ unsigned scaled(unsigned d, __half2 inverse) { return bits(__hmul2(h2(d), inverse)); }

// A fragment of the 32 k starting at byte `k` of a [16][stride] byte tile in shared memory.
__device__ __forceinline__ void load_fragment8(unsigned (&a)[4], const Byte* tile, int stride, int k) {
    int lane = threadIdx.x % 32, matrix = lane / 8;
    const Byte* p = tile + (lane % 8 + (matrix & 1) * 8) * stride + k + (matrix >> 1) * 16;
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(address));
}

template<int C>
__device__ __forceinline__ void tile_in8(Byte* tile, const Byte* global, int valid_rows) {
    #pragma unroll 4
    for (int i = threadIdx.x % 32; i < 4 * C; i += 32) {
        *reinterpret_cast<unsigned*>(tile + 4 * i) =
            i / (C / 4) < valid_rows ? *reinterpret_cast<const unsigned*>(global + 4 * i) : 0u;
    }
    __syncwarp();
}

template<int C>
__device__ __forceinline__ void tile_out8(const Byte* tile, Byte* global, int valid_rows) {
    __syncwarp();
    #pragma unroll 4
    for (int i = threadIdx.x % 32; i < 4 * C; i += 32) {
        if (i / (C / 4) < valid_rows) *reinterpret_cast<unsigned*>(global + 4 * i) = *reinterpret_cast<const unsigned*>(tile + 4 * i);
    }
    __syncwarp();
}

// Four neighbouring column tiles (32 output columns from weight row `row`) over STEPS k steps.
// fragment(s, a) supplies the A fragment of step s, from registers or from a shared tile.
template<int STEPS, int TERMS, class Fragment>
__device__ __forceinline__ void batch4(unsigned (&d)[4][2], Fragment&& fragment, const QW& w, size_t offset, int row, int k) {
    int lane = threadIdx.x % 32;
    const char* b[4];
    unsigned e[4][2];
    ptrdiff_t second = TERMS == 2 ? w.second - w.w : 0;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        d[q][0] = d[q][1] = e[q][0] = e[q][1] = 0;
        b[q] = reinterpret_cast<const char*>(w.w) + offset + static_cast<size_t>(row + 8 * q + lane / 4) * k + 4 * (lane % 4);
    }
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        unsigned a[4];
        fragment(s, a);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            mma32(d[q][0], d[q][1], a[0], a[1], a[2], a[3], ldw(b[q] + 32 * s), ldw(b[q] + 32 * s + 16));
            if constexpr (TERMS == 2) {
                mma32(e[q][0], e[q][1], a[0], a[1], a[2], a[3], ldw(b[q] + second + 32 * s), ldw(b[q] + second + 32 * s + 16));
            }
        }
    }
    if constexpr (TERMS == 2) {
        __half2 sixteenth = __float2half2_rn(0.0625f);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            d[q][0] = bits(__hfma2(h2(e[q][0]), sixteenth, h2(d[q][0])));
            d[q][1] = bits(__hfma2(h2(e[q][1]), sixteenth, h2(d[q][1])));
        }
    }
}

// Four FP16 tiles -> the A fragment of one k step (permuted k order, see the header).
__device__ __forceinline__ void to_fragment(unsigned (&a)[4], const unsigned (&d)[4][2]) {
    a[0] = e4pair(d[0][0]) | e4pair(d[1][0]) << 16;
    a[1] = e4pair(d[0][1]) | e4pair(d[1][1]) << 16;
    a[2] = e4pair(d[2][0]) | e4pair(d[3][0]) << 16;
    a[3] = e4pair(d[2][1]) | e4pair(d[3][1]) << 16;
}

template<bool Activate>
__device__ __forceinline__ void finish(unsigned (&d)[4][2], __half2 inverse) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            unsigned v = scaled(d[q][h], inverse);
            d[q][h] = Activate ? silu2(v) : v;
        }
    }
}

// Feed-forward, residual and (when `value` is given) the DWConv value projection, C = 32 to 512.
template<int C, int WARPS, int TERMS>
__global__ void ffn_e4(Byte* state, Byte* value, int rows, QW expand, QW grouped, QW mid, QW contract,
                       const Half* gain, QW value_weight) {
#if NR_HAS_E4
    constexpr int S = C / 32;
    __shared__ alignas(16) Byte tiles[WARPS][2][16 * C];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    size_t tile = (static_cast<size_t>(blockIdx.x) * WARPS + warp) * 16;
    if (tile >= rows) return;
    Byte* local = tiles[warp][0];
    Byte* second = tiles[warp][1];
    int valid = static_cast<int>(rows - tile < 16 ? rows - tile : 16);
    // C = 32: FP16 state, kept in its own tile for the residual; `local` holds its E4M3 image for the MMA.
    constexpr bool WIDE = C == 32;
    __shared__ alignas(16) Half exact_tiles[WIDE ? WARPS : 1][WIDE ? 16 * C : 2];
    Half* exact = exact_tiles[WIDE ? warp : 0];
    Half* state16 = reinterpret_cast<Half*>(state) + tile * C;
    if constexpr (WIDE) {
        tile_in<C>(exact, state16, valid);
        #pragma unroll 4
        for (int i = lane; i < 8 * C; i += 32) st16(local + 2 * i, e4pair(word(exact + 2 * i)));
        __syncwarp();
    } else {
        tile_in8<C>(local, state + tile * C, valid);
    }
    auto from_tile = [&](int s, unsigned (&a)[4]) { load_fragment8(a, local, C, 32 * s); };
    unsigned d[4][2];
    unsigned H[C == 512 ? 8 : 4][4], M[C == 32 ? 1 : S][4];
    auto from_h = [&](int s, unsigned (&a)[4]) { a[0] = H[s][0]; a[1] = H[s][1]; a[2] = H[s][2]; a[3] = H[s][3]; };
    if constexpr (C == 512) {
        unsigned E[16][4];
        #pragma unroll
        for (int t = 0; t < 16; ++t) {
            batch4<16, TERMS>(d, from_tile, expand, 0, 32 * t, C);
            finish<false>(d, both(expand.inverse));
            to_fragment(E[t], d);
        }
        #pragma unroll
        for (int group = 0; group < 8; ++group) {
            auto from_e = [&](int s, unsigned (&a)[4]) {
                a[0] = E[2 * group + s][0]; a[1] = E[2 * group + s][1]; a[2] = E[2 * group + s][2]; a[3] = E[2 * group + s][3];
            };
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                batch4<2, TERMS>(d, from_e, grouped, group * 256 * 64, 32 * t, 64);
                finish<true>(d, both(grouped.inverse));
                to_fragment(H[t], d);
            }
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                batch4<8, TERMS>(d, from_h, mid, group * 64 * 256, 32 * t, 256);
                finish<false>(d, both(mid.inverse));
                to_fragment(M[2 * group + t], d);
            }
        }
    } else {
        #pragma unroll
        for (int group = 0; group < C / 32; ++group) {
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                batch4<S, TERMS>(d, from_tile, expand, group * 128 * C, 32 * t, C);
                finish<true>(d, both(expand.inverse));
                to_fragment(H[t], d);
            }
            if constexpr (C != 32) {
                batch4<4, TERMS>(d, from_h, mid, group * 32 * 128, 0, 128);
                finish<false>(d, both(mid.inverse));
                to_fragment(M[group], d);
            }
        }
    }
    // Contract and residual; the new state replaces the old one in the tile, two columns at a time.
    auto from_m = [&](int s, unsigned (&a)[4]) { a[0] = M[s][0]; a[1] = M[s][1]; a[2] = M[s][2]; a[3] = M[s][3]; };
    __half2 inverse = both(contract.inverse);
    #pragma unroll
    for (int t = 0; t < S; ++t) {
        if constexpr (C == 32) batch4<4, TERMS>(d, from_h, contract, 0, 32 * t, 128);
        else batch4<S, TERMS>(d, from_m, contract, 0, 32 * t, C);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col = 32 * t + 8 * q + 2 * j;
            __half2 scale = h2(word(gain + col));
            Byte* c0 = local + g * C + col;
            Byte* c1 = c0 + 8 * C;
            if constexpr (WIDE) {
                Half* e0 = exact + g * C + col;
                unsigned y0 = bits(__hfma2(h2(word(e0)), scale, __hmul2(h2(d[q][0]), inverse)));
                unsigned y1 = bits(__hfma2(h2(word(e0 + 8 * C)), scale, __hmul2(h2(d[q][1]), inverse)));
                put_word(e0, y0);
                put_word(e0 + 8 * C, y1);
                st16(c0, e4pair(y0));
                st16(c1, e4pair(y1));
            } else {
                st16(c0, e4pair(bits(__hfma2(h2(f16pair(ld16(c0))), scale, __hmul2(h2(d[q][0]), inverse)))));
                st16(c1, e4pair(bits(__hfma2(h2(f16pair(ld16(c1))), scale, __hmul2(h2(d[q][1]), inverse)))));
            }
        }
    }
    if constexpr (WIDE) tile_out<C>(exact, state16, valid);
    else tile_out8<C>(local, state + tile * C, valid);
    if (!value) return;
    inverse = both(value_weight.inverse);
    #pragma unroll
    for (int t = 0; t < S; ++t) {
        batch4<S, TERMS>(d, from_tile, value_weight, 0, 32 * t, C);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            Byte* c0 = second + g * C + 32 * t + 8 * q + 2 * j;
            st16(c0, e4pair(scaled(d[q][0], inverse)));
            st16(c0 + 8 * C, e4pair(scaled(d[q][1], inverse)));
        }
    }
    tile_out8<C>(second, value + tile * C, valid);
#endif
}

// state[row] = E4M3(projection + state[row] * gain) for one row of C channels, four channels per lane and step.
// `projection`: FP16 row in shared memory.
template<int C>
__device__ __forceinline__ void residual_word(Byte* cell, const Half* projection, const Half* gain, int channel) {
    unsigned x = *reinterpret_cast<const unsigned*>(cell);
    unsigned y0 = bits(__hfma2(h2(f16pair(x)), h2(word(gain + channel)), h2(word(projection + channel))));
    unsigned y1 = bits(__hfma2(h2(f16pair(x >> 16)), h2(word(gain + channel + 2)), h2(word(projection + channel + 2))));
    *reinterpret_cast<unsigned*>(cell) = e4pair(y0) | e4pair(y1) << 16;
}

// Projection of the A fragments in registers into the warp's FP16 tile.
template<int C, int TERMS>
__device__ __forceinline__ void project_to_tile(Half* tile, const unsigned (*A)[4], QW project) {
    int lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    auto from_a = [&](int s, unsigned (&a)[4]) { a[0] = A[s][0]; a[1] = A[s][1]; a[2] = A[s][2]; a[3] = A[s][3]; };
    __half2 inverse = both(project.inverse);
    unsigned d[4][2];
    #pragma unroll
    for (int t = 0; t < C / 32; ++t) {
        batch4<C / 32, TERMS>(d, from_a, project, 0, 32 * t, C);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            Half* cell = tile + g * C + 32 * t + 8 * q + 2 * j;
            put_word(cell, scaled(d[q][0], inverse));
            put_word(cell + 8 * C, scaled(d[q][1], inverse));
        }
    }
    __syncwarp();
}

// Depthwise 3x3 of the E4M3 value field (FP16 taps and accumulation, zero padding), E4M3 output projection,
// residual. taps: FP16 [9][C].
template<int C, int WARPS, int TERMS>
__global__ void dw_project_e4(Byte* state, const Byte* value, int width, int height,
                              const Half* taps, QW project, const Half* gain) {
#if NR_HAS_E4
    constexpr int S = C / 32;
    __shared__ alignas(16) Half tiles[WARPS][16 * C];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, rows = width * height;
    int tile = (blockIdx.x * WARPS + warp) * 16;
    if (tile >= rows) return;
    Byte* conv = reinterpret_cast<Byte*>(tiles[warp]);
    int x0 = tile % width, y0 = tile / width;
    #pragma unroll 2
    for (int i = lane; i < 4 * C; i += 32) {
        int row = i / (C / 4), channel = 4 * (i % (C / 4));
        int x = x0 + row, y = y0;
        while (x >= width) { x -= width; ++y; }
        __half2 low = __float2half2_rn(0.f), high = low;
        if (tile + row < rows) {
            const Half* w = taps + channel;
            const Byte* v = value + static_cast<size_t>(tile + row) * C + channel;
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                if (y + dy < 0 || y + dy >= height) continue;
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    if (x + dx < 0 || x + dx >= width) continue;
                    unsigned codes = *reinterpret_cast<const unsigned*>(v + (dy * width + dx) * C);
                    const Half* tap = w + ((dy + 1) * 3 + dx + 1) * C;
                    low = __hfma2(h2(word(tap)), h2(f16pair(codes)), low);
                    high = __hfma2(h2(word(tap + 2)), h2(f16pair(codes >> 16)), high);
                }
            }
        }
        *reinterpret_cast<unsigned*>(conv + 4 * i) = e4pair(bits(low)) | e4pair(bits(high)) << 16;
    }
    __syncwarp();
    unsigned A[S][4];
    #pragma unroll
    for (int s = 0; s < S; ++s) load_fragment8(A[s], conv, C, 32 * s);
    project_to_tile<C, TERMS>(tiles[warp], A, project);
    if constexpr (C == 32) {
        // FP16 state at 32 channels.
        Half* origin = reinterpret_cast<Half*>(state) + static_cast<size_t>(tile) * C;
        #pragma unroll 4
        for (int i = lane; i < 8 * C; i += 32) {
            if (tile + i / (C / 2) >= rows) continue;
            __half2 scale = h2(word(gain + 2 * (i % (C / 2))));
            put_word(origin + 2 * i, bits(__hfma2(h2(word(origin + 2 * i)), scale, h2(word(tiles[warp] + 2 * i)))));
        }
    } else {
        Byte* origin = state + static_cast<size_t>(tile) * C;
        #pragma unroll 4
        for (int i = lane; i < 4 * C; i += 32) {
            int row = i / (C / 4), channel = 4 * (i % (C / 4));
            if (tile + row < rows) residual_word<C>(origin + 4 * i, tiles[warp] + row * C, gain, channel);
        }
    }
#endif
}

// One CTA per (window, head): the head's 96 QKV columns in E4M3 MMA straight from the state, then the window
// attention in FP16 (tile_attention32, unchanged), published as E4M3 in window order.
template<int C, int TERMS>
__global__ void window_head_e4(const Byte* state, Byte* out, Windows geometry, QW qkv,
                               const Half* temperature, const Half* bias, const Half* zeros) {
#if NR_HAS_E4
    constexpr int S = C / 32;
    __shared__ alignas(16) Half raw[64 * 96];
    __shared__ Half q[64][32], k[64][32], v[64][32], scores[64][64];
    int window = blockIdx.x, head = blockIdx.y;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    int pixel0 = window_pixel(geometry, window, warp * 16 + g), pixel1 = window_pixel(geometry, window, warp * 16 + g + 8);
    const char* p0 = reinterpret_cast<const char*>(pixel0 >= 0 ? state + static_cast<size_t>(pixel0) * C
                                                               : reinterpret_cast<const Byte*>(zeros)) + 4 * j;
    const char* p1 = reinterpret_cast<const char*>(pixel1 >= 0 ? state + static_cast<size_t>(pixel1) * C
                                                               : reinterpret_cast<const Byte*>(zeros)) + 4 * j;
    unsigned X[S][4];
    #pragma unroll
    for (int s = 0; s < S; ++s) {
        X[s][0] = ldw(p0 + 32 * s);
        X[s][1] = ldw(p1 + 32 * s);
        X[s][2] = ldw(p0 + 32 * s + 16);
        X[s][3] = ldw(p1 + 32 * s + 16);
    }
    auto from_x = [&](int s, unsigned (&a)[4]) { a[0] = X[s][0]; a[1] = X[s][1]; a[2] = X[s][2]; a[3] = X[s][3]; };
    __half2 inverse = both(qkv.inverse);
    unsigned d[4][2];
    #pragma unroll
    for (int t = 0; t < 3; ++t) {
        batch4<S, TERMS>(d, from_x, qkv, static_cast<size_t>(head) * 96 * C, 32 * t, C);
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            Half* cell = raw + (warp * 16 + g) * 96 + 32 * t + 8 * n + 2 * j;
            put_word(cell, scaled(d[n][0], inverse));
            put_word(cell + 8 * 96, scaled(d[n][1], inverse));
        }
    }
    __syncthreads();
    tile_attention32(raw, nullptr, temperature + head, bias + head * 64 * 64, q, k, v, scores, C,
                     out + (static_cast<size_t>(window) * 64 * C + head * 32));
#endif
}

// Output projection of the window-ordered attention result, residual, scatter. Each warp owns 16 tokens.
template<int C, int WARPS, int TERMS>
__global__ void project_scatter_e4(Byte* state, const Byte* updates, Windows geometry, QW project, const Half* gain) {
#if NR_HAS_E4
    constexpr int S = C / 32;
    __shared__ alignas(16) Half tiles[WARPS][16 * C];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int index = blockIdx.x * WARPS + warp, window = index / 4, first = (index % 4) * 16;
    Byte* local = reinterpret_cast<Byte*>(tiles[warp]);
    tile_in8<C>(local, updates + (static_cast<size_t>(window) * 64 + first) * C, 16);
    unsigned A[S][4];
    #pragma unroll
    for (int s = 0; s < S; ++s) load_fragment8(A[s], local, C, 32 * s);
    project_to_tile<C, TERMS>(tiles[warp], A, project);
    #pragma unroll 4
    for (int i = lane; i < 4 * C; i += 32) {
        int row = i / (C / 4), channel = 4 * (i % (C / 4));
        int pixel = window_pixel(geometry, window, first + row);
        if (pixel >= 0) residual_word<C>(state + static_cast<size_t>(pixel) * C + channel, tiles[warp] + row * C, gain, channel);
    }
#endif
}

// ---- Boundaries with the parts that are still FP16 (lift, resampling linears, global blocks, head) ----

__global__ void to_e4m3(const Half* input, Byte* output, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (4 * i >= count) return;
    *reinterpret_cast<unsigned*>(output + 4 * i) = e4pair(word(input + 4 * i)) | e4pair(word(input + 4 * i + 2)) << 16;
}

__global__ void from_e4m3(const Byte* input, Half* output, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (4 * i >= count) return;
    unsigned codes = *reinterpret_cast<const unsigned*>(input + 4 * i);
    put_word(output + 4 * i, f16pair(codes));
    put_word(output + 4 * i + 2, f16pair(codes >> 16));
}

// Host weights -> E4M3 [N][K] with a power-of-two scale; `permute` puts K in fragment order (see the header).
// `second` (optional) receives the second term: the first term's rounding error, times 16.
__global__ void pack_e4m3(const Half* input, Byte* output, Byte* second, int count, int k, float scale, bool permute) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int p = i % k, q = p % 16, slot = q % 4;
    int source = permute ? p - q + (q / 4) * 2 + (slot < 2 ? slot : 6 + slot) : p;
    float target = __half2float(input[i - p + source]) * scale;
    unsigned code = e4pair(pack(__float2half_rn(target), __float2half_rn(0.f)));
    output[i] = static_cast<Byte>(code);
    if (!second) return;
    float error = (target - __half2float(low_half(f16pair(code)))) * 16.f;
    second[i] = static_cast<Byte>(e4pair(pack(__float2half_rn(error), __float2half_rn(0.f))));
}

__device__ __forceinline__ __half2 pair_at(const void* base, size_t index, bool e4) {
    return e4 ? h2(f16pair(ld16(static_cast<const Byte*>(base) + index))) : h2(word(static_cast<const Half*>(base) + index));
}

// 2x2 average of an E4M3 field; FP16 or E4M3 output. One thread per channel pair.
__global__ void pooling_e4(const Byte* input, void* output, int width, int height, int channels, bool e4_output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int out_width = width / 2, pairs = channels / 2;
    if (i >= out_width * (height / 2) * pairs) return;
    int row = i / pairs, c = 2 * (i % pairs);
    size_t src = (static_cast<size_t>(2 * (row / out_width)) * width + 2 * (row % out_width)) * channels + c;
    __half2 quarter = __float2half2_rn(0.25f);
    __half2 a = __hadd2(__hmul2(pair_at(input, src, true), quarter), __hmul2(pair_at(input, src + channels, true), quarter));
    __half2 b = __hadd2(__hmul2(pair_at(input, src + static_cast<size_t>(width) * channels, true), quarter),
                        __hmul2(pair_at(input, src + static_cast<size_t>(width + 1) * channels, true), quarter));
    unsigned sum = bits(__hadd2(a, b));
    if (e4_output) st16(static_cast<Byte*>(output) + static_cast<size_t>(i) * 2, e4pair(sum));
    else put_word(static_cast<Half*>(output) + static_cast<size_t>(i) * 2, sum);
}

// 2x upsample (nearest or bilinear, align_corners=False) merged into the E4M3 skip. One thread per channel pair.
__global__ void up_merge_e4(const void* input, bool e4_input, Byte* skip, int width, int height, int channels,
                            const Half* skip_gain, const Half* up_gain, bool bilinear) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int pairs = channels / 2;
    if (i >= width * height * pairs) return;
    int row = i / pairs, c = 2 * (i % pairs), x = row % width, y = row / width;
    int sw = width / 2, sh = height / 2;
    auto at = [&](int yy, int xx) { return pair_at(input, (static_cast<size_t>(yy) * sw + xx) * channels + c, e4_input); };
    __half2 up;
    if (bilinear) {
        float sx = fmaxf(0.f, (x + 0.5f) * 0.5f - 0.5f), sy = fmaxf(0.f, (y + 0.5f) * 0.5f - 0.5f);
        int x0 = static_cast<int>(sx), y0 = static_cast<int>(sy);
        int x1 = min(x0 + 1, sw - 1), y1 = min(y0 + 1, sh - 1);
        __half2 fx = __float2half2_rn(sx - x0), fy = __float2half2_rn(sy - y0);
        __half2 a = at(y0, x0), b = at(y1, x0);
        __half2 top = __hfma2(fx, __hsub2(at(y0, x1), a), a);
        __half2 bottom = __hfma2(fx, __hsub2(at(y1, x1), b), b);
        up = __hfma2(fy, __hsub2(bottom, top), top);
    } else {
        up = at(y / 2, x / 2);
    }
    if (up_gain) up = __hmul2(up, h2(word(up_gain + c)));
    Byte* cell = skip + static_cast<size_t>(i) * 2;
    st16(cell, e4pair(bits(__hfma2(h2(f16pair(ld16(cell))), h2(word(skip_gain + c)), up))));
}

// Diagnostic (NR_Q_WEIGHTS=1): FP16 weights replaced in place by their E4M3 round trip, to measure the effect of
// weight quantization alone on the FP16 path.
__global__ void roundtrip_e4m3(Half* data, int count, float scale) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    unsigned code = e4pair(pack(__float2half_rn(__half2float(data[i]) * scale), __float2half_rn(0.f)));
    data[i] = __float2half_rn(__half2float(low_half(f16pair(code))) / scale);
}
