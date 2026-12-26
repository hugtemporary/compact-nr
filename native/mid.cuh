// Kernels of the 64 to 512 channel blocks, V1 (FP8 E4M3 operands, FP16 accumulation, SM89+ images):
//   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16
// Same register-chained design and formats as fp8.cuh; what changes is how the weights (B operand) are read.
//
// Measured on the RTX 5060 (swarm/mid/REPORT.md): in ffn_e4 the two B loads per MMA were 80 % of the kernel time
// at every level from 64 to 256 channels, although the weights sit in L1/L2. With weights stored [N][K], one load
// instruction reads 4 bytes from each of 8 different weight rows, K bytes apart: eight cache lines for 128 bytes.
// The MMAs, the SiLU and the E4M3 conversions together were not measurable.
//
// Fragment-major weights (FM): the same bytes, reordered inside each block of 32 rows (one batch4) so that a warp
// reads them front to back, 512 contiguous bytes per instruction, 16 bytes per lane, two MMAs per load:
//   block of rows [32t, 32t+32), K = 32 * STEPS  ->  [s][q / 2][lane][q % 2][b0 b1]      (STEPS * 1024 bytes)
//   b0 = W[32t + 8q + lane / 4][32s + 4 * (lane % 4) ..+3],  b1 = the same at k + 16.
// A block keeps its place and size, so offsets by whole blocks (groups, column tiles) are unchanged.

// NR_MID_ABL (bench only): ablation bits. 1 no MMA, 2 constant B.
#ifndef NR_MID_ABL
#define NR_MID_ABL 0
#endif
// NR_MID_STOP (bench only): ffn_g and dw_g return after phase n (0: never).
#ifndef NR_MID_STOP
#define NR_MID_STOP 0
#endif
#define NR_MID_PHASE(n, tile) if (NR_MID_STOP == n) { if (threadIdx.x == 0) state[base * C] = (tile)[5]; return; }

__device__ __forceinline__ uint4 ldq(const char* p) { return *reinterpret_cast<const uint4*>(p); }

// Host weights FP16 [N][K] -> E4M3 in FM layout. Same scale, same optional K permutation for layers fed from
// registers and same optional second term as pack_e4m3 (fp8.cuh).
__global__ void pack_e4m3_fm(const Half* input, Byte* output, Byte* second, int count, int k, float scale, bool permute) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int block = i / (32 * k), r = i % (32 * k);
    int s = r / 1024, pair = (r % 1024) / 512, lane = (r % 512) / 16, e = r % 16;
    int q = 2 * pair + e / 8, n = 32 * block + 8 * q + lane / 4;
    int p = 32 * s + 16 * ((e % 8) / 4) + 4 * (lane % 4) + e % 4;
    int t = p % 16, slot = t % 4;
    int source = permute ? p - t + (t / 4) * 2 + (slot < 2 ? slot : 6 + slot) : p;
    float target = __half2float(input[static_cast<size_t>(n) * k + source]) * scale;
    unsigned code = e4pair(pack(__float2half_rn(target), __float2half_rn(0.f)));
    output[i] = static_cast<Byte>(code);
    if (!second) return;
    float error = (target - __half2float(low_half(f16pair(code)))) * 16.f;
    second[i] = static_cast<Byte>(e4pair(pack(__float2half_rn(error), __float2half_rn(0.f))));
}

// batch4 (fp8.cuh) on FM weights: four neighbouring column tiles (32 output columns from weight row `row`, a
// multiple of 32) over STEPS k steps.
template<int STEPS, int TERMS, class Fragment>
__device__ __forceinline__ void batch4f(unsigned (&d)[4][2], Fragment&& fragment, const QW& w, size_t offset, int row, int k) {
    int lane = threadIdx.x % 32;
    const char* b = reinterpret_cast<const char*>(w.w) + offset + static_cast<size_t>(row) * k + 16 * lane;
    ptrdiff_t second = TERMS == 2 ? w.second - w.w : 0;
    unsigned e[4][2];
    #pragma unroll
    for (int q = 0; q < 4; ++q) d[q][0] = d[q][1] = e[q][0] = e[q][1] = 0;
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        unsigned a[4];
        fragment(s, a);
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            uint4 v = ldq(b + 1024 * s + 512 * pair);
            mma32(d[2 * pair][0], d[2 * pair][1], a[0], a[1], a[2], a[3], v.x, v.y);
            mma32(d[2 * pair + 1][0], d[2 * pair + 1][1], a[0], a[1], a[2], a[3], v.z, v.w);
            if constexpr (TERMS == 2) {
                uint4 u = ldq(b + second + 1024 * s + 512 * pair);
                mma32(e[2 * pair][0], e[2 * pair][1], a[0], a[1], a[2], a[3], u.x, u.y);
                mma32(e[2 * pair + 1][0], e[2 * pair + 1][1], a[0], a[1], a[2], a[3], u.z, u.w);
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

// ---- Group kernels: a weight fragment feeds R row tiles -------------------------------------------------------
//
// With FM weights the kernels above are still bound by the weights: every warp streams all the weights of the
// block through L1 for its 16 pixels (256 bytes of B per MMA). Here a unit of 16 * R consecutive pixels is shared
// by G warps, one per channel group of the feed-forward (G = C / 32, 8 at 512 channels), and each warp applies
// every B fragment it loads to the R row tiles of the unit: R times fewer weight bytes per MMA, and no two warps
// of a unit read the same weights. The group's chain expand -> SiLU -> mid stays in registers (R sets); the mid
// result crosses to the other warps as A fragments in shared memory, exactly as to_fragment produced them, so
// the K permutation of the contract weights still applies.

// batch4f for R row tiles. fragment(r, s, a): A fragment of row tile r, step s.
template<int R, int STEPS, int TERMS, class Fragment>
__device__ __forceinline__ void batchr(unsigned (&d)[R][4][2], Fragment&& fragment, const QW& w, size_t offset, int row, int k) {
    int lane = threadIdx.x % 32;
    const char* b = reinterpret_cast<const char*>(w.w) + offset + static_cast<size_t>(row) * k + 16 * lane;
    ptrdiff_t second = TERMS == 2 ? w.second - w.w : 0;
    unsigned e[TERMS == 2 ? R : 1][4][2];
    #pragma unroll
    for (int r = 0; r < R; ++r) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            d[r][q][0] = d[r][q][1] = 0;
            if constexpr (TERMS == 2) e[r][q][0] = e[r][q][1] = 0;
        }
    }
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        unsigned a[R][4];
        #pragma unroll
        for (int r = 0; r < R; ++r) fragment(r, s, a[r]);
        #pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
#if NR_MID_ABL & 2
            uint4 v = make_uint4(0x30303030u + s, 0x28282828u, 0x30283028u + pair, 0x28302830u);
#else
            uint4 v = ldq(b + 1024 * s + 512 * pair);
#endif
            #pragma unroll
            for (int r = 0; r < R; ++r) {
#if NR_MID_ABL & 1
                d[r][2 * pair][0] ^= a[r][0] + v.x; d[r][2 * pair][1] ^= a[r][1] + v.y;
                d[r][2 * pair + 1][0] ^= a[r][2] + v.z; d[r][2 * pair + 1][1] ^= a[r][3] + v.w;
#else
                mma32(d[r][2 * pair][0], d[r][2 * pair][1], a[r][0], a[r][1], a[r][2], a[r][3], v.x, v.y);
                mma32(d[r][2 * pair + 1][0], d[r][2 * pair + 1][1], a[r][0], a[r][1], a[r][2], a[r][3], v.z, v.w);
#endif
            }
            if constexpr (TERMS == 2) {
                uint4 u = ldq(b + second + 1024 * s + 512 * pair);
                #pragma unroll
                for (int r = 0; r < R; ++r) {
                    mma32(e[r][2 * pair][0], e[r][2 * pair][1], a[r][0], a[r][1], a[r][2], a[r][3], u.x, u.y);
                    mma32(e[r][2 * pair + 1][0], e[r][2 * pair + 1][1], a[r][0], a[r][1], a[r][2], a[r][3], u.z, u.w);
                }
            }
        }
    }
    if constexpr (TERMS == 2) {
        __half2 sixteenth = __float2half2_rn(0.0625f);
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                d[r][q][0] = bits(__hfma2(h2(e[r][q][0]), sixteenth, h2(d[r][q][0])));
                d[r][q][1] = bits(__hfma2(h2(e[r][q][1]), sixteenth, h2(d[r][q][1])));
            }
        }
    }
}

// The unit's rows between global memory and its shared tile, by all G warps of the unit, 128 contiguous bytes per
// instruction. `words`: 4-byte words in the unit; rows past `valid` read as zero and are not written.
template<int C, int G>
__device__ __forceinline__ void unit_in(Byte* tile, const Byte* global, int words, int valid, int member) {
    #pragma unroll 4
    for (int i = member * 32 + threadIdx.x % 32; i < words; i += 32 * G) {
        *reinterpret_cast<unsigned*>(tile + 4 * i) = i / (C / 4) < valid ? *reinterpret_cast<const unsigned*>(global + 4 * i) : 0u;
    }
}
template<int C, int G>
__device__ __forceinline__ void unit_out(const Byte* tile, Byte* global, int words, int valid, int member) {
    #pragma unroll 4
    for (int i = member * 32 + threadIdx.x % 32; i < words; i += 32 * G) {
        if (i / (C / 4) < valid) *reinterpret_cast<unsigned*>(global + 4 * i) = *reinterpret_cast<const unsigned*>(tile + 4 * i);
    }
}

// state columns [32t, 32t+32) of the R row tiles: state = E4M3(state * gain + d * inverse), in the shared tile.
template<int C, int R>
__device__ __forceinline__ void residual_tiles(Byte (*x)[16 * C], const unsigned (&d)[R][4][2], const Half* gain, __half2 inverse, int t) {
    int lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        int col = 32 * t + 8 * q + 2 * j;
        __half2 scale = h2(word(gain + col));
        #pragma unroll
        for (int r = 0; r < R; ++r) {
            Byte* c0 = x[r] + g * C + col;
            Byte* c1 = c0 + 8 * C;
            st16(c0, e4pair(bits(__hfma2(h2(f16pair(ld16(c0))), scale, __hmul2(h2(d[r][q][0]), inverse)))));
            st16(c1, e4pair(bits(__hfma2(h2(f16pair(ld16(c1))), scale, __hmul2(h2(d[r][q][1]), inverse)))));
        }
    }
}

// Feed-forward, residual and (when `value` is given) the DWConv value projection, C = 64 to 512.
// CTA: U units of 16 * R pixels, G warps each. Launch with 32 * G * U threads and ceil(rows / (16 * R * U)) CTAs.
template<int C, int R, int U, int TERMS>
__global__ void ffn_g(Byte* state, Byte* value, int rows, QW expand, QW grouped, QW mid, QW contract,
                      const Half* gain, QW value_weight) {
#if NR_HAS_E4
    constexpr int S = C / 32, G = C == 512 ? 8 : C / 32, T = S / G, WORDS = R * 4 * C;
    __shared__ alignas(16) Byte xs[U][R][16 * C];   // state rows
    __shared__ alignas(16) Byte ms[U][R][16 * C];   // mid result as A fragments [s][lane][16 bytes], then the value rows
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    int unit = warp / G, group = warp % G;
    long long base = (static_cast<long long>(blockIdx.x) * U + unit) * (16 * R);
    int valid = static_cast<int>(rows - base < 16 * R ? (rows - base > 0 ? rows - base : 0) : 16 * R);
    Byte (*x)[16 * C] = xs[unit];
    Byte (*m)[16 * C] = ms[unit];
    Byte* origin = state + base * C;
    unit_in<C, G>(x[0], origin, WORDS, valid, group);
    __syncthreads();
    NR_MID_PHASE(1, x[0])
    unsigned d[R][4][2];
    auto from_x = [&](int r, int s, unsigned (&a)[4]) { load_fragment8(a, x[r], C, 32 * s); };
    auto publish = [&](int r, int s) {
        unsigned f[4];
        to_fragment(f, d[r]);
        *reinterpret_cast<uint4*>(m[r] + (s * 32 + lane) * 16) = make_uint4(f[0], f[1], f[2], f[3]);
    };
    if (valid > 0) {
        if constexpr (C == 512) {
            unsigned E[R][2][4], H[R][8][4];
            auto from_e = [&](int r, int s, unsigned (&a)[4]) { a[0] = E[r][s][0]; a[1] = E[r][s][1]; a[2] = E[r][s][2]; a[3] = E[r][s][3]; };
            auto from_h = [&](int r, int s, unsigned (&a)[4]) { a[0] = H[r][s][0]; a[1] = H[r][s][1]; a[2] = H[r][s][2]; a[3] = H[r][s][3]; };
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                batchr<R, 16, TERMS>(d, from_x, expand, 0, 32 * (2 * group + t), C);
                #pragma unroll
                for (int r = 0; r < R; ++r) { finish<false>(d[r], both(expand.inverse)); to_fragment(E[r][t], d[r]); }
            }
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                batchr<R, 2, TERMS>(d, from_e, grouped, group * 256 * 64, 32 * t, 64);
                #pragma unroll
                for (int r = 0; r < R; ++r) { finish<true>(d[r], both(grouped.inverse)); to_fragment(H[r][t], d[r]); }
            }
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                batchr<R, 8, TERMS>(d, from_h, mid, group * 64 * 256, 32 * t, 256);
                #pragma unroll
                for (int r = 0; r < R; ++r) { finish<false>(d[r], both(mid.inverse)); publish(r, 2 * group + t); }
            }
        } else {
            unsigned H[R][4][4];
            auto from_h = [&](int r, int s, unsigned (&a)[4]) { a[0] = H[r][s][0]; a[1] = H[r][s][1]; a[2] = H[r][s][2]; a[3] = H[r][s][3]; };
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                batchr<R, S, TERMS>(d, from_x, expand, group * 128 * C, 32 * t, C);
                #pragma unroll
                for (int r = 0; r < R; ++r) { finish<true>(d[r], both(expand.inverse)); to_fragment(H[r][t], d[r]); }
            }
            batchr<R, 4, TERMS>(d, from_h, mid, group * 32 * 128, 0, 128);
            #pragma unroll
            for (int r = 0; r < R; ++r) { finish<false>(d[r], both(mid.inverse)); publish(r, group); }
        }
    }
    __syncthreads();
    NR_MID_PHASE(2, m[0])
    // Contract and residual: this warp's T column batches, the new state replacing the old one in the tile.
    auto from_m = [&](int r, int s, unsigned (&a)[4]) {
        uint4 f = *reinterpret_cast<const uint4*>(m[r] + (s * 32 + lane) * 16);
        a[0] = f.x; a[1] = f.y; a[2] = f.z; a[3] = f.w;
    };
    if (valid > 0) {
        #pragma unroll
        for (int tt = 0; tt < T; ++tt) {
            batchr<R, S, TERMS>(d, from_m, contract, 0, 32 * (group * T + tt), C);
            residual_tiles<C, R>(x, d, gain, both(contract.inverse), group * T + tt);
        }
    }
    __syncthreads();
    NR_MID_PHASE(3, x[0])
    unit_out<C, G>(x[0], origin, WORDS, valid, group);
    if (!value) return;
    if (valid > 0) {
        __half2 inverse = both(value_weight.inverse);
        #pragma unroll
        for (int tt = 0; tt < T; ++tt) {
            int t = group * T + tt;
            batchr<R, S, TERMS>(d, from_x, value_weight, 0, 32 * t, C);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    Byte* c0 = m[r] + g * C + 32 * t + 8 * q + 2 * j;
                    st16(c0, e4pair(scaled(d[r][q][0], inverse)));
                    st16(c0 + 8 * C, e4pair(scaled(d[r][q][1], inverse)));
                }
            }
        }
    }
    __syncthreads();
    unit_out<C, G>(m[0], value + base * C, WORDS, valid, group);
#endif
}

// Depthwise 3x3 of the E4M3 value field (FP16 taps and accumulation, zero padding), E4M3 output projection,
// residual; C = 64 to 512, same units as ffn_g. taps: FP16 [9][C]. A lane keeps the same four channels for the
// whole kernel, so its 18 tap words are loaded once; one value load per tap and pixel remains.
// UP (0, or the number of E4M3 terms of its weights: 1, 2): the up linear of the finer level (C -> C / 2, `up`:
// fragment-major) is applied to the block's output as well, FP16 [pixels][C / 2] into `low` (what up_linear_e4
// writes): the level change is not a pass of its own. The result is staged in the convolution tile, which is
// free by then. FM: `low` in fragment order (fragment_channel32, C = 64), as duo32.cuh reads it.
template<int C, int R, int U, int TERMS, int UP, bool FM>
__device__ __forceinline__ void dw_g_body(Byte* state, const Byte* value, int width, int height, const Half* taps, QW project, const Half* gain,
                     QW up, Half* low, int start) {   // start: index of the launch's first CTA in the field
#if NR_HAS_E4
    constexpr int S = C / 32, G = C == 512 ? 8 : C / 32, T = S / G, WORDS = R * 4 * C;
    constexpr int P = C / 4;                    // 4-byte words per pixel
    constexpr int NB = P >= 32 ? P / 32 : 1;    // channel blocks of 32 words
    constexpr int PER = P >= 32 ? 1 : 32 / P;   // pixels per warp instruction (two at 64 channels)
    constexpr int SPLIT = G / NB;               // warps sharing the pixels of one channel block
    __shared__ alignas(16) Byte xs[U][R][16 * C];   // state rows
    __shared__ alignas(16) Byte cs[U][R][16 * C];   // convolution result
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    int unit = warp / G, group = warp % G, rows = width * height;
    int base = ((start + blockIdx.x) * U + unit) * (16 * R);
    int valid = rows - base < 16 * R ? (rows - base > 0 ? rows - base : 0) : 16 * R;
    Byte (*x)[16 * C] = xs[unit];
    Byte (*conv)[16 * C] = cs[unit];
    Byte* origin = state + static_cast<size_t>(base) * C;
    unit_in<C, G>(x[0], origin, WORDS, valid, group);
    if (valid > 0) {
        int channel = 4 * (P >= 32 ? (group % NB) * 32 + lane : lane % P), share = group / NB;
        __half2 tap[9][2];
        #pragma unroll
        for (int n = 0; n < 9; ++n) {
            tap[n][0] = h2(word(taps + n * C + channel));
            tap[n][1] = h2(word(taps + n * C + channel + 2));
        }
        // A lane walks a run of consecutive pixels and keeps the converted values of the two columns it has
        // already read: three loads and six conversions per pixel instead of nine and eighteen. Taps outside the
        // field are zeros in the sum (exact: the sum is the same as with those terms left out). The loop is
        // unrolled, so the loads of a run are issued ahead of their use (measured: 0.07 ms of the frame).
        constexpr int RUN = 16 * R / (SPLIT * PER);
        const int first = (share * PER + (P >= 32 ? 0 : lane / P)) * RUN;
        const __half2 zero = __float2half2_rn(0.f);
        __half2 left[3][2], centre[3][2], right[3][2];
        auto column = [&](__half2 (&col)[3][2], const Byte* v, int px, int py, int dx) {
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                unsigned codes = 0;
                if (px + dx >= 0 && px + dx < width && py + dy >= 0 && py + dy < height) {
                    codes = *reinterpret_cast<const unsigned*>(v + (dy * width + dx) * C);
                }
                col[dy + 1][0] = h2(f16pair(codes));
                col[dy + 1][1] = h2(f16pair(codes >> 16));
            }
        };
        int px = base % width + first, py = base / width;
        while (px >= width) { px -= width; ++py; }
        #pragma unroll
        for (int it = 0; it < RUN; ++it) {
            int pixel = first + it;
            __half2 low = zero, high = zero;
            if (pixel < valid) {
                const Byte* v = value + static_cast<size_t>(base + pixel) * C + channel;
                if (it == 0 || px == 0) {
                    column(left, v, px, py, -1);
                    column(centre, v, px, py, 0);
                } else {
                    #pragma unroll
                    for (int n = 0; n < 3; ++n) {
                        left[n][0] = centre[n][0]; left[n][1] = centre[n][1];
                        centre[n][0] = right[n][0]; centre[n][1] = right[n][1];
                    }
                }
                column(right, v, px, py, 1);
                #pragma unroll
                for (int n = 0; n < 3; ++n) {
                    low = __hfma2(tap[3 * n][0], left[n][0], low);
                    high = __hfma2(tap[3 * n][1], left[n][1], high);
                    low = __hfma2(tap[3 * n + 1][0], centre[n][0], low);
                    high = __hfma2(tap[3 * n + 1][1], centre[n][1], high);
                    low = __hfma2(tap[3 * n + 2][0], right[n][0], low);
                    high = __hfma2(tap[3 * n + 2][1], right[n][1], high);
                }
            }
            *reinterpret_cast<unsigned*>(conv[0] + pixel * C + channel) = e4pair(bits(low)) | e4pair(bits(high)) << 16;
            if (++px == width) { px = 0; ++py; }
        }
    }
    __syncthreads();
    NR_MID_PHASE(1, conv[0])
    if (valid > 0) {
        unsigned d[R][4][2];
        auto from_conv = [&](int r, int s, unsigned (&a)[4]) { load_fragment8(a, conv[r], C, 32 * s); };
        #pragma unroll
        for (int tt = 0; tt < T; ++tt) {
            batchr<R, S, TERMS>(d, from_conv, project, 0, 32 * (group * T + tt), C);
            residual_tiles<C, R>(x, d, gain, both(project.inverse), group * T + tt);
        }
    }
    __syncthreads();
    NR_MID_PHASE(2, x[0])
    // (UP: nothing reads the state afterwards, but leaving this write out gained nothing: measured.)
    unit_out<C, G>(x[0], origin, WORDS, valid, group);
    if constexpr (UP) {
        if (valid > 0 && group < S / 2) {
            const int g = lane / 4, j = lane % 4;
            unsigned d[R][4][2];
            auto from_x = [&](int r, int s, unsigned (&a)[4]) { load_fragment8(a, x[r], C, 32 * s); };
            batchr<R, S, UP>(d, from_x, up, 0, 32 * group, C);
            const __half2 inverse = both(up.inverse);
            #pragma unroll
            for (int r = 0; r < R; ++r) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    Half* cell = reinterpret_cast<Half*>(conv[r]) + g * (C / 2) + 32 * group + (FM ? 8 * j + 2 * q : 8 * q + 2 * j);
                    put_word(cell, scaled(d[r][q][0], inverse));
                    put_word(cell + 8 * (C / 2), scaled(d[r][q][1], inverse));
                }
            }
        }
        __syncthreads();
        unit_out<C, G>(conv[0], reinterpret_cast<Byte*>(low) + static_cast<size_t>(base) * C, WORDS, valid, group);
    }
#endif
}
// r5/tune-var: the kernel, and the instantiations with a register limit of their own in the sm_120 image (regs.cuh).
template<int C, int R, int U, int TERMS, int UP = 0, bool FM = false>
__global__ void dw_g(Byte* state, const Byte* value, int width, int height, const Half* taps, QW project, const Half* gain, QW up, Half* low, int start) { dw_g_body<C, R, U, TERMS, UP, FM>(state, value, width, height, taps, project, gain, up, low, start); }
template<> __global__ NR_REGS(112) void dw_g<256, 4, 1, 1, 2, false>(Byte* state, const Byte* value, int width, int height, const Half* taps, QW project, const Half* gain, QW up, Half* low, int start) { dw_g_body<256, 4, 1, 1, 2, false>(state, value, width, height, taps, project, gain, up, low, start); }

// Launch shapes measured on the RTX 5060 (swarm/mid/REPORT.md): row tiles per unit (R) and units per CTA (U).
// Shared memory per CTA is 2 * U * R * 16 * C bytes and must stay under 48 KB.
// dw_g: R * 10 + U per channel count. -DNR_DWS_<C>=... overrides, for tuning builds.
#ifndef NR_DWS_64
#define NR_DWS_64 22
#endif
#ifndef NR_DWS_128
#define NR_DWS_128 21
#endif
#ifndef NR_DWS_256
#define NR_DWS_256 41
#endif
#ifndef NR_DWS_512
#define NR_DWS_512 21
#endif
template<int C> struct MidShape {
    static constexpr int groups = C == 512 ? 8 : C / 32;
    static constexpr int ffn_r = C == 256 ? 4 : 2, ffn_u = C == 64 ? 2 : 1;
    static constexpr int dw_code = C == 64 ? NR_DWS_64 : C == 128 ? NR_DWS_128 : C == 256 ? NR_DWS_256 : NR_DWS_512;
    static constexpr int dw_r = dw_code / 10, dw_u = dw_code % 10;
};
