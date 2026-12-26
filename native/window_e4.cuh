// V1 window-attention block of 64 to 512 channels in one kernel, SM89+ (follows NATIVE N9).
//   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 for every product: feed-forward, QKV, Q.K, P.V, projection.
// Accumulation is FP16 everywhere (R3). One CTA per shifted window. The state is read once (gather) and written
// once (scatter); nothing else touches global memory except weights and the bias table.
//
//   gather -> feed-forward + residual -> HC heads at a time: QKV, normalise, Q.K + bias, weights, P.V
//          -> projection + residual -> scatter
//
// What the measurements on the RTX 5060 said, in the order they were found (swarm/window/REPORT.md):
// 1. Weights are read once per window, not once per 16 tokens. A "unit" is 32 output columns; one warp computes
//    a unit for R row tiles (16 * R tokens) from one pass over its weights, so each B word feeds R MMAs. With one
//    pass per 16 tokens the stream of weights from L2 bounded the block (4.1 ms for the eight blocks, 1.3 ms with
//    the weight reads aliased to one L1 line).
// 2. Weights are repacked in the order a warp consumes them (repack_units): one 16-byte load per lane holds its B
//    words of two k steps, and the warp's 32 loads are 512 contiguous bytes. Row-major weights cost two 4-byte
//    loads per column tile and step, each touching 8 rows.
// 3. Shared tiles have a row stride of 16 mod 128 bytes. With a stride that is a multiple of 128 the 16 rows of an
//    ldmatrix and the 8 rows of a fragment store fall on the same banks (2.31 ms -> 1.70 ms for the eight blocks).
// 4. Everything in shared memory is in fragment order (below), so a residual is one ldmatrix and four word
//    stores, and keys, values and bias are laid out for one 8 or 16-byte load per lane.
//
// Fragment order: within each 16 columns, byte 4j + b of a row holds column 2j + b (b < 2) or 8 + 2j + b - 2.
// That is what to_fragment (fp8.cuh) builds from four neighbouring accumulator tiles, and what ldmatrix hands back
// as an A fragment. The weights that consume such a tile have their K axis in the same order (repack_units, or
// quantize(permute) for the ones that were already chained in registers).
//
// Shared memory: X [64][C] state, T [64][C] scratch (feed-forward middle, then Q, then the attention result),
// keys [64 tokens][32 * HC] and values [32 * HC channels][64 tokens] for HC heads at a time.

// Position of token `t` on the k axis of an A fragment built by to_fragment from four neighbouring column tiles.
__device__ __forceinline__ int fragment_slot(int t) { return (t & ~15) | ((t & 6) << 1) | ((t & 8) >> 2) | (t & 1); }

// Sum of squares of this lane's 16 values of one row (four tiles), completed over the four lanes of the row.
__device__ __forceinline__ float row_squares(const unsigned (&d)[4][2], int h) {
    __half2 s = __hmul2(h2(d[0][h]), h2(d[0][h]));
    #pragma unroll
    for (int q = 1; q < 4; ++q) s = __hfma2(h2(d[q][h]), h2(d[q][h]), s);
    float f = __half2float(__low2half(s)) + __half2float(__high2half(s));
    f += __shfl_xor_sync(0xffffffffu, f, 1);
    f += __shfl_xor_sync(0xffffffffu, f, 2);
    return f;
}

// d (FP16, true scale) -> d / max(|row|, 2^-7) * scale, both rows of the lane.
__device__ __forceinline__ void normalise_rows(unsigned (&d)[4][2], float scale) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        float r = fminf(rsqrtf(row_squares(d, h)), 128.f) * scale;
        __half2 factor = __float2half2_rn(r);
        #pragma unroll
        for (int q = 0; q < 4; ++q) d[q][h] = bits(__hmul2(h2(d[q][h]), factor));
    }
}

// The checkpoint's attention weight (attention_exp_half, window form) on two scores at once. `ramp` is
// score * 0.044921875 + 1.30078125; the bias table is stored with that slope and offset applied (repack_bias).
__device__ __forceinline__ unsigned attention_weight2(__half2 ramp) {
    ramp = __hmin2(__hmax2(ramp, __float2half2_rn(1.03125f)), __float2half2_rn(1.5693359375f));
    return (bits(ramp) & 0x03ff03ffu) << 5;
}

// Weights of the units, repacked so that one 16-byte load per lane is that lane's B words of two k steps and the
// warp's 32 loads are 512 contiguous bytes:  [unit][step pair][column tile][lane][step 0: b0 b1, step 1: b0 b1].
// `permute`: the K axis goes to fragment order (for weights whose operand tile is in fragment order and whose K
// axis is still in column order).
__global__ void repack_units(const Byte* input, Byte* output, int count, int k, bool permute) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int n = i / k, kk = i % k;
    if (permute) kk = fragment_slot(kk);
    int step = kk / 32, r = kk % 32;
    int lane = 4 * (n % 8) + (r % 16) / 4;
    size_t at = (((static_cast<size_t>(n / 32) * (k / 64) + step / 2) * 4 + n % 32 / 8) * 32 + lane) * 16 + (step % 2) * 8 + (r / 16) * 4 + r % 4;
    output[at] = input[i];
}

// Bias [head][64][64] -> [head][row tile][i][lane][n = 2i: row g, row g + 8; n = 2i + 1: row g, row g + 8], each
// entry the two columns 8n + 2j and 8n + 2j + 1, as bias * slope + offset of the weight function.
__global__ void repack_bias(const Half* input, Half* output, int count) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= count) return;
    int half_index = o % 2, w = o / 2 % 4, lane = o / 8 % 32, i = o / 256 % 4, m = o / 1024 % 4, head = o / 4096;
    int n = 2 * i + w / 2, row = 16 * m + lane / 4 + 8 * (w % 2), col = 8 * n + 2 * (lane % 4) + half_index;
    output[o] = __float2half_rn(__half2float(input[(head * 64 + row) * 64 + col]) * 0.044921875f + 1.30078125f);
}

// NR_WIN_ABL (bench only): ablation bits for unit_mma. 1 no MMA, 2 constant B.
#ifndef NR_WIN_ABL
#define NR_WIN_ABL 0
#endif
// One unit (32 output columns) for R row tiles over STEPS k steps (STEPS even); `unit` counts 32-row units from
// the start of the repacked tensor. fragment(m, s, a) supplies the A fragment of row tile m and step s.
template<int R, int STEPS, class Fragment>
__device__ __forceinline__ void unit_mma(unsigned (&d)[R][4][2], Fragment&& fragment, const QW& w, size_t unit) {
    int lane = threadIdx.x % 32;
    const uint4* b = reinterpret_cast<const uint4*>(w.w) + unit * (STEPS / 2) * 4 * 32 + lane;
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        #pragma unroll
        for (int m = 0; m < R; ++m) d[m][q][0] = d[m][q][1] = 0;
    }
    #pragma unroll
    for (int p = 0; p < STEPS / 2; ++p) {
        unsigned a[R][2][4];
        #pragma unroll
        for (int m = 0; m < R; ++m) {
            fragment(m, 2 * p, a[m][0]);
            fragment(m, 2 * p + 1, a[m][1]);
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
#if NR_WIN_ABL & 2
            uint4 v = make_uint4(0x30303030u + p, 0x28282828u, 0x30283028u + q, 0x28302830u);
#else
            uint4 v = b[(p * 4 + q) * 32];
#endif
            #pragma unroll
            for (int m = 0; m < R; ++m) {
#if NR_WIN_ABL & 1
                d[m][q][0] ^= a[m][0][0] + v.x; d[m][q][1] ^= a[m][0][1] + v.y;
                d[m][q][0] ^= a[m][1][2] + v.z; d[m][q][1] ^= a[m][1][3] + v.w;
#else
                mma32(d[m][q][0], d[m][q][1], a[m][0][0], a[m][0][1], a[m][0][2], a[m][0][3], v.x, v.y);
                mma32(d[m][q][0], d[m][q][1], a[m][1][0], a[m][1][1], a[m][1][2], a[m][1][3], v.z, v.w);
#endif
            }
        }
    }
}

// Four column tiles of one row tile as E4M3 fragment words at byte column `col` of a [..][stride] tile.
__device__ __forceinline__ void store_fragment(Byte* tile, int stride, int row_tile, int col, const unsigned (&d)[4][2]) {
    int lane = threadIdx.x % 32;
    unsigned f[4];
    to_fragment(f, d);
    Byte* p = tile + (16 * row_tile + lane / 4) * stride + col + 4 * (lane % 4);
    *reinterpret_cast<unsigned*>(p) = f[0];
    *reinterpret_cast<unsigned*>(p + 8 * stride) = f[1];
    *reinterpret_cast<unsigned*>(p + 16) = f[2];
    *reinterpret_cast<unsigned*>(p + 8 * stride + 16) = f[3];
}

// x[rows of row_tile][unit at byte column col] = E4M3(x * gain + d * inverse); x is in fragment order.
// scale[q]: this lane's gain pair of column tile q.
__device__ __forceinline__ void residual_store(Byte* x, int stride, int row_tile, int col, unsigned (&d)[4][2],
                                               const __half2 (&scale)[4], __half2 inverse) {
    unsigned old[4];
    load_fragment8(old, x + row_tile * 16 * stride, stride, col);
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        // old[0], old[1]: rows g and g + 8, column tiles 0 (low half) and 1 (high half); old[2], old[3]: tiles 2, 3.
        unsigned x0 = old[q & 2] >> (16 * (q & 1)), x1 = old[(q & 2) + 1] >> (16 * (q & 1));
        d[q][0] = bits(__hfma2(h2(f16pair(x0 & 0xffffu)), scale[q], __hmul2(h2(d[q][0]), inverse)));
        d[q][1] = bits(__hfma2(h2(f16pair(x1 & 0xffffu)), scale[q], __hmul2(h2(d[q][1]), inverse)));
    }
    __syncwarp();
    store_fragment(x, stride, row_tile, col, d);
}

// Shared-memory layout: row strides of the state and scratch tiles, the keys and the values. All are 16 mod 128.
template<int C, int HC> struct WindowTiles {
    static constexpr int xs = C + 16, ks = 32 * HC + 16, vs = 80;
    static constexpr int bytes = 2 * 64 * xs + 64 * ks + 32 * HC * vs;
};

// 16 bytes of a state row between column order (global memory) and fragment order (shared memory).
__device__ __forceinline__ uint4 to_fragment_order(uint4 n) {
    return make_uint4((n.x & 0xffffu) | (n.z << 16), (n.x >> 16) | (n.z & 0xffff0000u),
                      (n.y & 0xffffu) | (n.w << 16), (n.y >> 16) | (n.w & 0xffff0000u));
}
__device__ __forceinline__ uint4 to_column_order(uint4 f) {
    return make_uint4((f.x & 0xffffu) | (f.y << 16), (f.z & 0xffffu) | (f.w << 16),
                      (f.x >> 16) | (f.y & 0xffff0000u), (f.z >> 16) | (f.w & 0xffff0000u));
}

// WARPS warps per window; R row tiles per unit job (the 4 / R row groups of a unit are separate jobs);
// HC heads per attention chunk. `wbias`: repack_bias.
template<int C, int WARPS, int R, int HC>
__global__ void window_cta_e4(Byte* state, Windows geometry, QW expand, QW grouped, QW mid, QW contract,
                              const Half* ffn_gain, QW qkv, const Half* temperature, const Half* wbias,
                              QW project, const Half* gain) {
#if NR_HAS_E4
    constexpr int S = C / 32, HEADS = C / 32, NG = 4 / R;
    constexpr int XS = WindowTiles<C, HC>::xs, KS = WindowTiles<C, HC>::ks, VS = WindowTiles<C, HC>::vs;
    extern __shared__ __align__(16) Byte window_shared[];
    Byte* const X = window_shared;
    Byte* const T = X + 64 * XS;
    Byte* const keys = T + 64 * XS;
    Byte* const values = keys + 64 * KS;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int window = blockIdx.x;

    // Gather, 16 bytes per thread: a warp reads 512 contiguous bytes wherever the pixels are neighbours.
    for (int i = threadIdx.x; i < 4 * C; i += 32 * WARPS) {
        int token = i / (C / 16), chunk = i % (C / 16);
        int pixel = window_pixel(geometry, window, token);
        uint4 v = make_uint4(0, 0, 0, 0);
        if (pixel >= 0) v = to_fragment_order(*reinterpret_cast<const uint4*>(state + static_cast<size_t>(pixel) * C + 16 * chunk));
        *reinterpret_cast<uint4*>(X + token * XS + 16 * chunk) = v;
    }
    __syncthreads();

    unsigned d[R][4][2];
    // This lane's gain pairs of a unit's four column tiles.
    auto gains = [&](__half2 (&scale)[4], const Half* table, int unit) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) scale[q] = h2(word(table + 32 * unit + 8 * q + 2 * j));
    };

    // Feed-forward.
    if constexpr (C == 512) {
        // Split form: expand 512 -> 512 into T, then eight groups 64 -> 256 -> 64 in place.
        #pragma unroll 1
        for (int job = warp; job < 16 * NG; job += WARPS) {
            int t = job / NG, r0 = (job % NG) * R;
            auto from_x = [&](int m, int s, unsigned (&a)[4]) { load_fragment8(a, X + (r0 + m) * 16 * XS, XS, 32 * s); };
            unit_mma<R, S>(d, from_x, expand, t);
            #pragma unroll
            for (int m = 0; m < R; ++m) {
                finish<false>(d[m], both(expand.inverse));
                store_fragment(T, XS, r0 + m, 32 * t, d[m]);
            }
        }
        __syncthreads();
        // Two row tiles per job: the 256-wide tensor of the job stays in registers.
        #pragma unroll 1
        for (int job = warp; job < 16; job += WARPS) {
            int group = job / 2, r0 = (job % 2) * 2;
            unsigned e[2][4][2], H[2][8][4];
            auto from_t = [&](int m, int s, unsigned (&a)[4]) { load_fragment8(a, T + (r0 + m) * 16 * XS, XS, 64 * group + 32 * s); };
            auto from_h = [&](int m, int s, unsigned (&a)[4]) { a[0] = H[m][s][0]; a[1] = H[m][s][1]; a[2] = H[m][s][2]; a[3] = H[m][s][3]; };
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                unit_mma<2, 2>(e, from_t, grouped, group * 8 + t);
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    finish<true>(e[m], both(grouped.inverse));
                    to_fragment(H[m][t], e[m]);
                }
            }
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                unit_mma<2, 8>(e, from_h, mid, group * 2 + t);
                #pragma unroll
                for (int m = 0; m < 2; ++m) {
                    finish<false>(e[m], both(mid.inverse));
                    store_fragment(T, XS, r0 + m, 64 * group + 32 * t, e[m]);
                }
            }
        }
    } else {
        // One job per group and row group: expand C -> 128 into registers, SiLU, 128 -> 32 into T.
        #pragma unroll 1
        for (int job = warp; job < (C / 32) * NG; job += WARPS) {
            int group = job / NG, r0 = (job % NG) * R;
            unsigned H[R][4][4];
            auto from_x = [&](int m, int s, unsigned (&a)[4]) { load_fragment8(a, X + (r0 + m) * 16 * XS, XS, 32 * s); };
            auto from_h = [&](int m, int s, unsigned (&a)[4]) { a[0] = H[m][s][0]; a[1] = H[m][s][1]; a[2] = H[m][s][2]; a[3] = H[m][s][3]; };
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                unit_mma<R, S>(d, from_x, expand, group * 4 + t);
                #pragma unroll
                for (int m = 0; m < R; ++m) {
                    finish<true>(d[m], both(expand.inverse));
                    to_fragment(H[m][t], d[m]);
                }
            }
            unit_mma<R, 4>(d, from_h, mid, group);
            #pragma unroll
            for (int m = 0; m < R; ++m) {
                finish<false>(d[m], both(mid.inverse));
                store_fragment(T, XS, r0 + m, 32 * group, d[m]);
            }
        }
    }
    __syncthreads();
    // Contract and residual, X updated in place (a job only rewrites its own columns and rows).
    #pragma unroll 1
    for (int job = warp; job < S * NG; job += WARPS) {
        int t = job / NG, r0 = (job % NG) * R;
        auto from_t = [&](int m, int s, unsigned (&a)[4]) { load_fragment8(a, T + (r0 + m) * 16 * XS, XS, 32 * s); };
        unit_mma<R, S>(d, from_t, contract, t);
        __half2 scale[4];
        gains(scale, ffn_gain, t);
        #pragma unroll
        for (int m = 0; m < R; ++m) residual_store(X, XS, r0 + m, 32 * t, d[m], scale, both(contract.inverse));
    }
    __syncthreads();

    // Attention, HC heads at a time.
    const __half2 qkv_inverse = both(qkv.inverse);
    #pragma unroll 1
    for (int h0 = 0; h0 < HEADS; h0 += HC) {
        // QKV units: Q into T (the head's 32 columns), K and transposed V into the chunk tiles.
        #pragma unroll 1
        for (int job = warp; job < 3 * HC * NG; job += WARPS) {
            int unit = job / NG, r0 = (job % NG) * R, local_head = unit / 3, kind = unit % 3, head = h0 + local_head;
            auto from_x = [&](int m, int s, unsigned (&a)[4]) { load_fragment8(a, X + (r0 + m) * 16 * XS, XS, 32 * s); };
            unit_mma<R, S>(d, from_x, qkv, head * 3 + kind);
            #pragma unroll
            for (int m = 0; m < R; ++m) {
                finish<false>(d[m], qkv_inverse);
                if (kind == 0) {
                    // Q: normalised, times the head's temperature.
                    normalise_rows(d[m], __half2float(temperature[head]));
                    store_fragment(T, XS, r0 + m, 32 * head, d[m]);
                } else if (kind == 1) {
                    // K: normalised, times 16 (keeps small components above the E4M3 subnormals); per token
                    // [lane j][b0 b1], so a B fragment is one 8-byte load.
                    normalise_rows(d[m], 16.f);
                    unsigned f[4];
                    to_fragment(f, d[m]);
                    Byte* row = keys + (16 * (r0 + m) + g) * KS + 32 * local_head + 8 * j;
                    *reinterpret_cast<uint2*>(row) = make_uint2(f[0], f[2]);
                    *reinterpret_cast<uint2*>(row + 8 * KS) = make_uint2(f[1], f[3]);
                } else {
                    // V, transposed: per channel [lane j][step 0: b0 b1, step 1: b0 b1] over the token slots.
                    int slot0 = fragment_slot(16 * (r0 + m) + g), slot1 = fragment_slot(16 * (r0 + m) + g + 8);
                    int at0 = (slot0 % 16 / 4) * 16 + (slot0 / 32) * 8 + (slot0 % 32 / 16) * 4 + slot0 % 4;
                    int at1 = (slot1 % 16 / 4) * 16 + (slot1 / 32) * 8 + (slot1 % 32 / 16) * 4 + slot1 % 4;
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        unsigned v0 = e4pair(d[m][q][0]), v1 = e4pair(d[m][q][1]);
                        Byte* column = values + (32 * local_head + 8 * q + 2 * j) * VS;
                        column[at0] = static_cast<Byte>(v0);
                        column[VS + at0] = static_cast<Byte>(v0 >> 8);
                        column[at1] = static_cast<Byte>(v1);
                        column[VS + at1] = static_cast<Byte>(v1 >> 8);
                    }
                }
            }
        }
        __syncthreads();
        // One job per head and row tile: 16 queries against the window's 64 keys, then P.V over Q's place in T.
        #pragma unroll 1
        for (int job = warp; job < 4 * HC; job += WARPS) {
            int local_head = job / 4, m = job % 4, head = h0 + local_head;
            unsigned Q[4];
            load_fragment8(Q, T + m * 16 * XS, XS, 32 * head);
            const uint4* bias = reinterpret_cast<const uint4*>(wbias) + ((head * 4 + m) * 4) * 32 + lane;
            const __half2 slope = __float2half2_rn(0.044921875f / 16.f);
            unsigned W[8][2];
            __half2 sum0 = __float2half2_rn(0.f), sum1 = sum0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint4 offset = bias[i * 32];
                #pragma unroll
                for (int o = 0; o < 2; ++o) {
                    int n = 2 * i + o;
                    uint2 key = *reinterpret_cast<const uint2*>(keys + (8 * n + g) * KS + 32 * local_head + 8 * j);
                    unsigned d0 = 0, d1 = 0;
                    mma32(d0, d1, Q[0], Q[1], Q[2], Q[3], key.x, key.y);
                    W[n][0] = attention_weight2(__hfma2(h2(d0), slope, h2(o ? offset.z : offset.x)));
                    W[n][1] = attention_weight2(__hfma2(h2(d1), slope, h2(o ? offset.w : offset.y)));
                    sum0 = __hadd2(sum0, h2(W[n][0]));
                    sum1 = __hadd2(sum1, h2(W[n][1]));
                }
            }
            float total0 = __half2float(__low2half(sum0)) + __half2float(__high2half(sum0));
            float total1 = __half2float(__low2half(sum1)) + __half2float(__high2half(sum1));
            total0 += __shfl_xor_sync(0xffffffffu, total0, 1);
            total1 += __shfl_xor_sync(0xffffffffu, total1, 1);
            total0 += __shfl_xor_sync(0xffffffffu, total0, 2);
            total1 += __shfl_xor_sync(0xffffffffu, total1, 2);
            // P is scaled by 64 before the E4M3 conversion: a uniform weight, 1/64, is the smallest normal number.
            __half2 inverse0 = __float2half2_rn(64.f / fmaxf(total0, 0.00006103515625f));
            __half2 inverse1 = __float2half2_rn(64.f / fmaxf(total1, 0.00006103515625f));
            unsigned P[2][4], p[4][2];
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    p[q][0] = bits(__hmul2(h2(W[4 * s + q][0]), inverse0));
                    p[q][1] = bits(__hmul2(h2(W[4 * s + q][1]), inverse1));
                }
                to_fragment(P[s], p);
            }
            const __half2 unscale = __float2half2_rn(0.015625f);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint4 value = *reinterpret_cast<const uint4*>(values + (32 * local_head + 8 * q + g) * VS + 16 * j);
                unsigned d0 = 0, d1 = 0;
                mma32(d0, d1, P[0][0], P[0][1], P[0][2], P[0][3], value.x, value.y);
                mma32(d0, d1, P[1][0], P[1][1], P[1][2], P[1][3], value.z, value.w);
                p[q][0] = scaled(d0, unscale);
                p[q][1] = scaled(d1, unscale);
            }
            __syncwarp();   // Q of these rows was loaded by this warp only; its place now takes the result
            store_fragment(T, XS, m, 32 * head, p);
        }
        __syncthreads();
    }

    // Output projection and residual.
    #pragma unroll 1
    for (int job = warp; job < S * NG; job += WARPS) {
        int t = job / NG, r0 = (job % NG) * R;
        auto from_t = [&](int m, int s, unsigned (&a)[4]) { load_fragment8(a, T + (r0 + m) * 16 * XS, XS, 32 * s); };
        unit_mma<R, S>(d, from_t, project, t);
        __half2 scale[4];
        gains(scale, gain, t);
        #pragma unroll
        for (int m = 0; m < R; ++m) residual_store(X, XS, r0 + m, 32 * t, d[m], scale, both(project.inverse));
    }
    __syncthreads();
    for (int i = threadIdx.x; i < 4 * C; i += 32 * WARPS) {
        int token = i / (C / 16), chunk = i % (C / 16);
        int pixel = window_pixel(geometry, window, token);
        if (pixel >= 0) *reinterpret_cast<uint4*>(state + static_cast<size_t>(pixel) * C + 16 * chunk) =
            to_column_order(*reinterpret_cast<const uint4*>(X + token * XS + 16 * chunk));
    }
#endif
}

// Warps per window, row tiles per unit job, heads per attention chunk, as three decimal fields (warps * 100 +
// rows * 10 + heads), tuned on the RTX 5060 at 1080p. -DNR_WS_<C>=... overrides, for tuning builds.
#ifndef NR_WS_64
#define NR_WS_64 421
#endif
#ifndef NR_WS_128
#define NR_WS_128 422
#endif
#ifndef NR_WS_256
#define NR_WS_256 442
#endif
#ifndef NR_WS_512
#define NR_WS_512 844
#endif
template<int CODE> struct WindowShapeOf { static constexpr int warps = CODE / 100, rows = CODE / 10 % 10, heads = CODE % 10; };
template<int C> struct WindowShape : WindowShapeOf<C == 64 ? NR_WS_64 : C == 128 ? NR_WS_128 : C == 256 ? NR_WS_256 : NR_WS_512> {};
