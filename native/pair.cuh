// V1, SM89+: a window block of 64 to 512 channels together with what surrounds it, in one kernel per level
// (follows window_e4.cuh; same tiles, same unit order of the weights, same fragment order in shared memory).
//   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 for every product, FP16 accumulation (R3).
//
//   [2x2 pooling of the finer level + down linear]  ->  window block  ->  [feed-forward + value projection of the
//   DWConv block that follows]  ->  scatter of the state (and of the value field)
//
// IN: 0 the block's input is gathered from its own state; 1 it is the down linear of the 2x2 average of the finer
// level's E4M3 state (C / 2 channels); 2 the same from the FP16 state of the 32-channel level (two-term operand,
// as pool_down_e4<32, 2>); 4 the same from the 2x2 average itself, FP16 [height][width][32], which the 32-channel
// kernel in front wrote (onepass32_e4 MODE 2): 9 MB read instead of 35 MB at 1080p; 5 as 4, of the 16-channel state of
// narrow16.cuh, FP16 [height][width][16]: its two terms are one k step. 3 the decoder merge (below).
// The window must be unshifted for 1, 2, 4 and 5 (encoder blocks are).
// TAIL: the DWConv block's feed-forward, residual and value projection run on the tile the CTA already holds,
// before the scatter: its state pass (ffn_g) and one kernel are gone. dw_g then reads the value field as before.

struct PairHead {
    const void* input;   // IN 1, 2: finer level, [2 * height][2 * width][C / 2]. IN 3: up linear, FP16 [height / 2][width / 2][C]
    QW down, second;     // down linear in unit order, K in fragment order: first and second E4M3 term
    const Half* gain;    // IN 3: skip gain
};
struct PairTail {
    QW expand, grouped, mid, contract, value;   // unit order (repack_units)
    const Half* gain;
    Byte* out;           // value field, [pixels][C]
};

// Feed-forward of one window: X [64][C] in, X * gain + ffn(X) out, T scratch. Ends synchronised.
// RF: row tiles per job of the chained phase (below 512 channels: expand -> SiLU -> mid, the 128-wide middle of RF
// row tiles in registers; at 512 channels: grouped -> SiLU -> mid, 256 wide). With 4 at 256 channels the kernel
// needs more than 255 registers and spills 40 to 128 bytes per thread, and is still faster than with 2 (measured,
// swarm/r3/midwin/REPORT.md): a weight fragment that feeds four row tiles is worth more than the spills cost.
template<int C, int WARPS, int R, int RF>
__device__ __forceinline__ void pair_ffn(Byte* X, Byte* T, const QW& expand, const QW& grouped, const QW& mid,
                                         const QW& contract, const Half* ffn_gain) {
    constexpr int S = C / 32, NG = 4 / R, XS = C + 16;
    const int warp = threadIdx.x / 32, j = threadIdx.x % 4;
    unsigned d[R][4][2];
    if constexpr (C == 512) {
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
        #pragma unroll 1
        for (int job = warp; job < 8 * (4 / RF); job += WARPS) {
            int group = job / (4 / RF), r0 = (job % (4 / RF)) * RF;
            unsigned e[RF][4][2], H[RF][8][4];
            auto from_t = [&](int m, int s, unsigned (&a)[4]) { load_fragment8(a, T + (r0 + m) * 16 * XS, XS, 64 * group + 32 * s); };
            auto from_h = [&](int m, int s, unsigned (&a)[4]) { a[0] = H[m][s][0]; a[1] = H[m][s][1]; a[2] = H[m][s][2]; a[3] = H[m][s][3]; };
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                unit_mma<RF, 2>(e, from_t, grouped, group * 8 + t);
                #pragma unroll
                for (int m = 0; m < RF; ++m) {
                    finish<true>(e[m], both(grouped.inverse));
                    to_fragment(H[m][t], e[m]);
                }
            }
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                unit_mma<RF, 8>(e, from_h, mid, group * 2 + t);
                #pragma unroll
                for (int m = 0; m < RF; ++m) {
                    finish<false>(e[m], both(mid.inverse));
                    store_fragment(T, XS, r0 + m, 64 * group + 32 * t, e[m]);
                }
            }
        }
    } else {
        constexpr int NF = 4 / RF;
        #pragma unroll 1
        for (int job = warp; job < (C / 32) * NF; job += WARPS) {
            int group = job / NF, r0 = (job % NF) * RF;
            unsigned H[RF][4][4], c[RF][4][2];
            auto from_x = [&](int m, int s, unsigned (&a)[4]) { load_fragment8(a, X + (r0 + m) * 16 * XS, XS, 32 * s); };
            auto from_h = [&](int m, int s, unsigned (&a)[4]) { a[0] = H[m][s][0]; a[1] = H[m][s][1]; a[2] = H[m][s][2]; a[3] = H[m][s][3]; };
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                unit_mma<RF, S>(c, from_x, expand, group * 4 + t);
                #pragma unroll
                for (int m = 0; m < RF; ++m) {
                    finish<true>(c[m], both(expand.inverse));
                    to_fragment(H[m][t], c[m]);
                }
            }
            unit_mma<RF, 4>(c, from_h, mid, group);
            #pragma unroll
            for (int m = 0; m < RF; ++m) {
                finish<false>(c[m], both(mid.inverse));
                store_fragment(T, XS, r0 + m, 32 * group, c[m]);
            }
        }
    }
    __syncthreads();
    #pragma unroll 1
    for (int job = warp; job < S * NG; job += WARPS) {
        int t = job / NG, r0 = (job % NG) * R;
        auto from_t = [&](int m, int s, unsigned (&a)[4]) { load_fragment8(a, T + (r0 + m) * 16 * XS, XS, 32 * s); };
        unit_mma<R, S>(d, from_t, contract, t);
        __half2 scale[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) scale[q] = h2(word(ffn_gain + 32 * t + 8 * q + 2 * j));
        #pragma unroll
        for (int m = 0; m < R; ++m) residual_store(X, XS, r0 + m, 32 * t, d[m], scale, both(contract.inverse));
    }
    __syncthreads();
}

// 2x2 average of four words of E4M3 codes.
__device__ __forceinline__ unsigned pool_codes(unsigned a, unsigned b, unsigned c, unsigned d, __half2 quarter) {
    return e4pair(quarter_sum(f16pair(a), f16pair(b), f16pair(c), f16pair(d), quarter)) |
           e4pair(quarter_sum(f16pair(a >> 16), f16pair(b >> 16), f16pair(c >> 16), f16pair(d >> 16), quarter)) << 16;
}

// RQ: row tiles per QKV job (R for the other units). The QKV phase has 3 * HC * 4 / RQ jobs: they should divide
// evenly among the warps, or the phase waits for the warps that got one job more.
// DT: E4M3 terms of the down linear's weights (IN 1, 2). With one term, `head.second` is not read.
template<int C, int WARPS, int R, int RQ, int HC, int IN, bool TAIL, int DT, int RF>
__device__ __forceinline__ void window_pair_e4_body(Byte* state, Windows geometry, QW expand, QW grouped, QW mid, QW contract,
                               const Half* ffn_gain, QW qkv, const Half* temperature, const Half* wbias,
                               QW project, const Half* gain, PairHead head, PairTail tail) {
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
    unsigned d[R][4][2];

    if constexpr (IN == 0) {
        for (int i = threadIdx.x; i < 4 * C; i += 32 * WARPS) {
            int token = i / (C / 16), chunk = i % (C / 16);
            int pixel = window_pixel(geometry, window, token);
            uint4 v = make_uint4(0, 0, 0, 0);
            if (pixel >= 0) v = to_fragment_order(*reinterpret_cast<const uint4*>(state + static_cast<size_t>(pixel) * C + 16 * chunk));
            *reinterpret_cast<uint4*>(X + token * XS + 16 * chunk) = v;
        }
        __syncthreads();
    } else if constexpr (IN == 3) {
        // Decoder merge as the gather: skip * gain + bilinear 2x upsample (align_corners=False) of the up linear,
        // the arithmetic of up_merge_quad<true> (resample.cuh) in the same order.
        const int sw = geometry.width / 2, sh = geometry.height / 2;
        const __half2 near = __float2half2_rn(0.25f), far = __float2half2_rn(0.75f);
        for (int i = threadIdx.x; i < 4 * C; i += 32 * WARPS) {
            int token = i / (C / 16), chunk = i % (C / 16);
            int pixel = window_pixel(geometry, window, token);
            uint4 v = make_uint4(0, 0, 0, 0);
            if (pixel >= 0) {
                int x = pixel % geometry.width, y = pixel / geometry.width;
                int qx = (x + 1) >> 1, qy = (y + 1) >> 1;
                int x0 = max(qx - 1, 0), x1 = min(qx, sw - 1), y0 = max(qy - 1, 0), y1 = min(qy, sh - 1);
                const __half2 wx = (x & 1) ? near : far, wy = (y & 1) ? near : far;
                const char* low = static_cast<const char*>(head.input) + 32 * chunk;
                const char* ta = low + (static_cast<size_t>(y0) * sw + x0) * (2 * C);
                const char* tb = low + (static_cast<size_t>(y0) * sw + x1) * (2 * C);
                const char* tc = low + (static_cast<size_t>(y1) * sw + x0) * (2 * C);
                const char* td = low + (static_cast<size_t>(y1) * sw + x1) * (2 * C);
                const char* gains = reinterpret_cast<const char*>(head.gain) + 32 * chunk;
                uint4 old = *reinterpret_cast<const uint4*>(state + static_cast<size_t>(pixel) * C + 16 * chunk);
                unsigned codes[4] = {old.x, old.y, old.z, old.w}, merged[4];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint4 a = ldq(ta + 16 * h), b = ldq(tb + 16 * h), c = ldq(tc + 16 * h), e = ldq(td + 16 * h), gn = ldq(gains + 16 * h);
                    unsigned wa[4] = {a.x, a.y, a.z, a.w}, wb[4] = {b.x, b.y, b.z, b.w}, wc[4] = {c.x, c.y, c.z, c.w},
                             we[4] = {e.x, e.y, e.z, e.w}, wg[4] = {gn.x, gn.y, gn.z, gn.w};
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        __half2 top = __hfma2(wx, __hsub2(h2(wb[n]), h2(wa[n])), h2(wa[n]));
                        __half2 bottom = __hfma2(wx, __hsub2(h2(we[n]), h2(wc[n])), h2(wc[n]));
                        __half2 up = __hfma2(wy, __hsub2(bottom, top), top);
                        wa[n] = e4pair(bits(__hfma2(h2(f16pair(codes[2 * h + n / 2] >> (16 * (n % 2)))), h2(wg[n]), up)));
                    }
                    merged[2 * h] = wa[0] | wa[1] << 16;
                    merged[2 * h + 1] = wa[2] | wa[3] << 16;
                }
                v = to_fragment_order(make_uint4(merged[0], merged[1], merged[2], merged[3]));
            }
            *reinterpret_cast<uint4*>(X + token * XS + 16 * chunk) = v;
        }
        __syncthreads();
    } else {
        // Pooled operand of the down linear into T, fragment order.
        // IN 5: one k step of operand, applied twice: to the first E4M3 term of the weights and to what it leaves (a unit is
        // read two k steps at a time), so DT is 1 there.
        constexpr int K = IN == 2 || IN == 4 || IN == 5 ? 64 : C / 2;
        const size_t below = static_cast<size_t>(2 * geometry.width) * (C / 2) * (IN == 2 ? 2 : 1);   // bytes per finer row
        if constexpr (IN == 5) {
            const __half2 sixteen = __float2half2_rn(16.f), unit = __float2half2_rn(state_scale);
            for (int token = threadIdx.x; token < 64; token += 32 * WARPS) {
                const int pixel = window_pixel(geometry, window, token);
                uint4 q1 = make_uint4(0, 0, 0, 0), q2 = q1;
                if (pixel >= 0) {
                    const char* p = static_cast<const char*>(head.input) + static_cast<size_t>(pixel) * 32;
                    unsigned one[4], two[4];
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const uint4 a = ldq(p + 16 * h);
                        const unsigned s[4] = {scaled(a.x, unit), scaled(a.y, unit), scaled(a.z, unit), scaled(a.w, unit)};
                        unsigned c1[4], c2[4];
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            c1[n] = e4pair(s[n]);
                            c2[n] = e4pair(bits(__hmul2(__hsub2(h2(s[n]), h2(f16pair(c1[n]))), sixteen)));
                        }
                        one[2 * h] = c1[0] | c1[1] << 16; one[2 * h + 1] = c1[2] | c1[3] << 16;
                        two[2 * h] = c2[0] | c2[1] << 16; two[2 * h + 1] = c2[2] | c2[3] << 16;
                    }
                    q1 = to_fragment_order(make_uint4(one[0], one[1], one[2], one[3]));
                    q2 = to_fragment_order(make_uint4(two[0], two[1], two[2], two[3]));
                }
                *reinterpret_cast<uint4*>(T + token * XS) = q1;
                *reinterpret_cast<uint4*>(T + token * XS + 16) = q2;
            }
        } else if constexpr (IN == 2 || IN == 4) {
            const __half2 quarter = __float2half2_rn(0.25f * state_scale), sixteen = __float2half2_rn(16.f);
            const __half2 unit = __float2half2_rn(state_scale);
            for (int i = threadIdx.x; i < 128; i += 32 * WARPS) {
                int token = i / 2, chunk = i % 2;
                int pixel = window_pixel(geometry, window, token);
                uint4 q1 = make_uint4(0, 0, 0, 0), q2 = q1;
                if (pixel >= 0) {
                    int x = pixel % geometry.width, y = pixel / geometry.width;
                    const char* p = IN == 4 ? static_cast<const char*>(head.input) + static_cast<size_t>(pixel) * 64 + 32 * chunk
                                            : static_cast<const char*>(head.input) + static_cast<size_t>(2 * y) * below + (2 * x) * 64 + 32 * chunk;
                    unsigned one[4], two[4];
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        unsigned s[4];
                        if constexpr (IN == 4) {
                            uint4 a = ldq(p + 16 * h);
                            s[0] = scaled(a.x, unit); s[1] = scaled(a.y, unit); s[2] = scaled(a.z, unit); s[3] = scaled(a.w, unit);
                        } else {
                            uint4 a = ldq(p + 16 * h), b = ldq(p + 64 + 16 * h), c = ldq(p + below + 16 * h), e = ldq(p + below + 64 + 16 * h);
                            s[0] = quarter_sum(a.x, b.x, c.x, e.x, quarter); s[1] = quarter_sum(a.y, b.y, c.y, e.y, quarter);
                            s[2] = quarter_sum(a.z, b.z, c.z, e.z, quarter); s[3] = quarter_sum(a.w, b.w, c.w, e.w, quarter);
                        }
                        unsigned c1[4], c2[4];
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            c1[n] = e4pair(s[n]);
                            c2[n] = e4pair(bits(__hmul2(__hsub2(h2(s[n]), h2(f16pair(c1[n]))), sixteen)));
                        }
                        one[2 * h] = c1[0] | c1[1] << 16; one[2 * h + 1] = c1[2] | c1[3] << 16;
                        two[2 * h] = c2[0] | c2[1] << 16; two[2 * h + 1] = c2[2] | c2[3] << 16;
                    }
                    q1 = to_fragment_order(make_uint4(one[0], one[1], one[2], one[3]));
                    q2 = to_fragment_order(make_uint4(two[0], two[1], two[2], two[3]));
                }
                *reinterpret_cast<uint4*>(T + token * XS + 16 * chunk) = q1;
                *reinterpret_cast<uint4*>(T + token * XS + 32 + 16 * chunk) = q2;
            }
        } else {
            const __half2 quarter = __float2half2_rn(0.25f);
            for (int i = threadIdx.x; i < 4 * (C / 2); i += 32 * WARPS) {
                int token = i / (C / 32), chunk = i % (C / 32);
                int pixel = window_pixel(geometry, window, token);
                uint4 v = make_uint4(0, 0, 0, 0);
                if (pixel >= 0) {
                    int x = pixel % geometry.width, y = pixel / geometry.width;
                    const char* p = static_cast<const char*>(head.input) + static_cast<size_t>(2 * y) * below + (2 * x) * (C / 2) + 16 * chunk;
                    uint4 a = ldq(p), b = ldq(p + C / 2), c = ldq(p + below), e = ldq(p + below + C / 2);
                    v = to_fragment_order(make_uint4(pool_codes(a.x, b.x, c.x, e.x, quarter), pool_codes(a.y, b.y, c.y, e.y, quarter),
                                                     pool_codes(a.z, b.z, c.z, e.z, quarter), pool_codes(a.w, b.w, c.w, e.w, quarter)));
                }
                *reinterpret_cast<uint4*>(T + token * XS + 16 * chunk) = v;
            }
        }
        __syncthreads();
        // Down linear, DT E4M3 terms, into X.
        const __half2 sixteenth = __float2half2_rn(0.0625f), down_inverse = both(head.down.inverse);
        #pragma unroll 1
        for (int job = warp; job < S * NG; job += WARPS) {
            int t = job / NG, r0 = (job % NG) * R;
            auto from_t = [&](int m, int s, unsigned (&a)[4]) { load_fragment8(a, T + (r0 + m) * 16 * XS, XS, IN == 5 ? 0 : 32 * s); };
            unit_mma<R, K / 32>(d, from_t, head.down, t);
            if constexpr (DT == 2) {
                unsigned e[R][4][2];
                unit_mma<R, K / 32>(e, from_t, head.second, t);
                #pragma unroll
                for (int m = 0; m < R; ++m) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        d[m][q][0] = bits(__hfma2(h2(e[m][q][0]), sixteenth, h2(d[m][q][0])));
                        d[m][q][1] = bits(__hfma2(h2(e[m][q][1]), sixteenth, h2(d[m][q][1])));
                    }
                }
            }
            #pragma unroll
            for (int m = 0; m < R; ++m) {
                finish<false>(d[m], down_inverse);
                store_fragment(X, XS, r0 + m, 32 * t, d[m]);
            }
        }
        __syncthreads();
    }

    pair_ffn<C, WARPS, R, RF>(X, T, expand, grouped, mid, contract, ffn_gain);

    // Attention, HC heads at a time (as window_cta_e4).
    const __half2 qkv_inverse = both(qkv.inverse);
    #pragma unroll 1
    for (int h0 = 0; h0 < HEADS; h0 += HC) {
        #pragma unroll 1
        for (int job = warp; job < 3 * HC * (4 / RQ); job += WARPS) {
            int unit = job / (4 / RQ), r0 = (job % (4 / RQ)) * RQ, local_head = unit / 3, kind = unit % 3, hd = h0 + local_head;
            auto from_x = [&](int m, int s, unsigned (&a)[4]) { load_fragment8(a, X + (r0 + m) * 16 * XS, XS, 32 * s); };
            unsigned d[RQ][4][2];
            unit_mma<RQ, S>(d, from_x, qkv, hd * 3 + kind);
            #pragma unroll
            for (int m = 0; m < RQ; ++m) {
                finish<false>(d[m], qkv_inverse);
                if (kind == 0) {
                    normalise_rows(d[m], __half2float(temperature[hd]));
                    store_fragment(T, XS, r0 + m, 32 * hd, d[m]);
                } else if (kind == 1) {
                    normalise_rows(d[m], 16.f);
                    unsigned f[4];
                    to_fragment(f, d[m]);
                    Byte* row = keys + (16 * (r0 + m) + g) * KS + 32 * local_head + 8 * j;
                    *reinterpret_cast<uint2*>(row) = make_uint2(f[0], f[2]);
                    *reinterpret_cast<uint2*>(row + 8 * KS) = make_uint2(f[1], f[3]);
                } else {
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
        #pragma unroll 1
        for (int job = warp; job < 4 * HC; job += WARPS) {
            int local_head = job / 4, m = job % 4, hd = h0 + local_head;
            unsigned Q[4];
            load_fragment8(Q, T + m * 16 * XS, XS, 32 * hd);
            const uint4* bias = reinterpret_cast<const uint4*>(wbias) + ((hd * 4 + m) * 4) * 32 + lane;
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
            __syncwarp();
            store_fragment(T, XS, m, 32 * hd, p);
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
        #pragma unroll
        for (int q = 0; q < 4; ++q) scale[q] = h2(word(gain + 32 * t + 8 * q + 2 * j));
        #pragma unroll
        for (int m = 0; m < R; ++m) residual_store(X, XS, r0 + m, 32 * t, d[m], scale, both(project.inverse));
    }
    __syncthreads();

    if constexpr (TAIL) {
        // The DWConv block that follows: feed-forward and residual, then its value projection into T.
        pair_ffn<C, WARPS, R, RF>(X, T, tail.expand, tail.grouped, tail.mid, tail.contract, tail.gain);
        const __half2 value_inverse = both(tail.value.inverse);
        #pragma unroll 1
        for (int job = warp; job < S * NG; job += WARPS) {
            int t = job / NG, r0 = (job % NG) * R;
            auto from_x = [&](int m, int s, unsigned (&a)[4]) { load_fragment8(a, X + (r0 + m) * 16 * XS, XS, 32 * s); };
            unit_mma<R, S>(d, from_x, tail.value, t);
            #pragma unroll
            for (int m = 0; m < R; ++m) {
                finish<false>(d[m], value_inverse);
                store_fragment(T, XS, r0 + m, 32 * t, d[m]);
            }
        }
        __syncthreads();
    }
    for (int i = threadIdx.x; i < 4 * C; i += 32 * WARPS) {
        int token = i / (C / 16), chunk = i % (C / 16);
        int pixel = window_pixel(geometry, window, token);
        if (pixel >= 0) {
            *reinterpret_cast<uint4*>(state + static_cast<size_t>(pixel) * C + 16 * chunk) =
                to_column_order(*reinterpret_cast<const uint4*>(X + token * XS + 16 * chunk));
            if constexpr (TAIL) {
                *reinterpret_cast<uint4*>(tail.out + static_cast<size_t>(pixel) * C + 16 * chunk) =
                    to_column_order(*reinterpret_cast<const uint4*>(T + token * XS + 16 * chunk));
            }
        }
    }
#endif
}
// r5/tune-var: the kernel, and the instantiations with a register limit of their own in the sm_120 image (regs.cuh).
template<int C, int WARPS, int R, int RQ, int HC, int IN, bool TAIL, int DT = 2, int RF = R>
__global__ void window_pair_e4(Byte* state, Windows geometry, QW expand, QW grouped, QW mid, QW contract, const Half* ffn_gain, QW qkv, const Half* temperature, const Half* wbias, QW project, const Half* gain, PairHead head, PairTail tail) { window_pair_e4_body<C, WARPS, R, RQ, HC, IN, TAIL, DT, RF>(state, geometry, expand, grouped, mid, contract, ffn_gain, qkv, temperature, wbias, project, gain, head, tail); }
template<> __global__ NR_REGS(80) void window_pair_e4<64, 4, 2, 2, 1, 3, true, 2, 2>(Byte* state, Windows geometry, QW expand, QW grouped, QW mid, QW contract, const Half* ffn_gain, QW qkv, const Half* temperature, const Half* wbias, QW project, const Half* gain, PairHead head, PairTail tail) { window_pair_e4_body<64, 4, 2, 2, 1, 3, true, 2, 2>(state, geometry, expand, grouped, mid, contract, ffn_gain, qkv, temperature, wbias, project, gain, head, tail); }
template<> __global__ NR_REGS(152) void window_pair_e4<128, 4, 2, 2, 2, 3, true, 2, 2>(Byte* state, Windows geometry, QW expand, QW grouped, QW mid, QW contract, const Half* ffn_gain, QW qkv, const Half* temperature, const Half* wbias, QW project, const Half* gain, PairHead head, PairTail tail) { window_pair_e4_body<128, 4, 2, 2, 2, 3, true, 2, 2>(state, geometry, expand, grouped, mid, contract, ffn_gain, qkv, temperature, wbias, project, gain, head, tail); }
template<> __global__ NR_REGS(152) void window_pair_e4<128, 4, 2, 2, 2, 1, true, 2, 2>(Byte* state, Windows geometry, QW expand, QW grouped, QW mid, QW contract, const Half* ffn_gain, QW qkv, const Half* temperature, const Half* wbias, QW project, const Half* gain, PairHead head, PairTail tail) { window_pair_e4_body<128, 4, 2, 2, 2, 1, true, 2, 2>(state, geometry, expand, grouped, mid, contract, ffn_gain, qkv, temperature, wbias, project, gain, head, tail); }

// E4M3 weights [N][K] (N a multiple of 32) -> the fragment-major order of batch4f / batchr (mid.cuh).
__global__ void reorder_fm(const Byte* input, Byte* output, int count, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int block = i / (32 * k), r = i % (32 * k);
    int s = r / 1024, pair = (r % 1024) / 512, lane = (r % 512) / 16, e = r % 16;
    int q = 2 * pair + e / 8, n = 32 * block + 8 * q + lane / 4;
    int p = 32 * s + 16 * ((e % 8) / 4) + 4 * (lane % 4) + e % 4;
    output[i] = input[static_cast<size_t>(n) * k + p];
}

// Launch shape of window_pair_e4 as four decimal fields: warps * 1000 + R * 100 + RQ * 10 + HC, tuned on the
// RTX 5060 at 1080p (swarm/r2/midwin/REPORT.md). -DNR_PS_<C>=... overrides, for tuning builds.
#ifndef NR_PS_64
#define NR_PS_64 4221
#endif
#ifndef NR_PS_128
#define NR_PS_128 4222
#endif
#ifndef NR_PS_256
#define NR_PS_256 4442
#endif
#ifndef NR_PS_512
#define NR_PS_512 8444
#endif
template<int CODE> struct PairShapeOf { static constexpr int warps = CODE / 1000, rows = CODE / 100 % 10, qrows = CODE / 10 % 10, heads = CODE % 10; };
template<int C> struct PairShape : PairShapeOf<C == 64 ? NR_PS_64 : C == 128 ? NR_PS_128 : C == 256 ? NR_PS_256 : NR_PS_512> {
    // Row tiles per job of the chained feed-forward phase (pair_ffn RF). -DNR_PF_<C>=... overrides.
#ifndef NR_PF_64
#define NR_PF_64 0
#endif
#ifndef NR_PF_128
#define NR_PF_128 0
#endif
#ifndef NR_PF_256
#define NR_PF_256 0
#endif
#ifndef NR_PF_512
#define NR_PF_512 2
#endif
    static constexpr int frows_code = C == 64 ? NR_PF_64 : C == 128 ? NR_PF_128 : C == 256 ? NR_PF_256 : NR_PF_512;
    static constexpr int frows = frows_code ? frows_code : PairShapeOf<C == 64 ? NR_PS_64 : C == 128 ? NR_PS_128 : C == 256 ? NR_PS_256 : NR_PS_512>::rows;
};
