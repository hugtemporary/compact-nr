// INT8, the levels of 64 to 512 channels (int8.cuh has the numbers and the instruction): the kernels of mid16.cuh, window_pair16 and
// dw16, with every product but the two of the attention on s8 operands. What they read and write is the FP16 path's, byte layout and
// all: either kernel can be exchanged for its FP16 form alone.
//
//   window_pair_i8  as window_pair16, IN 3 (decoder merge) or 5 (pooled operand of the down linear, read by the expand too).
//   dw_i8           as dw16.
//
// Tiles. The state X stays FP16 (A-FM of mid16.cuh). Beside it lies its image, the s8 operand of the next product, written by the
// epilogue that updates X; the feed-forward's middle and the attention's result exist as s8 only. An s8 tile, "A-FM8":
// [row tile][k step of 32][lane][16 bytes], the A fragment of to_fragment8, one unit of 32 output columns = one 16-byte store a lane.
// So a window takes 128 C bytes of X, 64 C of image, 64 C of T, 12 KB a head in flight, all in shared memory: the FP16 kernels keep
// X and T (256 C) of the 128 to 512-channel levels in a global buffer, which costs a card with a small L2 more than the products do.
//
// Weights, "unit order 8": [unit of 32 rows][k step of 32][column tile pair][lane][tile 0: b0 b1, tile 1: b0 b1], k in the operand's
// order (fragment_slot). Unlike repack_units it holds one k step a load, so K = 32 fits (the 64-channel level's down linear).
// Per-column constants (scales, inverse steps, gains) are in the order of the lanes: [unit][j][column tile][2].

__global__ void repack_units8(const Byte* input, Byte* output, int count, int k) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int n = i / k, kk = fragment_slot(i % k), step = kk / 32, r = kk % 32, lane = 4 * (n % 8) + r % 16 / 4, tile = n % 32 / 8;
    output[((static_cast<size_t>(n / 32) * (k / 32) + step) * 2 + tile / 2) * 512 + 16 * lane + 8 * (tile % 2) + 4 * (r / 16) + r % 4] = input[i];
}

struct I8U { const Byte* w; const float* scale; };              // unit order 8; scale in lane order
struct Mid8W { I8U expand, grouped, mid, contract; const Half *in_grouped, *in_mid, *in_contract, *gain; };   // in_*: 1 / (254 step) of that product's operand
struct Mid8Block {                                               // the window block and the tile's entry
    Mid8W ffn;                                                   // IN 5: expand is expand * down
    I8U down;
    const Half *entry, *in_qkv;                                  // entry: natural order, for the gather
};
struct Mid8Attn { I8U qkv, project; const Half *temperature, *bias, *in_project, *gain, *in_next; };          // in_next: the tail's expand
struct Mid8Tail { Mid8W ffn; const Half* in_value; I8U value; Half* out; };
struct Mid8Dw { I8U project, up; const Half *in_project, *in_up; };   // in_project: natural order

__device__ __forceinline__ uint4 lane_order4(const Half* p, int unit) { return reinterpret_cast<const uint4*>(p)[unit * 4 + (threadIdx.x & 3)]; }
__device__ __forceinline__ uint4 fragment8_of(const unsigned (&d)[4][2], const uint4& inverse) {
    const __half2 inv[4] = {h2(inverse.x), h2(inverse.y), h2(inverse.z), h2(inverse.w)};
    return to_fragment8(d, inv);
}

// One unit for R row tiles over STEPS k steps of 32 -> FP16. fragment(m, s): the A fragment.
template<int R, int STEPS, int B, class Fragment>
__device__ __forceinline__ void unit8_(unsigned (&d)[R][4][2], Fragment&& fragment, const I8U& w, int unit) {
    constexpr bool SHORT = STEPS <= 8;
    const uint4* b = reinterpret_cast<const uint4*>(w.w) + static_cast<size_t>(unit) * (STEPS * 64) + (threadIdx.x & 31);
    unsigned acc[R][4][4];
    #pragma unroll
    for (int i = 0; i < 16 * R; ++i) acc[i / 16][i / 4 % 4][i % 4] = SHORT ? i8_start : 0u;
    #pragma unroll 1
    for (int s0 = 0; s0 < STEPS; s0 += B) {
        #pragma unroll
        for (int i = 0; i < B; ++i) {
            const int s = s0 + i;
            uint4 a[R];
            #pragma unroll
            for (int m = 0; m < R; ++m) a[m] = fragment(m, s);
            const uint4 v0 = b[(2 * s) * 32], v1 = b[(2 * s + 1) * 32];
            #pragma unroll
            for (int m = 0; m < R; ++m) {
                mma8(acc[m][0], a[m], v0.x, v0.y);
                mma8(acc[m][1], a[m], v0.z, v0.w);
                mma8(acc[m][2], a[m], v1.x, v1.y);
                mma8(acc[m][3], a[m], v1.z, v1.w);
            }
        }
    }
    const float4* scale = reinterpret_cast<const float4*>(w.scale) + unit * 8 + 2 * (threadIdx.x & 3);
    const float4 s0 = scale[0], s1 = scale[1];
    const float2 by[4] = {make_float2(s0.x, s0.y), make_float2(s0.z, s0.w), make_float2(s1.x, s1.y), make_float2(s1.z, s1.w)};
    // i8_halves_short in one instruction a sum: the scales leave their last four bits empty (i8_unit), so 1.5 * 2^23 * scale is exact.
    float2 start[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) start[q] = make_float2(-12582912.f * by[q].x, -12582912.f * by[q].y);
    #pragma unroll
    for (int m = 0; m < R; ++m) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned x = acc[m][q][2 * h], y = acc[m][q][2 * h + 1];
                if constexpr (SHORT) d[m][q][h] = bits(__floats2half2_rn(fmaf(__uint_as_float(x), by[q].x, start[q].x), fmaf(__uint_as_float(y), by[q].y, start[q].y)));
                else d[m][q][h] = i8_halves(x, y, by[q]);
            }
        }
    }
}
template<int R, int STEPS, class Fragment>
__device__ __forceinline__ void unit8(unsigned (&d)[R][4][2], Fragment&& fragment, const I8U& w, int unit) {
    unit8_<R, STEPS, (STEPS < 8 ? STEPS : 8)>(d, fragment, w, unit);
}

// Eight channels of a token (four words of halves, chunk = channel / 8) as codes into an A-FM8 tile.
__device__ __forceinline__ void fm8_put(uint4* tile, int steps, int token, int chunk, const uint4& v, const uint4& inverse) {
    unsigned short* p = reinterpret_cast<unsigned short*>(tile + ((token >> 4) * steps + (chunk >> 2)) * 32 + 4 * (token & 7)) +
                        2 * ((token >> 3 & 1) + (chunk & 2)) + (chunk & 1);
    const unsigned from[4] = {v.x, v.y, v.z, v.w}, by[4] = {inverse.x, inverse.y, inverse.z, inverse.w};
    #pragma unroll
    for (int i = 0; i < 4; ++i) p[8 * i] = static_cast<unsigned short>(i8_join(i8_code2(from[i], h2(by[i])), 0u));
}

// X = X * gain + d on the FP16 tile, and the image of the new X.
template<int S>   // k steps of 32 in a row tile
__device__ __forceinline__ void residual8(uint4* X, uint4* image, int m, int unit, unsigned (&d)[4][2], const uint4& gain, const uint4& inverse) {
    uint4* p = X + (m * 2 * S + 2 * unit) * 32 + (threadIdx.x & 31);
    const uint4 a = p[0], b = p[32];
    const unsigned old[4][2] = {{a.x, a.y}, {a.z, a.w}, {b.x, b.y}, {b.z, b.w}}, by[4] = {gain.x, gain.y, gain.z, gain.w};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) d[q][h] = bits(__hfma2(h2(old[q][h]), h2(by[q]), h2(d[q][h])));
    }
    p[0] = make_uint4(d[0][0], d[0][1], d[1][0], d[1][1]);
    p[32] = make_uint4(d[2][0], d[2][1], d[3][0], d[3][1]);
    image[(m * S + unit) * 32 + (threadIdx.x & 31)] = fragment8_of(d, inverse);
}

// Feed-forward of the CTA's N row tiles: X * gain + ffn(E), E an A-FM8 tile of SE steps; T scratch. `next`: inverse steps of the
// product that reads the image afterwards. R, RF as pair_ffn16. Ends synchronised.
template<int C, int WARPS, int R, int RF, int SE, int N>
__device__ __forceinline__ void mid8_ffn(uint4* X, uint4* image, uint4* T, const Mid8W& w, const uint4* E, const Half* next) {
    constexpr int S = C / 32, NG = N / R, NF = N / RF;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    if constexpr (C == 512) {
        #pragma unroll 1
        for (int job = warp; job < S * NG; job += WARPS) {
            const int t = job / NG, r0 = (job % NG) * R;
            unsigned d[R][4][2];
            unit8<R, SE>(d, [&](int m, int s) { return E[((r0 + m) * SE + s) * 32 + lane]; }, w.expand, t);
            const uint4 inverse = lane_order4(w.in_grouped, t);
            #pragma unroll
            for (int m = 0; m < R; ++m) T[((r0 + m) * S + t) * 32 + lane] = fragment8_of(d[m], inverse);
        }
        __syncthreads();
    }
    constexpr int GROUPS = C == 512 ? 8 : S, WIDE = C == 512 ? 8 : 4, OUT = C == 512 ? 2 : 1;   // units of the wide middle and of a group's result
    #pragma unroll 1
    for (int job = warp; job < GROUPS * NF; job += WARPS) {
        const int group = job / NF, r0 = (job % NF) * RF;
        uint4 H[RF][WIDE];
        unsigned c[RF][4][2];
        #pragma unroll
        for (int t = 0; t < WIDE; ++t) {
            const int unit = group * WIDE + t;
            if constexpr (C == 512) unit8<RF, 2>(c, [&](int m, int s) { return T[((r0 + m) * S + 2 * group + s) * 32 + lane]; }, w.grouped, unit);
            else unit8<RF, SE>(c, [&](int m, int s) { return E[((r0 + m) * SE + s) * 32 + lane]; }, w.expand, unit);
            const uint4 inverse = lane_order4(w.in_mid, unit);
            #pragma unroll
            for (int m = 0; m < RF; ++m) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) { c[m][q][0] = silu2(c[m][q][0]); c[m][q][1] = silu2(c[m][q][1]); }
                H[m][t] = fragment8_of(c[m], inverse);
            }
        }
        #pragma unroll
        for (int t = 0; t < OUT; ++t) {
            const int unit = group * OUT + t;
            unit8_<RF, WIDE, WIDE>(c, [&](int m, int s) { return H[m][s]; }, w.mid, unit);
            const uint4 inverse = lane_order4(w.in_contract, unit);
            #pragma unroll
            for (int m = 0; m < RF; ++m) T[((r0 + m) * S + unit) * 32 + lane] = fragment8_of(c[m], inverse);
        }
    }
    __syncthreads();
    #pragma unroll 1
    for (int job = warp; job < S * NG; job += WARPS) {
        const int t = job / NG, r0 = (job % NG) * R;
        unsigned d[R][4][2];
        unit8<R, S>(d, [&](int m, int s) { return T[((r0 + m) * S + s) * 32 + lane]; }, w.contract, t);
        const uint4 gain = lane_order4(w.gain, t), inverse = lane_order4(next, t);
        #pragma unroll
        for (int m = 0; m < R; ++m) residual8<S>(X, image, r0 + m, t, d[m], gain, inverse);
    }
    __syncthreads();
}

// Bytes of shared memory per CTA. LOC 1: X in the CTA's place of the global scratch buffer.
template<int C, int HC, int LOC, int NW> constexpr int mid8_bytes = NW * ((LOC ? 128 : 256) * C + HC * 12288);

// WARPS warps for NW windows; R, RQ, RF row tiles per job (plain units, QKV, chained feed-forward); HC heads per attention chunk.
// The bound: at most 128 registers, so that sixteen warps fit an SM. The shape changes no byte of the result. Arguments in the places of window_pair16's (flow.cuh).
template<int C, int WARPS, int R, int RQ, int RF, int HC, int IN, int LOC, int NW>
__global__ __launch_bounds__(512, 1) void window_pair_i8(Half* state, Windows geometry, Mid8Block block, Mid8Attn attn, Pair16Head head, Mid8Tail tail, uint4* scratch, int windows) {
#if NR_HAS_I8
    static_assert(IN == 3 || IN == 5, "window_pair_i8: the decoder merge or the pooled operand");
    extern __shared__ __align__(16) uint4 mid8_shared[];
    constexpr int S = C / 32, HEADS = C / 32, N = 4 * NW, NG = N / R, NQ = N / RQ, CH = C / 8, XT = N * 2 * S * 32, TT = N * S * 32;
    static_assert(IN != 5 || HC * 384 >= C, "the pooled operand is kept in the attention's tiles");
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int window = blockIdx.x * NW;
    uint4* const image = mid8_shared;
    uint4* const T = image + TT;
    uint4* const queries = T + TT;                       // [NW][HC][4 row tiles][2 k steps of 16][32]
    uint4* const keys = queries + NW * HC * 256;         // as window_pair16
    uint4* const values = keys + NW * HC * 256;
    uint4* const X = LOC ? scratch + static_cast<size_t>(blockIdx.x) * XT : values + NW * HC * 256;
    auto pixel_of = [&](int token) { return window + token / 64 < windows ? window_pixel(geometry, window + token / 64, token % 64) : -1; };
    char* const origin = reinterpret_cast<char*>(state);

    if constexpr (IN == 3) {
        // The arithmetic of up_merge_quad<false> (resample.cuh), per output pixel, as window_pair16.
        const int sw = geometry.width / 2, sh = geometry.height / 2;
        const __half2 near = __float2half2_rn(0.25f), far = __float2half2_rn(0.75f);
        for (int i = threadIdx.x; i < 64 * NW * CH; i += 32 * WARPS) {
            const int token = i / CH, chunk = i % CH, pixel = pixel_of(token);
            uint4 v = make_uint4(0, 0, 0, 0);
            if (pixel >= 0) {
                const int x = pixel % geometry.width, y = pixel / geometry.width;
                const int qx = (x + 1) >> 1, qy = (y + 1) >> 1;
                const int x0 = max(qx - 1, 0), x1 = min(qx, sw - 1), y0 = max(qy - 1, 0), y1 = min(qy, sh - 1);
                const __half2 wx = (x & 1) ? near : far, wy = (y & 1) ? near : far;
                const char* low = static_cast<const char*>(head.input) + 16 * chunk;
                const uint4 a = ldq(low + (static_cast<size_t>(y0) * sw + x0) * (2 * C)), b = ldq(low + (static_cast<size_t>(y0) * sw + x1) * (2 * C));
                const uint4 c = ldq(low + (static_cast<size_t>(y1) * sw + x0) * (2 * C)), e = ldq(low + (static_cast<size_t>(y1) * sw + x1) * (2 * C));
                const uint4 gn = ldq(reinterpret_cast<const char*>(head.gain) + 16 * chunk);
                const uint4 old = ldq(origin + static_cast<size_t>(pixel) * (2 * C) + 16 * chunk);
                auto one = [&](unsigned a, unsigned b, unsigned c, unsigned e, unsigned gn, unsigned old) {
                    const __half2 top = __hfma2(wx, __hsub2(h2(b), h2(a)), h2(a));
                    const __half2 bottom = __hfma2(wx, __hsub2(h2(e), h2(c)), h2(c));
                    return bits(__hfma2(h2(old), h2(gn), __hfma2(wy, __hsub2(bottom, top), top)));
                };
                v = make_uint4(one(a.x, b.x, c.x, e.x, gn.x, old.x), one(a.y, b.y, c.y, e.y, gn.y, old.y),
                               one(a.z, b.z, c.z, e.z, gn.z, old.z), one(a.w, b.w, c.w, e.w, gn.w, old.w));
            }
            fm_put(X, 2 * S, token, chunk, v);
            fm8_put(image, S, token, chunk, v, ldq(reinterpret_cast<const char*>(block.entry) + 16 * chunk));
        }
        __syncthreads();
        mid8_ffn<C, WARPS, R, RF, S, N>(X, image, T, block.ffn, image, block.in_qkv);
    } else {
        // The 2x2 average of the finer level, K = C / 2, as codes of the down linear's operand.
        constexpr int K = C / 2, KCH = K / 8, KS = K / 32;
        const size_t below = static_cast<size_t>(2 * geometry.width) * (2 * K);   // bytes per finer row
        const __half2 quarter = __float2half2_rn(0.25f);
        for (int i = threadIdx.x; i < 64 * NW * KCH; i += 32 * WARPS) {
            const int token = i / KCH, chunk = i % KCH, pixel = pixel_of(token);
            uint4 v = make_uint4(0, 0, 0, 0);
            if (pixel >= 0 && head.pooled) {
                v = ldq(static_cast<const char*>(head.input) + static_cast<size_t>(pixel) * (2 * K) + 16 * chunk);
            } else if (pixel >= 0) {
                const int x = pixel % geometry.width, y = pixel / geometry.width;
                const char* p = static_cast<const char*>(head.input) + static_cast<size_t>(2 * y) * below + static_cast<size_t>(2 * x) * (2 * K) + 16 * chunk;
                const uint4 a = ldq(p), b = ldq(p + 2 * K), c = ldq(p + below), e = ldq(p + below + 2 * K);
                v = make_uint4(quarter_sum(a.x, b.x, c.x, e.x, quarter), quarter_sum(a.y, b.y, c.y, e.y, quarter),
                               quarter_sum(a.z, b.z, c.z, e.z, quarter), quarter_sum(a.w, b.w, c.w, e.w, quarter));
            }
            fm8_put(queries, KS, token, chunk, v, ldq(reinterpret_cast<const char*>(block.entry) + 16 * chunk));
        }
        __syncthreads();
        #pragma unroll 1
        for (int job = warp; job < S * NG; job += WARPS) {
            const int t = job / NG, r0 = (job % NG) * R;
            unsigned d[R][4][2];
            unit8<R, KS>(d, [&](int m, int s) { return queries[((r0 + m) * KS + s) * 32 + lane]; }, block.down, t);
            #pragma unroll
            for (int m = 0; m < R; ++m) fm_store(X, 2 * S, r0 + m, t, d[m]);
        }
        __syncthreads();
        mid8_ffn<C, WARPS, R, RF, KS, N>(X, image, T, block.ffn, queries, block.in_qkv);
    }

    // Attention, HC heads at a time: window_pair16's in FP16 on Q, K and V of s8 products; its result as codes into T.
    #pragma unroll 1
    for (int h0 = 0; h0 < HEADS; h0 += HC) {
        #pragma unroll 1
        for (int job = warp; job < 3 * HC * NQ; job += WARPS) {
            const int unit = job / NQ, r0 = (job % NQ) * RQ, local_head = unit / 3, kind = unit % 3, hd = h0 + local_head;
            unsigned d[RQ][4][2];
            unit8<RQ, S>(d, [&](int m, int s) { return image[((r0 + m) * S + s) * 32 + lane]; }, attn.qkv, hd * 3 + kind);
            #pragma unroll
            for (int m = 0; m < RQ; ++m) {
                const int row16 = r0 + m, M = row16 % 4, slot = (row16 / 4 * HC + local_head) * 256;
                if (kind == 0) {
                    normalise16(d[m], __half2float(attn.temperature[hd]));
                    fm_store(queries + slot, 2, M, 0, d[m]);
                } else if (kind == 1) {
                    normalise16(d[m], 1.f);
                    uint4* row = keys + slot + (2 * M) * 32 + lane;
                    row[0] = make_uint4(d[m][0][0], d[m][1][0], d[m][2][0], d[m][3][0]);
                    row[32] = make_uint4(d[m][0][1], d[m][1][1], d[m][2][1], d[m][3][1]);
                } else {
                    Half* base = reinterpret_cast<Half*>(values + slot);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            // token 16 M + g + 8 h, channels 8 q + 2 j and + 1
                            Half* cell = base + ((q * 2 + M / 2) * 32 + 8 * j + g / 2) * 8 + (M % 2) * 4 + h * 2 + g % 2;
                            cell[0] = low_half(d[m][q][h]);
                            cell[32] = high_half(d[m][q][h]);
                        }
                    }
                }
            }
        }
        __syncthreads();
        #pragma unroll 1
        for (int job = warp; job < N * HC; job += WARPS) {
            const int local_head = job / N, m = job % N, hd = h0 + local_head, slot = (m / 4 * HC + local_head) * 256;
            const uint4 *query = queries + slot + (m % 4 * 2) * 32 + lane, Q0 = query[0], Q1 = query[32];
            const uint4* bias = reinterpret_cast<const uint4*>(attn.bias) + ((hd * 4 + m % 4) * 4) * 32 + lane;
            const uint4* key = keys + slot + lane;
            const __half2 slope = __float2half2_rn(0.044921875f);
            unsigned W[8][2];
            __half2 sum0 = __float2half2_rn(0.f), sum1 = sum0;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const uint4 offset = bias[i * 32];
                #pragma unroll
                for (int o = 0; o < 2; ++o) {
                    const int n = 2 * i + o;
                    const uint4 kf = key[n * 32];
                    unsigned d0 = 0, d1 = 0;
                    mma16q(d0, d1, Q0, kf.x, kf.y);
                    mma16q(d0, d1, Q1, kf.z, kf.w);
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
            const __half2 inverse0 = __float2half2_rn(1.f / fmaxf(total0, 0.00006103515625f));
            const __half2 inverse1 = __float2half2_rn(1.f / fmaxf(total1, 0.00006103515625f));
            uint4 P[4];
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                P[s] = make_uint4(bits(__hmul2(h2(W[2 * s][0]), inverse0)), bits(__hmul2(h2(W[2 * s][1]), inverse1)),
                                  bits(__hmul2(h2(W[2 * s + 1][0]), inverse0)), bits(__hmul2(h2(W[2 * s + 1][1]), inverse1)));
            }
            unsigned p[4][2];
            const uint4* value = values + slot + lane;
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const uint4 v0 = value[(2 * q) * 32], v1 = value[(2 * q + 1) * 32];
                unsigned d0 = 0, d1 = 0;
                mma16q(d0, d1, P[0], v0.x, v0.y);
                mma16q(d0, d1, P[1], v0.z, v0.w);
                mma16q(d0, d1, P[2], v1.x, v1.y);
                mma16q(d0, d1, P[3], v1.z, v1.w);
                p[q][0] = d0;
                p[q][1] = d1;
            }
            T[(m * S + hd) * 32 + lane] = fragment8_of(p, lane_order4(attn.in_project, hd));
        }
        __syncthreads();
    }
    #pragma unroll 1
    for (int job = warp; job < S * NG; job += WARPS) {
        const int t = job / NG, r0 = (job % NG) * R;
        unsigned d[R][4][2];
        unit8<R, S>(d, [&](int m, int s) { return T[((r0 + m) * S + s) * 32 + lane]; }, attn.project, t);
        const uint4 gain = lane_order4(attn.gain, t), inverse = lane_order4(attn.in_next, t);
        #pragma unroll
        for (int m = 0; m < R; ++m) residual8<S>(X, image, r0 + m, t, d[m], gain, inverse);
    }
    __syncthreads();
    mid8_ffn<C, WARPS, R, RF, S, N>(X, image, T, tail.ffn, image, tail.in_value);

    // The state is final: it leaves first, and its tile takes the value field.
    auto scatter = [&](Half* field) {
        for (int i = threadIdx.x; i < 64 * NW * CH; i += 32 * WARPS) {
            const int token = i / CH, chunk = i % CH, pixel = pixel_of(token);
            if (pixel >= 0) *reinterpret_cast<uint4*>(reinterpret_cast<char*>(field) + static_cast<size_t>(pixel) * (2 * C) + 16 * chunk) = fm_get(X, 2 * S, token, chunk);
        }
    };
    scatter(state);
    __syncthreads();
    #pragma unroll 1
    for (int job = warp; job < S * NG; job += WARPS) {
        const int t = job / NG, r0 = (job % NG) * R;
        unsigned d[R][4][2];
        unit8<R, S>(d, [&](int m, int s) { return image[((r0 + m) * S + s) * 32 + lane]; }, tail.value, t);
        #pragma unroll
        for (int m = 0; m < R; ++m) fm_store(X, 2 * S, r0 + m, t, d[m]);
    }
    __syncthreads();
    scatter(tail.out);
#endif
}

// dw16 with s8 projection and up linear: the depthwise sums (FP16) leave as codes. Same CTAs, same arguments in the same places.
template<int C, int R, int U, bool UP>
__global__ void dw_i8(Half* state, const Half* value, int width, int height, const Half* taps, Mid8Dw w, const Half* gain, const Half* spare, Half* low, int start) {
#if NR_HAS_I8
    constexpr int S = C / 32, G = C == 512 ? 8 : S, T = S / G, CH = C / 8, CHUNKS = R * 16 * CH;
    constexpr int P = C / 4;                    // lane slots of four channels per pixel
    constexpr int NB = P >= 32 ? P / 32 : 1;    // channel blocks of 32 slots
    constexpr int PER = P >= 32 ? 1 : 32 / P;   // pixels per warp instruction (two at 64 channels)
    constexpr int SPLIT = G / NB;               // warps sharing the pixels of one channel block
    __shared__ alignas(16) uint4 xs[U][R * 2 * S * 32];                 // state rows, A-FM
    __shared__ alignas(16) uint4 cs[U][R * S * 32];                     // convolution result, A-FM8; then the up linear's result, A-FM
    __shared__ alignas(16) uint4 is[UP ? U : 1][UP ? R * S * 32 : 1];   // image of the block's output, the up linear's operand
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int unit = warp / G, group = warp % G, rows = width * height;
    const int base = ((start + blockIdx.x) * U + unit) * (16 * R);
    const int valid = rows - base < 16 * R ? (rows - base > 0 ? rows - base : 0) : 16 * R;
    uint4* const x = xs[unit];
    uint4* const conv = cs[unit];
    uint4* const image = is[UP ? unit : 0];
    char* const origin = reinterpret_cast<char*>(state) + static_cast<size_t>(base) * (2 * C);
    #pragma unroll 2
    for (int i = group * 32 + lane; i < CHUNKS; i += 32 * G) {
        const int token = i / CH, chunk = i % CH;
        fm_put(x, 2 * S, token, chunk, token < valid ? load16<C == 64>(origin + static_cast<size_t>(i) * 16) : make_uint4(0, 0, 0, 0));
    }
    {
        const int channel = 4 * (P >= 32 ? (group % NB) * 32 + lane : lane % P), share = group / NB;
        __half2 tap[9][2];
        #pragma unroll
        for (int n = 0; n < 9; ++n) {
            tap[n][0] = h2(word(taps + n * C + channel));
            tap[n][1] = h2(word(taps + n * C + channel + 2));
        }
        const __half2 inverse0 = h2(word(w.in_project + channel)), inverse1 = h2(word(w.in_project + channel + 2));
        constexpr int RUN = 16 * R / (SPLIT * PER);   // a lane walks consecutive pixels and keeps two columns (dw16)
        const int first = (share * PER + (P >= 32 ? 0 : lane / P)) * RUN;
        const __half2 zero = __float2half2_rn(0.f);
        __half2 left[3][2], centre[3][2], right[3][2];
        auto column = [&](__half2 (&col)[3][2], const Half* v, int px, int py, int dx) {
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                uint2 codes = make_uint2(0, 0);
                if (px + dx >= 0 && px + dx < width && py + dy >= 0 && py + dy < height) codes = load8<C == 64>(v + (dy * width + dx) * C);
                col[dy + 1][0] = h2(codes.x);
                col[dy + 1][1] = h2(codes.y);
            }
        };
        int px = (base + first) % width, py = (base + first) / width;
        #pragma unroll
        for (int it = 0; it < RUN; ++it) {
            const int pixel = first + it;
            __half2 lo = zero, hi = zero;
            if (pixel < valid) {
                const Half* v = value + static_cast<size_t>(base + pixel) * C + channel;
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
                    lo = __hfma2(tap[3 * n][0], left[n][0], lo);
                    hi = __hfma2(tap[3 * n][1], left[n][1], hi);
                    lo = __hfma2(tap[3 * n + 1][0], centre[n][0], lo);
                    hi = __hfma2(tap[3 * n + 1][1], centre[n][1], hi);
                    lo = __hfma2(tap[3 * n + 2][0], right[n][0], lo);
                    hi = __hfma2(tap[3 * n + 2][1], right[n][1], hi);
                }
            }
            const int q = channel % 32 / 8;
            unsigned short* cell = reinterpret_cast<unsigned short*>(conv + ((pixel >> 4) * S + channel / 32) * 32 + 4 * (pixel & 7) + (channel % 8) / 2) +
                                   2 * ((pixel >> 3 & 1) + (q & 2)) + (q & 1);
            cell[0] = static_cast<unsigned short>(i8_join(i8_code2(bits(lo), inverse0), 0u));
            cell[8] = static_cast<unsigned short>(i8_join(i8_code2(bits(hi), inverse1), 0u));
            if (++px == width) { px = 0; ++py; }
        }
    }
    __syncthreads();
    if (valid > 0) {
        unsigned d[R][4][2];
        #pragma unroll
        for (int tt = 0; tt < T; ++tt) {
            const int t = group * T + tt;
            unit8<R, S>(d, [&](int m, int s) { return conv[(m * S + s) * 32 + lane]; }, w.project, t);
            const uint4 by = lane_order4(gain, t);
            if constexpr (UP) {
                const uint4 inverse = lane_order4(w.in_up, t);
                #pragma unroll
                for (int m = 0; m < R; ++m) residual8<S>(x, image, m, t, d[m], by, inverse);
            } else {
                const __half2 scale[4] = {h2(by.x), h2(by.y), h2(by.z), h2(by.w)};
                #pragma unroll
                for (int m = 0; m < R; ++m) fm_residual(x, 2 * S, m, t, d[m], scale);
            }
        }
    }
    __syncthreads();
    #pragma unroll 2
    for (int i = group * 32 + lane; i < CHUNKS; i += 32 * G) {
        const int token = i / CH, chunk = i % CH;
        if (token < valid) store16<C == 64>(origin + static_cast<size_t>(i) * 16, fm_get(x, 2 * S, token, chunk));
    }
    if constexpr (UP) {
        if (valid > 0 && group < S / 2) {
            unsigned d[R][4][2];
            unit8<R, S>(d, [&](int m, int s) { return image[(m * S + s) * 32 + lane]; }, w.up, group);
            #pragma unroll
            for (int m = 0; m < R; ++m) fm_store(conv, S, m, group, d[m]);
        }
        __syncthreads();
        char* const target = reinterpret_cast<char*>(low) + static_cast<size_t>(base) * C;
        #pragma unroll 2
        for (int i = group * 32 + lane; i < CHUNKS / 2; i += 32 * G) {
            const int token = i / (CH / 2), chunk = i % (CH / 2);
            if (token < valid) store16<C == 64>(target + static_cast<size_t>(i) * 16, fm_get(conv, S, token, chunk));
        }
    }
#endif
}

// Launch shapes of window_pair_i8, three a level (NR_I8_MID, int8_mid_host.cuh). `heads`: per attention chunk.
template<int WARPS, int R, int RQ, int RF, int HC, int LOC, int NW> struct Mid8Form {
    static constexpr int warps = WARPS, rows = R, qrows = RQ, frows = RF, heads = HC, loc = LOC, windows = NW;
};
template<int C, int SHAPE> struct Mid8Shape;
template<> struct Mid8Shape<64, 0> : Mid8Form<8, 1, 1, 1, 2, 0, 1> {};
template<> struct Mid8Shape<64, 1> : Mid8Form<16, 1, 1, 1, 2, 0, 2> {};
template<> struct Mid8Shape<64, 2> : Mid8Form<8, 2, 2, 2, 2, 0, 2> {};
template<> struct Mid8Shape<128, 0> : Mid8Form<8, 2, 1, 1, 1, 0, 1> {};
template<> struct Mid8Shape<128, 1> : Mid8Form<16, 2, 1, 1, 1, 0, 2> {};
template<> struct Mid8Shape<128, 2> : Mid8Form<8, 4, 1, 2, 1, 0, 2> {};
template<> struct Mid8Shape<256, 0> : Mid8Form<16, 2, 1, 1, 2, 0, 1> {};
template<> struct Mid8Shape<256, 1> : Mid8Form<16, 2, 1, 1, 4, 1, 1> {};
template<> struct Mid8Shape<256, 2> : Mid8Form<8, 2, 1, 1, 1, 1, 1> {};
template<> struct Mid8Shape<512, 0> : Mid8Form<16, 2, 1, 1, 2, 1, 1> {};
template<> struct Mid8Shape<512, 1> : Mid8Form<16, 4, 2, 1, 2, 1, 1> {};
template<> struct Mid8Shape<512, 2> : Mid8Form<8, 4, 1, 1, 2, 1, 1> {};
