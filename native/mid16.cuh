// V2 (FP16, SM75 and newer): the levels of 64 to 512 channels in two kernels per level each way, the designs of
// window_e4.cuh, pair.cuh and mid.cuh carried to FP16 operands.
//   mma16 (fused.cuh): two mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16 on the sm_75 image, one m16n8k16 on
//   the others, over the same words. FP16 operands, weights, state and accumulation (R3); nothing newer than
//   Turing: no ldmatrix is needed (see "A-FM" below), no cp.async, no FP8.
//
//   window_pair16   [2x2 pooling of the finer level + down linear | decoder merge]  ->  window block (feed-forward,
//                   QKV, attention, projection)  ->  feed-forward + value projection of the DWConv block behind it
//                   ->  scatter of the state and of the value field.  One CTA per window, or per two (128 and 256 channels).
//   dw16            depthwise 3x3 of the value field + output projection + residual [+ the up linear of the finer
//                   level on the block's output].  One CTA per U units of 16 * R consecutive pixels.
//
// Layouts (what the V1 rounds measured: weights and operands must be read 512 contiguous bytes per warp
// instruction; with FP16 that needs no ldmatrix and no permutation of the K axis, because an m16n8 accumulator pair
// already is half of an A fragment of the next product):
//   A-FM tile  an activation tile of 16 * M tokens by 16 * S channels, as [row tile][k step of 16][lane][4 words]:
//              word 0 (token g, channels 2j, 2j+1), word 1 (token g + 8, same), words 2 and 3 the same at
//              channel + 8; g = lane / 4, j = lane % 4. A lane's A fragment of one step is one 16-byte load, the
//              warp's 32 loads are 512 contiguous bytes, and four accumulator tiles of a unit (32 output columns)
//              are two 16-byte stores. A tile lives in shared memory or, where a Turing SM (64 KB) cannot hold it,
//              in a window-private slot of a global scratch buffer (LOC below): same code, same loads.
//   unit order weights [N][K] as [unit of 32 rows][k step][column tile pair][lane][tile 0: b0 b1, tile 1: b0 b1]
//              (repack_units16): one 16-byte load per lane holds its B words of two column tiles of one step.
//   keys       per head [key tile of 8 tokens][lane][step 0: b0 b1, step 1: b0 b1]: one load, two MMAs.
//   values     per head, transposed: [column tile of 8 channels][token step pair][lane][step: b0 b1].

#ifndef NR_M16_AHEAD
#define NR_M16_AHEAD 0   // 1: weights and A fragments loaded one step ahead (measured: no gain, 30 more registers)
#endif
#ifndef NR_M16_NORM32
#define NR_M16_NORM32 0   // 1: squares of the Q and K normalisation summed in FP32
#endif
#ifndef NR_M16_ABL
#define NR_M16_ABL 0   // bench only: 1 no MMA, 2 constant B, 4 every unit reads the weights of unit 0 (L1 hits)
#endif

// FP16 [N][K] (N a multiple of 32, K of 16) -> unit order. `count` halves.
__global__ void repack_units16(const Half* input, Half* output, int count, int k) {
    int o = blockIdx.x * blockDim.x + threadIdx.x;
    if (o >= count) return;
    const int steps = k / 16;
    int e = o % 8, lane = o / 8 % 32, p = o / 256 % 2, s = o / 512 % steps, unit = o / (512 * steps);
    int q = 2 * p + e / 4, n = 32 * unit + 8 * q + lane / 4, kk = 16 * s + 8 * (e / 2 % 2) + 2 * (lane % 4) + e % 2;
    output[o] = input[static_cast<size_t>(n) * k + kk];
}

__device__ __forceinline__ void mma16q(unsigned& d0, unsigned& d1, const uint4& a, unsigned b0, unsigned b1) {
#if NR_M16_ABL & 1
    d0 ^= a.x + b0; d1 ^= a.y + b1 + a.z + a.w;
#else
    mma16(d0, d1, a.x, a.y, a.z, a.w, b0, b1);
#endif
}

// One unit (32 output columns) for R row tiles over STEPS k steps of 16. fragment(m, s): the A fragment of row tile
// m and step s. B steps are unrolled in blocks of B (a runtime index into fragments held in registers would send
// them to the stack, so chained calls pass B = STEPS).
template<int R, int STEPS, int B, class Fragment>
__device__ __forceinline__ void unit16_(unsigned (&d)[R][4][2], Fragment&& fragment, const Half* w, size_t unit) {
#if NR_M16_ABL & 4
    const uint4* b = reinterpret_cast<const uint4*>(w) + (threadIdx.x & 31);   // bench: every unit reads the first one
#else
    const uint4* b = reinterpret_cast<const uint4*>(w) + unit * (STEPS * 64) + (threadIdx.x & 31);
#endif
    #pragma unroll
    for (int m = 0; m < R; ++m) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) d[m][q][0] = d[m][q][1] = 0;
    }
#if NR_M16_AHEAD
    // The weights and the A fragments of step s + 1 are loaded before the MMAs of step s (NATIVE N11, "rows read
    // ahead"): a warp does not stall on a load that every instruction of the step depends on.
    uint4 n0 = b[0], n1 = b[32], na[R];
    #pragma unroll
    for (int m = 0; m < R; ++m) na[m] = fragment(m, 0);
#endif
    #pragma unroll 1
    for (int s0 = 0; s0 < STEPS; s0 += B) {
        #pragma unroll
        for (int i = 0; i < B; ++i) {
            const int s = s0 + i;
            uint4 a[R];
#if NR_M16_AHEAD
            const uint4 v0 = n0, v1 = n1;
            #pragma unroll
            for (int m = 0; m < R; ++m) a[m] = na[m];
            if (s + 1 < STEPS) {
                n0 = b[(2 * s + 2) * 32];
                n1 = b[(2 * s + 3) * 32];
                #pragma unroll
                for (int m = 0; m < R; ++m) na[m] = fragment(m, s + 1);
            }
#else
            #pragma unroll
            for (int m = 0; m < R; ++m) a[m] = fragment(m, s);
#if NR_M16_ABL & 2
            uint4 v0 = make_uint4(0x3c003c00u + s, 0x38003800u, 0x3c003800u, 0x38003c00u), v1 = v0;
#else
            uint4 v0 = b[(2 * s) * 32], v1 = b[(2 * s + 1) * 32];
#endif
#endif
            #pragma unroll
            for (int m = 0; m < R; ++m) {
                mma16q(d[m][0][0], d[m][0][1], a[m], v0.x, v0.y);
                mma16q(d[m][1][0], d[m][1][1], a[m], v0.z, v0.w);
                mma16q(d[m][2][0], d[m][2][1], a[m], v1.x, v1.y);
                mma16q(d[m][3][0], d[m][3][1], a[m], v1.z, v1.w);
            }
        }
    }
}
template<int R, int STEPS, class Fragment>
__device__ __forceinline__ void unit16(unsigned (&d)[R][4][2], Fragment&& fragment, const Half* w, size_t unit) {
    unit16_<R, STEPS, (STEPS < 8 ? STEPS : 8)>(d, fragment, w, unit);
}

// 16 bytes of a natural-order row (8 channels from 8 * chunk) <-> their four words in an A-FM tile.
__device__ __forceinline__ void fm_put(uint4* tile, int steps, int token, int chunk, uint4 v) {
    unsigned* p = reinterpret_cast<unsigned*>(tile + ((token >> 4) * steps + (chunk >> 1)) * 32 + 4 * (token & 7)) +
                  ((token >> 3) & 1) + 2 * (chunk & 1);
    p[0] = v.x; p[4] = v.y; p[8] = v.z; p[12] = v.w;
}
__device__ __forceinline__ uint4 fm_get(const uint4* tile, int steps, int token, int chunk) {
    const unsigned* p = reinterpret_cast<const unsigned*>(tile + ((token >> 4) * steps + (chunk >> 1)) * 32 + 4 * (token & 7)) +
                        ((token >> 3) & 1) + 2 * (chunk & 1);
    return make_uint4(p[0], p[4], p[8], p[12]);
}
// The four accumulator tiles of unit `unit` of row tile m, as two A fragments.
__device__ __forceinline__ void fm_store(uint4* tile, int steps, int m, int unit, const unsigned (&d)[4][2]) {
    uint4* p = tile + (m * steps + 2 * unit) * 32 + (threadIdx.x & 31);
    p[0] = make_uint4(d[0][0], d[0][1], d[1][0], d[1][1]);
    p[32] = make_uint4(d[2][0], d[2][1], d[3][0], d[3][1]);
}
// tile = tile * gain + d on the same cells; scale[q]: this lane's gain pair of column tile q.
__device__ __forceinline__ void fm_residual(uint4* tile, int steps, int m, int unit, const unsigned (&d)[4][2], const __half2 (&scale)[4]) {
    uint4* p = tile + (m * steps + 2 * unit) * 32 + (threadIdx.x & 31);
    uint4 a = p[0], b = p[32];
    a.x = bits(__hfma2(h2(a.x), scale[0], h2(d[0][0]))); a.y = bits(__hfma2(h2(a.y), scale[0], h2(d[0][1])));
    a.z = bits(__hfma2(h2(a.z), scale[1], h2(d[1][0]))); a.w = bits(__hfma2(h2(a.w), scale[1], h2(d[1][1])));
    b.x = bits(__hfma2(h2(b.x), scale[2], h2(d[2][0]))); b.y = bits(__hfma2(h2(b.y), scale[2], h2(d[2][1])));
    b.z = bits(__hfma2(h2(b.z), scale[3], h2(d[3][0]))); b.w = bits(__hfma2(h2(b.w), scale[3], h2(d[3][1])));
    p[0] = a; p[32] = b;
}
__device__ __forceinline__ uint4 silu_fragment(const unsigned (&a)[2], const unsigned (&b)[2]) {
    return make_uint4(silu2(a[0]), silu2(a[1]), silu2(b[0]), silu2(b[1]));
}

struct Pair16W { const Half *expand, *grouped, *mid, *contract, *gain; };   // unit order; gain in channel order
struct Pair16Attn { const Half *qkv, *temperature, *bias, *project, *gain; };   // bias: repack_bias (window_e4.cuh)
struct Pair16Head {
    const void* input;   // IN 1: finer level, FP16 [2 * height][2 * width][C / 2]. IN 3: up linear, FP16 [height / 2][width / 2][C]
    const Half* down;    // IN 1: down linear [C][C / 2], unit order
    const Half* gain;    // IN 3: skip gain
    const Half* expand;  // IN 5: (expand of the window block) * down, [4 C or 512][C / 2], unit order
    int stop;            // bench only (NR_MID16_STOP): return after phase n (0: never)
    int pooled;          // IN 1, 5: `input` is already the 2x2 average, FP16 [height][width][C / 2] in natural order
                         // (written by the last 32-channel block, onepass32_f16.cuh MODE 2)
};
struct Pair16Tail { Pair16W ffn; const Half* value; Half* out; };   // out: value field, [pixels][C]

// Feed-forward of one window: X in, X * gain + ffn(X) out, T scratch. Ends synchronised.
// R: row tiles per job of the plain phases; RF: of the chained phase (expand -> SiLU -> mid below 512 channels,
// grouped -> SiLU -> mid at 512), whose 128 or 256 wide middle stays in registers as A fragments.
// E, SE: the operand tile of the expand and its k steps per row tile. X itself (SE = C / 16), or, in a block whose
// input is a down linear, the pooled operand of that linear with w.expand = expand * down (SE = C / 32).
// N: row tiles of the CTA, four a window.
template<int C, int WARPS, int R, int RF, int SE, int N>
__device__ __forceinline__ void pair_ffn16(uint4* X, uint4* T, const Pair16W& w, const uint4* E) {
    constexpr int S = C / 16, U = C / 32, NG = N / R, NF = N / RF;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, j = lane % 4;
    if constexpr (C == 512) {
        #pragma unroll 1
        for (int job = warp; job < U * NG; job += WARPS) {
            const int t = job / NG, r0 = (job % NG) * R;
            unsigned d[R][4][2];
            unit16<R, SE>(d, [&](int m, int s) { return E[((r0 + m) * SE + s) * 32 + lane]; }, w.expand, t);
            #pragma unroll
            for (int m = 0; m < R; ++m) fm_store(T, S, r0 + m, t, d[m]);
        }
        __syncthreads();
        #pragma unroll 1
        for (int job = warp; job < 8 * NF; job += WARPS) {
            const int group = job / NF, r0 = (job % NF) * RF;
            uint4 H[RF][16];
            unsigned e[RF][4][2];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                unit16<RF, 4>(e, [&](int m, int s) { return T[((r0 + m) * S + 4 * group + s) * 32 + lane]; }, w.grouped, group * 8 + t);
                #pragma unroll
                for (int m = 0; m < RF; ++m) {
                    H[m][2 * t] = silu_fragment(e[m][0], e[m][1]);
                    H[m][2 * t + 1] = silu_fragment(e[m][2], e[m][3]);
                }
            }
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                unit16_<RF, 16, 16>(e, [&](int m, int s) { return H[m][s]; }, w.mid, group * 2 + t);
                #pragma unroll
                for (int m = 0; m < RF; ++m) fm_store(T, S, r0 + m, 2 * group + t, e[m]);
            }
        }
    } else {
        #pragma unroll 1
        for (int job = warp; job < U * NF; job += WARPS) {
            const int group = job / NF, r0 = (job % NF) * RF;
            uint4 H[RF][8];
            unsigned c[RF][4][2];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                unit16<RF, SE>(c, [&](int m, int s) { return E[((r0 + m) * SE + s) * 32 + lane]; }, w.expand, group * 4 + t);
                #pragma unroll
                for (int m = 0; m < RF; ++m) {
                    H[m][2 * t] = silu_fragment(c[m][0], c[m][1]);
                    H[m][2 * t + 1] = silu_fragment(c[m][2], c[m][3]);
                }
            }
            unit16_<RF, 8, 8>(c, [&](int m, int s) { return H[m][s]; }, w.mid, group);
            #pragma unroll
            for (int m = 0; m < RF; ++m) fm_store(T, S, r0 + m, group, c[m]);
        }
    }
    __syncthreads();
    #pragma unroll 1
    for (int job = warp; job < U * NG; job += WARPS) {
        const int t = job / NG, r0 = (job % NG) * R;
        unsigned d[R][4][2];
        unit16<R, S>(d, [&](int m, int s) { return T[((r0 + m) * S + s) * 32 + lane]; }, w.contract, t);
        __half2 scale[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) scale[q] = h2(word(w.gain + 32 * t + 8 * q + 2 * j));
        #pragma unroll
        for (int m = 0; m < R; ++m) fm_residual(X, S, r0 + m, t, d[m], scale);
    }
    __syncthreads();
}

// d (two rows of this lane, four column tiles) -> d / max(|row|, 2^-7) * scale. The squares are summed in FP16
// within the lane, as the reference kernel sums them (norm_length, attention.cuh), then over the row's four lanes.
__device__ __forceinline__ void normalise16(unsigned (&d)[4][2], float scale) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
#if NR_M16_NORM32
        float f = 0.f;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            float2 v = __half22float2(h2(d[q][h]));
            f += v.x * v.x + v.y * v.y;
        }
#else
        __half2 sq = __hmul2(h2(d[0][h]), h2(d[0][h]));
        #pragma unroll
        for (int q = 1; q < 4; ++q) sq = __hfma2(h2(d[q][h]), h2(d[q][h]), sq);
        float f = __half2float(__low2half(sq)) + __half2float(__high2half(sq));
#endif
        f += __shfl_xor_sync(0xffffffffu, f, 1);
        f += __shfl_xor_sync(0xffffffffu, f, 2);
        const __half2 factor = __float2half2_rn(fminf(rsqrtf(f), 128.f) * scale);
        #pragma unroll
        for (int q = 0; q < 4; ++q) d[q][h] = bits(__hmul2(h2(d[q][h]), factor));
    }
}

// Where the two tiles X and T of a window live: 0 both in shared memory, 1 T in the global scratch, 2 both there.
template<int C, int HC, int LOC> constexpr int pair16_bytes = (LOC == 0 ? 2 : LOC == 1 ? 1 : 0) * 128 * C + HC * 8192;
// uint4 per window in the scratch buffer.
template<int C, int LOC> constexpr int pair16_scratch = (LOC == 0 ? 0 : LOC == 1 ? 1 : 2) * 8 * C;

// WARPS warps per window; R, RQ, RF row tiles per job (plain units, QKV units, chained feed-forward phase);
// HC heads per attention chunk. IN: 0 the block's input is gathered from its own state; 1 it is the down linear of
// the 2x2 average of the finer level (the window must be unshifted: encoder blocks are); 3 it is the decoder merge
// skip * gain + bilinear 2x upsample of head.input; 5 as 1, and the block's expand reads the pooled operand too, through
// head.expand = expand * down: half the k steps of the block's largest layer. TAIL: the DWConv block's feed-forward and value projection.
// NW windows per CTA (r5/hmid), neighbours in the launch: the row tiles of both are jobs side by side on one weight unit, so a
// weight leaves the L2 for eight row tiles, not for four. The products, their operands and their order are those of one window a
// CTA: the same bytes. `windows`: of the launch; a last CTA with fewer runs on zeros and writes nothing for the others.
template<int C, int WARPS, int R, int RQ, int RF, int HC, int IN, int LOC, bool TAIL, int NW>
__device__ __forceinline__ void pair16_block(Half* state, const Windows& geometry, const Pair16W& ffn, const Pair16Attn& attn, const Pair16Head& head,
                                             const Pair16Tail& tail, uint4* scratch, int windows, uint4* local) {
    constexpr int S = C / 16, U = C / 32, HEADS = C / 32, N = 4 * NW, NG = N / R, NQ = N / RQ, TILE = N * S * 32, CH = C / 8;
    static_assert(IN != 5 || HC * 128 >= C, "the pooled operand is kept in the key and value tiles");
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int window = blockIdx.x * NW;   // the first
    uint4 *X, *T;
    if constexpr (LOC == 2) { X = scratch + static_cast<size_t>(blockIdx.x) * (2 * TILE); T = X + TILE; }
    else if constexpr (LOC == 1) { X = local; local += TILE; T = scratch + static_cast<size_t>(blockIdx.x) * TILE; }
    else { X = local; T = local + TILE; local += 2 * TILE; }
    uint4* const keys = local;                // [NW][HC][8 key tiles][32]
    uint4* const values = keys + NW * HC * 256;    // [NW][HC][4 column tiles][2 step pairs][32]
    const char* const origin = reinterpret_cast<const char*>(state);
    auto pixel_of = [&](int token) {   // of the CTA's tokens, 64 a window; -1 outside the field
        if constexpr (NW == 1) return window_pixel(geometry, window, token);
        else return window + token / 64 < windows ? window_pixel(geometry, window + token / 64, token % 64) : -1;
    };

    if constexpr (IN == 0) {
        for (int i = threadIdx.x; i < 64 * NW * CH; i += 32 * WARPS) {
            const int token = i / CH, chunk = i % CH;
            const int pixel = pixel_of(token);
            uint4 v = make_uint4(0, 0, 0, 0);
            if (pixel >= 0) v = ldq(origin + static_cast<size_t>(pixel) * (2 * C) + 16 * chunk);
            fm_put(X, S, token, chunk, v);
        }
        __syncthreads();
    } else if constexpr (IN == 3) {
        // The arithmetic of up_merge_quad<false> (resample.cuh), per output pixel.
        const int sw = geometry.width / 2, sh = geometry.height / 2;
        const __half2 near = __float2half2_rn(0.25f), far = __float2half2_rn(0.75f);
        for (int i = threadIdx.x; i < 64 * NW * CH; i += 32 * WARPS) {
            const int token = i / CH, chunk = i % CH;
            const int pixel = pixel_of(token);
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
                const unsigned wa[4] = {a.x, a.y, a.z, a.w}, wb[4] = {b.x, b.y, b.z, b.w}, wc[4] = {c.x, c.y, c.z, c.w},
                               we[4] = {e.x, e.y, e.z, e.w}, wg[4] = {gn.x, gn.y, gn.z, gn.w}, wo[4] = {old.x, old.y, old.z, old.w};
                unsigned r[4];
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    const __half2 top = __hfma2(wx, __hsub2(h2(wb[n]), h2(wa[n])), h2(wa[n]));
                    const __half2 bottom = __hfma2(wx, __hsub2(h2(we[n]), h2(wc[n])), h2(wc[n]));
                    const __half2 up = __hfma2(wy, __hsub2(bottom, top), top);
                    r[n] = bits(__hfma2(h2(wo[n]), h2(wg[n]), up));
                }
                v = make_uint4(r[0], r[1], r[2], r[3]);
            }
            fm_put(X, S, token, chunk, v);
        }
        __syncthreads();
    } else {
        // (IN 1 or 5)
        // 2x2 average of the finer level (pool2_f16) as the operand of the down linear, K = C / 2: into T, or
        // (IN 5) into the key and value tiles, which are free until the attention and where the expand reads it too.
        constexpr int K = C / 2, KCH = K / 8, KS = K / 16;
        uint4* const pooled = IN == 5 ? keys : T;
        const size_t below = static_cast<size_t>(2 * geometry.width) * (2 * K);   // bytes per finer row
        const __half2 quarter = __float2half2_rn(0.25f);
        for (int i = threadIdx.x; i < 64 * NW * KCH; i += 32 * WARPS) {
            const int token = i / KCH, chunk = i % KCH;
            const int pixel = pixel_of(token);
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
            fm_put(pooled, KS, token, chunk, v);
        }
        __syncthreads();
        #pragma unroll 1
        for (int job = warp; job < U * NG; job += WARPS) {
            const int t = job / NG, r0 = (job % NG) * R;
            unsigned d[R][4][2];
            unit16<R, KS>(d, [&](int m, int s) { return pooled[((r0 + m) * KS + s) * 32 + lane]; }, head.down, t);
            #pragma unroll
            for (int m = 0; m < R; ++m) fm_store(X, S, r0 + m, t, d[m]);
        }
        __syncthreads();
    }

    if (head.stop == 1) return;
    if constexpr (IN == 5) {
        Pair16W first = ffn;
        first.expand = head.expand;
        pair_ffn16<C, WARPS, R, RF, C / 32, N>(X, T, first, keys);
    } else {
        pair_ffn16<C, WARPS, R, RF, C / 16, N>(X, T, ffn, X);
    }
    if (head.stop == 2) return;

    // Attention, HC heads at a time: Q into T (the head's 32 columns), K and transposed V into the chunk tiles.
    #pragma unroll 1
    for (int h0 = 0; h0 < HEADS; h0 += HC) {
        #pragma unroll 1
        for (int job = warp; job < 3 * HC * NQ; job += WARPS) {
            const int unit = job / NQ, r0 = (job % NQ) * RQ, local_head = unit / 3, kind = unit % 3, hd = h0 + local_head;
            unsigned d[RQ][4][2];
            unit16<RQ, S>(d, [&](int m, int s) { return X[((r0 + m) * S + s) * 32 + lane]; }, attn.qkv, hd * 3 + kind);
            #pragma unroll
            for (int m = 0; m < RQ; ++m) {
                const int row16 = r0 + m, M = row16 % 4, slot = (row16 / 4 * HC + local_head) * 256;
                if (kind == 0) {
                    normalise16(d[m], __half2float(attn.temperature[hd]));
                    fm_store(T, S, row16, hd, d[m]);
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
        // One job per head and row tile: 16 queries against the window's 64 keys, then P.V over Q's place in T.
        #pragma unroll 1
        for (int job = warp; job < N * HC; job += WARPS) {
            const int local_head = job / N, m = job % N, hd = h0 + local_head, slot = (m / 4 * HC + local_head) * 256;
            const uint4 Q0 = T[(m * S + 2 * hd) * 32 + lane], Q1 = T[(m * S + 2 * hd + 1) * 32 + lane];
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
            __syncwarp();   // Q of these rows was loaded by this warp only; its place now takes the result
            fm_store(T, S, m, hd, p);
        }
        __syncthreads();
    }

    if (head.stop == 3) return;
    // Output projection and residual.
    #pragma unroll 1
    for (int job = warp; job < U * NG; job += WARPS) {
        const int t = job / NG, r0 = (job % NG) * R;
        unsigned d[R][4][2];
        unit16<R, S>(d, [&](int m, int s) { return T[((r0 + m) * S + s) * 32 + lane]; }, attn.project, t);
        __half2 scale[4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) scale[q] = h2(word(attn.gain + 32 * t + 8 * q + 2 * j));
        #pragma unroll
        for (int m = 0; m < R; ++m) fm_residual(X, S, r0 + m, t, d[m], scale);
    }
    __syncthreads();

    if (head.stop == 4) return;
    if constexpr (TAIL) {
        pair_ffn16<C, WARPS, R, RF, C / 16, N>(X, T, tail.ffn, X);
        if (head.stop == 5) return;
        #pragma unroll 1
        for (int job = warp; job < U * NG; job += WARPS) {
            const int t = job / NG, r0 = (job % NG) * R;
            unsigned d[R][4][2];
            unit16<R, S>(d, [&](int m, int s) { return X[((r0 + m) * S + s) * 32 + lane]; }, tail.value, t);
            #pragma unroll
            for (int m = 0; m < R; ++m) fm_store(T, S, r0 + m, t, d[m]);
        }
        __syncthreads();
    }
    if (head.stop == 6) return;
    for (int i = threadIdx.x; i < 64 * NW * CH; i += 32 * WARPS) {
        const int token = i / CH, chunk = i % CH;
        const int pixel = pixel_of(token);
        if (pixel >= 0) {
            *reinterpret_cast<uint4*>(reinterpret_cast<char*>(state) + static_cast<size_t>(pixel) * (2 * C) + 16 * chunk) = fm_get(X, S, token, chunk);
            if constexpr (TAIL) {
                *reinterpret_cast<uint4*>(reinterpret_cast<char*>(tail.out) + static_cast<size_t>(pixel) * (2 * C) + 16 * chunk) = fm_get(T, S, token, chunk);
            }
        }
    }
}

template<int C, int WARPS, int R, int RQ, int RF, int HC, int IN, int LOC, bool TAIL, int NW>
__global__ void window_pair16(Half* state, Windows geometry, Pair16W ffn, Pair16Attn attn, Pair16Head head,
                              Pair16Tail tail, uint4* scratch, int windows) {
    extern __shared__ __align__(16) uint4 pair16_shared[];
    pair16_block<C, WARPS, R, RQ, RF, HC, IN, LOC, TAIL, NW>(state, geometry, ffn, attn, head, tail, scratch, windows, pair16_shared);
}
// The same with two windows per CTA, held to the registers with which a Turing SM runs the warps it ran with one: 3 CTAs of 8 warps
// at 128 channels, 2 at 256. Two kernels, because a bound that depends on a template argument crashes cicc 13.5 in an sm_75 compile.
template<int C, int WARPS, int R, int RQ, int RF, int HC, int IN, int LOC, bool TAIL, int NW>
__global__ __launch_bounds__(256, 3) void window_duo16a(Half* state, Windows geometry, Pair16W ffn, Pair16Attn attn, Pair16Head head,
                              Pair16Tail tail, uint4* scratch, int windows) {
    extern __shared__ __align__(16) uint4 pair16_shared[];
    pair16_block<C, WARPS, R, RQ, RF, HC, IN, LOC, TAIL, NW>(state, geometry, ffn, attn, head, tail, scratch, windows, pair16_shared);
}
template<int C, int WARPS, int R, int RQ, int RF, int HC, int IN, int LOC, bool TAIL, int NW>
__global__ __launch_bounds__(256, 2) void window_duo16b(Half* state, Windows geometry, Pair16W ffn, Pair16Attn attn, Pair16Head head,
                              Pair16Tail tail, uint4* scratch, int windows) {
    extern __shared__ __align__(16) uint4 pair16_shared[];
    pair16_block<C, WARPS, R, RQ, RF, HC, IN, LOC, TAIL, NW>(state, geometry, ffn, attn, head, tail, scratch, windows, pair16_shared);
}

// ---- Row kernels (merge swarm 2, track f16): a window block in CTAs of one to four row tiles ----------------------
// window_pair16 is one CTA per window: 40 CTAs at 512 channels and 135 at 256 at 1080p, whatever the card's SM count
// (68 on an RTX 2080 Ti). Everything in a window block but the attention's keys and values is local to a row tile of
// 16 tokens, so the block splits at the attention into two kernels whose CTAs own row tiles, not windows:
//   window_front16   gather (IN 3: the decoder merge; IN 5: the pooled operand and the down linear), feed-forward, QKV
//   window_back16    attention, projection, the DWConv block's feed-forward and value projection, scatter
// The row tiles of a launch are numbered window by window (4 * window + row tile, `tiles` in all) and CTA i owns
// tiles [i * tiles / gridDim.x, (i + 1) * tiles / gridDim.x): one to four of them, of one window or of two
// neighbours, so the grid can be any number of CTAs from tiles / 4 up (the card's SM count, or a multiple of it).
// A weight fragment still feeds every row tile of the CTA (rows16_each). The two tiles, the keys and values of every head and the
// pooled operand live in the window's slot of a scratch buffer (rows16_slot<C> uint4), nothing in shared memory, so
// the CTAs per SM are bound by the registers alone. Per row tile the mma16 are those of window_pair16 on the same
// operands in the same order: bit-identical to it for every grid.
template<int C> constexpr int rows16_slot = 36 * C;   // X and T (8 C each), keys and values (8 C each), pooled operand (4 C)

// f(Rows16Count<R>) with R = n. A phase that applies one weight fragment to all the CTA's row tiles is compiled once per
// number of row tiles, one to four, and the CTA takes its own: no MMA sits behind a test. (A first form tested `m < n`
// around the MMAs of each row tile: in the sm_75 image it took 1.77 ms at 512 channels where window_pair16, held to the
// same one CTA an SM, took 1.50.)
template<int R> struct Rows16Count { static constexpr int value = R; };
template<class F> __device__ __forceinline__ void rows16_each(int n, F&& f) {
    if (n == 4) f(Rows16Count<4>{});
    else if (n == 3) f(Rows16Count<3>{});
    else if (n == 2) f(Rows16Count<2>{});
    else if (n == 1) f(Rows16Count<1>{});
}

// The CTA's row tiles: tiles [first, first + count) of the launch; x[r]: row r of X in its window's slot (row r of T is
// TILE further), for r past `count` the first row's (never used).
template<int C> struct Rows16 {
    int first, count;
    uint4* x[4];
    __device__ __forceinline__ Rows16(uint4* scratch, int tiles) {
        first = static_cast<int>(static_cast<long long>(blockIdx.x) * tiles / gridDim.x);
        count = static_cast<int>(static_cast<long long>(blockIdx.x + 1) * tiles / gridDim.x) - first;
        #pragma unroll
        for (int r = 0; r < 4; ++r) x[r] = row(scratch, first + (r < count ? r : 0));
    }
    // Row tile `tile` of the launch: X of its window, and its row of X.
    static __device__ __forceinline__ uint4* window(uint4* scratch, int tile) { return scratch + static_cast<size_t>(tile >> 2) * rows16_slot<C>; }
    static __device__ __forceinline__ uint4* row(uint4* scratch, int tile) { return window(scratch, tile) + (tile & 3) * (C / 16 * 32); }
};

// pair_ffn16 on the CTA's row tiles. SE, POOLED: the expand reads the row of the pooled operand (K = C / 2,
// SE = C / 32, w.expand = expand * down) instead of X.
template<int C, int WARPS, int SE, bool POOLED>
__device__ __forceinline__ void rows_ffn16(uint4* scratch, const Rows16<C>& rows, const Pair16W& w) {
    constexpr int S = C / 16, U = C / 32, TILE = 4 * S * 32, HEADS = C / 32;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, j = lane % 4, n = rows.count;
    // Row `tile` of the expand's operand.
    auto operand = [&](int tile) -> const uint4* {
        if constexpr (POOLED) return Rows16<C>::window(scratch, tile) + 2 * TILE + HEADS * 512 + (tile & 3) * (SE * 32);
        else return Rows16<C>::row(scratch, tile);
    };
    if constexpr (C == 512) {
        const uint4* e[4];
        #pragma unroll
        for (int r = 0; r < 4; ++r) e[r] = operand(rows.first + (r < n ? r : 0));
        rows16_each(n, [&](auto count) {
            constexpr int R = decltype(count)::value;
            #pragma unroll 1
            for (int t = warp; t < U; t += WARPS) {
                unsigned d[R][4][2];
                unit16<R, SE>(d, [&](int m, int s) { return e[m][s * 32 + lane]; }, w.expand, t);
                #pragma unroll
                for (int m = 0; m < R; ++m) fm_store(rows.x[m] + TILE, S, 0, t, d[m]);
            }
        });
        __syncthreads();
        #pragma unroll 1
        for (int job = warp; job < 8 * n; job += WARPS) {
            const int group = job / n;
            uint4* const T = Rows16<C>::row(scratch, rows.first + job % n) + TILE;
            uint4 H[1][16];
            unsigned c[1][4][2];
            #pragma unroll
            for (int t = 0; t < 8; ++t) {
                unit16<1, 4>(c, [&](int, int s) { return T[(4 * group + s) * 32 + lane]; }, w.grouped, group * 8 + t);
                H[0][2 * t] = silu_fragment(c[0][0], c[0][1]);
                H[0][2 * t + 1] = silu_fragment(c[0][2], c[0][3]);
            }
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                unit16_<1, 16, 16>(c, [&](int, int s) { return H[0][s]; }, w.mid, group * 2 + t);
                fm_store(T, S, 0, 2 * group + t, c[0]);
            }
        }
    } else {
        #pragma unroll 1
        for (int job = warp; job < U * n; job += WARPS) {
            const int group = job / n, tile = rows.first + job % n;
            const uint4* const E = operand(tile);
            uint4 H[1][8];
            unsigned c[1][4][2];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                unit16<1, SE>(c, [&](int, int s) { return E[s * 32 + lane]; }, w.expand, group * 4 + t);
                H[0][2 * t] = silu_fragment(c[0][0], c[0][1]);
                H[0][2 * t + 1] = silu_fragment(c[0][2], c[0][3]);
            }
            unit16_<1, 8, 8>(c, [&](int, int s) { return H[0][s]; }, w.mid, group);
            fm_store(Rows16<C>::row(scratch, tile) + TILE, S, 0, group, c[0]);
        }
    }
    __syncthreads();
    rows16_each(n, [&](auto count) {
        constexpr int R = decltype(count)::value;
        #pragma unroll 1
        for (int t = warp; t < U; t += WARPS) {
            unsigned d[R][4][2];
            unit16<R, S>(d, [&](int m, int s) { return rows.x[m][TILE + s * 32 + lane]; }, w.contract, t);
            __half2 scale[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) scale[q] = h2(word(w.gain + 32 * t + 8 * q + 2 * j));
            #pragma unroll
            for (int m = 0; m < R; ++m) fm_residual(rows.x[m], S, 0, t, d[m], scale);
        }
    });
    __syncthreads();
}

template<int C, int WARPS, int IN>
__global__ void window_front16(const Half* state, Windows geometry, Pair16W ffn, Pair16Attn attn, Pair16Head head, uint4* scratch, int tiles) {
    constexpr int S = C / 16, U = C / 32, HEADS = C / 32, TILE = 4 * S * 32, CH = C / 8;
    static_assert(IN == 3 || IN == 5, "window_front16: the decoder merge or the pooled operand");
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const Rows16<C> rows(scratch, tiles);
    const int n = rows.count;
    const char* const origin = reinterpret_cast<const char*>(state);

    if constexpr (IN == 3) {
        // The arithmetic of up_merge_quad<false> (resample.cuh), per output pixel: as window_pair16.
        const int sw = geometry.width / 2, sh = geometry.height / 2;
        const __half2 near = __float2half2_rn(0.25f), far = __float2half2_rn(0.75f);
        for (int i = threadIdx.x; i < 16 * n * CH; i += 32 * WARPS) {
            const int tile = rows.first + i / (16 * CH), window = tile >> 2, token = 16 * (tile & 3) + i / CH % 16, chunk = i % CH;
            const int pixel = window_pixel(geometry, window, token);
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
                const unsigned wa[4] = {a.x, a.y, a.z, a.w}, wb[4] = {b.x, b.y, b.z, b.w}, wc[4] = {c.x, c.y, c.z, c.w},
                               we[4] = {e.x, e.y, e.z, e.w}, wg[4] = {gn.x, gn.y, gn.z, gn.w}, wo[4] = {old.x, old.y, old.z, old.w};
                unsigned r[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const __half2 top = __hfma2(wx, __hsub2(h2(wb[q]), h2(wa[q])), h2(wa[q]));
                    const __half2 bottom = __hfma2(wx, __hsub2(h2(we[q]), h2(wc[q])), h2(wc[q]));
                    const __half2 up = __hfma2(wy, __hsub2(bottom, top), top);
                    r[q] = bits(__hfma2(h2(wo[q]), h2(wg[q]), up));
                }
                v = make_uint4(r[0], r[1], r[2], r[3]);
            }
            fm_put(Rows16<C>::window(scratch, tile), S, token, chunk, v);
        }
        __syncthreads();
        rows_ffn16<C, WARPS, C / 16, false>(scratch, rows, ffn);
    } else {
        // The 2x2 average of the finer level as the operand of the down linear and of expand * down, K = C / 2.
        constexpr int K = C / 2, KCH = K / 8, KS = K / 16;
        const size_t below = static_cast<size_t>(2 * geometry.width) * (2 * K);   // bytes per finer row
        const __half2 quarter = __float2half2_rn(0.25f);
        for (int i = threadIdx.x; i < 16 * n * KCH; i += 32 * WARPS) {
            const int tile = rows.first + i / (16 * KCH), window = tile >> 2, token = 16 * (tile & 3) + i / KCH % 16, chunk = i % KCH;
            const int pixel = window_pixel(geometry, window, token);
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
            fm_put(Rows16<C>::window(scratch, tile) + 2 * TILE + HEADS * 512, KS, token, chunk, v);
        }
        __syncthreads();
        {
            const uint4* e[4];
            #pragma unroll
            for (int r = 0; r < 4; ++r) {
                const int tile = rows.first + (r < n ? r : 0);
                e[r] = Rows16<C>::window(scratch, tile) + 2 * TILE + HEADS * 512 + (tile & 3) * (KS * 32);
            }
            rows16_each(n, [&](auto count) {
                constexpr int R = decltype(count)::value;
                #pragma unroll 1
                for (int t = warp; t < U; t += WARPS) {
                    unsigned d[R][4][2];
                    unit16<R, KS>(d, [&](int m, int s) { return e[m][s * 32 + lane]; }, head.down, t);
                    #pragma unroll
                    for (int m = 0; m < R; ++m) fm_store(rows.x[m], S, 0, t, d[m]);
                }
            });
        }
        __syncthreads();
        Pair16W first = ffn;
        first.expand = head.expand;
        rows_ffn16<C, WARPS, C / 32, true>(scratch, rows, first);
    }

    // Q into T (the head's 32 columns), K and transposed V into the window's key and value tiles, every head. A job
    // is one unit (q, k or v of a head) for two of the CTA's row tiles, or for the last one.
    auto qkv = [&](auto count, int unit, int r0) {
        constexpr int R = decltype(count)::value;
        const int hd = unit / 3, kind = unit % 3;
        const uint4* const a0 = r0 ? rows.x[2] : rows.x[0];
        const uint4* const a1 = r0 ? rows.x[3] : rows.x[1];
        unsigned d[R][4][2];
        unit16<R, S>(d, [&](int m, int s) { return (m ? a1 : a0)[s * 32 + lane]; }, attn.qkv, unit);
        #pragma unroll
        for (int m = 0; m < R; ++m) {
            const int tile = rows.first + r0 + m, M = tile & 3;
            uint4* const T = Rows16<C>::window(scratch, tile) + TILE;
            uint4* const keys = T + TILE;               // [HEADS][8 key tiles][32]
            uint4* const values = keys + HEADS * 256;   // [HEADS][4 column tiles][2 step pairs][32]
            if (kind == 0) {
                normalise16(d[m], __half2float(attn.temperature[hd]));
                fm_store(T, S, M, hd, d[m]);
            } else if (kind == 1) {
                normalise16(d[m], 1.f);
                uint4* row = keys + hd * 256 + (2 * M) * 32 + lane;
                row[0] = make_uint4(d[m][0][0], d[m][1][0], d[m][2][0], d[m][3][0]);
                row[32] = make_uint4(d[m][0][1], d[m][1][1], d[m][2][1], d[m][3][1]);
            } else {
                Half* cells = reinterpret_cast<Half*>(values + hd * 256);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        // token 16 M + g + 8 h, channels 8 q + 2 j and + 1
                        Half* cell = cells + ((q * 2 + M / 2) * 32 + 8 * j + g / 2) * 8 + (M % 2) * 4 + h * 2 + g % 2;
                        cell[0] = low_half(d[m][q][h]);
                        cell[32] = high_half(d[m][q][h]);
                    }
                }
            }
        }
    };
    #pragma unroll 1
    for (int job = warp; job < 3 * HEADS * 2; job += WARPS) {
        const int unit = job / 2, r0 = 2 * (job % 2);
        if (n - r0 >= 2) qkv(Rows16Count<2>{}, unit, r0);
        else if (n - r0 == 1) qkv(Rows16Count<1>{}, unit, r0);
    }
}

template<int C, int WARPS>
__global__ void window_back16(Half* state, Windows geometry, Pair16Attn attn, Pair16Tail tail, uint4* scratch, int tiles) {
    constexpr int S = C / 16, U = C / 32, HEADS = C / 32, TILE = 4 * S * 32, CH = C / 8;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, j = lane % 4;
    const Rows16<C> rows(scratch, tiles);
    const int n = rows.count;

    // One job per head and row tile: 16 queries against the window's 64 keys, then P.V over Q's place in T.
    #pragma unroll 1
    for (int job = warp; job < HEADS * n; job += WARPS) {
        const int hd = job / n, tile = rows.first + job % n, m = tile & 3;
        uint4* const T = Rows16<C>::window(scratch, tile) + TILE;
        const uint4* const keys = T + TILE;
        const uint4* const values = keys + HEADS * 256;
        const uint4 Q0 = T[(m * S + 2 * hd) * 32 + lane], Q1 = T[(m * S + 2 * hd + 1) * 32 + lane];
        const uint4* bias = reinterpret_cast<const uint4*>(attn.bias) + ((hd * 4 + m) * 4) * 32 + lane;
        const uint4* key = keys + hd * 256 + lane;
        const __half2 slope = __float2half2_rn(0.044921875f);
        unsigned W[8][2];
        __half2 sum0 = __float2half2_rn(0.f), sum1 = sum0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const uint4 offset = bias[i * 32];
            #pragma unroll
            for (int o = 0; o < 2; ++o) {
                const int k = 2 * i + o;
                const uint4 kf = key[k * 32];
                unsigned d0 = 0, d1 = 0;
                mma16q(d0, d1, Q0, kf.x, kf.y);
                mma16q(d0, d1, Q1, kf.z, kf.w);
                W[k][0] = attention_weight2(__hfma2(h2(d0), slope, h2(o ? offset.z : offset.x)));
                W[k][1] = attention_weight2(__hfma2(h2(d1), slope, h2(o ? offset.w : offset.y)));
                sum0 = __hadd2(sum0, h2(W[k][0]));
                sum1 = __hadd2(sum1, h2(W[k][1]));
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
        const uint4* value = values + hd * 256 + lane;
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
        __syncwarp();   // Q of these rows was loaded by this warp only; its place now takes the result
        fm_store(T, S, m, hd, p);
    }
    __syncthreads();
    // Output projection and residual.
    rows16_each(n, [&](auto count) {
        constexpr int R = decltype(count)::value;
        #pragma unroll 1
        for (int t = warp; t < U; t += WARPS) {
            unsigned d[R][4][2];
            unit16<R, S>(d, [&](int m, int s) { return rows.x[m][TILE + s * 32 + lane]; }, attn.project, t);
            __half2 scale[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) scale[q] = h2(word(attn.gain + 32 * t + 8 * q + 2 * j));
            #pragma unroll
            for (int m = 0; m < R; ++m) fm_residual(rows.x[m], S, 0, t, d[m], scale);
        }
    });
    __syncthreads();
    rows_ffn16<C, WARPS, C / 16, false>(scratch, rows, tail.ffn);
    rows16_each(n, [&](auto count) {
        constexpr int R = decltype(count)::value;
        #pragma unroll 1
        for (int t = warp; t < U; t += WARPS) {
            unsigned d[R][4][2];
            unit16<R, S>(d, [&](int m, int s) { return rows.x[m][s * 32 + lane]; }, tail.value, t);
            #pragma unroll
            for (int m = 0; m < R; ++m) fm_store(rows.x[m] + TILE, S, 0, t, d[m]);
        }
    });
    __syncthreads();
    for (int i = threadIdx.x; i < 16 * n * CH; i += 32 * WARPS) {
        const int tile = rows.first + i / (16 * CH), window = tile >> 2, token = 16 * (tile & 3) + i / CH % 16, chunk = i % CH;
        const int pixel = window_pixel(geometry, window, token);
        if (pixel >= 0) {
            const uint4* const X = Rows16<C>::window(scratch, tile);
            *reinterpret_cast<uint4*>(reinterpret_cast<char*>(state) + static_cast<size_t>(pixel) * (2 * C) + 16 * chunk) = fm_get(X, S, token, chunk);
            *reinterpret_cast<uint4*>(reinterpret_cast<char*>(tail.out) + static_cast<size_t>(pixel) * (2 * C) + 16 * chunk) = fm_get(X + TILE, S, token, chunk);
        }
    }
}

// Warps per CTA of the row kernels. -DNR_R16_<C>=... overrides. Eight at both levels: at 256 channels four warps took
// 1.69 to 1.80 ms against eight warps' 1.61 on the sm_75 image on an RTX 5060 (window_pair16: 1.59). With eight warps the
// kernels have 92 to 140 registers on sm_75: one CTA per Turing SM at 512 channels, two at 256.
#ifndef NR_R16_256
#define NR_R16_256 8
#endif
#ifndef NR_R16_512
#define NR_R16_512 8
#endif
template<int C> struct Rows16Shape { static constexpr int warps = C == 512 ? NR_R16_512 : NR_R16_256; };

// Depthwise 3x3 of the FP16 value field (FP16 taps and accumulation, zero padding), output projection, residual;
// C = 64 to 512. CTA: U units of 16 * R consecutive pixels, G warps each (one per 32 output columns, or per 64 at
// 512 channels); a weight fragment feeds the R row tiles of the unit. taps: FP16 [9][C].
// UP: the up linear of the finer level (C -> C / 2, `up` in unit order) is applied to the block's output as well,
// FP16 [pixels][C / 2] into `low`: the level change is not a pass of its own.
template<int C, int R, int U, bool UP>
__global__ void dw16(Half* state, const Half* value, int width, int height, const Half* taps, const Half* project,
                     const Half* gain, const Half* up, Half* low, int start) {   // start: the launch's first CTA (flow.cuh)
    constexpr int S = C / 16, UN = C / 32, G = C == 512 ? 8 : C / 32, T = UN / G, CH = C / 8, CHUNKS = R * 16 * CH;
    constexpr int P = C / 4;                    // lane slots of four channels per pixel
    constexpr int NB = P >= 32 ? P / 32 : 1;    // channel blocks of 32 slots
    constexpr int PER = P >= 32 ? 1 : 32 / P;   // pixels per warp instruction (two at 64 channels)
    constexpr int SPLIT = G / NB;               // warps sharing the pixels of one channel block
    __shared__ alignas(16) uint4 xs[U][R * S * 32];   // state rows, A-FM
    __shared__ alignas(16) uint4 cs[U][R * S * 32];   // convolution result, A-FM; then the up linear's result
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, j = lane % 4;
    const int unit = warp / G, group = warp % G, rows = width * height;
    const int base = ((start + blockIdx.x) * U + unit) * (16 * R);
    const int valid = rows - base < 16 * R ? (rows - base > 0 ? rows - base : 0) : 16 * R;
    uint4* const x = xs[unit];
    uint4* const conv = cs[unit];
    char* const origin = reinterpret_cast<char*>(state) + static_cast<size_t>(base) * (2 * C);
    #pragma unroll 2
    for (int i = group * 32 + lane; i < CHUNKS; i += 32 * G) {
        const int token = i / CH, chunk = i % CH;
        fm_put(x, S, token, chunk, token < valid ? load16<C == 64>(origin + static_cast<size_t>(i) * 16) : make_uint4(0, 0, 0, 0));   // r5/tune-var
    }
    {
        const int channel = 4 * (P >= 32 ? (group % NB) * 32 + lane : lane % P), share = group / NB;
        __half2 tap[9][2];
        #pragma unroll
        for (int n = 0; n < 9; ++n) {
            tap[n][0] = h2(word(taps + n * C + channel));
            tap[n][1] = h2(word(taps + n * C + channel + 2));
        }
        // A lane walks a run of consecutive pixels and keeps the two columns it has already read (mid.cuh): three
        // 8-byte loads per pixel instead of nine. Taps outside the field are zeros in the sum.
        constexpr int RUN = 16 * R / (SPLIT * PER);
        const int first = (share * PER + (P >= 32 ? 0 : lane / P)) * RUN;
        const __half2 zero = __float2half2_rn(0.f);
        __half2 left[3][2], centre[3][2], right[3][2];
        auto column = [&](__half2 (&col)[3][2], const Half* v, int px, int py, int dx) {
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                uint2 codes = make_uint2(0, 0);
                if (px + dx >= 0 && px + dx < width && py + dy >= 0 && py + dy < height) {
                    codes = load8<C == 64>(v + (dy * width + dx) * C);   // r5/tune-var
                }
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
            unsigned* cell = reinterpret_cast<unsigned*>(conv + ((pixel >> 4) * S + channel / 16) * 32 + 4 * (pixel & 7) + (channel % 8) / 2) +
                             ((pixel >> 3) & 1) + 2 * ((channel >> 3) & 1);
            cell[0] = bits(lo);
            cell[4] = bits(hi);
            if (++px == width) { px = 0; ++py; }
        }
    }
    __syncthreads();
    if (valid > 0) {
        unsigned d[R][4][2];
        #pragma unroll
        for (int tt = 0; tt < T; ++tt) {
            const int t = group * T + tt;
            unit16<R, S>(d, [&](int m, int s) { return conv[(m * S + s) * 32 + lane]; }, project, t);
            __half2 scale[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) scale[q] = h2(word(gain + 32 * t + 8 * q + 2 * j));
            #pragma unroll
            for (int m = 0; m < R; ++m) fm_residual(x, S, m, t, d[m], scale);
        }
    }
    __syncthreads();
    #pragma unroll 2
    for (int i = group * 32 + lane; i < CHUNKS; i += 32 * G) {
        const int token = i / CH, chunk = i % CH;
        if (token < valid) store16<C == 64>(origin + static_cast<size_t>(i) * 16, fm_get(x, S, token, chunk));   // r5/tune-var
    }
    if constexpr (UP) {
        if (valid > 0 && group < UN / 2) {
            unsigned d[R][4][2];
            unit16<R, S>(d, [&](int m, int s) { return x[(m * S + s) * 32 + lane]; }, up, group);
            #pragma unroll
            for (int m = 0; m < R; ++m) fm_store(conv, S / 2, m, group, d[m]);
        }
        __syncthreads();
        char* const target = reinterpret_cast<char*>(low) + static_cast<size_t>(base) * C;
        #pragma unroll 2
        for (int i = group * 32 + lane; i < CHUNKS / 2; i += 32 * G) {
            const int token = i / (CH / 2), chunk = i % (CH / 2);
            if (token < valid) store16<C == 64>(target + static_cast<size_t>(i) * 16, fm_get(conv, S / 2, token, chunk));   // r5/tune-var
        }
    }
}

// Launch shapes. window_pair16: six decimal fields, warps * 100000 + R * 10000 + RQ * 1000 + RF * 100 + HC * 10 +
// LOC. dw16: R * 10 + U. -DNR_P16_<C>=..., -DNR_D16_<C>=... override, for tuning builds.
// The defaults must fit a Turing SM: 64 KB of shared memory (window_pair16: pair16_bytes; dw16: 64 * C * R * U
// bytes) and 65 536 registers. Measured on the RTX 5060 at 1080p, the 64-channel shape with the SM limited to the
// two CTAs a Turing SM holds (swarm/v2/midwin/REPORT.md).
#ifndef NR_P16_64
#define NR_P16_64 811120
#endif
#ifndef NR_P16_128
#define NR_P16_128 421112
#endif
#ifndef NR_P16_256
#define NR_P16_256 442222
#endif
#ifndef NR_P16_512
#define NR_P16_512 842142
#endif
#ifndef NR_D16_64
#define NR_D16_64 24
#endif
#ifndef NR_D16_128
#define NR_D16_128 21
#endif
#ifndef NR_D16_256
#define NR_D16_256 21
#endif
#ifndef NR_D16_512
#define NR_D16_512 11
#endif
template<int CODE> struct Pair16ShapeOf {
    static constexpr int warps = CODE / 100000, rows = CODE / 10000 % 10, qrows = CODE / 1000 % 10, frows = CODE / 100 % 10,
                         heads = CODE / 10 % 10, loc = CODE % 10;
};
template<int C> struct Pair16Shape : Pair16ShapeOf<C == 64 ? NR_P16_64 : C == 128 ? NR_P16_128 : C == 256 ? NR_P16_256 : NR_P16_512> { static constexpr int windows = 1; };
// The same tiles with two windows in a CTA of twice the warps, at 128 and 256 channels: the engine takes them where a product is an
// m16n8k16 (Engine::two16_, NR_V2_TWO). Machine A, nodes in ms, encoder and decoder, one window -> two: m16n8k16 0.522, 0.566 ->
// 0.494, 0.521 and 0.507, 0.602 -> 0.504, 0.516; m16n8k8, bound by its products, 0.733, 0.757 -> 0.756, 0.778 and 0.718, 0.782 ->
// 0.714, 0.766. At 64 channels two windows are slower in every shape (shared memory).
template<int C> struct Pair16Two : Pair16ShapeOf<C == 128 ? 821112 : C == 256 ? 842222 : 0> { static constexpr int windows = 2; };
template<int C> struct Dw16Shape {
    static constexpr int code = C == 64 ? NR_D16_64 : C == 128 ? NR_D16_128 : C == 256 ? NR_D16_256 : NR_D16_512;
    static constexpr int rows = code / 10, units = code % 10, groups = C == 512 ? 8 : C / 32;
};
