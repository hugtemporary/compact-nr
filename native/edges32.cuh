// V1, the two full-resolution blocks of a frame with everything around them (round 4, track "edges"), SM89+ images.
//   first32_e4   lift + block `first` + pooling: the feature field in, E4M3 skip and FP16 pooled state out
//   last32_e4    merge + block `last` + head + compose: skip and low-resolution state in, picture and history out
// They compute what onepass32_e4 MODE 3 and MODE 1 (with compose4 behind it) compute, bit for bit, from the same tables and with the
// same layouts in global memory (fragment order everywhere); the strips, the steps and the formats are described in onepass32.cuh. This
// file is the default path's shape only: one E4M3 term per weight (a calibrated model), an E4M3 skip, the compose inside.
//
// What bounds these kernels, and what follows from it (bench/ub2.cu, ub3.cu, and the variants in swarm/r4/edges/REPORT.md; the points
// marked * were found by the `half` track, swarm/r4/half/REPORT.md):
// - An MMA keeps a sub-core's tensor unit for 16 cycles. FP16 arithmetic (2 cycles), conversions to and from E4M3 (4 cycles) and MMAs
//   overlap: a mix of 1 MMA, 6 FP16 operations and 2 conversions runs at 17.6 cycles an MMA.
// - An access to shared memory beside that costs 5 to 6 cycles whatever its width: the weight tables of the row loop are stored as pairs
//   of MMAs, 16 bytes a lane and load, and the number of loads is what counts.
// - Four CTAs of four warps need at most 128 registers a thread; a kernel that sits at that limit pays in stalls and spills what it saves
//   in loads. With the loads twice as wide the expand weights cost 8 loads a step in shared memory and free 32 registers.
// - The convolution is a scatter: a value row goes into the sums of the three output rows it touches, two unfinished sums wait in
//   registers, and a lane reads two neighbours a step from shared memory instead of eighteen pixels. The additions come in the
//   order of the gather, so the result is the same bit for bit. Shared memory holds two value rows, y and y - 1, so that a warp ahead
//   never writes what a warp behind still reads (the ring of three rows of onepass32_e4 has that race).
// - * Rows g and g + 8 of an MMA's lane are the neighbouring pixels 2g and 2g + 1: one side of the convolution, the pooling pair and the
//   merge's interpolation are then in the lane's own registers.
// - * A plain global load that misses the L1 holds back every later shared load of its warp until its data is back. A texture fetch and
//   cp.async do not: every row is read ahead with one of those.

// Taps of the depthwise 3x3 by value: kernel parameters live in the constant bank, whose loads are no shared-memory loads. [tap][j]: the
// lane's four FP16 pairs of channels, times the inverse scale of the value rows.
struct Taps32 { Quad32 v[9][4]; };

// Weights of the row loop in shared memory as pairs of MMAs: [m / 2][lane] {b0, b1 of m, b0, b1 of m + 1}. `table`: pack_table32's layout.
__device__ __forceinline__ void pack_pairs(Quad32* out, const unsigned* table, int mmas) {
    for (int i = threadIdx.x; i < mmas / 2 * 32; i += blockDim.x) {
        const unsigned* const mine = table + i / 32 * 128 + i % 32 * 2;
        const Pair32 a = *reinterpret_cast<const Pair32*>(mine), b = *reinterpret_cast<const Pair32*>(mine + 64);
        out[i] = Quad32{{a.v[0], a.v[1], b.v[0], b.v[1]}};
    }
}
// Four MMAs on one A fragment, one per column tile, with the weights m to m + 3 of such a table (`mine`: its first entry of this lane).
__device__ __forceinline__ void mma_row(unsigned (&d)[4][2], const unsigned (&a)[4], const Quad32* mine, int m) {
    #pragma unroll
    for (int q = 0; q < 4; q += 2) {
        const Quad32 b = mine[(m + q) / 2 * 32];
        mma32(d[q][0], d[q][1], a[0], a[1], a[2], a[3], b.v[0], b.v[1]);
        mma32(d[q + 1][0], d[q + 1][1], a[0], a[1], a[2], a[3], b.v[2], b.v[3]);
    }
}
__device__ __forceinline__ void clear(unsigned (&d)[4][2]) {
    #pragma unroll
    for (int q = 0; q < 4; ++q) d[q][0] = d[q][1] = 0;
}

// Value rows in shared memory: the even pixels of the strip side by side, 64 bytes each, then the odd ones. A lane owns two neighbouring
// pixels; in plain order a warp would touch every other 64 bytes and take twice as long.
template<int PX> struct Line32 { static constexpr int bytes = (PX + 2) * 64, odd = (PX / 2 + 2) * 64; };   // odd: from pixel x (even) to x + 1

// Two FP16 pairs -> four E4M3 codes in one register, built from two 16-bit registers so that ptxas chains the conversions (the second
// one takes the first pair along) instead of merging them with a third instruction.
__device__ __forceinline__ unsigned e4four(unsigned low, unsigned high) {
    unsigned v = 0;
#if NR_HAS_E4
    unsigned short x, y;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(x) : "r"(low));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(y) : "r"(high));
    asm("mov.b32 %0, {%1, %2};" : "=r"(v) : "h"(x), "h"(y));
#endif
    return v;
}
__device__ __forceinline__ void fragment32(unsigned (&a)[4], const unsigned (&d)[4][2]) {   // to_fragment of fp8.cuh
    a[0] = e4four(d[0][0], d[1][0]);
    a[1] = e4four(d[0][1], d[1][1]);
    a[2] = e4four(d[2][0], d[3][0]);
    a[3] = e4four(d[2][1], d[3][1]);
}

struct Silu32 { __half2 high, c1, c0; };
// Expand, SiLU and contract of a row of 16 pixels: d is the contract's accumulator. Weights: expand from entry 0 of the table, contract
// from entry 16. The SiLU is the one of onepass32_e4 (its comment has the algebra).
__device__ __forceinline__ void feed_forward32(unsigned (&d)[4][2], const unsigned (&a)[4], const Quad32* mine, const Silu32& silu) {
    unsigned H[4][4];
    #pragma unroll
    for (int t = 0; t < 4; ++t) {
        clear(d);
        mma_row(d, a, mine, t * 4);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __half2 v = h2(d[i / 2][i % 2]), size = __habs2(v), u = __hmin2(size, silu.high);
            d[i / 2][i % 2] = bits(__hfma2(size, __hmul2(u, __hfma2(silu.c1, u, silu.c0)), v));
        }
        fragment32(H[t], d);
    }
    clear(d);
    #pragma unroll
    for (int s = 0; s < 4; ++s) mma_row(d, H[s], mine, 16 + s * 4);
}

// The convolution's sums with one more value row v (this lane's pixels x, x + 1; their outer neighbours come from shared memory):
// `done` is complete for the row above, `next` and `last` are what the row itself and the row below have so far.
template<int PX, class Tap>
__device__ __forceinline__ void scatter32(unsigned (&done)[4][2], unsigned (&next)[4][2], unsigned (&last)[4][2], Tap&& tap, const Byte* cell, const unsigned (&v)[4][2]) {
    const Quad32 left = *reinterpret_cast<const Quad32*>(cell + Line32<PX>::odd - 64), right = *reinterpret_cast<const Quad32*>(cell + 64);
    #pragma unroll
    for (int dx = 0; dx < 3; ++dx) {
        const Quad32 below = tap(6 + dx), at = tap(3 + dx), above = tap(dx);
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const int q = i / 2, h = i % 2, from = h + dx - 1;
            const __half2 value = h2(from < 0 ? left.v[q] : from > 1 ? right.v[q] : v[q][from & 1]);
            done[q][h] = bits(__hfma2(h2(below.v[q]), value, h2(dx == 0 ? next[q][h] : done[q][h])));
            next[q][h] = bits(__hfma2(h2(at.v[q]), value, h2(dx == 0 ? last[q][h] : next[q][h])));
            last[q][h] = bits(__hfma2(h2(above.v[q]), value, dx == 0 ? __float2half2_rn(0.f) : h2(last[q][h])));
        }
    }
}
template<int PX>
__device__ __forceinline__ void publish32(Byte* cell, const unsigned (&v)[4][2]) {
    #pragma unroll
    for (int h = 0; h < 2; ++h) *reinterpret_cast<Quad32*>(cell + h * Line32<PX>::odd) = Quad32{{v[0][h], v[1][h], v[2][h], v[3][h]}};
}

// A value the compiler must keep in its register: ptxas otherwise recomputes lane addresses from the thread id in every step.
__device__ __forceinline__ unsigned keep32(unsigned v, void* at) {
    const unsigned p = static_cast<unsigned>(__cvta_generic_to_shared(at));
    asm volatile("st.volatile.shared.b32 [%0], %1;" :: "r"(p), "r"(v));
    asm volatile("ld.volatile.shared.b32 %0, [%1];" : "=r"(v) : "r"(p));
    return v;
}

// The compose (compose_pixel, resample.cuh) on half a pixel: channels r, g (`odd` false) or b and the history's logit (`odd` true) as an
// FP16 pair in `head`; `seen` the same half of the warped history (its last half: 1 or 0 = valid), `rgba` the input pixel, `factors` the
// frame's residual_scale and blend_cap. The two lanes of a pixel are neighbours, the odd one sends the weight. Out: this half of the new
// history and of the output pixel.
__device__ __forceinline__ void compose_pair(unsigned head, unsigned seen, unsigned rgba, unsigned factors, bool odd, unsigned& kept, unsigned& bytes) {
    const Half scale = __ushort_as_half(static_cast<unsigned short>(factors)), cap = __ushort_as_half(static_cast<unsigned short>(factors >> 16));
    Half weight = half(0);
    if (seen >> 16) weight = clamp01(__hdiv(cap, __hadd(half(1), hexp(__hneg(__ushort_as_half(static_cast<unsigned short>(head >> 16)))))));
    const unsigned got = __shfl_sync(0xffffffffu, static_cast<unsigned>(__half_as_ushort(weight)), static_cast<int>(threadIdx.x % 32) | 1);
    const __half2 blend = both(__ushort_as_half(static_cast<unsigned short>(got)));
    const unsigned pair = odd ? rgba >> 16 : rgba;
    constexpr float byte = 1.f / 255.f;                                                 // the same halves as a division, for all 256 values
    const __half2 image = __floats2half2_rn((pair & 255u) * byte, (pair >> 8 & 255u) * byte);
    const __half2 zero = __float2half2_rn(0.f), one = __float2half2_rn(1.f);
    __half2 rgb = __hmin2(__hmax2(__hadd2(image, __hmul2(h2(head), both(scale))), zero), one);
    rgb = __hmin2(__hmax2(__hfma2(blend, __hsub2(h2(seen), rgb), rgb), zero), one);
    const unsigned v = bits(rgb);
    const unsigned low = static_cast<unsigned>(__float2int_rn(__half2float(__ushort_as_half(static_cast<unsigned short>(v))) * 255.f));
    const unsigned high = odd ? rgba >> 24 : static_cast<unsigned>(__float2int_rn(__half2float(__ushort_as_half(static_cast<unsigned short>(v >> 16))) * 255.f));
    kept = odd ? v & 0xffffu : v;
    bytes = low | high << 8;
}

// Rows [row0, row0 + bands * band) of the output, strips of 16 * WARPS - 4 pixels, one CTA per (strip, band); row0 and band even. Reads
// one row more of the field on each side. `field`: features16.cuh, as a linear texture of 4-byte texels.
template<int WARPS>
__global__ __maxnreg__(128) void first32_e4(cudaTextureObject_t field, Byte* skip, Half* pooled, int width, int height, int row0, int band, Block32 w, Taps32 small) {
#if NR_HAS_E4
    constexpr int PX = 16 * WARPS, LEFT = 2, INNER = PX - 4;
    __shared__ Quad32 table[20 * 32];                      // expand (entries 0 to 15), contract (16 to 31), value (32 to 35), project (36 to 39)
    __shared__ alignas(16) Byte ring[2][Line32<PX>::bytes];   // value rows y and y - 1
    __shared__ Quad32 lift_weights[2 * 32];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int local = 16 * warp + 2 * g;                   // strip coordinate of this lane's first pixel; the second is its right neighbour
    const int xs = static_cast<int>(blockIdx.x) * INNER - LEFT, y0 = row0 + static_cast<int>(blockIdx.y) * band;
    const bool in = xs + local >= 0 && xs + local < width;           // both pixels or neither: xs is even
    const bool put = local >= LEFT && local < LEFT + INNER && in;
    pack_pairs(table, w.table, 40);
    // The lift's codes go in as k 0 to 15 and again as k 16 to 31, against the two terms of its weights: words 0 and 2 of its table.
    for (int i = threadIdx.x; i < 2 * 32; i += blockDim.x) {
        const unsigned* const from = w.lift_table + (i / 32 * 64 + i % 32) * 4;
        lift_weights[i] = Quad32{{from[0], from[2], from[128], from[130]}};
    }
    unsigned fg[4], ag[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        fg[q] = word(w.ffn_gain + 8 * q + 2 * j);
        ag[q] = word(w.attention_gain + 8 * q + 2 * j);
    }
    const Silu32 silu{both(w.silu[1]), both(w.silu[2]), both(w.silu[3])};
    const __half2 contract_inverse = both(w.contract_inverse), project_inverse = both(w.project_inverse), lift_inverse = both(w.lift_inverse);
    Byte* const cell = ring[0] + keep32((local / 2 * 4 + j) * 16, ring[0] + 4 * threadIdx.x);
    const unsigned lane_at = keep32(lane * 16, ring[0] + 4 * threadIdx.x);
    const Quad32* const mine = reinterpret_cast<const Quad32*>(reinterpret_cast<const Byte*>(table) + lane_at);
    const Quad32* const lift_mine = reinterpret_cast<const Quad32*>(reinterpret_cast<const Byte*>(lift_weights) + lane_at);
    auto tap = [&](int k) { return small.v[k][j]; };
    int texel = ((y0 - 1) * width + xs + local) * 4 + j, next_row = y0 - 1;
    auto fetch = [&](unsigned (&to)[2]) {                            // the next row's codes of this lane: k 4j to 4j + 3 of its two pixels
        const bool inside = in && static_cast<unsigned>(next_row++) < static_cast<unsigned>(height);
        #pragma unroll
        for (int h = 0; h < 2; ++h) to[h] = inside ? tex1Dfetch<unsigned>(field, texel + 4 * h) : 0u;
        texel += width * 4;
    };
    unsigned state[2][4][2] = {}, ahead[2][2], next[4][2] = {}, last[4][2] = {}, above[4] = {};   // state, ahead: by the parity of the row
    Byte* target = skip + (static_cast<ptrdiff_t>(y0 - 2) * width + xs + local) * 32 + j * 8;
    Byte* target_low = reinterpret_cast<Byte*>(pooled) + (static_cast<ptrdiff_t>(y0 / 2 - 1) * (width / 2) + (xs + local) / 2) * 64 + j * 16;
    // One step: feed-forward and value of row y, then convolution, projection and output of row y - 1. ODD: the parity of y.
    auto advance = [&](int y, bool writes, auto odd) {
        constexpr int ODD = decltype(odd)::value;
        unsigned (&x)[4][2] = state[ODD], (&keep)[4][2] = state[1 - ODD], (&row)[2] = ahead[ODD];
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const Quad32 b = lift_mine[i * 32];
            #pragma unroll
            for (int k = 0; k < 2; ++k) {
                const int q = 2 * i + k;
                x[q][0] = x[q][1] = 0;
                mma32(x[q][0], x[q][1], row[0], row[1], row[0], row[1], b.v[2 * k], b.v[2 * k + 1]);
                x[q][0] = scaled(x[q][0], lift_inverse);
                x[q][1] = scaled(x[q][1], lift_inverse);
            }
        }
        fetch(ahead[1 - ODD]);
        unsigned a[4], d[4][2], done[4][2];
        fragment32(a, x);
        feed_forward32(d, a, mine, silu);
        #pragma unroll
        for (int i = 0; i < 8; ++i) x[i / 2][i % 2] = bits(__hfma2(h2(x[i / 2][i % 2]), h2(fg[i / 2]), __hmul2(h2(d[i / 2][i % 2]), contract_inverse)));
        fragment32(a, x);
        clear(d);
        mma_row(d, a, mine, 32);
        Byte* const line = cell + ODD * Line32<PX>::bytes;
        publish32<PX>(line, d);
        __syncthreads();
        scatter32<PX>(done, next, last, tap, line, d);
        fragment32(a, done);
        clear(d);
        mma_row(d, a, mine, 36);
        #pragma unroll
        for (int i = 0; i < 8; ++i) d[i / 2][i % 2] = bits(__hfma2(h2(keep[i / 2][i % 2]), h2(ag[i / 2]), __hmul2(h2(d[i / 2][i % 2]), project_inverse)));
        writes = writes && put && y - 1 < height;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const Pair32 codes{{e4four(d[0][h], d[1][h]), e4four(d[2][h], d[3][h])}};
            if (writes) *reinterpret_cast<Pair32*>(target + 32 * h) = codes;
        }
        target += static_cast<ptrdiff_t>(width) * 32;
        // The 2x2 average: the pixels of a pair are this lane's two, the rows y - 1 even and the next.
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const __half2 pair = __hadd2(h2(d[q][0]), h2(d[q][1]));
            if constexpr (ODD) above[q] = bits(pair);
            else above[q] = bits(__hmul2(__hadd2(h2(above[q]), pair), __float2half2_rn(0.25f)));
        }
        if constexpr (!ODD) {
            if (writes) *reinterpret_cast<Quad32*>(target_low) = Quad32{{above[0], above[1], above[2], above[3]}};
            target_low += static_cast<ptrdiff_t>(width / 2) * 64;
        }
    };
    fetch(ahead[1]);
    __syncthreads();
    #pragma unroll 1
    for (int step = 0; step < band + 2; step += 2) {
        advance(y0 - 1 + step, step > 0, std::integral_constant<int, 1>{});
        advance(y0 + step, step > 0, std::integral_constant<int, 0>{});
    }
#endif
}

__device__ __forceinline__ void copy_async4(void* to, const void* from) {
#if NR_HAS_E4
    asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(static_cast<unsigned>(__cvta_generic_to_shared(to))), "l"(from) : "memory");
#endif
}
__device__ __forceinline__ void async_commit() {
#if NR_HAS_E4
    asm volatile("cp.async.commit_group;" ::: "memory");
#endif
}
__device__ __forceinline__ void async_wait() {
#if NR_HAS_E4
    asm volatile("cp.async.wait_group 0;" ::: "memory");
#endif
}

// Rows [row0, row0 + bands * band) of the picture (rows past its height are not written), strips of 16 * WARPS - 2 pixels, one CTA per
// (strip, band); row0 and band even. Reads one row more of the skip on each side and the low rows (y - 1) >> 1 and the next of those.
// `skip`: E4M3 state as a linear texture of 8-byte texels; `low`: FP16 state, 16-byte texels.
template<int WARPS>
__global__ __maxnreg__(128) void last32_e4(cudaTextureObject_t skip, cudaTextureObject_t low, int width, int height, int row0, int band, Block32 w,
                                           const Half* skip_gain, const Half* up_gain, Compose32 out) {
#if NR_HAS_E4
    constexpr int PX = 16 * WARPS, LEFT = 1, INNER = PX - 2;
    __shared__ Quad32 table[18 * 32];                      // expand (entries 0 to 15), contract (16 to 31), value (32 to 35)
    __shared__ alignas(16) Byte ring[2][Line32<PX>::bytes];
    __shared__ Quad32 gains[2][4];
    __shared__ Quad32 taps[9][4];
    __shared__ Pair32 inputs[2][32 * WARPS];               // for the pixel half a lane composes in row y (slot y & 1): input pixel, warped history
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int local = 16 * warp + 2 * g;
    const int xs = static_cast<int>(blockIdx.x) * INNER - LEFT, y0 = row0 + static_cast<int>(blockIdx.y) * band;   // xs is odd
    unsigned BH[3][1][2];
    pack_pairs(table, w.table, 36);
    load_weights<3, 1>(BH, w.head_table);
    if (threadIdx.x < 36) {
        Quad32 tap;
        #pragma unroll
        for (int q = 0; q < 4; ++q) tap.v[q] = bits(__hmul2(h2(word(w.taps + (threadIdx.x / 4) * 32 + 8 * q + 2 * (threadIdx.x % 4))), both(w.value_inverse)));
        taps[threadIdx.x / 4][threadIdx.x % 4] = tap;
    }
    for (int i = threadIdx.x; i < 32; i += blockDim.x) {
        const int channel = fragment_channel32(i);
        reinterpret_cast<Half*>(gains[0])[i] = skip_gain[channel];
        reinterpret_cast<Half*>(gains[1])[i] = up_gain[channel];
    }
    unsigned fg[4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) fg[q] = word(w.ffn_gain + 8 * q + 2 * j);
    const Silu32 silu{both(w.silu[1]), both(w.silu[2]), both(w.silu[3])};
    const __half2 contract_inverse = both(w.contract_inverse);
    Byte* const cell = ring[0] + keep32((local / 2 * 4 + j) * 16, ring[0] + 4 * threadIdx.x);
    const Quad32* const mine = reinterpret_cast<const Quad32*>(reinterpret_cast<const Byte*>(table) + keep32(lane * 16, ring[0] + 4 * threadIdx.x));
    const Quad32* const mine_j = reinterpret_cast<const Quad32*>(reinterpret_cast<const Byte*>(taps) + keep32(j * 16, ring[0] + 4 * threadIdx.x));
    auto tap = [&](int k) { return mine_j[4 * k]; };
    const Quad32* const gains_mine = mine_j + (&gains[0][0] - &taps[0][0]);
    const int x0 = xs + local;
    const bool in[2] = {x0 >= 0 && x0 < width, x0 + 1 >= 0 && x0 + 1 < width};
    int texel = ((y0 - 1) * width + x0) * 4 + j, next_row = y0 - 1;
    auto fetch = [&](Pair32 (&to)[2]) {
        const bool inside = static_cast<unsigned>(next_row++) < static_cast<unsigned>(height);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            to[h] = Pair32{};
            if (inside && in[h]) {
                const uint2 v = tex1Dfetch<uint2>(skip, texel + 4 * h);
                to[h] = Pair32{{v.x, v.y}};
            }
        }
        texel += width * 4;
    };
    // Merge: output pixel x reads the low pixels (x - 1) >> 1 and the next one with weight 1/4 (x odd) or 3/4 (x even), clamped to the
    // field; the same for rows. This lane's pixels, odd and even, read the same two. `under`: the lower row of the pair in use, interpolated.
    const int sw = width / 2, sh = height / 2;
    const int low_texel[2] = {min(max((x0 - 1) >> 1, 0), sw - 1) * 4 + j, min(max(((x0 - 1) >> 1) + 1, 0), sw - 1) * 4 + j};
    int low_row = (y0 - 2) >> 1;
    Quad32 raw[2], under[2], later[2];
    auto fetch_low = [&]() {
        const int row = min(max(low_row++, 0), sh - 1) * sw * 4;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint4 v = tex1Dfetch<uint4>(low, row + low_texel[i]);
            raw[i] = Quad32{{v.x, v.y, v.z, v.w}};
        }
    };
    auto across = [&](Quad32 (&to)[2]) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) {
            const __half2 a = h2(raw[0].v[i % 4]), b = h2(raw[1].v[i % 4]);
            to[i / 4].v[i % 4] = bits(__hfma2(__float2half2_rn(i / 4 ? 0.75f : 0.25f), __hsub2(b, a), a));
        }
    };
    fetch_low();
    across(under);
    fetch_low();
    // The compose: lane (g, j) finishes the half j & 1 of pixel x0 + (j >> 1); rows advance by the pitches.
    const FrameData frame = *out.slot;
    const int column = local + (j >> 1), px = xs + column;
    const bool put = column >= LEFT && column < LEFT + INNER && px < out.g.width;
    const unsigned factors = static_cast<unsigned>(__half_as_ushort(out.control.residual_scale[0])) | static_cast<unsigned>(__half_as_ushort(out.control.residual_scale[1])) << 16;
    const Byte* picture = frame.input + static_cast<ptrdiff_t>(y0) * frame.input_pitch + 4 * px;
    Byte* output = frame.output + static_cast<ptrdiff_t>(y0) * frame.output_pitch + 4 * px + 2 * (j & 1);
    int at = (y0 * out.g.width + px) * 2 + (j & 1);
    auto ask = [&](int row) {
        if (!put || row >= out.g.height) return;
        copy_async4(&inputs[row & 1][threadIdx.x].v[0], picture);
        copy_async4(&inputs[row & 1][threadIdx.x].v[1], reinterpret_cast<const unsigned*>(out.warped) + at);
    };
    unsigned state_head[2] = {0u, 0u}, next[4][2] = {}, last[4][2] = {};
    Pair32 ahead[2][2];
    auto advance = [&](int y, bool writes, auto odd) {
        constexpr int ODD = decltype(odd)::value;
        unsigned x[4][2];
        Quad32 up[2];
        if constexpr (ODD) {
            // A new pair of low rows: the two output rows between them, y and y + 1, with weights 1/4 and 3/4.
            Quad32 fresh[2];
            across(fresh);
            const Quad32 gain = gains_mine[4];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half2 above = h2(under[i / 4].v[i % 4]), below = h2(fresh[i / 4].v[i % 4]), factor = h2(gain.v[i % 4]);
                const __half2 top = __hmul2(above, factor), rise = __hmul2(__hsub2(below, above), factor);
                up[i / 4].v[i % 4] = bits(__hfma2(__float2half2_rn(0.25f), rise, top));
                later[i / 4].v[i % 4] = bits(__hfma2(__float2half2_rn(0.75f), rise, top));
            }
            under[0] = fresh[0];
            under[1] = fresh[1];
        } else {
            up[0] = later[0];
            up[1] = later[1];
        }
        const bool row_in = static_cast<unsigned>(y) < static_cast<unsigned>(height);
        const Quad32 gain = gains_mine[0];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const Pair32 codes = ahead[ODD][h];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const __half2 v = h2(f16pair(codes.v[q / 2] >> (q % 2 * 16)));
                x[q][h] = in[h] && row_in ? bits(__hfma2(v, h2(gain.v[q]), h2(up[h].v[q]))) : 0u;
            }
        }
        fetch(ahead[1 - ODD]);
        if constexpr (!ODD) fetch_low();
        unsigned a[4], d[4][2], done[4][2];
        fragment32(a, x);
        feed_forward32(d, a, mine, silu);
        #pragma unroll
        for (int i = 0; i < 8; ++i) x[i / 2][i % 2] = bits(__hfma2(h2(x[i / 2][i % 2]), h2(fg[i / 2]), __hmul2(h2(d[i / 2][i % 2]), contract_inverse)));
        fragment32(a, x);
        clear(d);
        mma_row(d, a, mine, 32);
        // The head on the block's two operands instead of on its output, as in onepass32_e4: (head * gain) on this state in two E4M3
        // terms, (head * project) on the convolution below, on one accumulator.
        unsigned head_state[2] = {0u, 0u};
        mma_terms<1>(head_state, a, BH[0]);
        {
            unsigned rest[4][2], fine[4];
            #pragma unroll
            for (int i = 0; i < 8; ++i) {
                const __half2 first = h2(f16pair(a[i / 4 * 2 + i % 2] >> (i / 2 % 2 * 16)));
                rest[i / 2][i % 2] = bits(__hmul2(__hsub2(h2(x[i / 2][i % 2]), first), __float2half2_rn(16.f)));
            }
            fragment32(fine, rest);
            mma_terms<1>(head_state, fine, BH[2]);
        }
        Byte* const line = cell + ODD * Line32<PX>::bytes;
        publish32<PX>(line, d);
        __syncthreads();
        scatter32<PX>(done, next, last, tap, line, d);
        fragment32(a, done);
        unsigned four[2] = {state_head[0], state_head[1]};
        mma_terms<1>(four, a, BH[1]);
        state_head[0] = head_state[0];
        state_head[1] = head_state[1];
        // Lanes j = 0, 1 hold channels 2j, 2j + 1 of both pixels, lanes j = 2, 3 what the rounding of the weights left out of the same.
        // One exchange: j < 2 finish the first pixel, j >= 2 the second.
        const unsigned got = __shfl_xor_sync(0xffffffffu, j < 2 ? four[1] : four[0], 2);
        const unsigned value = bits(__hmul2(__hadd2(h2(j < 2 ? four[0] : got), h2(j < 2 ? got : four[1])), both(w.head_inverse)));
        if (writes) {
            async_wait();
            const Pair32 input = inputs[1 - ODD][threadIdx.x];                          // of row y - 1
            const unsigned rgba = input.v[0], seen = input.v[1];
            unsigned kept, bytes2;
            compose_pair(value, seen, rgba, factors, j & 1, kept, bytes2);
            if (put && y - 1 < out.g.height) {
                *reinterpret_cast<unsigned short*>(output) = static_cast<unsigned short>(bytes2);
                reinterpret_cast<unsigned*>(out.history)[at] = kept;
            }
            picture += frame.input_pitch;
            output += frame.output_pitch;
            at += out.g.width * 2;
            ask(y);
        }
        async_commit();
    };
    fetch(ahead[1]);
    ask(y0);
    async_commit();
    __syncthreads();
    #pragma unroll 1
    for (int step = 0; step < band + 2; step += 2) {
        advance(y0 - 1 + step, step > 0, std::integral_constant<int, 1>{});
        advance(y0 + step, step > 0, std::integral_constant<int, 0>{});
    }
#endif
}
