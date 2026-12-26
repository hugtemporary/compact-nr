// V1, SM89+: one level of 64 to 512 channels in one direction, as one launch (round four, track `mid`).
//   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16 for every product, FP16 accumulation (R3).
//
// The same arithmetic as window_pair_e4 (pair.cuh) followed by dw_g (mid.cuh), bit for bit:
//   A  [pooling + down linear | decoder merge | own state] -> feed-forward + residual -> K and V of the window
//   B  Q, attention, projection + residual -> feed-forward + residual of the DWConv block -> its value field
//   D  3x3 depthwise convolution -> projection + residual -> [up linear] -> state
//
// What is different is the unit of work. There a CTA is a window of 64 tokens, and 40 windows on 26 SMs that hold
// one each are two waves. Here a CTA owns a run of row tiles (16 tokens, a 4x4 block of pixels), every SM gets
// the same number of them to within one, and only the keys and values of a window cross from one CTA to another,
// through global memory, between stages A and B (the value field of the convolution between B and D). The CTAs
// meet there: a barrier across the grid (level_sync), or three launches with the state held in global memory.
//
// Everything in shared memory is an A fragment as to_fragment (fp8.cuh) builds it: [row tile][k step][lane][16
// bytes]. A warp reads or writes a fragment as one 16-byte access per lane, 512 contiguous bytes: no ldmatrix,
// no bank conflicts, no padding between rows.

struct LevelTile { short x, y; int slot; };   // block of 4x4 pixels (in blocks); slot = 4 * window + row tile in the window

struct LevelJob {
    const LevelTile* tiles;             // in window order
    int count, width, height;           // row tiles; the level's pixels
    int parties;                        // CTAs of the grid (they all meet in level_sync)
    Byte* state;                        // [height][width][C], E4M3, natural order
    PairHead head;                      // as window_pair_e4
    QW expand, grouped, mid, contract;  // unit order (repack_units), as window_pair_e4
    const Half* ffn_gain;
    QW qkv;
    const Half *temperature, *bias;
    QW project;
    const Half* gain;
    PairTail tail;                      // out: value field, [block y][block x][k step][lane][16 bytes]
    const Half* taps;                   // [9][C]
    QW dw_project;                      // unit order, K in fragment order
    const Half* dw_gain;
    QW up, up_second;                   // up linear (C -> C / 2), unit order, K in fragment order
    Half* low;                          // its result, FP16 [height][width][C / 2]
    Byte *keys, *values;                // [window][head][2048]; zero where a window has no pixels
    Byte* hold;                         // state between the stages when it cannot stay in shared memory
    int* sync;                          // four counters, zero before the launch and after it; then how often the clock released a wait
};

// All CTAs of the grid meet here. Terminates: every CTA of the grid arrives once per call site, and they are all
// resident (cooperative launch). Should that ever not hold, the clock lets the waiting CTAs go after 2^27 cycles
// (about 50 ms): the picture is wrong, the grid still ends, and level_leave puts the counters back to zero because
// every CTA adds to every counter exactly once in any case. `released` counts these (the engine logs them at its end).
__device__ __forceinline__ void level_sync(int* counter, int parties, int* released) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(counter, 1) + 1 < parties) {
            const long long start = clock64();
            while (*const_cast<volatile int*>(counter) < parties) {
                if (clock64() - start > (1ll << 27)) { atomicAdd(released, 1); break; }
            }
        }
        __threadfence();
    }
    __syncthreads();
}
__device__ __forceinline__ void level_leave(int* sync, int parties) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        if (atomicAdd(sync + 3, 1) + 1 == parties) {   // everyone is past the other counters
            sync[0] = sync[1] = sync[2] = 0;
            __threadfence();
            sync[3] = 0;
        }
    }
}

// NR_LEVEL_ABL (bench only): 1 the weights of level_mma come from one 2 KB block; 2 no MMAs in level_mma.
#ifndef NR_LEVEL_ABL
#define NR_LEVEL_ABL 0
#endif
// NR_LEVEL_TRACE (bench only): clock of every warp at the marked places of the feed-forward, [warp][n].
#ifdef NR_LEVEL_TRACE
__device__ unsigned level_trace[32][128];
#define NR_LEVEL_AT(k) if (threadIdx.x % 32 == 0 && blockIdx.x == 3 && trace_at < 128) level_trace[threadIdx.x / 32][trace_at++] = static_cast<unsigned>(clock()) << 4 | (k);
#else
#define NR_LEVEL_AT(k)
#endif
// The fragment of row tile m, k step s.
template<int S> __device__ __forceinline__ uint4* level_cell(Byte* tile, int m, int s) {
    return reinterpret_cast<uint4*>(tile + (m * S + s) * 512) + threadIdx.x % 32;
}
__device__ __forceinline__ uint4 fragment4(const unsigned (&d)[4][2]) {
    unsigned f[4];
    to_fragment(f, d);
    return make_uint4(f[0], f[1], f[2], f[3]);
}

// NR_LEVEL_TEX=1: weights through a texture over one allocation that holds them all (level_arena, set by the host). A plain
// global load that misses the L1 holds back every later shared load of its warp until its data is there, about 600
// cycles (found by the `half` track, swarm/r4/half/bench/order2.cu); a texture fetch does not, and here every fetch of
// weights is followed by the loads of the fragments they meet. It gained nothing in these kernels: NR_LEVEL_TEX=1 is for
// the bench only (the engine does not set level_arena); the default is plain loads.
#ifndef NR_LEVEL_TEX
#define NR_LEVEL_TEX 0
#endif
struct LevelArena { const uint4* base; cudaTextureObject_t texture; };
__constant__ LevelArena level_arena;
#if NR_LEVEL_TEX
using LevelAt = int;              // index of 16 bytes in the arena
#else
using LevelAt = const uint4*;
#endif
// The weights of unit `unit` of a tensor in unit order (repack_units), STEPS k steps: this lane's first words. A
// block of weights is 2 KB: the B words of two k steps for the unit's four column tiles.
template<int STEPS> __device__ __forceinline__ LevelAt level_unit(const QW& w, size_t unit) {
#if NR_LEVEL_TEX
    return static_cast<int>(reinterpret_cast<const uint4*>(w.w) - level_arena.base) + static_cast<int>(unit) * (STEPS / 2) * 128 + threadIdx.x % 32;
#else
    return reinterpret_cast<const uint4*>(w.w) + unit * (STEPS / 2) * 128 + threadIdx.x % 32;
#endif
}
__device__ __forceinline__ void level_block(uint4 (&v)[4], LevelAt b) {
#if NR_LEVEL_ABL & 1
    b = LevelAt{} + threadIdx.x % 32;   // no traffic (texture build only)
#endif
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
#if NR_LEVEL_TEX
        v[q] = tex1Dfetch<uint4>(level_arena.texture, b + 32 * q);
#else
        v[q] = b[32 * q];
#endif
    }
}
// NR_LEVEL_EXACT (experiment): row tiles past `valid` are computed too (their results are dropped where they would
// reach global memory), so the products and the epilogues of a job are one straight run of instructions.
#ifndef NR_LEVEL_EXACT
#define NR_LEVEL_EXACT 0
#endif
#define NR_LEVEL_LIVE(m, valid) (NR_LEVEL_EXACT || (m) < (valid))
#if NR_LEVEL_ABL & 2
#define NR_LEVEL_MMA(d0, d1, a, b0, b1) d0 ^= (a).x ^ b0 ^ (a).z, d1 ^= (a).y ^ b1 ^ (a).w
#else
#define NR_LEVEL_MMA(d0, d1, a, b0, b1) mma32(d0, d1, (a).x, (a).y, (a).z, (a).w, b0, b1)
#endif

// y = a . w^T for `valid` of R row tiles and NB units of 32 columns. cell(m, s): fragment of row tile m, step s.
// b(c): weights of unit c. v holds the first block of every unit on entry and the blocks at after(c) on return:
// weights are requested two k steps ahead of their MMAs, across jobs and barriers. A fragment feeds 4 * NB MMAs
// and a weight word R: with NB = 1 the reads of the fragments took two thirds of what the SM's load unit can do.
template<int NB, int R, int STEPS, class Cell, class Weights, class After>
__device__ __forceinline__ void level_mma(unsigned (&d)[NB][R][4][2], Cell&& cell, Weights&& b, After&& after, uint4 (&v)[NB][4], int valid) {
    #pragma unroll
    for (int i = 0; i < NB * R * 8; ++i) d[i / (R * 8)][i / 8 % R][i / 2 % 4][i % 2] = 0;
    auto step = [&](int s, bool high) {
        uint4 x[R];
        #pragma unroll
        for (int m = 0; m < R; ++m) {
#if NR_LEVEL_ABL & 8
            x[m] = make_uint4(v[0][0].x + m, v[0][0].y, v[0][1].x, v[0][1].y);   // no fragment loads
#else
            x[m] = cell(NR_LEVEL_LIVE(m, valid) ? m : 0, s);
#endif
        }
        #pragma unroll
        for (int m = 0; m < R; ++m) if (NR_LEVEL_LIVE(m, valid)) {
            #pragma unroll
            for (int c = 0; c < NB; ++c) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) NR_LEVEL_MMA(d[c][m][q][0], d[c][m][q][1], x[m], high ? v[c][q].z : v[c][q].x, high ? v[c][q].w : v[c][q].y);
            }
        }
    };
    auto pair = [&](int p, bool last) {
        uint4 n[NB][4];
        #pragma unroll
        for (int c = 0; c < NB; ++c) level_block(n[c], last ? after(c) : b(c) + 128 * (p + 1));
        step(2 * p, false);
        step(2 * p + 1, true);
        #pragma unroll
        for (int i = 0; i < NB * 4; ++i) v[i / 4][i % 4] = n[i / 4][i % 4];
    };
    if constexpr (STEPS <= 4) {
        #pragma unroll
        for (int p = 0; p < STEPS / 2; ++p) pair(p, p + 1 == STEPS / 2);
    } else {
        #pragma unroll 1
        for (int p = 0; p < STEPS / 2; ++p) pair(p, p + 1 == STEPS / 2);
    }
}

// One unit for R row tiles, unrolled, with background(i) behind the i-th product. A warp's products are 16 cycles
// apart and an FP16 instruction takes two (a conversion four): the epilogue of the unit before fits in between. Run
// after the products, by warps that are in step because they read the same weights, it leaves the MMA unit idle.
template<int R, int STEPS, class Cell, class Background>
__device__ __forceinline__ void level_spread(unsigned (&d)[R][4][2], Cell&& cell, LevelAt b, LevelAt next, uint4 (&v)[4], int valid, Background&& background) {
    #pragma unroll
    for (int i = 0; i < R * 8; ++i) d[i / 8][i / 2 % 4][i % 2] = 0;
    #pragma unroll
    for (int p = 0; p < STEPS / 2; ++p) {
        uint4 n[4];
        level_block(n, p + 1 < STEPS / 2 ? b + 128 * (p + 1) : next);
        #pragma unroll
        for (int k = 0; k < 2 * R; ++k) {
            const int high = k / R, m = k % R;
            const uint4 x = cell(m < valid ? m : 0, 2 * p + high);
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                if (m < valid) mma32(d[m][q][0], d[m][q][1], x.x, x.y, x.z, x.w, high ? v[q].z : v[q].x, high ? v[q].w : v[q].y);
                background((p * 2 * R + k) * 4 + q);
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) v[q] = n[q];
    }
}
// Word `i` of the 8 * R words of a unit's accumulators through the activation; every eighth completes a fragment.
template<int R> __device__ __forceinline__ void level_activate(unsigned (&u)[R][4][2], uint4 (&h)[R], int i, __half2 inverse) {
    unsigned& w = u[i / 8][i / 2 % 4][i % 2];
    w = silu2(scaled(w, inverse));
    if (i % 8 == 7) h[i / 8] = fragment4(u[i / 8]);
}

// How the jobs of a phase are dealt. A phase is `units` weight groups by `rows` groups of row tiles, and the last
// row group is usually short. What has to be equal is the work of the four sub-cores, not of the warps: a warp alone
// keeps its sub-core's MMA unit busy. So a weight group, with all its row groups, belongs to one sub-core (warp % 4;
// its warps then read the same weights at about the same time, out of L1), when the groups are a multiple of four.
template<int WARPS> struct LevelDeal {
    int units, rows, at, end;
    bool whole;
    __device__ __forceinline__ LevelDeal(int units_, int rows_) : units(units_), rows(rows_) {
        const int warp = threadIdx.x / 32;
        whole = units % 4 == 0;
        at = whole ? warp / 4 : warp;
        end = whole ? units / 4 * rows : units * rows;
    }
    __device__ __forceinline__ static int stride(bool whole) { return whole ? WARPS / 4 : WARPS; }
    __device__ __forceinline__ bool live() const { return at < end; }
    __device__ __forceinline__ bool more() const { return at + stride(whole) < end; }
    __device__ __forceinline__ void next() { at += stride(whole); }
    __device__ __forceinline__ int unit(int k) const { return whole ? k / rows * 4 + threadIdx.x / 32 % 4 : k / rows; }
    __device__ __forceinline__ int unit() const { return unit(at); }
    __device__ __forceinline__ int row() const { return at % rows; }
    __device__ __forceinline__ int next_unit() const { return unit(at + stride(whole)); }
    __device__ __forceinline__ int first_unit() const { return unit(at) % units; }   // of a new deal; any unit for a warp without jobs
};

#ifndef NR_LEVEL_STAGGER
#define NR_LEVEL_STAGGER 0
#endif
__device__ __forceinline__ void level_stagger() {
    const int late = threadIdx.x / 128 * NR_LEVEL_STAGGER;
    if (late) { const unsigned start = clock(); while (clock() - start < static_cast<unsigned>(late)) {} }
}

// A dense layer of the CTA's n row tiles: `groups` groups of NB units, by row groups of R row tiles. b(u, c): weights
// of unit c of group u; after(c): what the warp's next phase begins with. out(u, c, m, d): takes the accumulator of
// unit c of group u, row tile m. Ends synchronised.
template<int WARPS, int NB, int R, int STEPS, class Cell, class Weights, class After, class Out>
__device__ __forceinline__ void level_phase(int groups, int n, uint4 (&v)[NB][4], Cell&& cell, Weights&& b, After&& after, Out&& out) {
    LevelDeal<WARPS> deal(groups, (n + R - 1) / R);
    if (!deal.live()) {
        #pragma unroll
        for (int c = 0; c < NB; ++c) level_block(v[c], after(c));
    }
    #pragma unroll 1
    for (; deal.live(); deal.next()) {
        const int u = deal.unit(), r0 = deal.row() * R, valid = n - r0;
        const bool more = deal.more();
        const int then = deal.next_unit();
        unsigned d[NB][R][4][2];
        level_mma<NB, R, STEPS>(d, [&](int m, int s) { return cell(r0 + m, s); }, [&](int c) { return b(u, c); },
                                [&](int c) { return more ? b(then, c) : after(c); }, v, valid);
        #pragma unroll
        for (int m = 0; m < R; ++m) if (NR_LEVEL_LIVE(m, valid)) {
            #pragma unroll
            for (int c = 0; c < NB; ++c) out(u, c, r0 + m, d[c][m]);
        }
    }
    __syncthreads();
}
// The first weight group of this warp in a phase of `groups` groups.
template<class Shape> __device__ __forceinline__ int level_own(int groups, int n) {
    return LevelDeal<Shape::WARPS>(groups, (n + Shape::R - 1) / Shape::R).first_unit();
}

// x = E4M3(x * gain + d * inverse), one fragment of unit t (residual_store of window_e4.cuh).
__device__ __forceinline__ void level_residual(uint4* cell, unsigned (&d)[4][2], const Half* gain, int t, __half2 inverse) {
    const uint4 o = *cell;
    const unsigned old[4] = {o.x, o.y, o.z, o.w};
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        const __half2 scale = h2(word(gain + 32 * t + 8 * q + 2 * (threadIdx.x % 4)));
        unsigned x0 = old[q & 2] >> (16 * (q & 1)), x1 = old[(q & 2) + 1] >> (16 * (q & 1));
        d[q][0] = bits(__hfma2(h2(f16pair(x0 & 0xffffu)), scale, __hmul2(h2(d[q][0]), inverse)));
        d[q][1] = bits(__hfma2(h2(f16pair(x1 & 0xffffu)), scale, __hmul2(h2(d[q][1]), inverse)));
    }
    *cell = fragment4(d);
}

// Launch shape. WARPS per CTA; NT row tiles held at once; R row tiles and NB units per job; RF row tiles per
// register chain of the feed-forward; MA row tiles per attention job.
template<int WARPS_, int NT_, int R_, int NB_, int RF_, int MA_, int PER_SM_ = 1, bool SPREAD_ = false> struct LevelShapeOf {
    static constexpr int PER_SM = PER_SM_;   // CTAs per SM
    static constexpr bool SPREAD = SPREAD_;  // the activation of a unit runs between the products of the next (level_spread)
    static constexpr int WARPS = WARPS_, NT = NT_, R = R_, NB = NB_, RF = RF_, MA = MA_;
};

// First weights of the feed-forward for this warp (what level_ffn finds in v).
template<int C, class Shape> __device__ __forceinline__ LevelAt level_ffn_first(const QW& expand, int n, int c) {
    constexpr int S = C / 32;
    if constexpr (C == 512) return level_unit<S>(expand, 2 * (threadIdx.x / 32) + c);
    else return level_unit<S>(expand, LevelDeal<Shape::WARPS>(S, (n + Shape::RF - 1) / Shape::RF).first_unit() * 4 + c);
}

// Feed-forward and residual of n row tiles: X * gain + ffn(X). v: level_ffn_first on entry, after(c) on return.
// Ends synchronised.
template<int C, class Shape, class After>
__device__ __forceinline__ void level_ffn(Byte* X, Byte* T, int n, const QW& expand, const QW& grouped, const QW& mid,
                                          const QW& contract, const Half* gain, uint4 (&v)[Shape::NB][4], After&& after) {
    constexpr int S = C / 32, WARPS = Shape::WARPS, R = Shape::R, NB = Shape::NB, RF = Shape::RF;
#ifdef NR_LEVEL_TRACE
    int trace_at = 0;
#endif
    NR_LEVEL_AT(0)
    const int own = level_own<Shape>(S / NB, n);
    const __half2 expand_inverse = both(expand.inverse), mid_inverse = both(mid.inverse), contract_inverse = both(contract.inverse);
    auto contract_unit = [&](int u, int c) { return level_unit<S>(contract, NB * u + c); };
    if constexpr (C == 512) {
        // One warp per group: its two units of expand for all row tiles (through T), then its chain 64 -> 256 ->
        // SiLU -> 64, RF row tiles at a time. Nothing crosses warps, so there is no barrier inside.
        static_assert(WARPS == 8 && Shape::NT <= R && NB <= 2, "one warp per group, all row tiles in one job");
        const __half2 grouped_inverse = both(grouped.inverse);
        const int group = threadIdx.x / 32;
        #pragma unroll 1
        for (int t = 0; t < 2; t += NB) {
            unsigned d[NB][R][4][2];
            level_mma<NB, R, S>(d, [&](int m, int s) { return *level_cell<S>(X, m, s); }, [&](int c) { return level_unit<S>(expand, 2 * group + t + c); },
                                [&](int c) { return t + NB < 2 ? level_unit<S>(expand, 2 * group + t + NB + c) : level_unit<2>(grouped, group * 8 + c); }, v, n);
            #pragma unroll
            for (int m = 0; m < R; ++m) if (NR_LEVEL_LIVE(m, n)) {
                #pragma unroll
                for (int c = 0; c < NB; ++c) {
                    finish<false>(d[c][m], expand_inverse);
                    *level_cell<S>(T, m, 2 * group + t + c) = fragment4(d[c][m]);
                }
            }
        }
        #pragma unroll 1
        for (int r0 = 0; r0 < n; r0 += RF) {
            const int valid = n - r0;
            if constexpr (Shape::SPREAD) {
                uint4 E[RF][2], H[8][RF], w[4];
                #pragma unroll
                for (int i = 0; i < 2 * RF; ++i) E[i / 2][i % 2] = *level_cell<S>(T, r0 + (i / 2 < valid ? i / 2 : 0), 2 * group + i % 2);
                #pragma unroll
                for (int q = 0; q < 4; ++q) w[q] = v[0][q];
                unsigned u[8][RF][4][2], e[RF][4][2];
                #pragma unroll
                for (int k = 0; k < 8; ++k) {
                    level_spread<RF, 2>(u[k], [&](int m, int s) { return E[m][s]; }, LevelAt{},
                                        k < 7 ? level_unit<2>(grouped, group * 8 + k + 1) : level_unit<8>(mid, group * 2), w, valid,
                                        [&](int i) { if (k > 0 && i < 8 * RF) level_activate<RF>(u[k - 1], H[k - 1], i, grouped_inverse); });
                }
                #pragma unroll
                for (int t = 0; t < 2; ++t) {
                    level_spread<RF, 8>(e, [&](int m, int s) { return H[s][m]; }, level_unit<8>(mid, group * 2 + t), level_unit<8>(mid, group * 2 + (t == 0)), w, valid,
                                        [&](int i) { if (t == 0 && i < 8 * RF) level_activate<RF>(u[7], H[7], i, grouped_inverse); });
                    #pragma unroll
                    for (int m = 0; m < RF; ++m) if (m < valid) {
                        finish<false>(e[m], mid_inverse);
                        *level_cell<S>(T, r0 + m, 2 * group + t) = fragment4(e[m]);
                    }
                }
            } else {
            uint4 E[RF][2], H[RF][8];
            #pragma unroll
            for (int i = 0; i < 2 * RF; ++i) E[i / 2][i % 2] = *level_cell<S>(T, r0 + (NR_LEVEL_LIVE(i / 2, valid) ? i / 2 : 0), 2 * group + i % 2);
            // Weights in the order of use: eight blocks of `grouped`, eight of `mid`.
            uint4 w[4], ahead[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) w[q] = v[0][q];
            auto advance = [&](int k) {   // block k + 1 of the sixteen behind block k
                level_block(ahead, k < 7 ? level_unit<2>(grouped, group * 8 + k + 1) : level_unit<8>(mid, group * 2) + 128 * (k < 15 ? k - 7 : 0));
            };
            unsigned e[RF][4][2];
            #pragma unroll
            for (int k = 0; k < 16; ++k) {
                advance(k);
                if (k < 8 || k % 4 == 0) {
                    #pragma unroll
                    for (int i = 0; i < 8 * RF; ++i) e[i / 8][i / 2 % 4][i % 2] = 0;
                }
                #pragma unroll
                for (int m = 0; m < RF; ++m) if (NR_LEVEL_LIVE(m, valid)) {
                    const uint4 a0 = k < 8 ? E[m][0] : H[m][2 * (k % 4)], a1 = k < 8 ? E[m][1] : H[m][2 * (k % 4) + 1];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) NR_LEVEL_MMA(e[m][q][0], e[m][q][1], a0, w[q].x, w[q].y);
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) NR_LEVEL_MMA(e[m][q][0], e[m][q][1], a1, w[q].z, w[q].w);
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) w[q] = ahead[q];
                if (k < 8) {
                    #pragma unroll
                    for (int m = 0; m < RF; ++m) {
                        finish<true>(e[m], grouped_inverse);
                        H[m][k] = fragment4(e[m]);
                    }
                } else if (k % 4 == 3) {
                    #pragma unroll
                    for (int m = 0; m < RF; ++m) if (NR_LEVEL_LIVE(m, valid)) {
                        finish<false>(e[m], mid_inverse);
                        *level_cell<S>(T, r0 + m, 2 * group + k / 12) = fragment4(e[m]);
                    }
                }
            }
            }
            #pragma unroll
            for (int c = 0; c < NB; ++c) {
                if (r0 + RF < n) level_block(v[c], level_unit<2>(grouped, group * 8 + c));
                else level_block(v[c], contract_unit(own, c));
            }
        }
    } else {
        if (NR_LEVEL_STAGGER) level_stagger();
        #pragma unroll 1
        for (LevelDeal<WARPS> deal(S, (n + RF - 1) / RF); deal.live(); deal.next()) {
            const int group = deal.unit(), r0 = deal.row() * RF, valid = n - r0;
            if constexpr (Shape::SPREAD) {
                static_assert(NB == 1, "one unit at a time");
                uint4 H[4][RF];
                unsigned u[4][RF][4][2], e[RF][4][2];
                #pragma unroll
                for (int t = 0; t < 4; ++t) {
                    level_spread<RF, S>(u[t], [&](int m, int s) { return *level_cell<S>(X, r0 + m, s); }, level_unit<S>(expand, group * 4 + t),
                                        t < 3 ? level_unit<S>(expand, group * 4 + t + 1) : level_unit<4>(mid, group), v[0], valid, [&](int i) {
                        constexpr int every = S / 2;   // 4 * RF * S products, 8 * RF words
                        if (t > 0 && i % every == 0) level_activate<RF>(u[t - 1], H[t - 1], i / every, expand_inverse);
                    });
                }
                level_spread<RF, 4>(e, [&](int m, int s) { return H[s][m]; }, level_unit<4>(mid, group),
                                    deal.more() ? level_unit<S>(expand, deal.next_unit() * 4) : contract_unit(own, 0), v[0], valid,
                                    [&](int i) { if (i < 8 * RF) level_activate<RF>(u[3], H[3], i, expand_inverse); });
                #pragma unroll
                for (int m = 0; m < RF; ++m) if (m < valid) {
                    finish<false>(e[m], mid_inverse);
                    *level_cell<S>(T, r0 + m, group) = fragment4(e[m]);
                }
            } else {
            uint4 H[RF][4];
            #pragma unroll
            for (int t = 0; t < 4; t += NB) {
                unsigned e[NB][RF][4][2];
                level_mma<NB, RF, S>(e, [&](int m, int s) { return *level_cell<S>(X, r0 + m, s); }, [&](int c) { return level_unit<S>(expand, group * 4 + t + c); },
                                     [&](int c) { return t + NB < 4 ? level_unit<S>(expand, group * 4 + t + NB + c) : level_unit<4>(mid, group); }, v, valid);
                NR_LEVEL_AT(1)
                #pragma unroll
                for (int m = 0; m < RF; ++m) {
                    #pragma unroll
                    for (int c = 0; c < NB; ++c) {
#if NR_LEVEL_ABL & 4
                        H[m][t + c] = make_uint4(e[c][m][0][0], e[c][m][1][1], e[c][m][2][0], e[c][m][3][1]);
#else
                        finish<true>(e[c][m], expand_inverse);
                        H[m][t + c] = fragment4(e[c][m]);
#endif
                    }
                }
            }
            NR_LEVEL_AT(2)
            unsigned e[RF][4][2];
            uint4 w[2][4];
            level_block(w[1], level_unit<4>(mid, group) + 128);
            #pragma unroll
            for (int q = 0; q < 4; ++q) w[0][q] = v[0][q];
            #pragma unroll
            for (int c = 0; c < NB; ++c) {
                level_block(v[c], deal.more() ? level_unit<S>(expand, deal.next_unit() * 4 + c) : contract_unit(own, c));
            }
            #pragma unroll
            for (int i = 0; i < 8 * RF; ++i) e[i / 8][i / 2 % 4][i % 2] = 0;
            #pragma unroll
            for (int s = 0; s < 4; ++s) {
                #pragma unroll
                for (int m = 0; m < RF; ++m) if (NR_LEVEL_LIVE(m, valid)) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) NR_LEVEL_MMA(e[m][q][0], e[m][q][1], H[m][s], s % 2 ? w[s / 2][q].z : w[s / 2][q].x, s % 2 ? w[s / 2][q].w : w[s / 2][q].y);
                }
            }
            #pragma unroll
            for (int m = 0; m < RF; ++m) if (NR_LEVEL_LIVE(m, valid)) {
                finish<false>(e[m], mid_inverse);
                *level_cell<S>(T, r0 + m, group) = fragment4(e[m]);
            }
            }
            NR_LEVEL_AT(3)
        }
    }
    NR_LEVEL_AT(4)
    __syncthreads();
    NR_LEVEL_AT(5)
    level_phase<WARPS, NB, R, S>(S / NB, n, v, [&](int m, int s) { return *level_cell<S>(T, m, s); }, contract_unit, after,
        [&](int u, int c, int m, unsigned (&d)[4][2]) { level_residual(level_cell<S>(X, m, NB * u + c), d, gain, NB * u + c, contract_inverse); });
    NR_LEVEL_AT(6)
}

// Address of the word of token t and 16-channel chunk c, column group n (0 to 3), in a row tile of fragments.
__device__ __forceinline__ unsigned* level_word(Byte* tile, int t, int c, int n) {
    return reinterpret_cast<unsigned*>(tile + (c / 2) * 512 + ((t % 8) * 4 + n) * 16 + (t / 8 + 2 * (c % 2)) * 4);
}
// 16 channels of one token, in fragment order (to_fragment_order), into a row tile of fragments and back.
__device__ __forceinline__ void level_put(Byte* tile, int t, int c, uint4 v) {
    *level_word(tile, t, c, 0) = v.x; *level_word(tile, t, c, 1) = v.y; *level_word(tile, t, c, 2) = v.z; *level_word(tile, t, c, 3) = v.w;
}
__device__ __forceinline__ uint4 level_get(Byte* tile, int t, int c) {
    return make_uint4(*level_word(tile, t, c, 0), *level_word(tile, t, c, 1), *level_word(tile, t, c, 2), *level_word(tile, t, c, 3));
}

enum { LEVEL_A = 1, LEVEL_B = 2, LEVEL_D = 4 };
// NR_LEVEL_CLOCK (bench only): cycles spent in every phase, all rounds together, [CTA][phase] in level_clock.
#ifdef NR_LEVEL_CLOCK
__device__ long long level_clock[256][32];
__device__ __forceinline__ long long level_time() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
#define NR_LEVEL_MARK(n) if (threadIdx.x == 0) { \
        const long long now = clock64(); \
        if (n == 0) { for (int i = 0; i < 16; ++i) level_clock[blockIdx.x][i] = 0; level_clock[blockIdx.x][16] = level_time(); level_clock[blockIdx.x][18] = now; } \
        else level_clock[blockIdx.x][n] += now - level_last; \
        level_last = now; \
        if (n == 14) { level_clock[blockIdx.x][17] = level_time(); level_clock[blockIdx.x][19] = now; } }
#else
#define NR_LEVEL_MARK(n)
#endif

// Grid: `parties` CTAs of 32 * WARPS threads, dynamic shared memory level_bytes<C, NT>.
// A CTA takes its share of the row tiles in rounds of at most Shape::NT.
// IN: 0, 1, 3, 4 as window_pair_e4. UP: E4M3 terms of the folded up linear, 0 none.
// MANY: the CTA's share takes several rounds, or the stages are launches of their own (STAGES: which of A, B and D
// this one runs): the state goes through `hold` between the stages. Otherwise it stays in shared memory, and the
// queries are made with the keys and values in stage A.
template<int C, int NT> constexpr int level_bytes = 2 * NT * 16 * C;

// __launch_bounds__: the register limit of the occupancy the shape is made for; without it ptxas takes twice as many.
template<int C, class Shape, bool MANY, int IN, int UP, int DT = 2, int STAGES = 7>
__global__ void __launch_bounds__(32 * Shape::WARPS, Shape::PER_SM) level_e4(const LevelJob a) {
#if NR_HAS_E4
    constexpr int WARPS = Shape::WARPS, NT = Shape::NT, R = Shape::R, NB = Shape::NB, MA = Shape::MA;
    static_assert(MANY || STAGES == 7, "stages of their own exchange the state in global memory");
    constexpr int S = C / 32, HEADS = C / 32, TB = 16 * C;   // TB: bytes of a row tile
    extern __shared__ __align__(16) Byte level_shared[];
    Byte* const X = level_shared;
    Byte* const T = X + NT * TB;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int across = (a.width + 3) / 4;   // blocks per row of the value field
    const int first = static_cast<int>(static_cast<long long>(blockIdx.x) * a.count / a.parties);
    const int mine = static_cast<int>(static_cast<long long>(blockIdx.x + 1) * a.count / a.parties) - first;
    const int rounds = MANY ? (mine + NT - 1) / NT : 1;
    auto round_start = [&](int r) { return first + r * mine / rounds; };
    // Pixel (x, y) of token t of a tile; false outside the field.
    auto pixel_of = [&](LevelTile tile, int t, int& x, int& y) {
        x = 4 * tile.x + t % 4;
        y = 4 * tile.y + t / 4;
        return x < a.width && y < a.height;
    };
    auto restore = [&](int t0, int n) {
        for (int i = threadIdx.x; i < n * C; i += 32 * WARPS) reinterpret_cast<uint4*>(X)[i] = reinterpret_cast<const uint4*>(a.hold + static_cast<size_t>(t0) * TB)[i];
        __syncthreads();
    };
    auto save = [&](int t0, int n) {
        for (int i = threadIdx.x; i < n * C; i += 32 * WARPS) reinterpret_cast<uint4*>(a.hold + static_cast<size_t>(t0) * TB)[i] = reinterpret_cast<const uint4*>(X)[i];
        __syncthreads();
    };
    uint4 v[NB][4];   // the weights this warp needs next, requested before the barrier in front of them
#ifdef NR_LEVEL_CLOCK
    long long level_last = 0;
#endif
    NR_LEVEL_MARK(0)

    if constexpr (STAGES & LEVEL_A) {
        #pragma unroll 1
        for (int round = 0; round < rounds; ++round) {
            const int t0 = round_start(round), n = round_start(round + 1) - t0;
            auto to_expand = [&](int c) { return level_ffn_first<C, Shape>(a.expand, n, c); };
            if constexpr (IN == 0 || IN == 3) {
                #pragma unroll
                for (int c = 0; c < NB; ++c) level_block(v[c], to_expand(c));
            }
            // ---- Input of the level into X ----
            if constexpr (IN == 0) {
                for (int i = threadIdx.x; i < n * C; i += 32 * WARPS) {
                    const int m = i / C, t = i % C / (C / 16), c = i % (C / 16);
                    int x, y;
                    uint4 v = make_uint4(0, 0, 0, 0);
                    if (pixel_of(a.tiles[t0 + m], t, x, y)) v = to_fragment_order(ldq(reinterpret_cast<const char*>(a.state) + (static_cast<size_t>(y) * a.width + x) * C + 16 * c));
                    level_put(X + m * TB, t, c, v);
                }
                __syncthreads();
            } else if constexpr (IN == 3) {
                const int sw = a.width / 2, sh = a.height / 2;
                const __half2 near = __float2half2_rn(0.25f), far = __float2half2_rn(0.75f);
                for (int i = threadIdx.x; i < n * C; i += 32 * WARPS) {
                    const int m = i / C, t = i % C / (C / 16), chunk = i % (C / 16);
                    int x, y;
                    uint4 v = make_uint4(0, 0, 0, 0);
                    if (pixel_of(a.tiles[t0 + m], t, x, y)) {
                        int qx = (x + 1) >> 1, qy = (y + 1) >> 1;
                        int x0 = max(qx - 1, 0), x1 = min(qx, sw - 1), y0 = max(qy - 1, 0), y1 = min(qy, sh - 1);
                        const __half2 wx = (x & 1) ? near : far, wy = (y & 1) ? near : far;
                        const char* low = static_cast<const char*>(a.head.input) + 32 * chunk;
                        const char* ta = low + (static_cast<size_t>(y0) * sw + x0) * (2 * C);
                        const char* tb = low + (static_cast<size_t>(y0) * sw + x1) * (2 * C);
                        const char* tc = low + (static_cast<size_t>(y1) * sw + x0) * (2 * C);
                        const char* td = low + (static_cast<size_t>(y1) * sw + x1) * (2 * C);
                        const char* gains = reinterpret_cast<const char*>(a.head.gain) + 32 * chunk;
                        uint4 old = ldq(reinterpret_cast<const char*>(a.state) + (static_cast<size_t>(y) * a.width + x) * C + 16 * chunk);
                        unsigned codes[4] = {old.x, old.y, old.z, old.w}, merged[4];
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            uint4 pa = ldq(ta + 16 * h), pb = ldq(tb + 16 * h), pc = ldq(tc + 16 * h), pe = ldq(td + 16 * h), gn = ldq(gains + 16 * h);
                            unsigned wa[4] = {pa.x, pa.y, pa.z, pa.w}, wb[4] = {pb.x, pb.y, pb.z, pb.w}, wc[4] = {pc.x, pc.y, pc.z, pc.w},
                                     we[4] = {pe.x, pe.y, pe.z, pe.w}, wg[4] = {gn.x, gn.y, gn.z, gn.w};
                            #pragma unroll
                            for (int k = 0; k < 4; ++k) {
                                __half2 top = __hfma2(wx, __hsub2(h2(wb[k]), h2(wa[k])), h2(wa[k]));
                                __half2 bottom = __hfma2(wx, __hsub2(h2(we[k]), h2(wc[k])), h2(wc[k]));
                                __half2 up = __hfma2(wy, __hsub2(bottom, top), top);
                                wa[k] = e4pair(bits(__hfma2(h2(f16pair(codes[2 * h + k / 2] >> (16 * (k % 2)))), h2(wg[k]), up)));
                            }
                            merged[2 * h] = wa[0] | wa[1] << 16;
                            merged[2 * h + 1] = wa[2] | wa[3] << 16;
                        }
                        v = to_fragment_order(make_uint4(merged[0], merged[1], merged[2], merged[3]));
                    }
                    level_put(X + m * TB, t, chunk, v);
                }
                __syncthreads();
            } else {
                // Pooled operand of the down linear into T: K / 32 steps of fragments per row tile, stride TB.
                constexpr int K = IN == 2 || IN == 4 ? 64 : C / 2;
                const size_t below = static_cast<size_t>(2 * a.width) * (C / 2) * (IN == 2 ? 2 : 1);
                if constexpr (IN == 4) {
                    const __half2 unit = __float2half2_rn(state_scale), sixteen = __float2half2_rn(16.f);
                    for (int i = threadIdx.x; i < 32 * n; i += 32 * WARPS) {
                        const int m = i / 32, t = i % 32 / 2, c = i % 2;
                        int x, y;
                        uint4 q1 = make_uint4(0, 0, 0, 0), q2 = q1;
                        if (pixel_of(a.tiles[t0 + m], t, x, y)) {
                            const char* p = static_cast<const char*>(a.head.input) + (static_cast<size_t>(y) * a.width + x) * 64 + 32 * c;
                            unsigned one[4], two[4];
                            #pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                uint4 l = ldq(p + 16 * h);
                                unsigned s[4] = {scaled(l.x, unit), scaled(l.y, unit), scaled(l.z, unit), scaled(l.w, unit)}, c1[4], c2[4];
                                #pragma unroll
                                for (int k = 0; k < 4; ++k) {
                                    c1[k] = e4pair(s[k]);
                                    c2[k] = e4pair(bits(__hmul2(__hsub2(h2(s[k]), h2(f16pair(c1[k]))), sixteen)));
                                }
                                one[2 * h] = c1[0] | c1[1] << 16; one[2 * h + 1] = c1[2] | c1[3] << 16;
                                two[2 * h] = c2[0] | c2[1] << 16; two[2 * h + 1] = c2[2] | c2[3] << 16;
                            }
                            q1 = to_fragment_order(make_uint4(one[0], one[1], one[2], one[3]));
                            q2 = to_fragment_order(make_uint4(two[0], two[1], two[2], two[3]));
                        }
                        level_put(T + m * TB, t, c, q1);
                        level_put(T + m * TB, t, c + 2, q2);
                    }
                } else {
                    static_assert(IN == 1, "the FP16 state of level 0 is pooled by the kernel in front");
                    const __half2 quarter = __float2half2_rn(0.25f);
                    for (int i = threadIdx.x; i < n * (C / 2); i += 32 * WARPS) {
                        const int m = i / (C / 2), t = i % (C / 2) / (C / 32), c = i % (C / 32);
                        int x, y;
                        uint4 v = make_uint4(0, 0, 0, 0);
                        if (pixel_of(a.tiles[t0 + m], t, x, y)) {
                            const char* p = static_cast<const char*>(a.head.input) + static_cast<size_t>(2 * y) * below + (2 * x) * (C / 2) + 16 * c;
                            uint4 pa = ldq(p), pb = ldq(p + C / 2), pc = ldq(p + below), pe = ldq(p + below + C / 2);
                            v = to_fragment_order(make_uint4(pool_codes(pa.x, pb.x, pc.x, pe.x, quarter), pool_codes(pa.y, pb.y, pc.y, pe.y, quarter),
                                                             pool_codes(pa.z, pb.z, pc.z, pe.z, quarter), pool_codes(pa.w, pb.w, pc.w, pe.w, quarter)));
                        }
                        level_put(T + m * TB, t, c, v);
                    }
                }
                __syncthreads();
                NR_LEVEL_MARK(1)
                // Down linear into X; the two terms of a unit are two units on the same fragments.
                const __half2 sixteenth = __float2half2_rn(0.0625f), down_inverse = both(a.head.down.inverse);
                {
                    uint4 t[DT][4];
                    auto terms = [&](int u, int c) { return level_unit<K / 32>(c ? a.head.second : a.head.down, u); };
                    LevelDeal<WARPS> deal(S, (n + R - 1) / R);
                    #pragma unroll
                    for (int c = 0; c < DT; ++c) level_block(t[c], terms(deal.first_unit(), c));
                    #pragma unroll 1
                    for (; deal.live(); deal.next()) {
                        const int u = deal.unit(), r0 = deal.row() * R, valid = n - r0, then = deal.more() ? deal.next_unit() : u;
                        unsigned d[DT][R][4][2];
                        level_mma<DT, R, K / 32>(d, [&](int m, int s) { return *level_cell<S>(T, r0 + m, s); }, [&](int c) { return terms(u, c); },
                                                 [&](int c) { return terms(then, c); }, t, valid);
                        #pragma unroll
                        for (int m = 0; m < R; ++m) if (NR_LEVEL_LIVE(m, valid)) {
                            if constexpr (DT == 2) {
                                #pragma unroll
                                for (int i = 0; i < 8; ++i) d[0][m][i / 2][i % 2] = bits(__hfma2(h2(d[1][m][i / 2][i % 2]), sixteenth, h2(d[0][m][i / 2][i % 2])));
                            }
                            finish<false>(d[0][m], down_inverse);
                            *level_cell<S>(X, r0 + m, u) = fragment4(d[0][m]);
                        }
                    }
                    #pragma unroll
                    for (int c = 0; c < NB; ++c) level_block(v[c], to_expand(c));
                }
                __syncthreads();
            }

            NR_LEVEL_MARK(2)
            // The units of QKV made here: K and V of a head, and its Q unless the state is spilled (then in stage B).
            constexpr int KINDS = MANY ? 2 : 3;
            const int kind_groups = KINDS * HEADS / NB;
            auto qkv_unit = [&](int u, int c) { const int i = NB * u + c; return level_unit<S>(a.qkv, i / KINDS * 3 + i % KINDS + (3 - KINDS)); };
            level_ffn<C, Shape>(X, T, n, a.expand, a.grouped, a.mid, a.contract, a.ffn_gain, v, [&](int c) { return qkv_unit(level_own<Shape>(kind_groups, n), c); });
            NR_LEVEL_MARK(3)

            // ---- Keys and values, straight from the accumulators to global memory; queries into T ----
            const __half2 qkv_inverse = both(a.qkv.inverse);
            level_phase<WARPS, NB, R, S>(kind_groups, n, v, [&](int m, int s) { return *level_cell<S>(X, m, s); }, qkv_unit,
                [&](int c) { return level_unit<S>(MANY ? a.qkv : a.project, (NB * level_own<Shape>(S / NB, n) + c) * (MANY ? 3 : 1)); },
                [&](int u, int c, int m, unsigned (&d)[4][2]) {
                    const int i = NB * u + c, head = i / KINDS, kind = i % KINDS + (3 - KINDS);   // 0 q, 1 k, 2 v
                    const int slot = a.tiles[t0 + (NR_LEVEL_EXACT && m >= n ? 0 : m)].slot, part = slot % 4;
                    const size_t at = (static_cast<size_t>(slot / 4) * HEADS + head) * 2048;
                    finish<false>(d, qkv_inverse);
                    if (kind == 0) {
                        normalise_rows(d, __half2float(a.temperature[head]));
                        *level_cell<S>(T, m, head) = fragment4(d);
                    } else if (NR_LEVEL_EXACT && m >= n) {
                    } else if (kind == 1) {
                        // B fragments of key tiles 2 * part and 2 * part + 1
                        normalise_rows(d, 16.f);
                        const uint4 f = fragment4(d);
                        *reinterpret_cast<uint4*>(a.keys + at + part * 512 + 16 * lane) = make_uint4(f.x, f.z, f.y, f.w);
                    } else {
                        // Transposed: [column tile q][lane of channel 8q + g'][word `part`: tokens of this row tile].
                        // Lanes g and g ^ 1 complete each other's words (global_dense_finish).
                        Byte* base = a.values + at + 4 * part;
                        const int target = 4 * (2 * j + (g & 1)) + g / 2;
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            unsigned lo = e4pair(d[q][0]), hi = e4pair(d[q][1]);
                            unsigned own = g & 1 ? (lo >> 8 & 0xffu) | (hi >> 8 & 0xffu) << 8 : (lo & 0xffu) | (hi & 0xffu) << 8;
                            unsigned wanted = g & 1 ? (lo & 0xffu) | (hi & 0xffu) << 8 : (lo >> 8 & 0xffu) | (hi >> 8 & 0xffu) << 8;
                            unsigned theirs = __shfl_xor_sync(0xffffffffu, wanted, 4);
                            unsigned x = g & 1 ? (theirs & 0xffu) | (own & 0xffu) << 8 | (theirs >> 8 & 0xffu) << 16 | (own >> 8 & 0xffu) << 24
                                               : (own & 0xffu) | (theirs & 0xffu) << 8 | (own >> 8 & 0xffu) << 16 | (theirs >> 8 & 0xffu) << 24;
                            *reinterpret_cast<unsigned*>(base + q * 512 + target * 16) = x;
                        }
                    }
                });
            NR_LEVEL_MARK(4)
            if (MANY) save(t0, n);
        }
    }
    if constexpr (STAGES == 7) level_sync(a.sync, a.parties, a.sync + 4);
    NR_LEVEL_MARK(5)

    if constexpr (STAGES & LEVEL_B) {
        #pragma unroll 1
        for (int round = 0; round < rounds; ++round) {
            const int t0 = round_start(round), n = round_start(round + 1) - t0;
            auto project_unit = [&](int u, int c) { return level_unit<S>(a.project, NB * u + c); };
            const int own = level_own<Shape>(S / NB, n);   // this warp's first group in a phase of S units
            if constexpr (MANY) {
                #pragma unroll
                for (int c = 0; c < NB; ++c) level_block(v[c], level_unit<S>(a.qkv, (NB * own + c) * 3));
                restore(t0, n);
                const __half2 qkv_inverse = both(a.qkv.inverse);
                level_phase<WARPS, NB, R, S>(HEADS / NB, n, v, [&](int m, int s) { return *level_cell<S>(X, m, s); },
                    [&](int u, int c) { return level_unit<S>(a.qkv, (NB * u + c) * 3); }, [&](int c) { return project_unit(own, c); },
                    [&](int u, int c, int m, unsigned (&d)[4][2]) {
                        finish<false>(d, qkv_inverse);
                        normalise_rows(d, __half2float(a.temperature[NB * u + c]));
                        *level_cell<S>(T, m, NB * u + c) = fragment4(d);
                    });
            }
            NR_LEVEL_MARK(6)
            // ---- Attention: a head's queries, MA row tiles at a time, against the 64 keys of their windows; the
            // result replaces Q. The row tiles of a job are independent, which hides the latencies of one another ----
            const int packs = (n + MA - 1) / MA;
            #pragma unroll 1
            for (int job = warp; job < HEADS * packs; job += WARPS) {
                const int head = job / packs, m0 = job % packs * MA;
                const __half2 slope = __float2half2_rn(0.044921875f / 16.f), unscale = __float2half2_rn(0.015625f);
                uint4* cell[MA];
                size_t at[MA];
                int part[MA];
                unsigned W[MA][8][2], P[MA][2][4], o[MA][4][2];
                #pragma unroll
                for (int i = 0; i < MA; ++i) {
                    const int m = m0 + i < n ? m0 + i : m0, slot = a.tiles[t0 + m].slot;   // a short job repeats a row tile
                    cell[i] = level_cell<S>(T, m, head);
                    at[i] = (static_cast<size_t>(slot / 4) * HEADS + head) * 2048 + 16 * lane;
                    part[i] = slot % 4;
                }
                #pragma unroll
                for (int i = 0; i < MA; ++i) {
                    const uint4 Q = *cell[i];
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint4 key = *reinterpret_cast<const uint4*>(a.keys + at[i] + 512 * k);
                        W[i][2 * k][0] = W[i][2 * k][1] = W[i][2 * k + 1][0] = W[i][2 * k + 1][1] = 0;
                        mma32(W[i][2 * k][0], W[i][2 * k][1], Q.x, Q.y, Q.z, Q.w, key.x, key.y);
                        mma32(W[i][2 * k + 1][0], W[i][2 * k + 1][1], Q.x, Q.y, Q.z, Q.w, key.z, key.w);
                    }
                }
                float total[MA][2];
                #pragma unroll
                for (int i = 0; i < MA; ++i) {
                    const uint4* bias = reinterpret_cast<const uint4*>(a.bias) + ((head * 4 + part[i]) * 4) * 32 + lane;
                    __half2 sum0 = __float2half2_rn(0.f), sum1 = sum0;
                    #pragma unroll
                    for (int k = 0; k < 4; ++k) {
                        const uint4 offset = bias[32 * k];
                        const unsigned shift[4] = {offset.x, offset.y, offset.z, offset.w};
                        #pragma unroll
                        for (int c = 0; c < 2; ++c) {
                            W[i][2 * k + c][0] = attention_weight2(__hfma2(h2(W[i][2 * k + c][0]), slope, h2(shift[2 * c])));
                            W[i][2 * k + c][1] = attention_weight2(__hfma2(h2(W[i][2 * k + c][1]), slope, h2(shift[2 * c + 1])));
                            sum0 = __hadd2(sum0, h2(W[i][2 * k + c][0]));
                            sum1 = __hadd2(sum1, h2(W[i][2 * k + c][1]));
                        }
                    }
                    total[i][0] = __half2float(__low2half(sum0)) + __half2float(__high2half(sum0));
                    total[i][1] = __half2float(__low2half(sum1)) + __half2float(__high2half(sum1));
                }
                #pragma unroll
                for (int bit = 1; bit < 4; bit *= 2) {
                    #pragma unroll
                    for (int i = 0; i < 2 * MA; ++i) total[i / 2][i % 2] += __shfl_xor_sync(0xffffffffu, total[i / 2][i % 2], bit);
                }
                #pragma unroll
                for (int i = 0; i < MA; ++i) {
                    const __half2 inverse0 = __float2half2_rn(64.f / fmaxf(total[i][0], 0.00006103515625f));
                    const __half2 inverse1 = __float2half2_rn(64.f / fmaxf(total[i][1], 0.00006103515625f));
                    #pragma unroll
                    for (int s = 0; s < 2; ++s) {
                        unsigned p[4][2];
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) {
                            p[q][0] = bits(__hmul2(h2(W[i][4 * s + q][0]), inverse0));
                            p[q][1] = bits(__hmul2(h2(W[i][4 * s + q][1]), inverse1));
                        }
                        to_fragment(P[i][s], p);
                    }
                }
                #pragma unroll
                for (int i = 0; i < MA; ++i) {
                    uint4 value[4];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        value[q] = *reinterpret_cast<const uint4*>(a.values + at[i] + 512 * q);
                        o[i][q][0] = o[i][q][1] = 0;
                        mma32(o[i][q][0], o[i][q][1], P[i][0][0], P[i][0][1], P[i][0][2], P[i][0][3], value[q].x, value[q].y);
                    }
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) mma32(o[i][q][0], o[i][q][1], P[i][1][0], P[i][1][1], P[i][1][2], P[i][1][3], value[q].z, value[q].w);
                }
                #pragma unroll
                for (int i = 0; i < MA; ++i) if (m0 + i < n) {
                    finish<false>(o[i], unscale);
                    *cell[i] = fragment4(o[i]);
                }
            }
            __syncthreads();
            NR_LEVEL_MARK(7)
            // ---- Output projection and residual ----
            const __half2 project_inverse = both(a.project.inverse);
            level_phase<WARPS, NB, R, S>(S / NB, n, v, [&](int m, int s) { return *level_cell<S>(T, m, s); }, project_unit,
                [&](int c) { return level_ffn_first<C, Shape>(a.tail.expand, n, c); },
                [&](int u, int c, int m, unsigned (&d)[4][2]) { level_residual(level_cell<S>(X, m, NB * u + c), d, a.gain, NB * u + c, project_inverse); });
            NR_LEVEL_MARK(8)
            // ---- The DWConv block: feed-forward, then its value field ----
            auto value_unit = [&](int u, int c) { return level_unit<S>(a.tail.value, NB * u + c); };
            level_ffn<C, Shape>(X, T, n, a.tail.expand, a.tail.grouped, a.tail.mid, a.tail.contract, a.tail.gain, v, [&](int c) { return value_unit(own, c); });
            NR_LEVEL_MARK(9)
            const __half2 value_inverse = both(a.tail.value.inverse);
            level_phase<WARPS, NB, R, S>(S / NB, n, v, [&](int m, int s) { return *level_cell<S>(X, m, s); }, value_unit,
                [&](int c) { return level_unit<S>(a.dw_project, NB * own + c); },
                [&](int u, int c, int m, unsigned (&d)[4][2]) {
                    const LevelTile tile = a.tiles[t0 + (NR_LEVEL_EXACT && m >= n ? 0 : m)];
                    finish<false>(d, value_inverse);
                    if (NR_LEVEL_EXACT && m >= n) return;
                    *level_cell<S>(a.tail.out + (static_cast<size_t>(tile.y) * across + tile.x) * TB, 0, NB * u + c) = fragment4(d);
                });
            if (MANY) save(t0, n);
        }
    }
    NR_LEVEL_MARK(10)
    if constexpr (STAGES == 7) level_sync(a.sync + 1, a.parties, a.sync + 4);
    NR_LEVEL_MARK(11)

    if constexpr (STAGES & LEVEL_D) {
        #pragma unroll 1
        for (int round = 0; round < rounds; ++round) {
            const int t0 = round_start(round), n = round_start(round + 1) - t0;
            const int own = level_own<Shape>(S / NB, n);
            if constexpr (MANY) {
                #pragma unroll
                for (int c = 0; c < NB; ++c) level_block(v[c], level_unit<S>(a.dw_project, NB * own + c));
            }
            if (MANY) restore(t0, n);
            // ---- Convolution: a lane computes one word (four channels in fragment order) of a tile's 16 pixels ----
            for (int i = threadIdx.x; i < n * (C / 4); i += 32 * WARPS) {
                const int m = i / (C / 4), w = i % (C / 4), s = w / 8, half = w / 4 % 2, column = w % 4;
                const LevelTile tile = a.tiles[t0 + m];
                const int channel = 32 * s + 16 * half + 2 * column;
                __half2 tap[9][2];
                #pragma unroll
                for (int k = 0; k < 9; ++k) {
                    tap[k][0] = h2(word(a.taps + k * C + channel));
                    tap[k][1] = h2(word(a.taps + k * C + channel + 8));
                }
                const Byte* field = a.tail.out + s * 512 + column * 16 + half * 8;
                const int x0 = 4 * tile.x, y0 = 4 * tile.y;
                // All 36 words around the tile are requested before any is used: one latency of L2 for the tile.
                unsigned codes[6][6];
                #pragma unroll
                for (int k = 0; k < 36; ++k) {
                    const int x = x0 - 1 + k / 6, y = y0 - 1 + k % 6;
                    codes[k / 6][k % 6] = 0;
                    if (x >= 0 && x < a.width && y >= 0 && y < a.height) {
                        codes[k / 6][k % 6] = *reinterpret_cast<const unsigned*>(field + (static_cast<size_t>(y >> 2) * across + (x >> 2)) * TB +
                                                                                 ((y & 1) * 4 + (x & 3)) * 64 + (y >> 1 & 1) * 4);
                    }
                }
                __half2 v[3][6][2];
                auto convert = [&](int at, int column) {
                    #pragma unroll
                    for (int k = 0; k < 6; ++k) {
                        v[at][k][0] = h2(f16pair(codes[column][k]));
                        v[at][k][1] = h2(f16pair(codes[column][k] >> 16));
                    }
                };
                convert(0, 0);
                convert(1, 1);
                #pragma unroll
                for (int dx = 0; dx < 4; ++dx) {
                    const int l = dx % 3, c = (dx + 1) % 3, r = (dx + 2) % 3;
                    convert(r, dx + 2);
                    #pragma unroll
                    for (int dy = 0; dy < 4; ++dy) {
                        __half2 low = __float2half2_rn(0.f), high = low;
                        #pragma unroll
                        for (int k = 0; k < 3; ++k) {
                            low = __hfma2(tap[3 * k][0], v[l][dy + k][0], low);
                            high = __hfma2(tap[3 * k][1], v[l][dy + k][1], high);
                            low = __hfma2(tap[3 * k + 1][0], v[c][dy + k][0], low);
                            high = __hfma2(tap[3 * k + 1][1], v[c][dy + k][1], high);
                            low = __hfma2(tap[3 * k + 2][0], v[r][dy + k][0], low);
                            high = __hfma2(tap[3 * k + 2][1], v[r][dy + k][1], high);
                        }
                        const int t = 4 * dy + dx;
                        *level_word(T + m * TB, t, 2 * s + half, column) = e4pair(bits(low)) | e4pair(bits(high)) << 16;
                    }
                }
            }
            __syncthreads();
            NR_LEVEL_MARK(12)
            const __half2 dw_inverse = both(a.dw_project.inverse);
            level_phase<WARPS, NB, R, S>(S / NB, n, v, [&](int m, int s) { return *level_cell<S>(T, m, s); },
                [&](int u, int c) { return level_unit<S>(a.dw_project, NB * u + c); },
                [&](int c) { return level_unit<S>(a.dw_project, NB * own + c); },
                [&](int u, int c, int m, unsigned (&d)[4][2]) { level_residual(level_cell<S>(X, m, NB * u + c), d, a.dw_gain, NB * u + c, dw_inverse); });
            NR_LEVEL_MARK(13)
            for (int i = threadIdx.x; i < n * C; i += 32 * WARPS) {
                const int m = i / C, t = i % C / (C / 16), c = i % (C / 16);
                int x, y;
                if (pixel_of(a.tiles[t0 + m], t, x, y)) {
                    *reinterpret_cast<uint4*>(a.state + (static_cast<size_t>(y) * a.width + x) * C + 16 * c) = to_column_order(level_get(X + m * TB, t, c));
                }
            }
            if constexpr (UP) {
                // The up linear on the block's output, FP16 [token][C / 2] in T, then to its place by 16 bytes.
                const __half2 up_inverse = both(a.up.inverse), sixteenth = __float2half2_rn(0.0625f);
                uint4 t[UP][4];   // the two terms of a unit are two units on the same fragments
                auto terms = [&](int u, int c) { return level_unit<S>(c ? a.up_second : a.up, u); };
                LevelDeal<WARPS> deal(S / 2, (n + R - 1) / R);
                #pragma unroll
                for (int c = 0; c < UP; ++c) level_block(t[c], terms(deal.first_unit(), c));
                #pragma unroll 1
                for (; deal.live(); deal.next()) {
                    const int u = deal.unit(), r0 = deal.row() * R, valid = n - r0, then = deal.more() ? deal.next_unit() : u;
                    unsigned d[UP][R][4][2];
                    level_mma<UP, R, S>(d, [&](int m, int s) { return *level_cell<S>(X, r0 + m, s); }, [&](int c) { return terms(u, c); },
                                        [&](int c) { return terms(then, c); }, t, valid);
                    #pragma unroll
                    for (int m = 0; m < R; ++m) if (NR_LEVEL_LIVE(m, valid)) {
                        Half* out = reinterpret_cast<Half*>(T + (r0 + m) * TB) + g * (C / 2) + 32 * u + 2 * j;
                        #pragma unroll
                        for (int i = 0; i < 8; ++i) {
                            unsigned sum = d[0][m][i / 2][i % 2];
                            if constexpr (UP == 2) sum = bits(__hfma2(h2(d[1][m][i / 2][i % 2]), sixteenth, h2(sum)));
                            put_word(out + 8 * (i / 2) + (i % 2) * 8 * (C / 2), scaled(sum, up_inverse));
                        }
                    }
                }
                __syncthreads();
                for (int i = threadIdx.x; i < n * C; i += 32 * WARPS) {
                    const int m = i / C, t = i % C / (C / 16), c = i % (C / 16);
                    int x, y;
                    if (pixel_of(a.tiles[t0 + m], t, x, y)) {
                        *reinterpret_cast<uint4*>(reinterpret_cast<Byte*>(a.low) + (static_cast<size_t>(y) * a.width + x) * C + 16 * c) =
                            *reinterpret_cast<const uint4*>(T + m * TB + t * C + 16 * c);
                    }
                }
            }
            __syncthreads();   // the next round reuses X and T
            NR_LEVEL_MARK(15)
        }
    }
    NR_LEVEL_MARK(14)
    if constexpr (STAGES == 7) level_leave(a.sync, a.parties);
#endif
}

// Launch shapes measured on the RTX 5060 at 1080p (swarm/r4/mid/REPORT.md): warps, row tiles held, row tiles and
// units per job, row tiles per feed-forward chain and per attention job; PER_SM CTAs for every SM.
#ifndef NR_LS_256
#define NR_LS_256 16, 11, 3, 1, 2, 2
#endif
#ifndef NR_LS_512
#define NR_LS_512 8, 6, 6, 2, 2, 3
#endif
template<int C> struct LevelShape;
template<> struct LevelShape<256> : LevelShapeOf<NR_LS_256> {};
template<> struct LevelShape<512> : LevelShapeOf<NR_LS_512> {};
