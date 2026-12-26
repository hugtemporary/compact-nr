// Global blocks (1024 channels), second form: no shared-memory staging. V1 kernels for the SM89+ images.
//   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16, FP16 accumulation.
//
// global.cuh stages both operands in shared memory, 64 bytes of k at a time: every weight byte is copied nine
// times at 540 tokens (once per 64-row CTA) and the GEMMs run at 47 % of the card's peak MMA rate. Here every
// operand of the stage is stored in the order the MMA wants it, so that a warp reads it from global memory with
// 16-byte loads per lane, 512 contiguous bytes per instruction, and uses it from registers:
//
// - Weights, "B-FM" (the fragment-major layout of mid.cuh): per block of 32 output columns, per k step of 32,
//   [pair][lane][16 bytes] = the B fragments of column tiles 2 * pair and 2 * pair + 1.
// - Activations, "A-FM": [k step][row tile of 16 tokens][lane][16 bytes] = the four registers of the A
//   fragment, exactly what to_fragment (fp8.cuh) makes of four neighbouring accumulator tiles. So every epilogue
//   stores one uint4 per lane and row tile, and the next kernel loads it back as its A operand: no ldmatrix, no
//   barrier, no staging. The k order inside a step is the permuted one of fp8.cuh; the weights' K axis is
//   permuted to match when they are quantized, as before.
// - The FP16 residual state, "S-FM": [block of 32 columns][row tile][lane][8 words] = the accumulator words
//   [tile n][row half h] of that lane; an A-FM image of it (E4M3) is kept beside it.
// - Q and K of the attention: A-FM and B-FM of the 32 channels of a head. V: B-FM over the tokens.
//
// A warp of global_dense_e4 owns MT row tiles by four column tiles (32 columns: one k step of the next layer) and
// applies each weight load to all MT row tiles: one 512-byte weight read per 2 * MT MMAs. Both operands of a
// step are loaded one step ahead of its MMAs.
// The same kernel runs the down and up linears of the levels from 64 channels up (two-term weights), which the
// kernels of resample.cuh ran three to four times slower.
// Rows past the last token inside the last row tile are zero in every A-FM and S-FM tensor and stay zero.

enum { GLOBAL_DOWN = 4, GLOBAL_UP = 5, GLOBAL_DOWN_E4 = 6 };   // after GLOBAL_EXPAND .. GLOBAL_PROJECT (global.cuh)

struct GlobalFm {
    Byte* out8;               // expand: hidden; contract, project, down: A-FM image of the new state;
                              // down_e4: E4M3 result [tokens][N] in natural order
    Half* state;              // contract, project, down: FP16 state, S-FM
    const Half* gain;         // contract, project: residual gain [N]
    Byte *q, *k, *v;          // qkv: [head][2 * steps][512] twice, [head][steps][1024]; steps = ceil(tiles / 2)
    const Half* temperature;  // qkv: [heads]
    Half* out16;              // up: FP16 result [tokens][N] in natural order
    int tokens;               // up, down_e4
};

// E4M3 weights [N][K] -> B-FM. One thread per byte. `permute`: the K axis of the input is in natural order and
// the A operand in the fragment order of to_fragment (the global blocks' weights are quantized in that order
// already, global.cuh).
__global__ void global_weights_fm(const Byte* input, Byte* output, int count, int k, bool permute) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int block = i / (32 * k), r = i % (32 * k);
    int s = r / 1024, pair = (r % 1024) / 512, lane = (r % 512) / 16, e = r % 16;
    int q = 2 * pair + e / 8, n = 32 * block + 8 * q + lane / 4;
    int p = 32 * s + 16 * ((e % 8) / 4) + 4 * (lane % 4) + e % 4;
    int t = p % 16, slot = t % 4;
    int source = permute ? p - t + (t / 4) * 2 + (slot < 2 ? slot : 6 + slot) : p;
    output[i] = input[static_cast<size_t>(n) * k + source];
}

// 2x2 average of an E4M3 field [height][width][C] (the arithmetic of pool_down_e4, resample.cuh) -> A-FM with the
// k axis in natural order: [C / 32 steps][tiles][lane][16 bytes]. One thread per lane slot.
__global__ void global_pool_fm(const Byte* input, Byte* output, int width, int height, int C, int tiles) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (C / 32) * tiles * 32) return;
    int lane = i % 32, m = (i / 32) % tiles, s = i / (32 * tiles), g = lane / 4, j = lane % 4;
    int out_width = width / 2, rows = out_width * (height / 2);
    __half2 quarter = __float2half2_rn(0.25f);
    unsigned f[4];
    #pragma unroll
    for (int part = 0; part < 4; ++part) {   // a0: row g, k 4j..; a1: row g + 8; a2: row g, k 16 + 4j..; a3
        int row = 16 * m + g + 8 * (part & 1), channel = 32 * s + 16 * (part >> 1) + 4 * j;
        f[part] = 0;
        if (row < rows) {
            const Byte* p = input + (static_cast<size_t>(2 * (row / out_width)) * width + 2 * (row % out_width)) * C + channel;
            size_t down = static_cast<size_t>(width) * C;
            unsigned a = *reinterpret_cast<const unsigned*>(p), b = *reinterpret_cast<const unsigned*>(p + C);
            unsigned c = *reinterpret_cast<const unsigned*>(p + down), d = *reinterpret_cast<const unsigned*>(p + down + C);
            unsigned low = quarter_sum(f16pair(a), f16pair(b), f16pair(c), f16pair(d), quarter);
            unsigned high = quarter_sum(f16pair(a >> 16), f16pair(b >> 16), f16pair(c >> 16), f16pair(d >> 16), quarter);
            f[part] = e4pair(low) | e4pair(high) << 16;
        }
    }
    reinterpret_cast<uint4*>(output)[i] = make_uint4(f[0], f[1], f[2], f[3]);
}

// FP16 state [tokens][C] in natural order -> S-FM and its A-FM image. One thread per lane slot (32 bytes of S-FM).
__global__ void global_enter_fm(const Half* input, Half* state, Byte* image, int tokens, int tiles, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tiles * C) return;
    int lane = i % 32, group = (i / 32) % (C / 32), m = i / C, g = lane / 4, j = lane % 4;
    unsigned d[4][2];
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int row = 16 * m + g + 8 * h;
            d[n][h] = row < tokens ? word(input + static_cast<size_t>(row) * C + 32 * group + 8 * n + 2 * j) : 0u;
        }
    }
    size_t slot = (static_cast<size_t>(group) * tiles + m) * 32 + lane;
    uint4* cell = reinterpret_cast<uint4*>(state) + 2 * slot;
    cell[0] = make_uint4(d[0][0], d[0][1], d[1][0], d[1][1]);
    cell[1] = make_uint4(d[2][0], d[2][1], d[3][0], d[3][1]);
    unsigned f[4];
    to_fragment(f, d);
    reinterpret_cast<uint4*>(image)[slot] = make_uint4(f[0], f[1], f[2], f[3]);
}

// S-FM -> FP16 state [tokens][C] in natural order. One thread per lane slot.
__global__ void global_leave_fm(const Half* state, Half* output, int tokens, int tiles, int C) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= tiles * C) return;
    int lane = i % 32, group = (i / 32) % (C / 32), m = i / C, g = lane / 4, j = lane % 4;
    const uint4* cell = reinterpret_cast<const uint4*>(state) + 2 * ((static_cast<size_t>(group) * tiles + m) * 32 + lane);
    uint4 lo = cell[0], hi = cell[1];
    unsigned d[4][2] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
    #pragma unroll
    for (int n = 0; n < 4; ++n) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int row = 16 * m + g + 8 * h;
            if (row < tokens) put_word(output + static_cast<size_t>(row) * C + 32 * group + 8 * n + 2 * j, d[n][h]);
        }
    }
}

// E4M3 field [rows][C] in natural order -> A-FM with the k axis in natural order. One thread per lane slot.
__global__ void global_gather_fm(const Byte* input, Byte* output, int rows, int C, int tiles) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (C / 32) * tiles * 32) return;
    int lane = i % 32, m = (i / 32) % tiles, s = i / (32 * tiles), g = lane / 4, j = lane % 4;
    unsigned f[4];
    #pragma unroll
    for (int part = 0; part < 4; ++part) {
        int row = 16 * m + g + 8 * (part & 1);
        f[part] = row < rows ? *reinterpret_cast<const unsigned*>(input + static_cast<size_t>(row) * C + 32 * s + 16 * (part >> 1) + 4 * j) : 0u;
    }
    reinterpret_cast<uint4*>(output)[i] = make_uint4(f[0], f[1], f[2], f[3]);
}

// The epilogue of one accumulator tile (16 tokens by 32 columns) of a dense layer: `d` is the accumulator of the
// lane, `group` the block of 32 output columns, `tile` the row tile. Shared by the kernels of this file.
template<int MODE>
__device__ __forceinline__ void global_dense_finish(unsigned (&d)[4][2], int group, int tile, int tiles, int N, int lane,
                                                    __half2 inverse, const unsigned (&gain)[4], const GlobalFm& p) {
    const int g = lane / 4, j = lane % 4;
    size_t slot = (static_cast<size_t>(group) * tiles + tile) * 32 + lane;   // lane slot of (column block, row tile)
    if constexpr (MODE == GLOBAL_EXPAND) {
        finish<true>(d, inverse);
        unsigned f[4];
        to_fragment(f, d);
        reinterpret_cast<uint4*>(p.out8)[slot] = make_uint4(f[0], f[1], f[2], f[3]);
    } else if constexpr (MODE == GLOBAL_DOWN) {
        finish<false>(d, inverse);
        uint4* cell = reinterpret_cast<uint4*>(p.state) + 2 * slot;
        cell[0] = make_uint4(d[0][0], d[0][1], d[1][0], d[1][1]);
        cell[1] = make_uint4(d[2][0], d[2][1], d[3][0], d[3][1]);
        unsigned f[4];
        to_fragment(f, d);
        reinterpret_cast<uint4*>(p.out8)[slot] = make_uint4(f[0], f[1], f[2], f[3]);
    } else if constexpr (MODE == GLOBAL_DOWN_E4) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int row = 16 * (tile) + g + 8 * h;
            if (row >= p.tokens) continue;
            Byte* cell = p.out8 + static_cast<size_t>(row) * N + 32 * group + 2 * j;
            #pragma unroll
            for (int n = 0; n < 4; ++n) st16(cell + 8 * n, e4pair(scaled(d[n][h], inverse)));
        }
    } else if constexpr (MODE == GLOBAL_UP) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int row = 16 * (tile) + g + 8 * h;
            if (row >= p.tokens) continue;
            Half* cell = p.out16 + static_cast<size_t>(row) * N + 32 * group + 2 * j;
            #pragma unroll
            for (int n = 0; n < 4; ++n) put_word(cell + 8 * n, scaled(d[n][h], inverse));
        }
    } else if constexpr (MODE == GLOBAL_CONTRACT || MODE == GLOBAL_PROJECT) {
        uint4* cell = reinterpret_cast<uint4*>(p.state) + 2 * slot;
        uint4 lo = cell[0], hi = cell[1];
        unsigned old[4][2] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) d[n][h] = bits(__hfma2(h2(old[n][h]), h2(gain[n]), __hmul2(h2(d[n][h]), inverse)));
        }
        cell[0] = make_uint4(d[0][0], d[0][1], d[1][0], d[1][1]);
        cell[1] = make_uint4(d[2][0], d[2][1], d[3][0], d[3][1]);
        unsigned f[4];
        to_fragment(f, d);
        reinterpret_cast<uint4*>(p.out8)[slot] = make_uint4(f[0], f[1], f[2], f[3]);
    } else {
        // The block of 32 columns is one head of q, k or v.
        int heads = N / 96, part = group / heads, head = group % heads;
        finish<false>(d, inverse);
        if (part == 2) {
            // V / 16 as the B operand of P.V: [head][key step][pair][lane'][tile % 2][b0 b1], k = token slot.
            // Lane (g, j) holds rows g, g + 8 of columns 8n + 2j, 8n + 2j + 1; the word of channel c and token
            // slots 4j'.. is (rows 2j', 2j' + 1, 2j' + 8, 2j' + 9): lanes g and g ^ 1 complete each other.
            __half2 sixteenth = __float2half2_rn(0.0625f);
            Byte* base = p.v + (static_cast<size_t>(head) * ((tiles + 1) / 2) + (tile) / 2) * 1024 + ((tile) & 1) * 4;
            int target = 4 * (2 * j + (g & 1)) + g / 2;
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                unsigned lo = e4pair(bits(__hmul2(h2(d[n][0]), sixteenth)));   // row g: columns c0, c1
                unsigned hi = e4pair(bits(__hmul2(h2(d[n][1]), sixteenth)));   // row g + 8
                unsigned mine = g & 1 ? (lo >> 8 & 0xffu) | (hi >> 8 & 0xffu) << 8 : (lo & 0xffu) | (hi & 0xffu) << 8;
                unsigned wanted = g & 1 ? (lo & 0xffu) | (hi & 0xffu) << 8 : (lo >> 8 & 0xffu) | (hi >> 8 & 0xffu) << 8;
                unsigned theirs = __shfl_xor_sync(0xffffffffu, wanted, 4);
                // even g: column c0, bytes (g, g + 1, g + 8, g + 9); odd g: column c1, bytes (g - 1, g, g + 7, g + 8)
                unsigned x = g & 1 ? (theirs & 0xffu) | (mine & 0xffu) << 8 | (theirs >> 8 & 0xffu) << 16 | (mine >> 8 & 0xffu) << 24
                                   : (mine & 0xffu) | (theirs & 0xffu) << 8 | (mine >> 8 & 0xffu) << 16 | (theirs >> 8 & 0xffu) << 24;
                *reinterpret_cast<unsigned*>(base + (n / 2) * 512 + target * 16 + (n % 2) * 8) = x;
            }
        } else {
            float squares[2] = {0.f, 0.f};
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    float2 x = __half22float2(h2(d[n][h]));
                    squares[h] += x.x * x.x + x.y * x.y;
                }
                squares[h] += __shfl_xor_sync(0xffffffffu, squares[h], 1);
                squares[h] += __shfl_xor_sync(0xffffffffu, squares[h], 2);
            }
            float factor = 1.f / fmaxf(sqrtf(squares[0]), 0.0078125f);
            float factor8 = 1.f / fmaxf(sqrtf(squares[1]), 0.0078125f);
            if (part == 0) {
                float t = __half2float(p.temperature[head]) * 5.65685424949f;
                factor *= t;
                factor8 *= t;
            }
            __half2 f0 = __float2half2_rn(factor), f8 = __float2half2_rn(factor8);
            unsigned u00 = e4pair(bits(__hmul2(h2(d[0][0]), f0))) | e4pair(bits(__hmul2(h2(d[1][0]), f0))) << 16;
            unsigned u01 = e4pair(bits(__hmul2(h2(d[2][0]), f0))) | e4pair(bits(__hmul2(h2(d[3][0]), f0))) << 16;
            unsigned u10 = e4pair(bits(__hmul2(h2(d[0][1]), f8))) | e4pair(bits(__hmul2(h2(d[1][1]), f8))) << 16;
            unsigned u11 = e4pair(bits(__hmul2(h2(d[2][1]), f8))) | e4pair(bits(__hmul2(h2(d[3][1]), f8))) << 16;
            size_t at = (static_cast<size_t>(head) * (2 * ((tiles + 1) / 2)) + tile) * 32 + lane;
            // q: the A fragment of the row tile. k: the B fragments of its two key tiles (rows g.., rows g + 8..).
            if (part == 0) reinterpret_cast<uint4*>(p.q)[at] = make_uint4(u00, u10, u01, u11);
            else reinterpret_cast<uint4*>(p.k)[at] = make_uint4(u00, u01, u10, u11);
        }
    }
}

// y = a . w^T over `tiles` row tiles. a: A-FM, K / 32 steps. w: B-FM.
// Grid (N / 32 / NB, ceil(tiles / MT)): a CTA is NB blocks of 32 output columns by MT row tiles. P = 1: one warp.
// P > 1 (a long K axis and few columns: contract, the up linear): P warps split the K axis and add their FP16
// partial accumulators through shared memory, global_dense_bytes<MT, P, NB> of dynamic shared memory.
//
// What the launch shape answers to, measured on the RTX 5060 (swarm/r2/global/REPORT.md, probe/occ.cu and
// probe/loads.cu there):
// - An SM reaches its peak MMA rate with four warps, and a warp alone gives a quarter of it. CTAs are not moved
//   between SMs once placed: a grid of a few large CTAs that is not a multiple of the SM count loses up to 40 %,
//   many small CTAs (several times the number that fit at once) balance by themselves. Hence one-warp CTAs.
// - Loads that hit L1 or shared memory are free next to the MMAs. Loads that miss L1 are not: beyond about half
//   a cache line per MMA the fills from L2 set the pace. Hence small MT rather than the whole field per warp
//   (the more warps are resident, the better the misses overlap), and NB = 2 where the A operand is too large
//   to stay in L1 (contract: 2.2 MB).
// - The best shapes were the same from 240 to 2040 tokens: MT = 5, and for contract MT = 6, P = 2, NB = 2.
// Shared memory of the partial sums: a warp leaves there the row tiles whose epilogue another warp runs (with
// P = 2, half of them: the fewer bytes a CTA holds, the more CTAs an SM keeps resident).
template<int MT, int P> constexpr int global_dense_kept = P == 2 ? (MT + 1) / 2 : MT;
template<int MT, int P, int NB = 1> constexpr int global_dense_bytes = P > 1 ? P * NB * global_dense_kept<MT, P> * 1024 : 0;

// TERMS = 2: two-term weights (fp8.cuh), W ~ (Q1 + Q2 / 16) * 2^-s, for the down and up linears: next to the
// global blocks, down writes the state the blocks start from and up reads the one they leave; at the levels
// above (down_e4, up) the operand is first put in A-FM order by global_pool_fm or global_gather_fm.
// NB: blocks of 32 columns per warp (grid.x = N / 32 / NB): an A fragment then feeds 4 * NB MMAs.
//
// Job tables (round three, swarm/r3/global/REPORT.md). The card deals the CTAs of a launch to its SMs one at a
// time in a fixed round, and does not move them afterwards. A grid whose CTAs all fit at once is therefore
// spread unevenly unless their number is a multiple of the SM count: contract at 540 tokens was 16 x 6 = 96 CTAs
// for 26 SMs, 18 SMs with four and 8 with three, and the last row group has four tiles instead of six, so the
// fullest SM carried 14.7 % more than the mean and set the time of the launch. With `jobs` the launch is a
// one-dimensional grid and CTA i takes jobs[i]: a block of columns and a range of row tiles; the host cuts
// the layer into a multiple of the SM count of nearly equal jobs and orders them so that every SM gets the
// same amount of work (Engine::global_jobs). Contract: 0.0562 to 0.0517 ms. It is not used for expand and QKV:
// their grids take several waves, which balances them, and the order of the plain grid keeps the CTAs of a row
// group together on an SM, whose L1 then holds their A operand (with a job table: 0.0495 to 0.0517 ms).
struct GlobalJob { short group0, tile0, count, pad; };   // first block of 32 columns, first row tile, row tiles (<= MT)

// JOBS is a template parameter and not a test of the pointer: with the test, the kernels took 16 registers more
// per thread (expand 80 to 96), which is four CTAs fewer on an SM.
template<int MT, int P, int MODE, int TERMS = 1, int NB = 1, bool JOBS = false>
__global__ void global_dense_e4(const Byte* a, int tiles, int K, int N, QW w, GlobalFm p, const GlobalJob* jobs) {
#if NR_HAS_E4
    extern __shared__ alignas(16) unsigned global_dense_sums[];   // P > 1: [warp][column block][row tile][8][lane]
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int S = K / 32, steps = S / P, first = warp * steps;
    const size_t astride = static_cast<size_t>(tiles) * 512;
    __half2 inverse = both(w.inverse);
    int group0 = blockIdx.x * NB, m0 = blockIdx.y * MT;   // first block of 32 output columns, first row tile
    int valid = tiles - m0 < MT ? tiles - m0 : MT;
    if constexpr (JOBS) {
        const GlobalJob job = jobs[blockIdx.x];
        group0 = job.group0;
        m0 = job.tile0;
        valid = job.count;
    }
    const char* bp = reinterpret_cast<const char*>(w.w) + (static_cast<size_t>(group0) * S + first) * 1024 + 16 * lane;
    const char* ap = reinterpret_cast<const char*>(a) + (static_cast<size_t>(first) * tiles + m0) * 512 + 16 * lane;
    const size_t bstride = static_cast<size_t>(S) * 1024;   // from one column block to the next
    const ptrdiff_t second = TERMS == 2 ? w.second - w.w : 0;
    unsigned acc[NB][MT][4][2], err[TERMS == 2 ? NB : 1][TERMS == 2 ? MT : 1][4][2];
    #pragma unroll
    for (int c = 0; c < NB; ++c) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                acc[c][m][n][0] = acc[c][m][n][1] = 0;
                if constexpr (TERMS == 2) err[c][m][n][0] = err[c][m][n][1] = 0;
            }
        }
    }
#ifndef NR_GFM_NOLOOP   // NR_GFM_NOLOOP, NR_GFM_NOA, NR_GFM_NOB: ablations for the bench (probe/bench.cu)
    // Both operands of a step are requested one step before its MMAs.
    uint4 b[NB][2], e[NB][2], x[MT];
    #pragma unroll
    for (int c = 0; c < NB; ++c) {
        b[c][0] = ldq(bp + c * bstride);
        b[c][1] = ldq(bp + c * bstride + 512);
        if constexpr (TERMS == 2) { e[c][0] = ldq(bp + second + c * bstride); e[c][1] = ldq(bp + second + c * bstride + 512); }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) x[m] = ldq(ap + 512 * (m < valid ? m : 0));
    for (int s = 0; s < steps; ++s) {
        int ahead = s + 1 < steps ? s + 1 : s;
        uint4 nb[NB][2], ne[NB][2], y[MT];
        #pragma unroll
        for (int c = 0; c < NB; ++c) {
#ifdef NR_GFM_NOB
            nb[c][0] = nb[c][1] = make_uint4(0x30303030u + s, 0x28282828u, 0x30283028u, 0x28302830u);
#else
            nb[c][0] = ldq(bp + c * bstride + 1024 * ahead);
            nb[c][1] = ldq(bp + c * bstride + 1024 * ahead + 512);
#endif
            if constexpr (TERMS == 2) {
                ne[c][0] = ldq(bp + second + c * bstride + 1024 * ahead);
                ne[c][1] = ldq(bp + second + c * bstride + 1024 * ahead + 512);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
#ifdef NR_GFM_NOA
            y[m] = make_uint4(0x30303030u + s, 0x28282828u + m, 0x30283028u, 0x28302830u);
#else
            y[m] = ldq(ap + ahead * astride + 512 * (m < valid ? m : 0));
#endif
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < valid) {
                #pragma unroll
                for (int c = 0; c < NB; ++c) {
                    mma32(acc[c][m][0][0], acc[c][m][0][1], x[m].x, x[m].y, x[m].z, x[m].w, b[c][0].x, b[c][0].y);
                    mma32(acc[c][m][1][0], acc[c][m][1][1], x[m].x, x[m].y, x[m].z, x[m].w, b[c][0].z, b[c][0].w);
                    mma32(acc[c][m][2][0], acc[c][m][2][1], x[m].x, x[m].y, x[m].z, x[m].w, b[c][1].x, b[c][1].y);
                    mma32(acc[c][m][3][0], acc[c][m][3][1], x[m].x, x[m].y, x[m].z, x[m].w, b[c][1].z, b[c][1].w);
                    if constexpr (TERMS == 2) {
                        mma32(err[c][m][0][0], err[c][m][0][1], x[m].x, x[m].y, x[m].z, x[m].w, e[c][0].x, e[c][0].y);
                        mma32(err[c][m][1][0], err[c][m][1][1], x[m].x, x[m].y, x[m].z, x[m].w, e[c][0].z, e[c][0].w);
                        mma32(err[c][m][2][0], err[c][m][2][1], x[m].x, x[m].y, x[m].z, x[m].w, e[c][1].x, e[c][1].y);
                        mma32(err[c][m][3][0], err[c][m][3][1], x[m].x, x[m].y, x[m].z, x[m].w, e[c][1].z, e[c][1].w);
                    }
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < NB; ++c) {
            b[c][0] = nb[c][0];
            b[c][1] = nb[c][1];
            if constexpr (TERMS == 2) { e[c][0] = ne[c][0]; e[c][1] = ne[c][1]; }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) x[m] = y[m];
    }
#endif
    if constexpr (TERMS == 2) {
        __half2 sixteenth = __float2half2_rn(0.0625f);
        #pragma unroll
        for (int c = 0; c < NB; ++c) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                #pragma unroll
                for (int i = 0; i < 8; ++i) acc[c][m][i / 2][i % 2] = bits(__hfma2(h2(err[c][m][i / 2][i % 2]), sixteenth, h2(acc[c][m][i / 2][i % 2])));
            }
        }
    }
    constexpr int KEPT = global_dense_kept<MT, P>;
    if constexpr (P > 1) {
        #pragma unroll
        for (int c = 0; c < NB; ++c) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (P == 2 && m % 2 == warp) continue;   // this warp runs the epilogue of the tile itself
                const int kept = P == 2 ? m / 2 : m;
                #pragma unroll
                for (int i = 0; i < 8; ++i) global_dense_sums[(((warp * NB + c) * KEPT + kept) * 8 + i) * 32 + lane] = acc[c][m][i / 2][i % 2];
            }
        }
        __syncthreads();
    }
  const int tile0 = m0;
  #pragma unroll
  for (int c = 0; c < NB; ++c) {
    const int group = group0 + c;
    unsigned gain[4] = {0u, 0u, 0u, 0u};
    if constexpr (MODE == GLOBAL_CONTRACT || MODE == GLOBAL_PROJECT) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) gain[n] = word(p.gain + 32 * group + 8 * n + 2 * j);
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m >= valid) continue;
        unsigned d[4][2];
        if constexpr (P > 1) {
            if (m % P != warp) continue;   // the row tiles are shared out among the P warps for the epilogue
            if constexpr (P == 2) {
                const unsigned* sums = global_dense_sums + ((((1 - warp) * NB + c) * KEPT + m / 2) * 8) * 32 + lane;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    // warp 0's share of K first, as with any P
                    __half2 mine = h2(acc[c][m][i / 2][i % 2]), other = h2(sums[i * 32]);
                    d[i / 2][i % 2] = bits(warp == 0 ? __hadd2(mine, other) : __hadd2(other, mine));
                }
            } else {
                const unsigned* sums = global_dense_sums + ((c * MT + m) * 8) * 32 + lane;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    __half2 sum = h2(sums[i * 32]);
                    #pragma unroll
                    for (int other = 1; other < P; ++other) sum = __hadd2(sum, h2(sums[other * NB * MT * 256 + i * 32]));
                    d[i / 2][i % 2] = bits(sum);
                }
            }
        } else {
            #pragma unroll
            for (int i = 0; i < 8; ++i) d[i / 2][i % 2] = acc[c][m][i / 2][i % 2];
        }
        global_dense_finish<MODE>(d, group, tile0 + m, tiles, N, lane, inverse, gain, p);
    }
  }
#endif
}

// One job of a dense layer with one-term weights, one warp: up to MT row tiles by 32 columns. The arithmetic of
// global_dense_e4<MT, 1, MODE> in the same order, for kernels whose warps run several jobs.
template<int MT, int MODE>
__device__ __forceinline__ void global_dense_job(const Byte* a, int tiles, int K, int N, const QW& w, const GlobalFm& p, __half2 inverse, const GlobalJob job) {
#if NR_HAS_E4
    const int lane = threadIdx.x % 32, steps = K / 32, group = job.group0, m0 = job.tile0, valid = job.count;
    const size_t astride = static_cast<size_t>(tiles) * 512;
    const char* bp = reinterpret_cast<const char*>(w.w) + static_cast<size_t>(group) * steps * 1024 + 16 * lane;
    const char* ap = reinterpret_cast<const char*>(a) + static_cast<size_t>(m0) * 512 + 16 * lane;
    const unsigned gain[4] = {0u, 0u, 0u, 0u};   // expand and QKV have no residual
    unsigned acc[MT][4][2];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) acc[m][i / 2][i % 2] = 0;
    }
    uint4 b0 = ldq(bp), b1 = ldq(bp + 512), x[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) x[m] = ldq(ap + 512 * (m < valid ? m : 0));
    for (int s = 0; s < steps; ++s) {
        const int ahead = s + 1 < steps ? s + 1 : s;
        const uint4 n0 = ldq(bp + 1024 * ahead), n1 = ldq(bp + 1024 * ahead + 512);
        uint4 y[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) y[m] = ldq(ap + ahead * astride + 512 * (m < valid ? m : 0));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m >= valid) continue;
            mma32(acc[m][0][0], acc[m][0][1], x[m].x, x[m].y, x[m].z, x[m].w, b0.x, b0.y);
            mma32(acc[m][1][0], acc[m][1][1], x[m].x, x[m].y, x[m].z, x[m].w, b0.z, b0.w);
            mma32(acc[m][2][0], acc[m][2][1], x[m].x, x[m].y, x[m].z, x[m].w, b1.x, b1.y);
            mma32(acc[m][3][0], acc[m][3][1], x[m].x, x[m].y, x[m].z, x[m].w, b1.z, b1.w);
        }
        b0 = n0;
        b1 = n1;
        #pragma unroll
        for (int m = 0; m < MT; ++m) x[m] = y[m];
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m < valid) global_dense_finish<MODE>(acc[m], group, m0 + m, tiles, N, lane, inverse, gain, p);
    }
#endif
}

// Two ways to keep the SMs of a card equally busy (round four, swarm/r4/global/REPORT.md). A plain grid of one-warp CTAs
// that does not fit the card at once leaves its last CTAs to whichever SM frees first, four at a time: at 540 tokens the
// fullest SM of an expand or QKV launch ended 11 to 13 % after the mean one.
//
// Teams (expand): one CTA per SM, and the host gives every SM the same amount of work (global_plan.cuh). The TEAM warps
// each run one job a round, `rounds` rounds one after the other, without a barrier; jobs: [SM][round][TEAM].
template<int TEAM, int MT, int MODE>
__global__ __maxnreg__(160) void global_dense_team(const Byte* a, int tiles, int K, int N, QW w, GlobalFm p, const GlobalJob* jobs, int rounds) {
#if NR_HAS_E4
    const __half2 inverse = both(w.inverse);
    for (int round = 0; round < rounds; ++round) {
        global_dense_job<MT, MODE>(a, tiles, K, N, w, p, inverse, jobs[(blockIdx.x * rounds + round) * TEAM + threadIdx.x / 32]);
    }
#endif
}

// Workers (QKV): as many one-warp CTAs as the card holds; each draws the next job until none is left. `ticket` is 0
// before the launch and after it: every worker leaves on its first draw past the last job, so count + workers numbers
// are drawn in all, and the worker that draws the last of them (the others have left the counter for good) sets it back.
// No worker waits for another, so the launch ends whatever the order of its CTAs.
template<int MT, int MODE>
__global__ NR_REGS_OR(112, MT == 5 && MODE == 2 ? 104 : 112) void global_dense_workers(const Byte* a, int tiles, int K, int N, QW w, GlobalFm p, const GlobalJob* jobs, int count, unsigned* ticket) {
#if NR_HAS_E4
    const int lane = threadIdx.x % 32;
    const __half2 inverse = both(w.inverse);
    for (;;) {
        unsigned drawn = 0;
        if (lane == 0) drawn = atomicAdd(ticket, 1u);
        drawn = __shfl_sync(0xffffffffu, drawn, 0);
        if (drawn >= static_cast<unsigned>(count)) {
            if (lane == 0 && drawn == static_cast<unsigned>(count) + gridDim.x - 1) *ticket = 0u;
            return;
        }
        global_dense_job<MT, MODE>(a, tiles, K, N, w, p, inverse, jobs[drawn]);
    }
#endif
}

// Global attention of one head, E4M3 operands in the layouts above; each warp owns MT query tiles.
// q, k: [head][2 * steps][512] (zero past `tiles`); v: [head][steps][1024], steps = ceil(tiles / 2).
// A step is 32 keys: four Q.K MMAs give the weights of 16 queries, which are scaled by 4 (so that the smallest,
// 2^-8, is a normal E4M3 value), converted in registers and used as the A fragment of four P.V MMAs, and of a
// fifth against a row of ones that accumulates their sum (the normalization then divides by the sum of the very
// weights P.V used). v holds v / 16 (global.cuh: the FP16 accumulator of P.V overflowed at 920 tokens without it).
// The kernel is bound by its FP16 instructions, not by the MMAs: about 70 per query tile and step.
// Result: A-FM (a head is a k step), rows past `tokens` zero.
template<int WARPS, int MT>
__global__ void global_attention_fm(const Byte* q, const Byte* k, const Byte* v, Byte* out, int tokens, int tiles, int channels) {
#if NR_HAS_E4
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    int head = blockIdx.y, m0 = (blockIdx.x * WARPS + warp) * MT;
    if (m0 >= tiles) return;
    const int steps = (tiles + 1) / 2;
    const char* qh = reinterpret_cast<const char*>(q) + (static_cast<size_t>(head) * 2 * steps + m0) * 512 + 16 * lane;
    const char* kh = reinterpret_cast<const char*>(k) + static_cast<size_t>(head) * steps * 1024 + 16 * lane;
    const char* vh = reinterpret_cast<const char*>(v) + static_cast<size_t>(head) * steps * 1024 + 16 * lane;
    uint4 qa[MT];
    unsigned acc[MT][4][2], sum[MT][2];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        qa[m] = m0 + m < tiles ? ldq(qh + 512 * m) : make_uint4(0, 0, 0, 0);
        sum[m][0] = sum[m][1] = 0;
        #pragma unroll
        for (int n = 0; n < 4; ++n) acc[m][n][0] = acc[m][n][1] = 0;
    }
    const unsigned ones = 0x38383838u;   // E4M3 1.0
    const __half2 slope = __float2half2_rn(0.08953947f), offset = __float2half2_rn(1.70936143f);
    const __half2 low = __float2half2_rn(1.439453125f), high = __float2half2_rn(1.9775390625f);
    for (int step = 0; step < steps; ++step) {
        uint4 k0 = ldq(kh + 1024 * step), k1 = ldq(kh + 1024 * step + 512);
        uint4 v0 = ldq(vh + 1024 * step), v1 = ldq(vh + 1024 * step + 512);
        unsigned mask[4];
        bool edge = 32 * step + 32 > tokens;
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            int key = 32 * step + 8 * t + 2 * j;
            mask[t] = (key < tokens ? 0xffffu : 0u) | (key + 1 < tokens ? 0xffff0000u : 0u);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            unsigned d[4][2];
            #pragma unroll
            for (int t = 0; t < 4; ++t) d[t][0] = d[t][1] = 0;
            mma32(d[0][0], d[0][1], qa[m].x, qa[m].y, qa[m].z, qa[m].w, k0.x, k0.y);
            mma32(d[1][0], d[1][1], qa[m].x, qa[m].y, qa[m].z, qa[m].w, k0.z, k0.w);
            mma32(d[2][0], d[2][1], qa[m].x, qa[m].y, qa[m].z, qa[m].w, k1.x, k1.y);
            mma32(d[3][0], d[3][1], qa[m].x, qa[m].y, qa[m].z, qa[m].w, k1.z, k1.w);
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    // global_weight2 times 4: the ramp lies in [1, 2), its ten mantissa bits moved up by four
                    // are a half in [2^-8, 1.64]; two more in the exponent field make it times 4. In one go:
                    // ((bits - 0x3c00) << 4) + 0x0800 = (bits - 0x3b80) << 4, per half.
                    __half2 ramp = __hmin2(__hmax2(__hfma2(h2(d[t][h]), slope, offset), low), high);
                    unsigned weight = (bits(ramp) - 0x3b803b80u) << 4;
                    if (edge) weight &= mask[t];
                    d[t][h] = e4pair(weight);
                }
            }
            unsigned a0 = d[0][0] | d[1][0] << 16, a1 = d[0][1] | d[1][1] << 16;
            unsigned a2 = d[2][0] | d[3][0] << 16, a3 = d[2][1] | d[3][1] << 16;
            mma32(acc[m][0][0], acc[m][0][1], a0, a1, a2, a3, v0.x, v0.y);
            mma32(acc[m][1][0], acc[m][1][1], a0, a1, a2, a3, v0.z, v0.w);
            mma32(acc[m][2][0], acc[m][2][1], a0, a1, a2, a3, v1.x, v1.y);
            mma32(acc[m][3][0], acc[m][3][1], a0, a1, a2, a3, v1.z, v1.w);
            mma32(sum[m][0], sum[m][1], a0, a1, a2, a3, ones, ones);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m0 + m >= tiles) continue;
        unsigned f[4];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            // every column of the sum tile holds the row's total
            float total = __half2float(__low2half(h2(sum[m][h])));
            __half2 inverse = __float2half2_rn(16.f / fmaxf(total, 0.000244140625f));
            bool live = 16 * (m0 + m) + g + 8 * h < tokens;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                unsigned codes = e4pair(bits(__hmul2(h2(acc[m][2 * u][h]), inverse))) |
                                 e4pair(bits(__hmul2(h2(acc[m][2 * u + 1][h]), inverse))) << 16;
                f[2 * u + h] = live ? codes : 0u;
            }
        }
        reinterpret_cast<uint4*>(out)[(static_cast<size_t>(head) * tiles + m0 + m) * 32 + lane] = make_uint4(f[0], f[1], f[2], f[3]);
    }
#endif
}
