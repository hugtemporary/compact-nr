// Global blocks (1024 channels) in FP16 without cuBLAS: V2 kernels, for the sm_75 and sm_80 images (and for the
// FP16 path of the newer ones). The design of global_fm.cuh (V1, E4M3) with FP16 operands:
//   SM75      two  mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16   per k step of 16
//   SM80+     one  mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
// through mma16 (fused.cuh), which reads the same four A words and two B words in both encodings: one memory
// layout for the two images. FP16 operands, weights, state and accumulation. Nothing newer than Turing: no
// ldmatrix, no cp.async, no shared-memory staging; plain 16-byte loads per lane.
//
// Every operand is stored in the order the MMA wants it, so that a warp reads it from global memory with 16-byte
// loads per lane, 512 contiguous bytes per instruction, and uses it from registers:
//
// - Weights, "B-FM16": per block of 32 output columns, per k step of 16: [lane][column tile n = 0..3][b0 b1]
//   = 32 bytes per lane, 1024 contiguous bytes per warp and step. b0: k 16s + 2j, 2j + 1 of column
//   32 block + 8n + g; b1: the same eight k further (lane = 4g + j).
//   Or half of that, "B-FM8" (E4M3 weights on one power-of-two grid, DECISIONS D49): [lane][column tile n], one word
//   for b0 and b1, expanded in registers to the same FP16 bits (global16_expand): 512 bytes per warp and step.
// - Activations and the residual state, "A-FM16": [k step of 16][row tile of 16 tokens][lane][16 bytes] = the
//   four registers of the A fragment (a0: row g, k 16s + 2j..; a1: row g + 8; a2, a3: k + 8). In FP16 the
//   accumulators of two neighbouring column tiles ARE that fragment (no conversion, no permutation of K), so an
//   epilogue stores one uint4 per lane, row tile and 16 columns and the next kernel loads it back as its A
//   operand. The state has no second image: the FP16 state is the operand.
// - Q of the attention: [head][row tile][lane][2 x 16 bytes], the A fragments of the head's two k steps.
//   K: [head][row tile][lane][2 x 16 bytes], the B fragments (two k steps) of its two key tiles.
//   V: [head][row tile][lane][2 x 16 bytes], the B fragments of the four channel tiles over the 16 keys of the
//   row tile, of v / 16 (the FP16 accumulator of P.V overflows at 920 tokens without it, NATIVE N10; a power
//   of two, so nothing is lost).
// Rows past the last token inside the last row tile are zero in every A-FM16 tensor and stay zero.
//
// A warp of global_dense_h owns MT row tiles by NB blocks of 32 columns and applies each weight load to all its
// row tiles; both operands of a step are loaded one step ahead of its MMAs (global_fm.cuh for the measurements
// behind that shape).

enum { G16_EXPAND, G16_CONTRACT, G16_QKV, G16_PROJECT, G16_DOWN, G16_NATURAL };

struct Global16 {
    Half* out;                // expand: hidden, A-FM16; natural: FP16 result [tokens][N] in natural order
    Half* state;              // contract, project: residual state, A-FM16 (read and written); down: written
    const Half* gain;         // contract, project: residual gain [N]
    Half *q, *k, *v;          // qkv
    const Half* temperature;  // qkv: [heads]
    int tokens;               // natural
    int column_major;         // launch order of a plain grid (global_dense_h)
    int more;                 // JOBS: jobs a warp runs one after the other beyond its first (NR_G16_ROUNDS)
    unsigned scale;           // BYTES: two halves, what global16_expand multiplies by
};

// FP16 weights [N][K] -> B-FM16. One thread per word (two halves).
__global__ void global16_weights(const Half* input, Half* output, int count, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;   // word index
    if (i >= count) return;
    const int per_block = 16 * k;                     // words per block of 32 columns: (k / 16) steps * 256
    int block = i / per_block, r = i % per_block;
    int s = r / 256, lane = (r % 256) / 8, n = (r % 8) / 2, e = r % 2;
    int g = lane / 4, j = lane % 4;
    put_word(output + 2 * static_cast<size_t>(i),
             word(input + static_cast<size_t>(32 * block + 8 * n + g) * k + 16 * s + 8 * e + 2 * j));
}

// E4M3 codes [N][K], natural order -> B-FM8. The four codes of a word sit where the expansion needs the fewest
// instructions: b0's two as sign at 15 and 31, magnitude at 7..13 and 23..29, b1's two in the bits between:
// sign at 14 and 30, magnitude at 0..6 and 16..22. One thread per word.
__global__ void global16_weights_e4(const Byte* input, unsigned* output, int count, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    const int per_block = 8 * k;                      // words per block of 32 columns: (k / 16) steps * 128
    int block = i / per_block, r = i % per_block;
    int s = r / 128, lane = (r % 128) / 4, n = r % 4;
    int g = lane / 4, j = lane % 4;
    const Byte* row = input + static_cast<size_t>(32 * block + 8 * n + g) * k + 16 * s + 2 * j;
    auto near = [](unsigned c) { return (c & 0x80u) << 8 | (c & 0x7fu) << 7; };
    auto far = [](unsigned c) { return (c & 0x80u) << 7 | (c & 0x7fu); };
    output[i] = near(row[0]) | near(row[1]) << 16 | far(row[8]) | far(row[9]) << 16;
}

// A word of B-FM8 -> b0, b1. An E4M3 magnitude at a half's bits 7..13 reads as its value times 2^-8, zero and
// subnormals included; one multiply by a power of two gives the weight, the same bits as from the FP16 file.
__device__ __forceinline__ void global16_expand(unsigned w, __half2 scale, unsigned& b0, unsigned& b1) {
    b0 = bits(__hmul2(h2(w & 0xbf80bf80u), scale));
    b1 = bits(__hmul2(h2((w << 7 & 0x3f803f80u) | (w << 1 & 0x80008000u)), scale));
}
__device__ __forceinline__ void global16_expand(const uint4& w, __half2 scale, uint4 (&b)[2]) {
    global16_expand(w.x, scale, b[0].x, b[0].y);
    global16_expand(w.y, scale, b[0].z, b[0].w);
    global16_expand(w.z, scale, b[1].x, b[1].y);
    global16_expand(w.w, scale, b[1].z, b[1].w);
}

// The three conversions below run one thread per (k step, row tile, g): the 16 halves of the step of rows g and
// g + 8 are two 16-byte loads each, and the four lanes 4g..4g + 3 of the A-FM16 cell are 64 contiguous bytes.
// Threads are numbered row-major, so that neighbours read neighbouring bytes of one input row (numbered step-major,
// every step swept the whole field again: three times slower than pool2_f16 on the same field).
__device__ __forceinline__ unsigned at4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }

// FP16 field [rows][C] in natural order -> A-FM16. Rows past `rows`: zero.
__global__ void global16_gather(const Half* input, Half* output, int rows, int C, int tiles) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (C / 16) * tiles * 8) return;
    int s = i % (C / 16), g = (i / (C / 16)) % 8, m = i / (C / 16 * 8);   // row-major: neighbours read one row
    uint4 r[2][2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int row = 16 * m + g + 8 * h;
        r[h][0] = r[h][1] = make_uint4(0, 0, 0, 0);
        if (row < rows) {
            const uint4* p = reinterpret_cast<const uint4*>(input + static_cast<size_t>(row) * C + 16 * s);
            r[h][0] = p[0];
            r[h][1] = p[1];
        }
    }
    uint4* cell = reinterpret_cast<uint4*>(output) + (static_cast<size_t>(s) * tiles + m) * 32 + 4 * g;
    #pragma unroll
    for (int j = 0; j < 4; ++j) cell[j] = make_uint4(at4(r[0][0], j), at4(r[1][0], j), at4(r[0][1], j), at4(r[1][1], j));
}

// A-FM16 -> FP16 field [rows][C] in natural order.
__global__ void global16_leave(const Half* input, Half* output, int rows, int C, int tiles) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (C / 16) * tiles * 8) return;
    int s = i % (C / 16), g = (i / (C / 16)) % 8, m = i / (C / 16 * 8);   // row-major: neighbours read one row
    const uint4* cell = reinterpret_cast<const uint4*>(input) + (static_cast<size_t>(s) * tiles + m) * 32 + 4 * g;
    uint4 c0 = cell[0], c1 = cell[1], c2 = cell[2], c3 = cell[3];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int row = 16 * m + g + 8 * h;
        if (row >= rows) continue;
        uint4* p = reinterpret_cast<uint4*>(output + static_cast<size_t>(row) * C + 16 * s);
        p[0] = h ? make_uint4(c0.y, c1.y, c2.y, c3.y) : make_uint4(c0.x, c1.x, c2.x, c3.x);
        p[1] = h ? make_uint4(c0.w, c1.w, c2.w, c3.w) : make_uint4(c0.z, c1.z, c2.z, c3.z);
    }
}

// 2x2 average of an FP16 field [height][width][C] (the arithmetic of pool2_f16, resample.cuh) -> A-FM16.
__global__ void global16_pool(const Half* input, Half* output, int width, int height, int C, int tiles) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (C / 16) * tiles * 8) return;
    int s = i % (C / 16), g = (i / (C / 16)) % 8, m = i / (C / 16 * 8);   // row-major: neighbours read one row
    int out_width = width / 2, rows = out_width * (height / 2);
    __half2 quarter = __float2half2_rn(0.25f);
    uint4 r[2][2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        int row = 16 * m + g + 8 * h;
        r[h][0] = r[h][1] = make_uint4(0, 0, 0, 0);
        if (row < rows) {
            const Half* p = input + (static_cast<size_t>(2 * (row / out_width)) * width + 2 * (row % out_width)) * C + 16 * s;
            const uint4* a = reinterpret_cast<const uint4*>(p);
            const uint4* b = reinterpret_cast<const uint4*>(p + C);
            const uint4* c = reinterpret_cast<const uint4*>(p + static_cast<size_t>(width) * C);
            const uint4* d = reinterpret_cast<const uint4*>(p + static_cast<size_t>(width + 1) * C);
            #pragma unroll
            for (int e = 0; e < 2; ++e) {
                uint4 va = a[e], vb = b[e], vc = c[e], vd = d[e];
                r[h][e] = make_uint4(quarter_sum(va.x, vb.x, vc.x, vd.x, quarter), quarter_sum(va.y, vb.y, vc.y, vd.y, quarter),
                                     quarter_sum(va.z, vb.z, vc.z, vd.z, quarter), quarter_sum(va.w, vb.w, vc.w, vd.w, quarter));
            }
        }
    }
    uint4* cell = reinterpret_cast<uint4*>(output) + (static_cast<size_t>(s) * tiles + m) * 32 + 4 * g;
    #pragma unroll
    for (int j = 0; j < 4; ++j) cell[j] = make_uint4(at4(r[0][0], j), at4(r[1][0], j), at4(r[0][1], j), at4(r[1][1], j));
}

// One A fragment against the four column tiles of a block of 32 columns: b0 = [n0 b0 b1, n1 b0 b1], b1 = n2, n3.
// On SM75 the two m16n8k8 of a tile follow each other on the same accumulator. Issuing the four first halves
// before the four second halves, so that no MMA waits for the one before it, measured the same on the RTX 5060
// (eight expands 1.328 against 1.305 ms): the SM's MMA unit is the bound, not the chain. Kept tile by tile.
__device__ __forceinline__ void mma16x4(unsigned (&d)[4][2], const uint4& a, const uint4& b0, const uint4& b1) {
    mma16(d[0][0], d[0][1], a.x, a.y, a.z, a.w, b0.x, b0.y);
    mma16(d[1][0], d[1][1], a.x, a.y, a.z, a.w, b0.z, b0.w);
    mma16(d[2][0], d[2][1], a.x, a.y, a.z, a.w, b1.x, b1.y);
    mma16(d[3][0], d[3][1], a.x, a.y, a.z, a.w, b1.z, b1.w);
}

// The epilogue of one accumulator tile (16 tokens by 32 columns) of a dense layer: `d` is the accumulator of the
// lane, `group` the block of 32 output columns, `tile` the row tile.
template<int MODE>
__device__ __forceinline__ void global16_finish(unsigned (&d)[4][2], int group, int tile, int tiles, int N, int lane,
                                                const unsigned (&gain)[4], const Global16& p) {
    const int g = lane / 4, j = lane % 4;
    // lane slot of (k step 2 * group, row tile) in an A-FM16 tensor of N columns; the second step is `tiles` further
    const size_t slot = (static_cast<size_t>(2 * group) * tiles + tile) * 32 + lane;
    const size_t next = static_cast<size_t>(tiles) * 32;
    if constexpr (MODE == G16_EXPAND) {
        uint4* cell = reinterpret_cast<uint4*>(p.out) + slot;
        cell[0] = make_uint4(silu2(d[0][0]), silu2(d[0][1]), silu2(d[1][0]), silu2(d[1][1]));
        cell[next] = make_uint4(silu2(d[2][0]), silu2(d[2][1]), silu2(d[3][0]), silu2(d[3][1]));
    } else if constexpr (MODE == G16_DOWN) {
        uint4* cell = reinterpret_cast<uint4*>(p.state) + slot;
        cell[0] = make_uint4(d[0][0], d[0][1], d[1][0], d[1][1]);
        cell[next] = make_uint4(d[2][0], d[2][1], d[3][0], d[3][1]);
    } else if constexpr (MODE == G16_NATURAL) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int row = 16 * tile + g + 8 * h;
            if (row >= p.tokens) continue;
            Half* cell = p.out + static_cast<size_t>(row) * N + 32 * group + 2 * j;
            #pragma unroll
            for (int n = 0; n < 4; ++n) put_word(cell + 8 * n, d[n][h]);
        }
    } else if constexpr (MODE == G16_CONTRACT || MODE == G16_PROJECT) {
        uint4* cell = reinterpret_cast<uint4*>(p.state) + slot;
        uint4 lo = cell[0], hi = cell[next];
        unsigned old[4][2] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) d[n][h] = bits(__hfma2(h2(old[n][h]), h2(gain[n]), h2(d[n][h])));
        }
        cell[0] = make_uint4(d[0][0], d[0][1], d[1][0], d[1][1]);
        cell[next] = make_uint4(d[2][0], d[2][1], d[3][0], d[3][1]);
    } else {
        // The block of 32 columns is one head of q, k or v.
        int heads = N / 96, part = group / heads, head = group % heads;
        uint4* cell = reinterpret_cast<uint4*>(part == 0 ? p.q : part == 1 ? p.k : p.v) + 2 * ((static_cast<size_t>(head) * tiles + tile) * 32);
        if (part == 2) {
            // V / 16 as the B operand of P.V: [lane'][n][b0 b1], b0 = keys 2j', 2j' + 1 and b1 = keys 8 + 2j', 9 + 2j'
            // of channel 8n + g'. Lane (g, j) holds keys g, g + 8 of channels 8n + 2j, 8n + 2j + 1: lanes g and g ^ 1
            // complete each other's words. Even g writes channel 2j (lane' = (2j, g / 2)), odd g channel 2j + 1.
            __half2 sixteenth = __float2half2_rn(0.0625f);
            unsigned out[4][2];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    unsigned mine = bits(__hmul2(h2(d[n][h]), sixteenth));
                    unsigned theirs = __shfl_xor_sync(0xffffffffu, mine, 4);
                    out[n][h] = g & 1 ? (theirs >> 16) | (mine & 0xffff0000u) : (mine & 0xffffu) | (theirs << 16);
                }
            }
            int target = 4 * (2 * j + (g & 1)) + g / 2;
            cell[2 * target] = make_uint4(out[0][0], out[0][1], out[1][0], out[1][1]);
            cell[2 * target + 1] = make_uint4(out[2][0], out[2][1], out[3][0], out[3][1]);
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
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                d[n][0] = bits(__hmul2(h2(d[n][0]), f0));
                d[n][1] = bits(__hmul2(h2(d[n][1]), f8));
            }
            if (part == 0) {
                // q: the A fragments of the two k steps of the row tile
                cell[2 * lane] = make_uint4(d[0][0], d[0][1], d[1][0], d[1][1]);
                cell[2 * lane + 1] = make_uint4(d[2][0], d[2][1], d[3][0], d[3][1]);
            } else {
                // k: the B fragments (two k steps) of the key tile of rows g.., then of rows g + 8..
                cell[2 * lane] = make_uint4(d[0][0], d[1][0], d[2][0], d[3][0]);
                cell[2 * lane + 1] = make_uint4(d[0][1], d[1][1], d[2][1], d[3][1]);
            }
        }
    }
}

// y = a . w^T over `tiles` row tiles. a: A-FM16, K / 16 steps. w: B-FM16.
// Grid (N / 32 / NB, ceil(tiles / MT)): a CTA is NB blocks of 32 output columns by MT row tiles. P = 1: one warp.
// P > 1: P warps split the K axis and add their FP16 partial accumulators through shared memory,
// global16_bytes<MT, P, NB> of dynamic shared memory. JOBS: CTA i takes jobs[i] (GlobalJob, global_fm.cuh).
// TEAMS (with JOBS): a CTA is `team` = blockDim.x / (32 P) members (each P warps with their own stretch of the shared
// memory), and a member runs p.more + 1 jobs one after the other: job (round, CTA, member) is
// jobs[(round * gridDim.x + CTA) * team + member]. Which CTA does which job changes no bit of the result: a job's
// sums do not depend on its neighbours. A kernel of its own, so that the JOBS kernel keeps its registers.
// BYTES: w is B-FM8, expanded just before a step's MMAs: what waits a step in registers is half as large.
template<int MT, int P> constexpr int global16_kept = P == 2 ? (MT + 1) / 2 : MT;
template<int MT, int P, int NB = 1> constexpr int global16_bytes = P > 1 ? P * NB * global16_kept<MT, P> * 1024 : 0;

template<int MT, int P, int MODE, int NB, bool JOBS, bool TEAMS, bool BYTES>
__device__ __forceinline__ void global_dense_h_body(const Half* a, int tiles, int K, int N, const Half* w, Global16 p, const GlobalJob* jobs) {
    extern __shared__ alignas(16) unsigned global16_shared[];   // P > 1: [member][warp][column block][row tile][8][lane]
    const int member = TEAMS ? threadIdx.x / (32 * P) : 0;
    unsigned* const global16_sums = TEAMS ? global16_shared + member * (global16_bytes<MT, P, NB> / 4) : global16_shared;
    int warp = TEAMS ? threadIdx.x / 32 % P : threadIdx.x / 32, lane = threadIdx.x % 32, j = lane % 4;
    const int S = K / 16, steps = S / P, first = warp * steps;
    const size_t astride = static_cast<size_t>(tiles) * 512;
    const int rounds = TEAMS ? p.more + 1 : 1;
    #pragma unroll 1
    for (int round = 0; round < rounds; ++round) {
    // Plain grid, row-major (the order of global_fm.cuh): x = block of columns, y = row group; the CTAs of a row group
    // start together and share its A operand. p.column_major (NR_G16_ORDER=0): x = row group, y = block of columns, so
    // that the row groups of one block of columns start together and read its weights at the same time. Measured on
    // the RTX 5060 (32 MB of L2): row-major is 0.21 ms a frame faster. Not measured: a card whose L2 (3 to 6 MB on
    // the RTX 20 and 30) is smaller than a layer's weights (8.4 MB in expand), where the other order reads each
    // weight byte from DRAM once per launch however few CTAs are resident.
    int group0 = (p.column_major ? blockIdx.y : blockIdx.x) * NB, m0 = (p.column_major ? blockIdx.x : blockIdx.y) * MT;
    int valid = tiles - m0 < MT ? tiles - m0 : MT;
    if constexpr (JOBS) {
        const GlobalJob job = TEAMS ? jobs[(static_cast<size_t>(round) * gridDim.x + blockIdx.x) * (blockDim.x / (32 * P)) + member] : jobs[blockIdx.x];
        group0 = job.group0;
        m0 = job.tile0;
        valid = job.count;
    }
    constexpr int CELL = BYTES ? 512 : 1024;   // weight bytes of a warp and step
    const char* bp = reinterpret_cast<const char*>(w) + (static_cast<size_t>(group0) * S + first) * CELL + CELL / 32 * lane;
    const char* ap = reinterpret_cast<const char*>(a) + (static_cast<size_t>(first) * tiles + m0) * 512 + 16 * lane;
    const size_t bstride = static_cast<size_t>(S) * CELL;   // from one column block to the next
    unsigned acc[NB][MT][4][2];
    #pragma unroll
    for (int c = 0; c < NB; ++c) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) acc[c][m][n][0] = acc[c][m][n][1] = 0;
        }
    }
#ifndef NR_G16_NOLOOP   // ablation: the fixed part of a launch
    // Both operands of a step are requested one step before its MMAs.
    uint4 b[NB][2], x[MT];
    #pragma unroll
    for (int c = 0; c < NB; ++c) {
        b[c][0] = ldq(bp + c * bstride);
        if constexpr (!BYTES) b[c][1] = ldq(bp + c * bstride + 16);
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) x[m] = ldq(ap + 512 * (m < valid ? m : 0));
    for (int s = 0; s < steps; ++s) {
        int ahead = s + 1 < steps ? s + 1 : s;
        uint4 nb[NB][2], y[MT];
        #pragma unroll
        for (int c = 0; c < NB; ++c) {
            nb[c][0] = ldq(bp + c * bstride + CELL * ahead);
            if constexpr (!BYTES) nb[c][1] = ldq(bp + c * bstride + CELL * ahead + 16);
            else global16_expand(uint4(b[c][0]), h2(p.scale), b[c]);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) y[m] = ldq(ap + ahead * astride + 512 * (m < valid ? m : 0));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < valid) {
                #pragma unroll
                for (int c = 0; c < NB; ++c) {
                    mma16x4(acc[c][m], x[m], b[c][0], b[c][1]);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < NB; ++c) {
            b[c][0] = nb[c][0];
            if constexpr (!BYTES) b[c][1] = nb[c][1];
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) x[m] = y[m];
    }
#endif
    constexpr int KEPT = global16_kept<MT, P>;
    (void)KEPT;
    if constexpr (P > 1) {
        #pragma unroll
        for (int c = 0; c < NB; ++c) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (P == 2 && m % 2 == warp) continue;   // this warp runs the epilogue of the tile itself
                const int kept = P == 2 ? m / 2 : m;
                #pragma unroll
                for (int i = 0; i < 8; ++i) global16_sums[(((warp * NB + c) * KEPT + kept) * 8 + i) * 32 + lane] = acc[c][m][i / 2][i % 2];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int c = 0; c < NB; ++c) {
        const int group = group0 + c;
        unsigned gain[4] = {0u, 0u, 0u, 0u};
        if constexpr (MODE == G16_CONTRACT || MODE == G16_PROJECT) {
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
                    const unsigned* sums = global16_sums + ((((1 - warp) * NB + c) * KEPT + m / 2) * 8) * 32 + lane;
                    #pragma unroll
                    for (int i = 0; i < 8; ++i) {
                        // warp 0's share of K first, as with any P
                        __half2 mine = h2(acc[c][m][i / 2][i % 2]), other = h2(sums[i * 32]);
                        d[i / 2][i % 2] = bits(warp == 0 ? __hadd2(mine, other) : __hadd2(other, mine));
                    }
                } else {
                    const unsigned* sums = global16_sums + ((c * MT + m) * 8) * 32 + lane;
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
            global16_finish<MODE>(d, group, m0 + m, tiles, N, lane, gain, p);
        }
    }
    if constexpr (TEAMS && P > 1) __syncthreads();   // the next job's partial sums go where this one's were read
    }
}
// r5/tune-var: the kernel, and the instantiations with a register limit of their own in the sm_120 image (regs.cuh).
template<int MT, int P, int MODE, int NB = 1, bool JOBS = false, bool TEAMS = false, bool BYTES = false>
__global__ void global_dense_h(const Half* a, int tiles, int K, int N, const Half* w, Global16 p, const GlobalJob* jobs) { global_dense_h_body<MT, P, MODE, NB, JOBS, TEAMS, BYTES>(a, tiles, K, N, w, p, jobs); }
template<> __global__ NR_REGS(104) void global_dense_h<5, 1, 0, 1, false, false, false>(const Half* a, int tiles, int K, int N, const Half* w, Global16 p, const GlobalJob* jobs) { global_dense_h_body<5, 1, 0, 1, false, false, false>(a, tiles, K, N, w, p, jobs); }
template<> __global__ NR_REGS(104) void global_dense_h<5, 1, 2, 1, false, false, false>(const Half* a, int tiles, int K, int N, const Half* w, Global16 p, const GlobalJob* jobs) { global_dense_h_body<5, 1, 2, 1, false, false, false>(a, tiles, K, N, w, p, jobs); }

// Global attention of one head, FP16 operands in the layouts above; each warp owns MT query tiles.
// A step is 16 keys (one row tile of K and V): four mma16 give the scores of 16 queries against them, the weight
// function runs on the accumulators in registers, and those four words are the A fragment of the four mma16 of
// P.V. The weights' sum is kept in FP16 per lane and reduced once at the end. v holds v / 16.
// Result: A-FM16 (a head is two k steps), rows past `tokens` zero.
// CODES: the result as s8 codes, A-FM8 with the steps of the output projection (global_i8.cuh); `out` is then bytes.
template<int WARPS, int MT, bool CODES>
__device__ __forceinline__ void global_attention_h_body(const Half* q, const Half* k, const Half* v, void* out, const Half* inverse8, int tokens, int tiles) {
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    int head = blockIdx.y, m0 = (blockIdx.x * WARPS + warp) * MT;
    if (m0 >= tiles) return;
    const size_t head_bytes = static_cast<size_t>(tiles) * 1024;
    const char* qh = reinterpret_cast<const char*>(q) + head * head_bytes + static_cast<size_t>(m0) * 1024 + 32 * lane;
    const char* kh = reinterpret_cast<const char*>(k) + head * head_bytes + 32 * lane;
    const char* vh = reinterpret_cast<const char*>(v) + head * head_bytes + 32 * lane;
    uint4 qa[MT][2];
    unsigned acc[MT][4][2];
    __half2 sum[MT][2];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const bool live = m0 + m < tiles;
        qa[m][0] = live ? ldq(qh + 1024 * m) : make_uint4(0, 0, 0, 0);
        qa[m][1] = live ? ldq(qh + 1024 * m + 16) : make_uint4(0, 0, 0, 0);
        sum[m][0] = sum[m][1] = __float2half2_rn(0.f);
        #pragma unroll
        for (int n = 0; n < 4; ++n) acc[m][n][0] = acc[m][n][1] = 0;
    }
    const __half2 slope = __float2half2_rn(0.08953947f), offset = __float2half2_rn(1.70936143f);
    const __half2 low = __float2half2_rn(1.439453125f), high = __float2half2_rn(1.9775390625f);
    uint4 k0 = ldq(kh), k1 = ldq(kh + 16), v0 = ldq(vh), v1 = ldq(vh + 16);
    for (int step = 0; step < tiles; ++step) {
        const int ahead = step + 1 < tiles ? step + 1 : step;
        uint4 nk0 = ldq(kh + 1024 * ahead), nk1 = ldq(kh + 1024 * ahead + 16);
        uint4 nv0 = ldq(vh + 1024 * ahead), nv1 = ldq(vh + 1024 * ahead + 16);
        const bool edge = 16 * step + 16 > tokens;
        unsigned mask[2];
        #pragma unroll
        for (int t = 0; t < 2; ++t) {
            int key = 16 * step + 8 * t + 2 * j;
            mask[t] = (key < tokens ? 0xffffu : 0u) | (key + 1 < tokens ? 0xffff0000u : 0u);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            unsigned d[2][2] = {{0u, 0u}, {0u, 0u}};
            mma16(d[0][0], d[0][1], qa[m][0].x, qa[m][0].y, qa[m][0].z, qa[m][0].w, k0.x, k0.y);
            mma16(d[0][0], d[0][1], qa[m][1].x, qa[m][1].y, qa[m][1].z, qa[m][1].w, k0.z, k0.w);
            mma16(d[1][0], d[1][1], qa[m][0].x, qa[m][0].y, qa[m][0].z, qa[m][0].w, k1.x, k1.y);
            mma16(d[1][0], d[1][1], qa[m][1].x, qa[m][1].y, qa[m][1].z, qa[m][1].w, k1.z, k1.w);
            #pragma unroll
            for (int t = 0; t < 2; ++t) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    // attention_exp_half(score, true) on two halves: the ramp lies in [1, 2); its ten mantissa bits
                    // moved up by four are the weight, a half in [2^-8, 1.64].
                    __half2 ramp = __hmin2(__hmax2(__hadd2(__hmul2(h2(d[t][h]), slope), offset), low), high);
                    unsigned weight = (bits(ramp) & 0x03ff03ffu) << 4;
                    if (edge) weight &= mask[t];
                    d[t][h] = weight;
                }
            }
            sum[m][0] = __hadd2(sum[m][0], __hadd2(h2(d[0][0]), h2(d[1][0])));
            sum[m][1] = __hadd2(sum[m][1], __hadd2(h2(d[0][1]), h2(d[1][1])));
            mma16(acc[m][0][0], acc[m][0][1], d[0][0], d[0][1], d[1][0], d[1][1], v0.x, v0.y);
            mma16(acc[m][1][0], acc[m][1][1], d[0][0], d[0][1], d[1][0], d[1][1], v0.z, v0.w);
            mma16(acc[m][2][0], acc[m][2][1], d[0][0], d[0][1], d[1][0], d[1][1], v1.x, v1.y);
            mma16(acc[m][3][0], acc[m][3][1], d[0][0], d[0][1], d[1][0], d[1][1], v1.z, v1.w);
        }
        k0 = nk0; k1 = nk1; v0 = nv0; v1 = nv1;
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (m0 + m >= tiles) continue;
        unsigned f[4][2];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float2 parts = __half22float2(sum[m][h]);
            float total = parts.x + parts.y;
            total += __shfl_xor_sync(0xffffffffu, total, 1);
            total += __shfl_xor_sync(0xffffffffu, total, 2);
            __half2 inverse = __float2half2_rn(16.f / fmaxf(total, 0.00006103515625f));
            const bool live = 16 * (m0 + m) + g + 8 * h < tokens;
            #pragma unroll
            for (int n = 0; n < 4; ++n) f[n][h] = live ? bits(__hmul2(h2(acc[m][n][h]), inverse)) : 0u;
        }
        if constexpr (CODES) {
            __half2 steps[4];
            #pragma unroll
            for (int n = 0; n < 4; ++n) steps[n] = h2(word(inverse8 + 32 * head + 8 * n + 2 * j));
            reinterpret_cast<uint4*>(out)[(static_cast<size_t>(head) * tiles + m0 + m) * 32 + lane] = to_fragment8(f, steps);
        } else {
            uint4* cell = reinterpret_cast<uint4*>(out) + (static_cast<size_t>(2 * head) * tiles + m0 + m) * 32 + lane;
            cell[0] = make_uint4(f[0][0], f[0][1], f[1][0], f[1][1]);
            cell[static_cast<size_t>(tiles) * 32] = make_uint4(f[2][0], f[2][1], f[3][0], f[3][1]);
        }
    }
}
template<int WARPS, int MT>
__global__ void global_attention_h(const Half* q, const Half* k, const Half* v, Half* out, int tokens, int tiles) { global_attention_h_body<WARPS, MT, false>(q, k, v, out, nullptr, tokens, tiles); }
template<int WARPS, int MT>
__global__ void global_attention_i8(const Half* q, const Half* k, const Half* v, Byte* out, const Half* inverse8, int tokens, int tiles) { global_attention_h_body<WARPS, MT, true>(q, k, v, out, inverse8, tokens, tiles); }
