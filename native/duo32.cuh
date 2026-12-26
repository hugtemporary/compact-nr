// V1, the two 32-channel DWConv blocks of a half-resolution pair (encoder.0.0 + encoder.0.1, decoder.0.0 +
// decoder.0.1) in one kernel, for the SM89+ images.
//   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16, FP16 accumulation: the arithmetic of two onepass32_e4, bit for bit.
//
// Why one kernel (measured on the RTX 5060 Laptop GPU, swarm/r4/half/REPORT.md): one block alone reads and writes a
// 35 MB state, 0.215 ms of DRAM time with no arithmetic at all, and its arithmetic takes about as long, so neither
// can be made faster alone. Here the state between the two blocks never leaves the registers.
//
// Geometry: a CTA owns strips of PX = 16 * T * WARPS pixels and marches down their rows. Each step runs the
// feed-forward and the value projection of block A on row y, then A's convolution, projection and residual for row
// y - 1, whose result is block B's input: B's feed-forward and value on row y - 1, B's convolution and output for row
// y - 2. A strip overlaps its neighbours by two pixels on each side and a range of rows by two above and below.
// - The 3x3 convolution is done by partial sums: value row y is applied at once to the three output rows it reaches,
//   two of which wait in registers. A value row is read once from shared memory (its neighbours; the pixel itself is in
//   registers) instead of three times, and each block needs one row there, not a ring of three. The products are
//   added in the order of onepass32_e4 (row above, row, row below), so the result is the same bit for bit.
// - A lane of an MMA holds rows g and g + 8 of its tile; here these are the adjacent pixels 2g and 2g + 1. So half of the
//   convolution's neighbours are in the lane's own registers, and so are the two pixels of the pooling and of the
//   merge's interpolation.
// - The states of both blocks fill the registers (up to 168, twelve warps on an SM), so all weights are in shared memory.
// - The source row of the next step is read through the texture unit. A plain global load that misses the L1 blocks
//   every later shared load of its warp until its data is back (measured: about 600 clocks, bench/order2.cu), so
//   reading a row ahead with one does not hide the memory's latency from a kernel whose weights are in shared memory.
//   A texture fetch (and cp.async) does not block them.
// - Every step has two barriers, one per block. A block's value row is written after the other block's barrier and read
//   before the next one: a row is never overwritten while a slower warp still reads it.
// - The card deals CTAs to its SMs in a fixed round. The rows of all strips, one strip after the other, are one
//   list cut into `jobs` parts, as many as the card holds CTAs at once: no SM waits for a last CTA. A CTA
//   that crosses the end of a strip starts the next one (four rows of warm-up, as at any start).

// Value rows in shared memory: the even pixels of the strip side by side, 64 bytes each, then the odd ones. A lane's two pixels
// are neighbours, so in plain order a warp would touch every other 64 bytes, half of the banks, and take twice as long.
template<int PX> constexpr int duo_odd = (PX / 2 + 2) * 64;          // from pixel x (even) to x + 1

struct Duo32 {               // what the kernel reads of a Block32
    const unsigned* table;   // expand, contract, value, project: one E4M3 term each, 64 words per MMA (pack_table32)
    Half contract_inverse, value_inverse, project_inverse;
    Half silu[3];            // Block32::silu[1..3]
    const Half *ffn_gain, *attention_gain;
    const Half* taps;
};

inline Duo32 duo_block(const Block32& b) {
    return {b.table, b.contract_inverse, b.value_inverse, b.project_inverse, {b.silu[1], b.silu[2], b.silu[3]}, b.ffn_gain, b.attention_gain, b.taps};
}

// One block's constants in shared memory, laid out as a lane reads them: 16 bytes for the MMAs 2p and 2p + 1.
struct DuoTable {
    Quad32 pairs[20][32];    // 0 to 7 expand (term step, column tiles), 8 to 15 contract, 16 and 17 value, 18 and 19 project
    Quad32 taps[9][4];       // [tap][j], times the value scale
    Quad32 ffn_gain[4], attention_gain[4];   // [j]
};

// KIND 3 (the network's narrow form, narrow16.cuh): what the decoder pair needs beside the two blocks' tables. `skip`: the matrix from
// the 16-channel skip to 32 channels, four MMAs of one k step (Merge32::narrow). `out`: the matrix from (convolution, state's first
// term, state's second term) to the 16 channels of the result, three k steps of two MMAs (onepass32_e4, MODE 4).
struct DuoNarrow { const unsigned *skip, *out; Half out_inverse; };
template<bool NARROW> struct DuoShared { DuoTable tables[2]; };
// The first two k steps of `out` take the place of the second block's project weights, which this form has no use for.
template<> struct DuoShared<true> { DuoTable tables[2]; Quad32 skip[2][32], out[32]; };

// The table's words are read in one go and stored afterwards: a loop of load and store waits for the memory every time.
// `project`: read the last four MMAs of the table there instead.
template<int THREADS>
__device__ __forceinline__ void duo_load(DuoTable& to, const Duo32& b, const unsigned* project = nullptr) {
    constexpr int EACH = 40 * 32 / THREADS;                  // MMAs per warp of the CTA
    const int m0 = threadIdx.x / 32 * EACH, l = threadIdx.x % 32;
    const Pair32* from = reinterpret_cast<const Pair32*>(b.table) + m0 * 32 + l;
    Pair32 held[EACH];
    #pragma unroll
    for (int i = 0; i < EACH; ++i) held[i] = project && m0 + i >= 36 ? reinterpret_cast<const Pair32*>(project)[(m0 + i - 36) * 32 + l] : from[32 * i];
    Quad32 v;
    const bool side = threadIdx.x < 44;
    const int n = threadIdx.x / 4, j = threadIdx.x % 4;
    if (side) {
        const Half* at = n < 9 ? b.taps + n * 32 : n == 9 ? b.ffn_gain : b.attention_gain;
        #pragma unroll
        for (int q = 0; q < 4; ++q) v.v[q] = word(at + 8 * q + 2 * j);
    }
    #pragma unroll
    for (int i = 0; i < EACH; ++i) reinterpret_cast<Pair32*>(&to.pairs[(m0 + i) / 2][l])[(m0 + i) & 1] = held[i];
    if (side) {
        if (n < 9) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) v.v[q] = bits(__hmul2(h2(v.v[q]), both(b.value_inverse)));
        }
        (n < 9 ? to.taps[n] : n == 9 ? to.ffn_gain : to.attention_gain)[j] = v;
    }
}

// Two FP16 pairs -> four E4M3 codes in one register. Built from two 16-bit registers so that ptxas chains the two
// conversions (F2FP ... UNPACK_B_MERGE_C takes the first pair along) instead of merging them with a third instruction.
__device__ __forceinline__ unsigned e4quad(unsigned low, unsigned high) {
    unsigned v = 0;
#if NR_HAS_E4
    unsigned short x, y;
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(x) : "r"(low));
    asm("cvt.rn.satfinite.e4m3x2.f16x2 %0, %1;" : "=h"(y) : "r"(high));
    asm("mov.b32 %0, {%1, %2};" : "=r"(v) : "h"(x), "h"(y));
#endif
    return v;
}
__device__ __forceinline__ void duo_fragment(unsigned (&a)[4], const unsigned (&d)[4][2]) {   // to_fragment of fp8.cuh
    a[0] = e4quad(d[0][0], d[1][0]);
    a[1] = e4quad(d[0][1], d[1][1]);
    a[2] = e4quad(d[2][0], d[3][0]);
    a[3] = e4quad(d[2][1], d[3][1]);
}

struct DuoScale { __half2 silu_high, silu_c1, silu_c0, contract, project; };
__device__ __forceinline__ DuoScale duo_scale(const Duo32& b) {
    return {both(b.silu[0]), both(b.silu[1]), both(b.silu[2]), both(b.contract_inverse), both(b.project_inverse)};
}

// Four column tiles of T row tiles against one k step: pairs p and p + 1 of the table.
template<int T>
__device__ __forceinline__ void duo_mma(unsigned (&d)[T][4][2], const unsigned (&a)[T][4], const Quad32 (*mine)[32], int p) {
    #pragma unroll
    for (int half = 0; half < 2; ++half) {
        const Quad32 b = *mine[p + half];
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            mma32(d[t][2 * half][0], d[t][2 * half][1], a[t][0], a[t][1], a[t][2], a[t][3], b.v[0], b.v[1]);
            mma32(d[t][2 * half + 1][0], d[t][2 * half + 1][1], a[t][0], a[t][1], a[t][2], a[t][3], b.v[2], b.v[3]);
        }
    }
}

// `table` and `at_j`: the block's table seen from this lane and from its j (duo32_e4 moves the pointers).
// Feed-forward with its residual (x is updated; a: its E4M3 codes) and the value projection (v), one row of T * 16 pixels.
template<int T>
__device__ __forceinline__ void duo_ffn(unsigned (&x)[T][4][2], unsigned (&v)[T][4][2], unsigned (&a)[T][4], const DuoTable& table, const DuoTable& at_j, const DuoScale& scale) {
    const Quad32 (*mine)[32] = reinterpret_cast<const Quad32(*)[32]>(&table.pairs[0][0]);
    unsigned H[4][T][4], d[T][4][2];
    #pragma unroll
    for (int t = 0; t < T; ++t) duo_fragment(a[t], x[t]);
    #pragma unroll
    for (int e = 0; e < 4; ++e) {
        #pragma unroll
        for (int i = 0; i < T * 8; ++i) d[i / 8][i / 2 % 4][i % 2] = 0;
        duo_mma<T>(d, a, mine, 2 * e);
        #pragma unroll
        for (int i = 0; i < T * 8; ++i) {
            unsigned& w = d[i / 8][i / 2 % 4][i % 2];
            const __half2 s = h2(w), size = __habs2(s), u = __hmin2(size, scale.silu_high);
            w = bits(__hfma2(size, __hmul2(u, __hfma2(scale.silu_c1, u, scale.silu_c0)), s));
        }
        #pragma unroll
        for (int t = 0; t < T; ++t) duo_fragment(H[e][t], d[t]);
    }
    #pragma unroll
    for (int i = 0; i < T * 8; ++i) d[i / 8][i / 2 % 4][i % 2] = 0;
    #pragma unroll
    for (int s = 0; s < 4; ++s) duo_mma<T>(d, H[s], mine, 8 + 2 * s);
    const Quad32 gain = at_j.ffn_gain[0];
    #pragma unroll
    for (int i = 0; i < T * 8; ++i) {
        unsigned& w = x[i / 8][i / 2 % 4][i % 2];
        w = bits(__hfma2(h2(w), h2(gain.v[i / 2 % 4]), __hmul2(h2(d[i / 8][i / 2 % 4][i % 2]), scale.contract)));
    }
    #pragma unroll
    for (int t = 0; t < T; ++t) duo_fragment(a[t], x[t]);
    #pragma unroll
    for (int i = 0; i < T * 8; ++i) v[i / 8][i / 2 % 4][i % 2] = 0;
    duo_mma<T>(v, a, mine, 16);
}

// The convolution's partial sums with one more value row (v; the outer neighbours of this lane's two pixels come from
// shared memory). `sum`: the row that is complete.
template<int T>
__device__ __forceinline__ void duo_sums(unsigned (&sum)[T][4][2], const unsigned (&v)[T][4][2], unsigned (&upper)[T][4][2],
                                         unsigned (&middle)[T][4][2], const Byte* cell, int odd_at, const DuoTable& at_j) {
    const Quad32* taps = &at_j.taps[0][0];
    Quad32 left[T], right[T];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        left[t] = *reinterpret_cast<const Quad32*>(cell + 8 * t * 64 + odd_at - 64);
        right[t] = *reinterpret_cast<const Quad32*>(cell + 8 * t * 64 + 64);
    }
    // Columns left, centre, right; for each, the taps of the rows below, at and above the value row.
    #pragma unroll
    for (int dx = 0; dx < 3; ++dx) {
        const Quad32 below = taps[4 * (6 + dx)], at = taps[4 * (3 + dx)], above = taps[4 * dx];
        #pragma unroll
        for (int i = 0; i < T * 8; ++i) {
            const int t = i / 8, q = i / 2 % 4, h = i % 2, from = h + dx - 1;     // from -1 and 2: the neighbouring lanes' pixels
            const __half2 value = h2(from < 0 ? left[t].v[q] : from > 1 ? right[t].v[q] : v[t][q][from & 1]);
            sum[t][q][h] = bits(__hfma2(h2(below.v[q]), value, h2(dx == 0 ? upper[t][q][h] : sum[t][q][h])));
            // The sums move up one row: row y takes over from what row y - 1 gave, row y + 1 starts at zero.
            upper[t][q][h] = bits(__hfma2(h2(at.v[q]), value, h2(dx == 0 ? middle[t][q][h] : upper[t][q][h])));
            middle[t][q][h] = bits(__hfma2(h2(above.v[q]), value, dx == 0 ? __float2half2_rn(0.f) : h2(middle[t][q][h])));
        }
    }
}
// The same, then the projection of the complete row and its residual with `keep` (the state of that row): `out`, the block's output.
template<int T>
__device__ __forceinline__ void duo_conv(unsigned (&out)[T][4][2], const unsigned (&v)[T][4][2], unsigned (&upper)[T][4][2],
                                         unsigned (&middle)[T][4][2], const unsigned (&keep)[T][4][2], const Byte* cell, int odd_at,
                                         const DuoTable& table, const DuoTable& at_j, const DuoScale& scale) {
    const Quad32 (*mine)[32] = reinterpret_cast<const Quad32(*)[32]>(&table.pairs[0][0]);
    unsigned sum[T][4][2];
    duo_sums<T>(sum, v, upper, middle, cell, odd_at, at_j);
    unsigned a[T][4], d[T][4][2];
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        duo_fragment(a[t], sum[t]);
        #pragma unroll
        for (int q = 0; q < 4; ++q) d[t][q][0] = d[t][q][1] = 0;
    }
    duo_mma<T>(d, a, mine, 18);
    const Quad32 gain = at_j.attention_gain[0];
    #pragma unroll
    for (int i = 0; i < T * 8; ++i) {
        const int t = i / 8, q = i / 2 % 4, h = i % 2;
        out[t][q][h] = bits(__hfma2(h2(keep[t][q][h]), h2(gain.v[q]), __hmul2(h2(d[t][q][h]), scale.project)));
    }
}

// One k step against the two column tiles of a 16-channel result.
template<int T>
__device__ __forceinline__ void duo_mma16(unsigned (&d)[T][2][2], const unsigned (&a)[T][4], const Quad32& at) {
    const Quad32 b = at;
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        mma32(d[t][0][0], d[t][0][1], a[t][0], a[t][1], a[t][2], a[t][3], b.v[0], b.v[1]);
        mma32(d[t][1][0], d[t][1][1], a[t][0], a[t][1], a[t][2], a[t][3], b.v[2], b.v[3]);
    }
}
// Second E4M3 term of a pair of values, times 16.
__device__ __forceinline__ unsigned duo_rest(unsigned v) {
    return bits(__hmul2(__hsub2(h2(v), h2(f16pair(e4pair(v)))), __float2half2_rn(16.f)));
}

template<int T>
__device__ __forceinline__ void duo_publish(Byte* cell, int odd_at, const unsigned (&v)[T][4][2]) {
    #pragma unroll
    for (int t = 0; t < T; ++t) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) *reinterpret_cast<Quad32*>(cell + 8 * t * 64 + h * odd_at) = Quad32{{v[t][0][h], v[t][1][h], v[t][2][h], v[t][3][h]}};
    }
}

// A value the compiler must keep in its register: it comes back from shared memory (`at`: a private word there). ptxas
// recomputes lane addresses from the thread id in every step otherwise, 40 instructions of a step.
__device__ __forceinline__ unsigned duo_keep(unsigned v, void* at) {
    const unsigned p = static_cast<unsigned>(__cvta_generic_to_shared(at));
    asm volatile("st.volatile.shared.b32 [%0], %1;" :: "r"(p), "r"(v));
    asm volatile("ld.volatile.shared.b32 %0, [%1];" : "=r"(v) : "r"(p));
    return v;
}

// KIND 0: a plain pair. KIND 1 (encoder): the 2x2 average of the pair's output goes to `pooled` as well (FP16
// [rows / 4][32], natural channel order, or fragment order with FRAGMENT), bit for bit what onepass32_e4 MODE 2 writes.
// KIND 2 (decoder): the pair's input is src * skip_gain + the 2x bilinear upsampling of `low` (Merge32 without an up
// gain), `low` in fragment order.
// Rows [start, start + rows) of the result are computed, both even (`height` rows exist): flow.cuh launches bands of rows. A
// row's result needs two rows of the source on each side; the row below those is fetched and not used (flow.cuh: Kernel::spare). States are FP16 in fragment order
// (fragment_channel32). `src` and `low` are read through the texture unit: linear textures of 16-byte texels.
// KIND 3: KIND 2 between 16-channel states (narrow16.cuh), bit for bit onepass32_e4 with NARROW and then MODE 4: `src` is FP16
// [rows][16] (8-byte texels), taken to 32 channels by narrow.skip, and `dst` gets FP16 [rows][16]. The second block then has no
// residual and no projection of its own: it holds two partial sums per pixel instead of the row's state.
template<int WARPS, int T, int KIND, bool FRAGMENT = false>
__global__ void __launch_bounds__(32 * WARPS, (T == 1 ? 12 : 8) / WARPS) duo32_e4(cudaTextureObject_t src, Half* dst, Half* pooled, int width, int height, int rows, int jobs, int round, Duo32 first, Duo32 second,
                         cudaTextureObject_t low, const Half* skip_gain, int start, DuoNarrow narrow) {
#if NR_HAS_E4
    constexpr bool POOL = KIND == 1, NARROW = KIND == 3, MERGE = KIND == 2 || NARROW;
    constexpr int OUT = NARROW ? 32 : 64;                   // bytes of a pixel of the result
    constexpr int PX = 16 * T * WARPS, LEFT = 2, INNER = PX - 2 * LEFT, LINE = (PX + 2) * 64, ODD_AT = duo_odd<PX>;
    __shared__ alignas(16) Byte line[2][LINE];              // the value row of each block: see duo_odd
    __shared__ DuoShared<NARROW> store;
    DuoTable (&tables)[2] = store.tables;
    __shared__ Quad32 skip[MERGE ? 4 : 1];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int local = 16 * T * warp + 2 * g;                          // strip pixel of this lane's first row
    static_assert(40 % WARPS == 0, "the tables are read by equal shares of the warps");
    duo_load<32 * WARPS>(tables[0], first);
    duo_load<32 * WARPS>(tables[1], second, NARROW ? narrow.out : nullptr);
    if constexpr (NARROW) {                                 // four MMAs of `skip` and the last two of `out`
        static_assert(WARPS == 4, "a warp loads two of the six");
        const Pair32* skips = reinterpret_cast<const Pair32*>(narrow.skip) + warp * 32 + lane;
        const Pair32 one = *skips, two = warp < 2 ? reinterpret_cast<const Pair32*>(narrow.out)[(4 + warp) * 32 + lane] : Pair32{};
        reinterpret_cast<Pair32*>(&store.skip[warp / 2][lane])[warp & 1] = one;
        if (warp < 2) reinterpret_cast<Pair32*>(&store.out[lane])[warp] = two;
    }
    if (MERGE && threadIdx.x < 4) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) skip[j].v[q] = word(skip_gain + 8 * q + 2 * j);
    }
    const DuoScale scale[2] = {duo_scale(first), duo_scale(second)};
    Byte* const cell = line[0] + duo_keep((local / 2 * 4 + j) * 16, line[0] + 4 * threadIdx.x);
    const DuoTable* const lane_table = reinterpret_cast<const DuoTable*>(reinterpret_cast<const Byte*>(tables) + duo_keep(lane * 16, line[0] + 4 * threadIdx.x));
    const DuoTable* const taps_table = reinterpret_cast<const DuoTable*>(reinterpret_cast<const Byte*>(tables) + duo_keep(j * 16, line[0] + 4 * threadIdx.x));
    const ptrdiff_t pitch = static_cast<ptrdiff_t>(width) * 64, out_pitch = static_cast<ptrdiff_t>(width) * OUT;
    const int strips = (width + INNER - 1) / INNER;
    const long long all = static_cast<long long>(strips) * (rows / 2);
    // The CTAs of one SM do not run at the same speed: the warp schedulers prefer the oldest. With equal shares the first
    // `round` CTAs (one per SM) ended at 273 us, the second at 324 and the third at 367, the SM half empty by then. Round k
    // of n gets the share 1 + SKEW (n - 1 - 2 k) / 256: at 40 the three end together (354, 355, 350 us). Shares change no result.
    constexpr int SKEW = 40;
    auto share = [&](int i) {
        const int n = jobs / round, k = min(i / round, n - 1), inside = i - k * round;
        const long long before = static_cast<long long>(round) * k * (256 + SKEW * (n - k)) + static_cast<long long>(inside) * (256 + SKEW * (n - 1 - 2 * k));
        return static_cast<int>(all * before / (static_cast<long long>(round) * n * 256)) * 2;            // even: pairs of rows stay together
    };
    int at = share(blockIdx.x);
    const int end = share(blockIdx.x + 1);
    __syncthreads();
    #pragma unroll 1
    while (at < end) {
        const int strip = at / rows, inside = at - strip * rows, y0 = start + inside, band = min(rows - inside, end - at);
        at += band;
        const int xs = strip * INNER - LEFT, x0 = xs + local;
        // A lane's two pixels, x even and x + 1, are both inside the field or both outside, written by this strip or not.
        bool in[T], put[T];
        int texel[T], next = y0 - 2;                                // of the source row to read next, and that row
        #pragma unroll
        for (int t = 0; t < T; ++t) {
            const int s = local + 16 * t, x = xs + s;
            in[t] = x >= 0 && x < width;
            put[t] = s >= LEFT && s < LEFT + INNER && x < width;
            texel[t] = ((y0 - 2) * width + x) * 4 + j;
        }
        auto fetch = [&](Quad32 (&to)[T][2]) {                      // zero outside the field
            const bool row_in = static_cast<unsigned>(next++) < static_cast<unsigned>(height);
            #pragma unroll
            for (int t = 0; t < T; ++t) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    to[t][h] = Quad32{};
                    if (in[t] && row_in) {
                        if constexpr (NARROW) {
                            const uint2 v = tex1Dfetch<uint2>(src, texel[t] + 4 * h);
                            to[t][h].v[0] = v.x;
                            to[t][h].v[1] = v.y;
                        } else {
                            const uint4 v = tex1Dfetch<uint4>(src, texel[t] + 4 * h);
                            to[t][h] = Quad32{{v.x, v.y, v.z, v.w}};
                        }
                    }
                }
                texel[t] += width * 4;
            }
        };
        // Merge: output pixel x reads the low pixels (x - 1) >> 1 and the next one with weight 1/4 (x odd) or 3/4 (x even),
        // clamped to the field; the same for rows. `up` holds the horizontal interpolation of the two low rows in use.
        const int sw = width / 2, sh = height / 2;
        int low_texel[MERGE ? T : 1][3], low_row = y0 / 2 - 2;
        Quad32 raw[MERGE ? T : 1][3], up[2][MERGE ? T : 1][2];
        auto fetch_low = [&]() {
            const int row = min(max(low_row++, 0), sh - 1) * sw * 4;
            #pragma unroll
            for (int i = 0; i < T * 3; ++i) {
                const uint4 v = tex1Dfetch<uint4>(low, row + low_texel[i / 3][i % 3]);
                raw[i / 3][i % 3] = Quad32{{v.x, v.y, v.z, v.w}};
            }
        };
        auto across = [&](Quad32 (&to)[MERGE ? T : 1][2]) {
            #pragma unroll
            for (int i = 0; i < T * 8; ++i) {
                const int t = i / 8, h = i / 4 % 2, n = i % 4;                 // h: the pixel's parity
                const __half2 a = h2(raw[t][h].v[n]), b = h2(raw[t][h + 1].v[n]);
                to[t][h].v[n] = bits(__hfma2(__float2half2_rn(h ? 0.25f : 0.75f), __hsub2(b, a), a));
            }
        };
        if constexpr (MERGE) {
            #pragma unroll
            for (int i = 0; i < T * 3; ++i) low_texel[i / 3][i % 3] = min(max(x0 / 2 + 8 * (i / 3) + i % 3 - 1, 0), sw - 1) * 4 + j;
            fetch_low(); across(up[0]);                             // row y0 - 2 is even: low rows y0 / 2 - 2 and the next
            fetch_low(); across(up[1]);
        }
        Quad32 ahead[2][T][2];
        unsigned a[2][T][4][2] = {}, upper_a[T][4][2] = {}, middle_a[T][4][2] = {};   // a, b: each block's state of this row and of the last
        unsigned b[2][T][4][2] = {}, upper_b[T][4][2] = {}, middle_b[T][4][2] = {};
        unsigned above[POOL ? T : 1][4] = {};
        unsigned held[NARROW ? 2 : 1][T][2][2] = {};                // NARROW: the result's partial sums of this row and of the last
        Byte* target = reinterpret_cast<Byte*>(dst) + (y0 - 4) * out_pitch + (static_cast<ptrdiff_t>(x0) * 4 + j) * (OUT / 4);
        Byte* target_low = reinterpret_cast<Byte*>(pooled) + (y0 / 2 - 2) * (pitch / 2) + static_cast<ptrdiff_t>(x0 / 2) * 64 + j * (FRAGMENT ? 16 : 4);
        // One row. ODD: the parity of the step, of the value row y of block A and of the output row y - 2.
        auto advance = [&](int y, bool writes, auto odd) {
            constexpr int ODD = decltype(odd)::value;
            unsigned (&x)[T][4][2] = a[ODD], (&mid)[T][4][2] = b[ODD], v[T][4][2], out[T][4][2];
            Quad32 fresh[MERGE ? T : 1][2];                         // y odd: the pair of low rows moves on by one
            if constexpr (MERGE && ODD) across(fresh);
            const bool row_in = static_cast<unsigned>(y) < static_cast<unsigned>(height);
            const Quad32 gain = skip[MERGE ? j : 0];
            unsigned wide[NARROW ? T : 1][4][2];                    // the skip in 32 channels
            if constexpr (NARROW) {
                unsigned code[T][4];
                #pragma unroll
                for (int i = 0; i < T * 2; ++i) {
                    const Quad32& s = ahead[ODD][i / 2][i % 2];
                    code[i / 2][i % 2] = e4quad(s.v[0], s.v[1]);
                    code[i / 2][2 + i % 2] = e4quad(duo_rest(s.v[0]), duo_rest(s.v[1]));
                }
                #pragma unroll
                for (int i = 0; i < T * 8; ++i) wide[i / 8][i / 2 % 4][i % 2] = 0;
                duo_mma<T>(wide, code, reinterpret_cast<const Quad32(*)[32]>(&reinterpret_cast<const DuoShared<NARROW>*>(lane_table)->skip[0][0]), 0);
            }
            #pragma unroll
            for (int i = 0; i < T * 8; ++i) {
                const int t = i / 8, q = i / 2 % 4, h = i % 2;
                unsigned w = NARROW ? wide[NARROW ? t : 0][q][h] : ahead[ODD][t][h].v[q];
                if constexpr (MERGE) {
                    const __half2 top = h2(up[ODD][t][h].v[q]), bottom = h2(ODD ? fresh[t][h].v[q] : up[1][t][h].v[q]);
                    const __half2 fy = __float2half2_rn(ODD ? 0.25f : 0.75f);
                    const __half2 merged = __hfma2(h2(w), h2(gain.v[q]), __hfma2(fy, __hsub2(bottom, top), top));
                    w = in[t] && row_in ? bits(merged) : 0u;
                }
                x[t][q][h] = w;
            }
            if constexpr (MERGE && ODD) {
                #pragma unroll
                for (int i = 0; i < T * 2; ++i) { up[0][i / 2][i % 2] = up[1][i / 2][i % 2]; up[1][i / 2][i % 2] = fresh[i / 2][i % 2]; }
            }
            fetch(ahead[1 - ODD]);
            if constexpr (MERGE && !ODD) fetch_low();
            unsigned codes[T][4];
            duo_ffn<T>(x, v, codes, lane_table[0], taps_table[0], scale[0]);
            duo_publish<T>(cell, ODD_AT, v);
            __syncthreads();
            duo_conv<T>(mid, v, upper_a, middle_a, a[1 - ODD], cell, ODD_AT, lane_table[0], taps_table[0], scale[0]);
            const bool mid_in = static_cast<unsigned>(y - 1) < static_cast<unsigned>(height);
            #pragma unroll
            for (int i = 0; i < T * 8; ++i) {
                if (!(in[i / 8] && mid_in)) mid[i / 8][i / 2 % 4][i % 2] = 0;
            }
            duo_ffn<T>(mid, v, codes, lane_table[1], taps_table[1], scale[1]);
            if constexpr (NARROW) {
                unsigned (&now)[T][2][2] = held[ODD], rest[T][4][2], fine[T][4];
                #pragma unroll
                for (int i = 0; i < T * 8; ++i) rest[i / 8][i / 2 % 4][i % 2] = duo_rest(mid[i / 8][i / 2 % 4][i % 2]);
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    duo_fragment(fine[t], rest[t]);
                    now[t][0][0] = now[t][0][1] = now[t][1][0] = now[t][1][1] = 0;
                }
                duo_mma16<T>(now, codes, lane_table[1].pairs[19][0]);
                duo_mma16<T>(now, fine, reinterpret_cast<const DuoShared<NARROW>*>(lane_table)->out[0]);
            }
            duo_publish<T>(cell + LINE, ODD_AT, v);
            __syncthreads();
            if constexpr (NARROW) {
                unsigned sum[T][4][2], (&last)[T][2][2] = held[1 - ODD];
                duo_sums<T>(sum, v, upper_b, middle_b, cell + LINE, ODD_AT, taps_table[1]);
                #pragma unroll
                for (int t = 0; t < T; ++t) duo_fragment(codes[t], sum[t]);
                duo_mma16<T>(last, codes, lane_table[1].pairs[18][0]);
                #pragma unroll
                for (int i = 0; i < T * 4; ++i) out[i / 4][i / 2 % 2][i % 2] = scaled(last[i / 4][i / 2 % 2][i % 2], both(narrow.out_inverse));
            } else duo_conv<T>(out, v, upper_b, middle_b, b[1 - ODD], cell + LINE, ODD_AT, lane_table[1], taps_table[1], scale[1]);
            if (writes) {
                #pragma unroll
                for (int t = 0; t < T; ++t) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        if (!put[t]) continue;
                        if constexpr (NARROW) *reinterpret_cast<Pair32*>(target + (16 * t + h) * OUT) = Pair32{{out[t][0][h], out[t][1][h]}};
                        else *reinterpret_cast<Quad32*>(target + (16 * t + h) * OUT) = Quad32{{out[t][0][h], out[t][1][h], out[t][2][h], out[t][3][h]}};
                    }
                }
            }
            target += out_pitch;
            if constexpr (POOL) {
                // The pixels of a pair are this lane's two (the strip starts on an even pixel).
                #pragma unroll
                for (int i = 0; i < T * 4; ++i) {
                    const int t = i / 4, q = i % 4;
                    const __half2 pair = __hadd2(h2(out[t][q][0]), h2(out[t][q][1]));
                    if constexpr (ODD) above[t][q] = bits(__hmul2(__hadd2(h2(above[t][q]), pair), __float2half2_rn(0.25f)));
                    else above[t][q] = bits(pair);
                }
                if constexpr (ODD) {
                    if (writes) {
                        #pragma unroll
                        for (int t = 0; t < T; ++t) {
                            if (!put[t]) continue;
                            Byte* to = target_low + 8 * t * 64;
                            if constexpr (FRAGMENT) *reinterpret_cast<Quad32*>(to) = Quad32{{above[t][0], above[t][1], above[t][2], above[t][3]}};
                            else {
                                #pragma unroll
                                for (int q = 0; q < 4; ++q) reinterpret_cast<unsigned*>(to)[4 * q] = above[t][q];
                            }
                        }
                    }
                    target_low += pitch / 2;
                }
            }
        };
        fetch(ahead[0]);
        #pragma unroll 1
        for (int step = 0; step < band + 4; step += 2) {
            advance(y0 - 2 + step, step >= 4, std::integral_constant<int, 0>{});
            advance(y0 - 1 + step, step >= 4, std::integral_constant<int, 1>{});
        }
    }
#endif
}
