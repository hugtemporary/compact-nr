// V1, SM89+: encoder.0.0 and encoder.0.1 of the narrow network (narrow16.cuh, 16-channel state) in one kernel, with the pooling: bit for bit
// narrow16_e4 MODE 0 and then MODE 2, without the state between them in memory (16.7 MB written and read at 1920x1080).
//   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16, FP16 accumulation.
// Geometry as duo32.cuh: each step runs block A's feed-forward and value on row y, A's convolution for row y - 1, B's feed-forward and value on
// that row, B's convolution for row y - 2. Strips of 16 * WARPS pixels overlap by two pixels on each side, bands by two rows. The
// convolution is done by partial sums (duo_sums): a value row is read once, and each block needs one row in shared memory. The products
// are added in narrow16_e4's order. A lane's two accumulator rows are the neighbouring pixels 2g and 2g + 1, so a pair of the pooling is in one lane.
// The 28 MMAs' weights are in registers, as in narrow16_e4: 164 of them, twelve warps on an SM. In shared memory (126 registers, sixteen
// warps) the kernel is 5 to 13 % slower; two warps a CTA or bands on a plain grid are slower as well (round 5, track narrow).
// Rows [start, start + rows) of the result are computed, both even; the launch reads two source rows above and below. The rows of all
// strips are one list cut into `jobs` parts dealt in rounds of `round`, as in duo32_e4, whose argument list this is (flow.cuh treats them alike).
template<int WARPS, int HT, int SKEW = 20>
__global__ void __launch_bounds__(32 * WARPS) enc16_e4(cudaTextureObject_t src, Half* dst, Half* pooled, int width, int height, int rows, int jobs, int round, Narrow16 first, Narrow16 second,
                                                       cudaTextureObject_t, const Half*, int start) {
#if NR_HAS_E4
    static_assert(WARPS >= 3, "72 threads read the taps");
    constexpr int PX = 16 * WARPS, LEFT = 2, INNER = PX - 2 * LEFT, KS = HT / 4 + 1, CELL = 32;
    constexpr int ODD_AT = (PX / 2 + 2) * CELL, LINE = 2 * ODD_AT;
    static_assert(HT % 4 == 2, "the hidden units leave half a k step for the state");
    __shared__ alignas(16) Byte line[2][LINE];             // a block's value row: the even pixels side by side, then the odd ones
    __shared__ Pair32 taps[2][9][4];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int local = 16 * warp + 2 * g;
    // The table's MMAs two by two: HT / 2 pairs of the expand, KS of the contract, the value's and the project's.
    constexpr int PAIRS = HT / 2 + KS + 2;
    struct Side {
        Quad32 held[PAIRS];
        __half2 fg[2], ag[2], silu_high, silu_c1, silu_c0, contract, project;
    } side[2];
    auto load = [&](Side& s, const Narrow16& w) {
        const Pair32* mine = reinterpret_cast<const Pair32*>(w.table) + lane;
        #pragma unroll
        for (int p = 0; p < PAIRS; ++p) {
            const Pair32 one = mine[64 * p], two = mine[64 * p + 32];
            s.held[p] = Quad32{{one.v[0], one.v[1], two.v[0], two.v[1]}};
        }
        #pragma unroll
        for (int q = 0; q < 2; ++q) { s.fg[q] = h2(word(w.gain + 8 * q + 2 * j)); s.ag[q] = h2(word(w.gain2 + 8 * q + 2 * j)); }
        s.silu_high = both(w.silu[0]); s.silu_c1 = both(w.silu[1]); s.silu_c0 = both(w.silu[2]);
        s.contract = both(w.contract_inverse); s.project = both(w.project_inverse);
    };
    load(side[0], first);
    load(side[1], second);
    if (threadIdx.x < 72) {
        const Narrow16& w = threadIdx.x < 36 ? first : second;
        const int n = threadIdx.x % 36;
        const Half* t = w.taps + (n / 4) * 16 + 2 * (n % 4);
        taps[threadIdx.x / 36][n / 4][n % 4] = Pair32{{bits(__hmul2(h2(word(t)), both(w.value_inverse))), bits(__hmul2(h2(word(t + 8)), both(w.value_inverse)))}};
    }
    Byte* const cell = line[0] + ((local / 2 + 1) * 4 + j) * (CELL / 4);
    const Pair32* const taps_mine = &taps[0][0][j];
    const __half2 sixteen = __float2half2_rn(16.f), zero = __float2half2_rn(0.f);
    // State [channel tile][pixel 2g, 2g + 1] -> two E4M3 terms, one k step (narrow16_e4).
    auto two_terms = [&](unsigned (&a)[4], const unsigned (&x)[2][2]) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const unsigned lo = e4pair(x[0][h]), hi = e4pair(x[1][h]);
            a[h] = lo | hi << 16;
            a[2 + h] = e4pair(bits(__hmul2(__hsub2(h2(x[0][h]), h2(f16pair(lo))), sixteen))) |
                       e4pair(bits(__hmul2(__hsub2(h2(x[1][h]), h2(f16pair(hi))), sixteen))) << 16;
        }
    };
    // Feed-forward with its residual (x), the value projection (v), the first terms of the new state (code).
    auto feed = [&](int block, unsigned (&x)[2][2], unsigned (&v)[2][2], unsigned (&code)[2]) {
        const Side& s = side[block];
        unsigned a[4], H[KS][4], d[2][2];
        two_terms(a, x);
        #pragma unroll
        for (int t = 0; t < HT; ++t) {
            unsigned e[2] = {0u, 0u};
            const Quad32& w = s.held[t / 2];
            mma32(e[0], e[1], a[0], a[1], a[2], a[3], w.v[t % 2 * 2], w.v[t % 2 * 2 + 1]);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const __half2 p = h2(e[h]), size = __habs2(p), u = __hmin2(size, s.silu_high);
                const unsigned c = e4pair(bits(__hfma2(size, __hmul2(u, __hfma2(s.silu_c1, u, s.silu_c0)), p)));
                unsigned& slot = H[t / 4][(t % 4) / 2 * 2 + h];
                slot = t % 2 ? slot | c << 16 : c;
            }
        }
        H[KS - 1][2] = a[0];
        H[KS - 1][3] = a[1];
        d[0][0] = d[0][1] = d[1][0] = d[1][1] = 0;
        #pragma unroll
        for (int k = 0; k < KS; ++k) {
            const Quad32& w = s.held[HT / 2 + k];
            #pragma unroll
            for (int q = 0; q < 2; ++q) mma32(d[q][0], d[q][1], H[k][0], H[k][1], H[k][2], H[k][3], w.v[2 * q], w.v[2 * q + 1]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) x[i / 2][i % 2] = bits(__hfma2(h2(x[i / 2][i % 2]), s.fg[i / 2], __hmul2(h2(d[i / 2][i % 2]), s.contract)));
        two_terms(a, x);
        v[0][0] = v[0][1] = v[1][0] = v[1][1] = 0;
        const Quad32& w = s.held[PAIRS - 2];
        #pragma unroll
        for (int q = 0; q < 2; ++q) mma32(v[q][0], v[q][1], a[0], a[1], a[2], a[3], w.v[2 * q], w.v[2 * q + 1]);
        code[0] = a[0];
        code[1] = a[1];
    };
    auto publish = [&](Byte* at, const unsigned (&v)[2][2]) {
        *reinterpret_cast<Pair32*>(at) = Pair32{{v[0][0], v[1][0]}};
        *reinterpret_cast<Pair32*>(at + ODD_AT) = Pair32{{v[0][1], v[1][1]}};
    };
    // One more value row in the partial sums; the row that is complete, projected, with its residual.
    auto blend = [&](int block, unsigned (&out)[2][2], const unsigned (&v)[2][2], unsigned (&upper)[2][2], unsigned (&middle)[2][2],
                     const unsigned (&keep)[2][2], const unsigned (&code)[2]) {
        const Side& s = side[block];
        const Byte* at = cell + block * LINE;
        const Pair32 left = *reinterpret_cast<const Pair32*>(at + ODD_AT - CELL), right = *reinterpret_cast<const Pair32*>(at + CELL);
        const Pair32* tap = taps_mine + 36 * block;
        unsigned sum[2][2];
        #pragma unroll
        for (int dx = 0; dx < 3; ++dx) {
            const Pair32 below = tap[4 * (6 + dx)], here = tap[4 * (3 + dx)], above = tap[4 * dx];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q = i / 2, h = i % 2, from = h + dx - 1;
                const __half2 value = h2(from < 0 ? left.v[q] : from > 1 ? right.v[q] : v[q][from & 1]);
                sum[q][h] = bits(__hfma2(h2(below.v[q]), value, h2(dx == 0 ? upper[q][h] : sum[q][h])));
                upper[q][h] = bits(__hfma2(h2(here.v[q]), value, h2(dx == 0 ? middle[q][h] : upper[q][h])));
                middle[q][h] = bits(__hfma2(h2(above.v[q]), value, dx == 0 ? zero : h2(middle[q][h])));
            }
        }
        const Quad32& w = s.held[PAIRS - 1];
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            unsigned d[2] = {0u, 0u};
            mma32(d[0], d[1], e4pair(sum[0][0]) | e4pair(sum[1][0]) << 16, e4pair(sum[0][1]) | e4pair(sum[1][1]) << 16, code[0], code[1], w.v[2 * q], w.v[2 * q + 1]);
            #pragma unroll
            for (int h = 0; h < 2; ++h) out[q][h] = bits(__hfma2(h2(keep[q][h]), s.ag[q], __hmul2(h2(d[h]), s.project)));
        }
    };
    const int strips = (width + INNER - 1) / INNER;
    const long long all = static_cast<long long>(strips) * (rows / 2);
    auto share = [&](int i) {                              // duo32_e4: the first CTAs of an SM get the larger parts
        const int n = jobs / round, k = min(i / round, n - 1), inside = i - k * round;
        const long long before = static_cast<long long>(round) * k * (256 + SKEW * (n - k)) + static_cast<long long>(inside) * (256 + SKEW * (n - 1 - 2 * k));
        return static_cast<int>(all * before / (static_cast<long long>(round) * n * 256)) * 2;
    };
    int part = share(blockIdx.x);
    const int end = share(blockIdx.x + 1);
    __syncthreads();
    #pragma unroll 1
    while (part < end) {
        const int strip = part / rows, inside = part - strip * rows, y0 = start + inside, band = min(rows - inside, end - part);
        part += band;
        const int x0 = strip * INNER - LEFT + local;
        const bool in = x0 >= 0 && x0 < width, put = local >= LEFT && local < LEFT + INNER && x0 < width;
        int next = y0 - 2, texel = ((y0 - 2) * width + x0) * 4 + j;
        auto fetch = [&](unsigned (&to)[2][2]) {               // zero outside the field
            const bool row_in = static_cast<unsigned>(next++) < static_cast<unsigned>(height);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                to[0][h] = to[1][h] = 0;
                if (in && row_in) {
                    const uint2 v = tex1Dfetch<uint2>(src, texel + 4 * h);
                    to[0][h] = v.x;
                    to[1][h] = v.y;
                }
            }
            texel += width * 4;
        };
        unsigned ahead[2][2][2];
        unsigned a[2][2][2] = {}, upper_a[2][2] = {}, middle_a[2][2] = {}, code_a[2][2] = {};
        unsigned b[2][2][2] = {}, upper_b[2][2] = {}, middle_b[2][2] = {}, code_b[2][2] = {};
        unsigned above[2] = {};
        Byte* target = reinterpret_cast<Byte*>(dst) + ((static_cast<ptrdiff_t>(y0) - 4) * width + x0) * 32 + 8 * j;
        Byte* target_low = reinterpret_cast<Byte*>(pooled) + ((static_cast<ptrdiff_t>(y0) / 2 - 2) * (width / 2) + x0 / 2) * 32 + 8 * j;
        auto advance = [&](int y, bool last, bool warm, auto odd) {
            constexpr int ODD = decltype(odd)::value;
            unsigned (&x)[2][2] = a[ODD], (&mid)[2][2] = b[ODD], v[2][2], out[2][2];
            #pragma unroll
            for (int i = 0; i < 4; ++i) x[i / 2][i % 2] = ahead[ODD][i / 2][i % 2];
            if (!last) fetch(ahead[1 - ODD]);
            feed(0, x, v, code_a[ODD]);
            publish(cell, v);
            __syncthreads();
            blend(0, mid, v, upper_a, middle_a, a[1 - ODD], code_a[1 - ODD]);
            const bool mid_in = in && static_cast<unsigned>(y - 1) < static_cast<unsigned>(height);
            #pragma unroll
            for (int i = 0; i < 4; ++i) if (!mid_in) mid[i / 2][i % 2] = 0;
            feed(1, mid, v, code_b[ODD]);
            publish(cell + LINE, v);
            __syncthreads();
            blend(1, out, v, upper_b, middle_b, b[1 - ODD], code_b[1 - ODD]);
            const bool writes = !warm && put && y - 2 < height;
            if (writes) {
                *reinterpret_cast<Pair32*>(target) = Pair32{{out[0][0], out[1][0]}};
                *reinterpret_cast<Pair32*>(target + 32) = Pair32{{out[0][1], out[1][1]}};
            }
            target += static_cast<ptrdiff_t>(width) * 32;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                const __half2 pair = __hadd2(h2(out[q][0]), h2(out[q][1]));
                above[q] = ODD ? bits(__hmul2(__hadd2(h2(above[q]), pair), __float2half2_rn(0.25f))) : bits(pair);
            }
            if constexpr (ODD != 0) {
                if (writes) *reinterpret_cast<Pair32*>(target_low) = Pair32{{above[0], above[1]}};
                target_low += static_cast<ptrdiff_t>(width / 2) * 32;
            }
        };
        fetch(ahead[0]);
        #pragma unroll 1
        for (int step = 0; step < band + 4; step += 2) {
            advance(y0 - 2 + step, false, step < 4, std::integral_constant<int, 0>{});
            advance(y0 - 1 + step, step + 2 >= band + 4, step < 4, std::integral_constant<int, 1>{});
        }
    }
#endif
}
