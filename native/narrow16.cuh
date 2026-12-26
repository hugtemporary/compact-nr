// V1, SM89+: the early blocks of the network (`first`, encoder.0.0, encoder.0.1) in a state of 16 channels instead of 32.
//   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16, FP16 accumulation, as onepass32.cuh, from which it is derived.
//
// The states of these blocks have an effective rank of 12 to 16 (docs/reports/round4/prune.md): in a basis of their own, 16 channels
// carry them. The weights come from a calibration file (NR_NARROW); a block is
//     h  = silu(E z)               4 * HQ hidden units... (HT tiles of 8), z as two E4M3 terms: they fill the 32 k of the MMA
//     z1 = D z + C [h | q(z)]      the last k step holds the hidden units that are left over and one E4M3 term of the state
//     v  = V z1                    16 value channels, FP16 in the ring as in onepass32.cuh
//     z2 = D2 z1 + P [conv(v) | q(z1)]
// 14 MMAs per 16 pixels with 48 hidden units (HT = 6), against 40 (44 for `first`, whose lift is folded into E and C here: its
// operand is the feature field itself, and there is no residual).
// Same march as onepass32_e4: strips of 16 * WARPS pixels, `band` rows, a ring of three value rows in shared memory.
//
// State in memory: FP16 [rows][16], chunk j (8 bytes) of a pixel holding channels 2j, 2j + 1, 8 + 2j, 9 + 2j: what lane
// (g, j) of a warp holds of pixel g in its two accumulator tiles. E4M3 states: the same order, 4 bytes a chunk.
struct Narrow16 {
    const unsigned* table;       // B registers: expand [HT], contract [2 per k step], value [2], project [2], as {b0, b1} per lane
    Half expand_inverse, contract_inverse, value_inverse, project_inverse;
    Half silu[3];                // 4 / s, -s^2 / 16, s / 2 (Block32::silu)
    const Half *gain, *gain2;    // D, D2 [16]
    const Half* taps;            // FP16 [9][16]
    Half merge_inverse;          // MODE 4: scale of the merge's matrix, two MMAs behind the project's in the table
};

// MODE 0: a block, FP16 state to FP16 state. MODE 2: the same, and the 2x2 average of the output to `pooled`. MODE 3: `first`: `src` is
// the feature field (E4M3 [rows][16], features16.cuh), `dst` E4M3 bytes, and `pooled` is written. MODE 4: the decoder's first block:
// its input is up + N [q1(skip) | q2(skip)], `src` the skip (FP16 [rows][16]) and `up` the 2x bilinear upsampling
// (align_corners=False) of `low`, FP16 [rows / 4][32] of which the first 16 are a pixel's four chunks.
// MODE 5: `last`: E's operand is [q(up) | src], `src` the full-resolution skip (E4M3 [rows][16]) and `up` the upsampling of `low`,
// FP16 [rows / 4][16], times nothing: both gains are in the weights. The contract's last k step is that operand again (HT a multiple
// of 4). Instead of a state the kernel writes the head's four channels (FP16 [rows][4]) to `dst`:
// head = Hc conv(v) + Hs z1, z1 as two terms, the weights' rounding error in columns 4 to 7 (onepass32.cuh, HEAD).
template<int WARPS, int HT, int MODE>
__global__ void narrow16_e4(const Byte* src, Byte* dst, Half* pooled, const Half* low, int width, int height, int band, Narrow16 w, int start) {   // start: first row of the launch
#if NR_HAS_E4
    constexpr bool POOL = MODE == 2 || MODE == 3, FIRST = MODE == 3, MERGE = MODE >= 4, LAST = MODE == 5;
    constexpr int LOW = LAST ? 16 : 32;                   // halves of a low-resolution pixel in memory
    constexpr int PX = 16 * WARPS, LEFT = POOL ? 2 : 1, INNER = POOL ? PX - 4 : PX - 2, CELL = 32, STRIDE = (PX + 2) * CELL;
    constexpr int KS = HT / 4 + 1;                        // k steps of the contract: HT hidden tiles and half a step of state
    static_assert(HT % 4 == (LAST ? 0 : 2), "the hidden units leave half a k step for the state (LAST: a whole one)");
    __shared__ Pair32 lows[MERGE ? WARPS : 1][MERGE ? 2 : 1][MERGE ? 36 : 1];
    __shared__ alignas(16) Byte ring[3][STRIDE];
    __shared__ Pair32 taps[9][4];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int local = 16 * warp + g, xs = static_cast<int>(blockIdx.x) * INNER - LEFT, y0 = start + static_cast<int>(blockIdx.y) * band;
    const bool in0 = xs + local >= 0 && xs + local < width, in1 = xs + local + 8 >= 0 && xs + local + 8 < width;
    unsigned BE[HT][2], BC[KS][2][2], BV[2][2], BP[2][2], BN[2][2];
    {
        const Pair32* mine = reinterpret_cast<const Pair32*>(w.table) + lane;
        auto take = [&](unsigned (&b)[2]) { const Pair32 v = *mine; b[0] = v.v[0]; b[1] = v.v[1]; mine += 32; };
        #pragma unroll
        for (int t = 0; t < HT; ++t) take(BE[t]);
        #pragma unroll
        for (int s = 0; s < KS; ++s) { take(BC[s][0]); take(BC[s][1]); }
        take(BV[0]); take(BV[1]); take(BP[0]); take(BP[1]);
        if constexpr (MODE == 4) { take(BN[0]); take(BN[1]); }
    }
    if (threadIdx.x < 36) {
        const Half* t = w.taps + (threadIdx.x / 4) * 16 + 2 * (threadIdx.x % 4);
        taps[threadIdx.x / 4][threadIdx.x % 4] = Pair32{{bits(__hmul2(h2(word(t)), both(w.value_inverse))), bits(__hmul2(h2(word(t + 8)), both(w.value_inverse)))}};
    }
    __half2 fg[2], ag[2];
    #pragma unroll
    for (int q = 0; q < 2; ++q) {
        fg[q] = FIRST ? both(__float2half_rn(0.f)) : h2(word(w.gain + 8 * q + 2 * j));
        ag[q] = LAST ? both(__float2half_rn(0.f)) : h2(word(w.gain2 + 8 * q + 2 * j));
    }
    const __half2 silu_high = both(w.silu[0]), silu_c1 = both(w.silu[1]), silu_c0 = both(w.silu[2]);
    const __half2 contract_inverse = both(w.contract_inverse), project_inverse = both(w.project_inverse), sixteen = __float2half2_rn(16.f);
    const Pair32* const taps_mine = &taps[0][j];
    Byte* const cell = ring[0] + ((local + 1) * 4 + j) * (CELL / 4);
    // The source row of step s + 1 is read at the top of step s (onepass32.cuh).
    Pair32 ahead[2];
    auto fetch = [&](int y) {
        const Byte* origin = src + (static_cast<ptrdiff_t>(y) * width + xs + 16 * warp) * (FIRST || LAST ? 16 : 32);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = xs + local + 8 * i;
            ahead[i] = Pair32{};
            if (y >= 0 && y < height && p >= 0 && p < width) {
                if constexpr (FIRST || LAST) ahead[i].v[0] = reinterpret_cast<const unsigned*>(origin)[lane + 32 * i];
                else ahead[i] = reinterpret_cast<const Pair32*>(origin)[lane + 32 * i];
            }
        }
    };
    // Two E4M3 terms of a state as the A fragment of one k step: k 0 to 15 the first term, k 16 to 31 the second (times 16).
    auto two_terms = [&](unsigned (&a)[4], const unsigned (&x)[2][2]) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const unsigned lo = e4pair(x[0][h]), hi = e4pair(x[1][h]);
            a[h] = lo | hi << 16;
            a[2 + h] = e4pair(bits(__hmul2(__hsub2(h2(x[0][h]), h2(f16pair(lo))), sixteen))) |
                       e4pair(bits(__hmul2(__hsub2(h2(x[1][h]), h2(f16pair(hi))), sixteen))) << 16;
        }
    };
    // The low rows of the merge, read two steps before their use, the two current ones in shared memory (onepass32.cuh). The
    // horizontal interpolation of a pair of low rows serves two rows: it waits in registers.
    const int sw = width / 2, sh = height / 2, first_low = (xs + 16 * warp - 1) >> 1;
    Pair32 low_ahead{};
    unsigned low_ahead9 = 0;
    int low_have = 0, merged_row = -1 << 30;
    __half2 low_top[2][2], low_step[2][2];
    auto fetch_low = [&](int n) {
        const Half* line = low + static_cast<ptrdiff_t>(min(max(n, 0), sh - 1)) * sw * LOW;
        low_ahead = reinterpret_cast<const Pair32*>(line + min(max(first_low + lane / 4, 0), sw - 1) * LOW)[lane % 4];
        if (lane < 8) low_ahead9 = word(line + min(max(first_low + 8, 0), sw - 1) * LOW + 2 * lane);
    };
    auto keep_low = [&](int n) {
        lows[warp][n & 1][lane] = low_ahead;
        if (lane < 8) reinterpret_cast<unsigned*>(lows[warp][n & 1] + 32)[lane] = low_ahead9;
    };
    if constexpr (MERGE) {
        low_have = ((y0 - 2) >> 1) + 1;
        fetch_low(low_have - 1);
        keep_low(low_have - 1);
        fetch_low(low_have);
        keep_low(low_have);
        fetch_low(low_have + 1);
    }
    fetch(y0 - 1);
    unsigned keep[2][2] = {}, kept_code[4] = {}, above[POOL ? 2 : 1][2] = {};
    __syncthreads();
    for (int step = 0; step < band + 2; ++step) {
        const int y = y0 - 1 + step, rc = y - 1;
        unsigned x[2][2], a[4], H[KS][4], d[2][2];
        const Pair32 row[2] = {ahead[0], ahead[1]};
        if (step <= band) fetch(y + 1);
        __half2 up[2][2];                                              // MERGE: [chunk's word][pixel g, g + 8]
        if constexpr (MERGE) {
            const int low_row = (y - 1) >> 1;
            if (low_row + 1 > low_have) {
                keep_low(++low_have);
                fetch_low(low_have + 1);
            }
            if (low_row != merged_row) {
                merged_row = low_row;
                __syncwarp();
                const Pair32 *upper = lows[warp][low_row & 1], *lower = lows[warp][(low_row + 1) & 1];
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const int pixel = g + 8 * i, at = (pixel >> 1) * 4 + j;
                    const __half2 fx = __float2half2_rn(pixel & 1 ? 0.75f : 0.25f);
                    const Pair32 a = upper[at], b = upper[at + 4], e = lower[at], f = lower[at + 4];
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        low_top[q][i] = __hfma2(fx, __hsub2(h2(b.v[q]), h2(a.v[q])), h2(a.v[q]));
                        low_step[q][i] = __hsub2(__hfma2(fx, __hsub2(h2(f.v[q]), h2(e.v[q])), h2(e.v[q])), low_top[q][i]);
                    }
                }
                __syncwarp();
            }
            const __half2 fy = __float2half2_rn(y & 1 ? 0.25f : 0.75f), none = __float2half2_rn(0.f);
            const bool rows_in = y >= 0 && y < height;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                up[q][0] = rows_in && in0 ? __hfma2(fy, low_step[q][0], low_top[q][0]) : none;
                up[q][1] = rows_in && in1 ? __hfma2(fy, low_step[q][1], low_top[q][1]) : none;
            }
        }
        if constexpr (LAST) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                x[0][h] = bits(up[0][h]);
                x[1][h] = bits(up[1][h]);
                a[h] = e4pair(x[0][h]) | e4pair(x[1][h]) << 16;
                a[2 + h] = row[h].v[0];
            }
        } else if constexpr (FIRST) {
            // The 16 feature codes fill both halves of K, against the two terms of the weights.
            a[0] = a[2] = row[0].v[0];
            a[1] = a[3] = row[1].v[0];
        } else {
            #pragma unroll
            for (int q = 0; q < 2; ++q) { x[q][0] = row[0].v[q]; x[q][1] = row[1].v[q]; }
            two_terms(a, x);
            if constexpr (MODE == 4) {
                const __half2 scale = both(w.merge_inverse);
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    unsigned n[2] = {0u, 0u};
                    mma32(n[0], n[1], a[0], a[1], a[2], a[3], BN[q][0], BN[q][1]);
                    x[q][0] = bits(__hfma2(h2(n[0]), scale, up[q][0]));
                    x[q][1] = bits(__hfma2(h2(n[1]), scale, up[q][1]));
                }
                two_terms(a, x);
            }
        }
        #pragma unroll
        for (int t = 0; t < HT; ++t) {
            unsigned e[2] = {0u, 0u};
            mma32(e[0], e[1], a[0], a[1], a[2], a[3], BE[t][0], BE[t][1]);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const __half2 v = h2(e[h]), size = __habs2(v), u = __hmin2(size, silu_high);
                const unsigned code = e4pair(bits(__hfma2(size, __hmul2(u, __hfma2(silu_c1, u, silu_c0)), v)));
                unsigned& slot = H[t / 4][(t % 4) / 2 * 2 + h];
                slot = t % 2 ? slot | code << 16 : code;
            }
        }
        if constexpr (LAST) {
            #pragma unroll
            for (int i = 0; i < 4; ++i) H[KS - 1][i] = a[i];
        } else {
            H[KS - 1][2] = a[0];
            H[KS - 1][3] = a[1];
        }
        d[0][0] = d[0][1] = d[1][0] = d[1][1] = 0;
        #pragma unroll
        for (int s = 0; s < KS; ++s) {
            #pragma unroll
            for (int q = 0; q < 2; ++q) mma32(d[q][0], d[q][1], H[s][0], H[s][1], H[s][2], H[s][3], BC[s][q][0], BC[s][q][1]);
        }
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                x[q][h] = FIRST ? scaled(d[q][h], contract_inverse) : bits(__hfma2(h2(x[q][h]), fg[q], __hmul2(h2(d[q][h]), contract_inverse)));
                d[q][h] = 0;
            }
        }
        two_terms(a, x);
        #pragma unroll
        for (int q = 0; q < 2; ++q) mma32(d[q][0], d[q][1], a[0], a[1], a[2], a[3], BV[q][0], BV[q][1]);
        const int slot = (y + 3) % 3, slot_above = slot == 2 ? 0 : slot + 1, slot_below = slot == 0 ? 2 : slot - 1;
        *reinterpret_cast<Pair32*>(cell + slot * STRIDE) = Pair32{{d[0][0], d[1][0]}};
        *reinterpret_cast<Pair32*>(cell + slot * STRIDE + 8 * CELL) = Pair32{{d[0][1], d[1][1]}};
        __syncthreads();
        if (step >= 2 && rc < height) {
            __half2 sum[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) sum[h][0] = sum[h][1] = __float2half2_rn(0.f);
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                const Byte* line = cell + (dy == 1 ? slot : dy == 0 ? slot_below : slot_above) * STRIDE;
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    const Pair32 tap = taps_mine[((dy + 1) * 3 + dx + 1) * 4];
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const Pair32 v = *reinterpret_cast<const Pair32*>(line + (8 * h + dx) * CELL);
                        sum[h][0] = __hfma2(h2(tap.v[0]), h2(v.v[0]), sum[h][0]);
                        sum[h][1] = __hfma2(h2(tap.v[1]), h2(v.v[1]), sum[h][1]);
                    }
                }
            }
            unsigned o[2][2];
            if constexpr (LAST) {
                // Columns 0 to 3: the head's channels; 4 to 7: the rounding error of their weights (lanes j = 2, 3).
                o[0][0] = o[0][1] = 0;
                mma32(o[0][0], o[0][1], e4pair(bits(sum[0][0])) | e4pair(bits(sum[0][1])) << 16, e4pair(bits(sum[1][0])) | e4pair(bits(sum[1][1])) << 16,
                      kept_code[0], kept_code[1], BP[0][0], BP[0][1]);
                mma32(o[0][0], o[0][1], kept_code[2], kept_code[3], 0u, 0u, BP[1][0], BP[1][1]);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    o[0][h] = scaled(bits(__hadd2(h2(o[0][h]), h2(__shfl_down_sync(0xffffffffu, o[0][h], 2)))), project_inverse);
                    const int s = local + 8 * h;
                    if (j < 2 && s >= LEFT && s < LEFT + INNER && xs + s < width) {
                        put_word(reinterpret_cast<Half*>(dst) + (static_cast<ptrdiff_t>(rc) * width + xs + s) * 4 + 2 * j, o[0][h]);
                    }
                }
            }
            else {
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                o[q][0] = o[q][1] = 0;
                mma32(o[q][0], o[q][1], e4pair(bits(sum[0][0])) | e4pair(bits(sum[0][1])) << 16, e4pair(bits(sum[1][0])) | e4pair(bits(sum[1][1])) << 16,
                      kept_code[0], kept_code[1], BP[q][0], BP[q][1]);
                #pragma unroll
                for (int h = 0; h < 2; ++h) o[q][h] = bits(__hfma2(h2(keep[q][h]), ag[q], __hmul2(h2(o[q][h]), project_inverse)));
            }
            Byte* target = dst + (static_cast<ptrdiff_t>(rc) * width + xs + 16 * warp) * (FIRST ? 16 : 32);
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int s = local + 8 * h;
                if (s >= LEFT && s < LEFT + INNER && xs + s < width) {
                    if constexpr (FIRST) reinterpret_cast<unsigned*>(target)[lane + 32 * h] = e4pair(o[0][h]) | e4pair(o[1][h]) << 16;
                    else reinterpret_cast<Pair32*>(target)[lane + 32 * h] = Pair32{{o[0][h], o[1][h]}};
                }
            }
            }
            if constexpr (POOL) {
                unsigned mean[2][2];
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const unsigned v = (h ? in1 : in0) ? o[q][h] : 0u;
                        const unsigned pair = bits(__hadd2(h2(v), h2(__shfl_xor_sync(0xffffffffu, v, 4))));
                        if (rc & 1) mean[q][h] = bits(__hmul2(__hadd2(h2(above[q][h]), h2(pair)), __float2half2_rn(0.25f)));
                        else above[q][h] = pair;
                    }
                }
                if (rc & 1) {
                    Pair32* low = reinterpret_cast<Pair32*>(pooled + (static_cast<ptrdiff_t>(rc / 2) * (width / 2) + (xs + 16 * warp) / 2) * 16);
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int s = local + 8 * h;
                        if (!(g & 1) && s >= LEFT && s < LEFT + INNER && xs + s < width) low[(g / 2 + 4 * h) * 4 + j] = Pair32{{mean[0][h], mean[1][h]}};
                    }
                }
            }
        }
        #pragma unroll
        for (int q = 0; q < 2; ++q) { keep[q][0] = x[q][0]; keep[q][1] = x[q][1]; }
        kept_code[0] = a[0];
        kept_code[1] = a[1];
        if constexpr (LAST) { kept_code[2] = a[2]; kept_code[3] = a[3]; }
    }
#endif
}
