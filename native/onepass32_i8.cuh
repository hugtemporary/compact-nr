// The 32-channel blocks of the FP16 path with their feed-forward on s8 operands (int8.cuh; NR_INT8 bits 32 and 64). onepass32_h of
// onepass32_f16.cuh, whose march, halo, bands, merge, lift, head, compose and state layout (fragment order, FP16) these are: a block on
// either kernel fits its neighbours on the other. Only the frame's own launches exist: encoder.0.0 (MODE 0, EDGE 5 or 1), decoder.0.0 with the
// merge (0, 3), decoder.0.1 (0, 5), `last` with the merge, the head and the compose (1, 9), `first` with the lift and the pooling (3, 11 or 9).
//
// Three states have both ends here and are s8 codes, half the bytes: the skip of `first` that `last` merges, decoder.0.0's output and, with
// both bits, the pooled field of `first`; the last two are the operand of the next block's expand as they stand (EDGE 5; 1 and 9: FP16). A pixel is 32 bytes, 8 per lane j: {tiles 0 and 1, tiles 2 and 3}, the words of
// to_fragment8. Its rows start where FP16 rows would (width * 64 bytes apart), so that flow.cuh's reasoning in rows holds for the buffer.
// Read back: code + 1152 is a half's low bits under 0x64, so one fma with (s, -1152 s) gives code * s; exact, as s has 7 bits (int8_32_host.cuh).
//
// What runs on s8, and why not the rest:
// - expand and contract: 64 of a block's 80 MMAs, 32 on s8. `first`: contract alone, its expand is folded into the lift (16 features, half a k step).
// - value and project stay FP16: they are 8 MMAs each, s8 would save four and cost as much in conversions.
// - encoder.0.1 stays FP16 whole (onepass32_h): in the emulation its feed-forward alone costs 1.1e-4 of MSE, the five others 1e-6 to 6e-6.
// A hidden group of four column tiles is one k step of the contract: expanded, activated, rounded and contracted at once, 128 channels never held.
//
// Weights, 16 bytes a lane an entry: 0..7 expand s8, tiles 2e and 2e + 1, two words each; 8..15 contract s8, entry 8 + 2G + q / 2, the
// same; 16..19 value, 20..23 project as in onepass32_h. K of the s8 entries is permuted as to_fragment8 does it: byte k = 16a + 4j + 2b + i
// is channel 16a + 8b + 2j + i. Shared memory of a CTA: 21.4 to 26.1 KB, registers held to 128 (`last`: 168): four CTAs on an
// SM of 100 KB, three of `last` and decoder.0.0 (its project left in global memory made it four, and no faster).
struct Block32I {
    const unsigned* table;        // 24 entries x 32 lanes x 4 words (nullptr: not used)
    const Half *ffn_gain, *attention_gain, *taps;
    const unsigned *head_table, *lift_table;   // onepass32_h's
    // Quads per j: 0..7 the hidden tiles 2i, 2i + 1: activate32's constants, halves (MODE 3: scale 1, else 16 times the expand's);
    // 8, 9 contract's output tiles 2i, 2i + 1: their scales, floats.
    const float* numbers;
    const Half* inverse;          // 1 / (254 step) of the state in front of the expand, [32]
    const Half* out_inverse;      // decoder.0.0, `first`: of the s8 state they write
    const Half* pool_inverse;     // `first`, EDGE 11: of the pooled state
    const Half* read;             // EDGE 5: gain * step of the s8 state it reads, in place of ffn_gain; `last`: skip gain * step
};
constexpr int numbers32i = 10;

#if NR_HAS_I8
// Starts four sums (or goes on): d = c + a . b.
__device__ __forceinline__ void mma8_from(unsigned (&d)[4], const uint4& a, unsigned b0, unsigned b1, const unsigned (&c)[4]) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%10,%11,%12,%13};"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1), "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3]));
}
#else
__device__ __forceinline__ void mma8_from(unsigned (&)[4], const uint4&, unsigned, unsigned, const unsigned (&)[4]) {}
#endif
// The hidden values of a group (four tiles by two halves of the rows) over their scale -> the s8 operand of the contract. constants: per
// two tiles {-scale / 4, scale c2 / (254 step)} each, as pairs of halves.
__device__ __forceinline__ uint4 activate32(const unsigned* s, const Quad32 (&constants)[2]) {
    __half2 bend[8];
    unsigned code[8];
    const __half2 one = __float2half2_rn(1.f), half = __float2half2_rn(0.5f);
    #pragma unroll
    for (int t = 0; t < 8; ++t) bend[t] = __hfma2_sat(__habs2(h2(s[t])), h2(constants[t / 4].v[t / 2 % 2 * 2]), one);
    #pragma unroll
    for (int t = 0; t < 8; ++t) bend[t] = __hfma2(__hneg2(bend[t]), bend[t], one);
    #pragma unroll
    for (int t = 0; t < 8; ++t) bend[t] = __hfma2(__habs2(h2(s[t])), bend[t], h2(s[t]));
    #pragma unroll
    for (int t = 0; t < 8; ++t) bend[t] = __hfma2_sat(bend[t], h2(constants[t / 4].v[t / 2 % 2 * 2 + 1]), half);
    #pragma unroll
    for (int t = 0; t < 8; ++t) code[t] = bits(__hfma2(bend[t], h2(0x5BF05BF0u), h2(0x65816581u)));   // i8_code2
    return make_uint4(i8_join(code[0], code[2]), i8_join(code[1], code[3]), i8_join(code[4], code[6]), i8_join(code[5], code[7]));
}

// Two codes of an s8 state (bytes 2i, 2i + 1 of a word whose bytes had 0x80 flipped) times s.
__device__ __forceinline__ __half2 state8(unsigned flipped, int i, __half2 s, __half2 offset) {
    return __hfma2(h2(__byte_perm(flipped, 0x64646464u, i ? 0x4342 : 0x4140)), s, offset);
}

template<int WARPS, int MODE, int PLACE, int ABL, int EDGE>   // onepass32_h's; PLACE and ABL: 0
__global__ __launch_bounds__(32 * WARPS, MODE == 1 ? 3 : 4) void onepass32_i(const Half* src, Half* dst, Half* pooled, int width, int height, int band, Block32I w, Merge32 merge, int order, Compose32 io) {
#if NR_HAS_I8
    constexpr bool HEAD = MODE == 1, LIFT = MODE == 3, MERGE = HEAD || EDGE == 3, IN8 = HEAD || EDGE == 5, OUT8 = LIFT || EDGE == 3, POOL8 = EDGE == 11, OPERAND = EDGE == 5;
    constexpr int PX = 16 * WARPS, LEFT = LIFT ? 2 : 1, INNER = LIFT ? PX - 4 : PX - 2, CELL = 64, STRIDE = (PX + 2) * CELL;
    constexpr int FIRST = LIFT ? 8 : 0, LAST = HEAD ? 20 : 24;
    __shared__ Quad32 lows[MERGE ? WARPS : 1][MERGE ? 2 : 1][MERGE ? 36 : 1];
    __shared__ Quad32 gains[MERGE ? 3 : 1][4];                 // skip, up; HEAD: the skip's offset
    __shared__ alignas(16) Byte ring[2][STRIDE];          // value rows y - 1 and y: pixel p, lane j at (p + 1) * 64 + 16j
    __shared__ Quad32 table[(LAST - FIRST) * 32];
    __shared__ Quad32 numbers[numbers32i][4];
    __shared__ Quad32 lift_weights[LIFT ? 10 * 32 : 1];
    __shared__ Quad32 taps[9][4];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int local = 16 * warp + g;
    const int xs = static_cast<int>(blockIdx.x) * INNER - LEFT;
    const int y0 = (order >> 8) + static_cast<int>(blockIdx.y) * band;
    const bool in0 = xs + local >= 0 && xs + local < width, in1 = xs + local + 8 >= 0 && xs + local + 8 < width;
    for (int i = threadIdx.x; i < (LAST - FIRST) * 32; i += blockDim.x) table[i] = reinterpret_cast<const Quad32*>(w.table)[FIRST * 32 + i];
    for (int i = threadIdx.x; i < numbers32i * 4; i += blockDim.x) numbers[0][i] = reinterpret_cast<const Quad32*>(w.numbers)[i];
    const Quad32* const mine = table + lane - FIRST * 32;
    const Quad32* const number = &numbers[0][j];
    Quad32 BH[HEAD ? 2 : 1];
    if constexpr (HEAD) {
        BH[0] = reinterpret_cast<const Quad32*>(w.head_table)[lane];
        BH[1] = reinterpret_cast<const Quad32*>(w.head_table)[32 + lane];
    }
    if constexpr (LIFT) for (int i = threadIdx.x; i < 10 * 32; i += blockDim.x) lift_weights[i] = reinterpret_cast<const Quad32*>(w.lift_table)[i];
    const Quad32* const lift_mine = lift_weights + (LIFT ? lane : 0);
    if (threadIdx.x < 36) {
        Quad32 tap;
        #pragma unroll
        for (int q = 0; q < 4; ++q) tap.v[q] = word(w.taps + (threadIdx.x / 4) * 32 + 8 * q + 2 * (threadIdx.x % 4));
        taps[threadIdx.x / 4][threadIdx.x % 4] = tap;
    }
    for (int i = threadIdx.x; i < 2 * STRIDE / 16; i += blockDim.x) reinterpret_cast<Quad32*>(ring[0])[i] = Quad32{};
    if constexpr (MERGE) {
        for (int i = threadIdx.x; i < 32; i += blockDim.x) {
            const int channel = fragment_channel32(i);
            const Half skip = HEAD ? w.read[channel] : merge.skip_gain[channel];
            reinterpret_cast<Half*>(gains[0])[i] = skip;
            reinterpret_cast<Half*>(gains[2])[i] = __hmul(skip, __float2half_rn(-1152.f));
            reinterpret_cast<Half*>(gains[1])[i] = HEAD ? merge.up_gain[channel] : __float2half_rn(1.f);
        }
    }
    unsigned head_keep[2] = {0u, 0u};
    unsigned fg[4], ag[4], keep[4][2], above[LIFT ? 4 : 1][2] = {};
    __half2 inverse[4], out_inverse[4];                   // OPERAND: inverse is the offset of the read
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        fg[q] = word((OPERAND ? w.read : w.ffn_gain) + 8 * q + 2 * j);
        ag[q] = word(w.attention_gain + 8 * q + 2 * j);
        if constexpr (OPERAND) inverse[q] = __hmul2(h2(fg[q]), __float2half2_rn(-1152.f));
        else if constexpr (!LIFT) inverse[q] = h2(word(w.inverse + 8 * q + 2 * j));
        if constexpr (OUT8) out_inverse[q] = h2(word(w.out_inverse + 8 * q + 2 * j));
        keep[q][0] = keep[q][1] = 0;
    }
    __half2 pool_inverse[POOL8 ? 4 : 1];
    if constexpr (POOL8) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) pool_inverse[q] = h2(word(w.pool_inverse + 8 * q + 2 * j));
    }
    unsigned start[4], start16[4];                                    // the sums' start value in registers of its own: no move in front of an MMA
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        asm volatile("mov.b32 %0, 0x4B400000;" : "=r"(start[i]));     // i8_start
        asm volatile("mov.b32 %0, 0x49400000;" : "=r"(start16[i]));   // 1.5 * 2^19: the sum in sixteenths, a half's range for K = 32
    }
    const Quad32* const taps_mine = &taps[0][j];
    Byte* const cell = ring[0] + ((local + 1) * 4 + j) * (CELL / 4);
    __half2 centre[2][4], top[2][4];                      // partial sums of the convolution, as onepass32_h
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) centre[h][n] = top[h][n] = __float2half2_rn(0.f);
    }
    // The source row of step s + 1 is read at the top of step s. LIFT: the 16-byte pixel of features_h16.
    Quad32 ahead[2];
    unsigned conditioning_pair = 0;
    if constexpr (LIFT) {
        const Half* const lanes = io.slot->lanes;
        if (j) conditioning_pair = static_cast<unsigned>(__half_as_ushort(lanes[2 * j - 2])) | static_cast<unsigned>(__half_as_ushort(lanes[2 * j - 1])) << 16;
    }
    auto fetch = [&](int y) {
        const Half* const origin = src + (static_cast<ptrdiff_t>(y) * width + xs + 16 * warp) * 32;
        const Pair32* const pixel = reinterpret_cast<const Pair32*>(src) + (static_cast<ptrdiff_t>(y) * width + xs + local) * 2 + (j ? 1 : 0);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = xs + local + 8 * i;
            ahead[i] = Quad32{};
            if (y >= 0 && y < height && p >= 0 && p < width) {
                if constexpr (LIFT) {
                    const Pair32 pair = pixel[16 * i];
                    ahead[i].v[0] = pair.v[0];
                    ahead[i].v[1] = pair.v[1];
                } else if constexpr (IN8) {
                    const Pair32 pair = reinterpret_cast<const Pair32*>(src + static_cast<ptrdiff_t>(y) * width * 32)[p * 4 + j];
                    ahead[i].v[0] = pair.v[0];
                    ahead[i].v[1] = pair.v[1];
                } else ahead[i] = reinterpret_cast<const Quad32*>(origin)[lane + 32 * i];
            }
        }
    };
    fetch(y0 - 1);
    const int sw = width / 2, sh = height / 2, first_low = (xs + 16 * warp - 1) >> 1;
    Quad32 low_ahead{};
    unsigned low_ahead9 = 0;
    int low_have = 0, merged_row = -1 << 30;
    Quad32 cached_top[2] = {}, cached_rise[2] = {};       // HEAD: the horizontal interpolation, once for the two rows that share it
    auto fetch_low = [&](int n) {
        const Half* line = merge.low + static_cast<ptrdiff_t>(min(max(n, 0), sh - 1)) * sw * 32;
        const Half* pixel = line + min(max(first_low + lane / 4, 0), sw - 1) * 32;
        const Half* ninth = line + min(max(first_low + 8, 0), sw - 1) * 32;
        if constexpr (!HEAD) {                             // the low field of MODE 0 is in natural channel order
            #pragma unroll
            for (int c = 0; c < 4; ++c) low_ahead.v[c] = word(pixel + 2 * (4 * c + lane % 4));
            if (lane < 16) low_ahead9 = word(ninth + 2 * (4 * (lane % 4) + lane / 4));
        } else {
            low_ahead = reinterpret_cast<const Quad32*>(pixel)[lane % 4];
            if (lane < 16) low_ahead9 = word(ninth + 2 * lane);
        }
    };
    auto keep_low = [&](int n) {
        lows[warp][n & 1][lane] = low_ahead;
        if (lane < 16) reinterpret_cast<unsigned*>(lows[warp][n & 1] + 32)[lane] = low_ahead9;
    };
    if constexpr (MERGE) {
        low_have = ((y0 - 2) >> 1) + 1;
        fetch_low(low_have - 1);
        keep_low(low_have - 1);
        fetch_low(low_have);
        keep_low(low_have);
        fetch_low(low_have + 1);
    }
    const int compose_at = local + 8 * (j >> 1);
    bool compose_put = false;
    const Byte* picture = nullptr;
    Byte* output = nullptr;
    int picture_pitch = 0, output_pitch = 0, history_at = 0, history_pitch = 0;
    unsigned compose_factors = 0, compose_byte0 = 0, compose_byte1 = 0, compose_seen = 0;
    if constexpr (HEAD) {
        const FrameData* const frame = io.slot;
        compose_put = compose_at >= LEFT && compose_at < LEFT + INNER && xs + compose_at < io.g.width;
        picture_pitch = frame->input_pitch;
        output_pitch = frame->output_pitch;
        picture = frame->input + static_cast<ptrdiff_t>(y0) * picture_pitch + 4 * (xs + compose_at) + 2 * (j & 1);
        output = frame->output + static_cast<ptrdiff_t>(y0) * output_pitch + 4 * (xs + compose_at) + 2 * (j & 1);
        history_pitch = io.g.width * 2;
        history_at = (y0 * io.g.width + xs + compose_at) * 2 + (j & 1);
        compose_factors = static_cast<unsigned>(__half_as_ushort(io.control.residual_scale[0])) | static_cast<unsigned>(__half_as_ushort(io.control.residual_scale[1])) << 16;
    }
    __syncthreads();
    const bool idle = xs + 16 * warp >= width;             // beyond the field's right edge: only the barrier
    for (int step = 0; step < band + 2; ++step) {
        if (idle) {
            __syncthreads();
            continue;
        }
        const int y = y0 - 1 + step;                       // feed-forward row; the convolution is on y - 1
        unsigned x[4][2], d[4][2], feature[2][2] = {};
        Quad32 row[2] = {ahead[0], ahead[1]};
        if (step <= band) fetch(y + 1);
        if constexpr (HEAD) {
            if (step >= 2 && compose_put && y - 1 < io.g.height) {
                compose_byte0 = picture[0];
                compose_byte1 = picture[1];
                compose_seen = reinterpret_cast<const unsigned*>(io.warped)[history_at];
            }
        }
        if constexpr (MERGE) {
            if (((y - 1) >> 1) + 1 > low_have) {
                keep_low(++low_have);
                fetch_low(low_have + 1);
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) x[q][0] = x[q][1] = 0;
        if (y >= 0 && y < height) {
            if constexpr (LIFT) {
                constexpr float byte = 1.f / 255.f;
                #pragma unroll
                for (int i = 0; i < 2; ++i) {
                    const unsigned a = row[i].v[0], b = row[i].v[1];
                    const unsigned first_byte = j == 3 ? b >> 16 & 255u : b & 255u;
                    const unsigned colour = bits(__hmul2(__hsub2(__floats2half2_rn(first_byte * byte, (b >> 8 & 255u) * byte), __float2half2_rn(0.5f)), __float2half2_rn(0.125f)));
                    const unsigned chunk0 = j == 0 ? a : j == 1 ? (a & 0xffffu) | 0x3c000000u : j == 2 ? colour : (colour & 0xffffu) | (a & 0xffff0000u);
                    const unsigned chunk1 = j == 0 ? b : conditioning_pair;
                    const bool inside = i ? in1 : in0;
                    feature[0][i] = inside ? chunk0 : 0u;
                    feature[1][i] = inside ? chunk1 : 0u;
                }
                const Quad32 lift[2] = {lift_mine[0], lift_mine[32]};
                #pragma unroll
                for (int q = 0; q < 4; ++q) mma_chunk(x[q][0], x[q][1], feature, &lift[q / 2].v[2 * (q % 2)], 1);
            } else {
                if constexpr (MERGE) {
                    const int low_row = (y - 1) >> 1;
                    const Quad32 skip_gain = gains[0][j];
                    Quad32 fresh_top[2], fresh_rise[2];
                    Quad32 (&merge_top)[2] = HEAD ? cached_top : fresh_top;
                    Quad32 (&merge_rise)[2] = HEAD ? cached_rise : fresh_rise;
                    if (!HEAD || low_row != merged_row) {
                        merged_row = low_row;
                        const Quad32* upper = lows[warp][low_row & 1];
                        const Quad32* lower = lows[warp][(low_row + 1) & 1];
                        const Quad32 up_gain = gains[1][j];
                        #pragma unroll
                        for (int i = 0; i < 2; ++i) {
                            const int pixel = g + 8 * i, at = (pixel >> 1) * 4 + j;
                            const __half2 fx = __float2half2_rn(pixel & 1 ? 0.75f : 0.25f);
                            const Quad32 a = upper[at], b = upper[at + 4], e = lower[at], f = lower[at + 4];
                            #pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                __half2 above_row = __hfma2(fx, __hsub2(h2(b.v[n]), h2(a.v[n])), h2(a.v[n]));
                                __half2 below_row = __hfma2(fx, __hsub2(h2(f.v[n]), h2(e.v[n])), h2(e.v[n]));
                                __half2 rise = __hsub2(below_row, above_row);
                                if constexpr (HEAD) {
                                    above_row = __hmul2(above_row, h2(up_gain.v[n]));
                                    rise = __hmul2(rise, h2(up_gain.v[n]));
                                }
                                merge_top[i].v[n] = bits(above_row);
                                merge_rise[i].v[n] = bits(rise);
                            }
                        }
                    }
                    const __half2 fy = __float2half2_rn(y & 1 ? 0.25f : 0.75f);
                    #pragma unroll
                    for (int i = 0; i < 2; ++i) {
                        const unsigned codes[2] = {row[i].v[0] ^ 0x80808080u, row[i].v[1] ^ 0x80808080u};
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            const __half2 up = __hfma2(fy, h2(merge_rise[i].v[n]), h2(merge_top[i].v[n]));
                            if constexpr (HEAD) row[i].v[n] = (i ? in1 : in0) ? bits(__hadd2(state8(codes[n / 2], n % 2, h2(skip_gain.v[n]), h2(gains[2][j].v[n])), up)) : 0u;
                            else row[i].v[n] = (i ? in1 : in0) ? bits(__hfma2(h2(row[i].v[n]), h2(skip_gain.v[n]), up)) : 0u;
                        }
                    }
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) { x[q][0] = row[0].v[q]; x[q][1] = row[1].v[q]; }
            }
        }
        // Feed-forward: a group of four hidden tiles is expanded, activated, rounded and contracted at once.
        {
            uint4 operand{};
            if constexpr (OPERAND) operand = y >= 0 && y < height ? make_uint4(row[0].v[0], row[1].v[0], row[0].v[1], row[1].v[1]) : make_uint4(0u, 0u, 0u, 0u);
            else if constexpr (!LIFT) operand = to_fragment8(x, inverse);
            unsigned sum[4][4];
            #pragma unroll
            for (int G = 0; G < 4; ++G) {
                uint4 hidden;
                if constexpr (LIFT) {
                    unsigned hid[4][2];
                    const Quad32 folded[2] = {lift_mine[(2 + 2 * G) * 32], lift_mine[(3 + 2 * G) * 32]};
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) {
                        hid[e][0] = hid[e][1] = 0;
                        mma_chunk(hid[e][0], hid[e][1], feature, &folded[e / 2].v[2 * (e % 2)], 1);
                    }
                    const Quad32 constants[2] = {number[2 * G * 4], number[(2 * G + 1) * 4]};
                    hidden = activate32(&hid[0][0], constants);
                } else {
                    unsigned hid[4][4];
                    const Quad32 be[2] = {mine[2 * G * 32], mine[(2 * G + 1) * 32]};
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) mma8_from(hid[e], operand, be[e / 2].v[2 * (e % 2)], be[e / 2].v[2 * (e % 2) + 1], start16);
                    // Sums in sixteenths (numbers32i), exact in FP32, then pairs of halves. With s = sum / 16 and x = s * scale the SiLU is
                    // scale (s + |s| (1 - t t)), t = max(1 - |s| scale / 4, 0): the scale costs no operation of its own, nor does c2.
                    const Quad32 constants[2] = {number[2 * G * 4], number[(2 * G + 1) * 4]};
                    unsigned pair[8];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) pair[t] = bits(__floats2half2_rn(__uint_as_float(hid[t / 2][2 * (t % 2)]) - 786432.f, __uint_as_float(hid[t / 2][2 * (t % 2) + 1]) - 786432.f));
                    hidden = activate32(pair, constants);
                }
                const Quad32 bc[2] = {mine[(8 + 2 * G) * 32], mine[(9 + 2 * G) * 32]};
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    if (G == 0) mma8_from(sum[q], hidden, bc[q / 2].v[2 * (q % 2)], bc[q / 2].v[2 * (q % 2) + 1], start);
                    else mma8(sum[q], hidden, bc[q / 2].v[2 * (q % 2)], bc[q / 2].v[2 * (q % 2) + 1]);
                }
            }
            const Quad32 scales[2] = {number[8 * 4], number[9 * 4]};
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float s0 = __uint_as_float(scales[q / 2].v[2 * (q % 2)]), s1 = __uint_as_float(scales[q / 2].v[2 * (q % 2) + 1]);
                const float o0 = -12582912.f * s0, o1 = -12582912.f * s1;
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const __half2 y2 = __floats2half2_rn(fmaf(__uint_as_float(sum[q][2 * h]), s0, o0), fmaf(__uint_as_float(sum[q][2 * h + 1]), s1, o1));
                    if constexpr (OPERAND) {
                        const unsigned codes = (q < 2 ? (h ? operand.y : operand.x) : h ? operand.w : operand.z) ^ 0x80808080u;
                        x[q][h] = bits(__hadd2(state8(codes, q % 2, h2(fg[q]), inverse[q]), y2));
                    } else x[q][h] = bits(__hfma2(h2(x[q][h]), h2(fg[q]), y2));
                }
            }
        }
        // Value projection; HEAD: head * gain on the state, head * project on the convolution (onepass32_h).
        unsigned head_state[2] = {0u, 0u};
        {
            Quad32 bv[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                bv[q] = mine[(16 + q) * 32];
                d[q][0] = d[q][1] = 0;
            }
            #pragma unroll
            for (int c = 1; c < 4; c += 2) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) mma_chunk(d[q][0], d[q][1], x, bv[q].v, c);
                if constexpr (HEAD) mma_chunk(head_state[0], head_state[1], x, BH[0].v, c);
            }
        }
        Byte* const line = cell + (step & 1) * STRIDE;
        *reinterpret_cast<Quad32*>(line) = Quad32{{d[0][0], d[1][0], d[2][0], d[3][0]}};
        *reinterpret_cast<Quad32*>(line + 8 * CELL) = Quad32{{d[0][1], d[1][1], d[2][1], d[3][1]}};
        __syncthreads();
        const int rc = y - 1;                              // convolution and output row
        unsigned conv[4][2];
        {
            Quad32 side[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                side[h][0] = *reinterpret_cast<const Quad32*>(line + (8 * h - 1) * CELL);
                side[h][1] = *reinterpret_cast<const Quad32*>(line + (8 * h + 1) * CELL);
            }
            #pragma unroll
            for (int role = 2; role >= 0; --role) {
                const Quad32 ta = taps_mine[(3 * role) * 4], tb = taps_mine[(3 * role + 1) * 4], tc = taps_mine[(3 * role + 2) * 4];
                __half2 row_sum[2][4];
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int h = t / 4, n = t % 4;
                    const __half2 a = h2(side[h][0].v[n]);
                    row_sum[h][n] = role == 0 ? __hmul2(h2(ta.v[n]), a) : __hfma2(h2(ta.v[n]), a, role == 2 ? centre[h][n] : top[h][n]);
                }
                #pragma unroll
                for (int t = 0; t < 8; ++t) row_sum[t / 4][t % 4] = __hfma2(h2(tb.v[t % 4]), h2(d[t % 4][t / 4]), row_sum[t / 4][t % 4]);
                #pragma unroll
                for (int t = 0; t < 8; ++t) {
                    const int h = t / 4, n = t % 4;
                    row_sum[h][n] = __hfma2(h2(tc.v[n]), h2(side[h][1].v[n]), row_sum[h][n]);
                    if (role == 2) conv[n][h] = bits(row_sum[h][n]);
                    else if (role == 1) centre[h][n] = row_sum[h][n];
                    else top[h][n] = row_sum[h][n];
                }
            }
        }
        if (step >= 2 && rc < height) {
            if constexpr (HEAD) {
                unsigned out[2] = {head_keep[0], head_keep[1]};
                #pragma unroll
                for (int c = 1; c < 4; c += 2) mma_chunk(out[0], out[1], conv, BH[1].v, c);
                const unsigned second = __shfl_xor_sync(0xffffffffu, out[1], 2);
                unsigned kept, bytes2;
                compose_half16(j < 2 ? out[0] : second, compose_seen, compose_byte0 | compose_byte1 << 8, compose_factors, j & 1, kept, bytes2);
                if (compose_put && rc < io.g.height) {
                    output[0] = static_cast<Byte>(bytes2);
                    output[1] = static_cast<Byte>(bytes2 >> 8);
                    reinterpret_cast<unsigned*>(io.history)[history_at] = kept;
                }
                picture += picture_pitch;
                output += output_pitch;
                history_at += history_pitch;
            } else {
                Quad32 bp[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    bp[q] = mine[(20 + q) * 32];
                    d[q][0] = d[q][1] = 0;
                }
                #pragma unroll
                for (int c = 1; c < 4; c += 2) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) mma_chunk(d[q][0], d[q][1], conv, bp[q].v, c);
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    d[q][0] = bits(__hfma2(h2(keep[q][0]), h2(ag[q]), h2(d[q][0])));
                    d[q][1] = bits(__hfma2(h2(keep[q][1]), h2(ag[q]), h2(d[q][1])));
                }
                Quad32* target = reinterpret_cast<Quad32*>(dst + (static_cast<ptrdiff_t>(rc) * width + xs + 16 * warp) * 32);
                uint4 codes{};
                if constexpr (OUT8) codes = to_fragment8(d, out_inverse);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int s = local + 8 * h;
                    if (s >= LEFT && s < LEFT + INNER && xs + s < width) {
                        if constexpr (OUT8) reinterpret_cast<Pair32*>(dst + static_cast<ptrdiff_t>(rc) * width * 32)[(xs + s) * 4 + j] = Pair32{{h ? codes.y : codes.x, h ? codes.w : codes.z}};
                        else target[lane + 32 * h] = Quad32{{d[0][h], d[1][h], d[2][h], d[3][h]}};
                    }
                }
                if constexpr (LIFT) {
                    unsigned mean[4][2];
                    #pragma unroll
                    for (int t = 0; t < 8; ++t) {
                        const int q = t / 2, h = t % 2;
                        const unsigned v = (h ? in1 : in0) ? d[q][h] : 0u;
                        const unsigned pair = bits(__hadd2(h2(v), h2(__shfl_xor_sync(0xffffffffu, v, 4))));
                        if (rc & 1) mean[q][h] = bits(__hmul2(__hadd2(h2(above[q][h]), h2(pair)), __float2half2_rn(0.25f)));
                        else above[q][h] = pair;
                    }
                    if (rc & 1) {
                        Quad32* low = reinterpret_cast<Quad32*>(pooled + (static_cast<ptrdiff_t>(rc / 2) * (width / 2) + (xs + 16 * warp) / 2) * 32);
                        Pair32* low8 = reinterpret_cast<Pair32*>(pooled + static_cast<ptrdiff_t>(rc / 2) * (width / 2) * 32) + (xs + 16 * warp) / 2 * 4;
                        uint4 mean8{};
                        if constexpr (POOL8) mean8 = to_fragment8(mean, pool_inverse);
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int s = local + 8 * h;
                            if (!(g & 1) && s >= LEFT && s < LEFT + INNER && xs + s < width) {
                                if constexpr (POOL8) low8[(g / 2 + 4 * h) * 4 + j] = Pair32{{h ? mean8.y : mean8.x, h ? mean8.w : mean8.z}};
                                else low[(g / 2 + 4 * h) * 4 + j] = Quad32{{mean[0][h], mean[1][h], mean[2][h], mean[3][h]}};
                            }
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) { keep[q][0] = x[q][0]; keep[q][1] = x[q][1]; }
        head_keep[0] = head_state[0];
        head_keep[1] = head_state[1];
    }
#endif
}
