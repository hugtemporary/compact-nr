// V2 (FP16), every image: the ends of the narrow network (`.narrow` file, DECISIONS D46) in a state of 16 channels:
// `first`, encoder.0.0, encoder.0.1 and `last` with the head and the compose. Derived from onepass32_h (onepass32_f16.cuh):
// the same march, the same mma16 (two m16n8k8 on sm_75, one m16n8k16 from sm_80), FP16 operands, weights, state and
// accumulation, two rows of values in shared memory, the convolution as two partial sums a lane.
//     h  = silu(E x)               48 hidden units (HT = 6 tiles of 8), 96 in `last`; x: 16 channels, in `last` [low | full], 32
//     z1 = C [h | x]               the block's gain and linear path are one matrix, so that the residual is two more k chunks
//     v  = V z1                    16 value channels
//     z2 = P [conv(v) | z1]        `last`: the head's four channels
// 20 mma16 per 16 pixels in the first three (onepass32_h: 80), 44 in `last` (68).
//
// A field of 16 channels in memory: FP16 [rows][16], chunk j (8 bytes) of a pixel holds channels 2j, 2j + 1, 8 + 2j, 9 + 2j:
// what lane (g, j) of a warp holds of pixel g in its two accumulator tiles, and its A operand of one mma16. The pooled field
// (MODE 2) is what the 64-channel kernel reads, [rows][32]: those 16 halves and 16 zeros (narrow16h_slot).
struct Narrow16H {
    // Quads (16 bytes a lane) for each lane, one mma chunk (8 k) a word.
    //   HT = 6: words 0..11 E [tile][2]; 12..27 C [tile][8]; 28..31 V [tile][2]; 32..39 P [tile][4]
    //   `last`: quads 0..HT-1 E [tile]; HT + 2 G + q C, hidden group G (the last one: x), tile q; then V {q0, q1}; the head
    const unsigned* table;
    const Half* taps;            // FP16 [9][16]
};
// Quads a lane of the table: `ht` tiles of hidden units.
__host__ __device__ constexpr int narrow16h_quads(bool last, int ht) { return last ? ht + 2 * (ht / 4 + 1) + 2 : (2 * ht + 2 * (ht + 2) + 12) / 4; }
// SiLU / 0.8945 on two halves, the polynomial of silu2 (fused.cuh) in three operations: x + |x| (1 - t t), t = max(1 - |x| / 4, 0).
__device__ __forceinline__ unsigned silu16h(unsigned w) {
    const __half2 x = h2(w), size = __habs2(x), one = __float2half2_rn(1.f), t = __hfma2_sat(size, __float2half2_rn(-0.25f), one);
    return bits(__hfma2(size, __hfma2(__hneg2(t), t, one), x));
}
// Channel at half i of a pixel of a 16-channel field.
__host__ __device__ constexpr int narrow16h_slot(int i) { return 2 * (i / 4) + i % 2 + (i % 4 < 2 ? 0 : 8); }

// Noise 0, 1 (`second` false) or 2 and nothing of a pixel, as pixel_noise<false> (feat32.cuh) computes them, FP16. `seed`: of that pair.
__device__ __forceinline__ unsigned noise_pair(unsigned seed, float gain, bool second) {
    const float radius = root(-2.f * log_unit(uniform(seed)));
    const Angle a = angle(uniform(seed + 1));
    const float ca = cosine_part(a), sa = sine_part(a);
    return bits(__floats2half2_rn(radius * flip(a.i & 1 ? sa : ca, a.i + 1) * gain, second ? 0.f : radius * flip(a.i & 1 ? ca : sa, a.i) * gain));
}

// The warp alone, one thread per pixel of the picture, FP16 {r, g, b, 1 or 0 = valid}: features_h16 without its feature field. The
// arguments are features_h16's (`none` is not used), so that the graph's bands (flow.cuh) treat it alike.
__global__ void warp_h(const FrameData* slot, Geometry g, Conditioning control, const Half* history, Half* warped, Byte* none, int start) {
    const int i = (start + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= g.width * g.height) return;
    const FrameView view = view_frame(slot, g);
    const int x = i % g.width, y = i / g.width;
    const uint8_t* const src = view.f.input + static_cast<ptrdiff_t>(y) * view.f.input_pitch + x * 4;
    const unsigned red = src[0], green = src[1], blue = src[2];
    constexpr float byte = 1.f / 255.f;                                                 // the same halves as a division, for all 256 values
    __half2 past01, past2;
    warped_pixel<false>(view, g, history, x, y, __floats2half2_rn(red * byte, green * byte), blue * byte, past01, past2);
    reinterpret_cast<uint2*>(warped)[i] = make_uint2(bits(past01), bits(past2));
}

// The features of `first` without a feature field (NR_V2_NARROW bit 2): from the warped history, the picture and noise made on the spot,
// bit for bit those of features_h16. Lane j of row g serves pixels g and g + 8 of its warp's 16.
struct DirectFeatures {
    const Pair32* past;            // the warped history, {r, g}, {b, valid} for each pixel of the picture
    const Byte* image;
    int width, height, pitch;
    unsigned seed;
    float gain;
    __device__ __forceinline__ void open(const Compose32& io, const Half* warped) {
        past = reinterpret_cast<const Pair32*>(warped);
        image = io.slot->input;
        pitch = io.slot->input_pitch;
        width = io.g.width;
        height = io.g.height;
        seed = mix(io.slot->seed);
        gain = io.slot->noise;
    }
    // Reads for row y of the padded field, pixels at and at + 8: the history's g, b (lane j = 0), the colour's r, g (2), its b and the
    // history's r (3). Nothing is computed from them here. Rows and columns beyond the picture are mirrored.
    const Byte *left[2];           // this lane's first byte in row 0 of the picture (j = 2, 3)
    const unsigned *seen[2];       // and of the warped history (j = 0, 3)
    bool in[2];
    __device__ __forceinline__ void columns(int at, int padded_width, int j) {
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = at + 8 * i, mx = min(p, 2 * (width - 1) - p);
            in[i] = p >= 0 && p < padded_width && j != 1;
            left[i] = image + 4 * mx + (j == 3 ? 2 : 0);
            seen[i] = reinterpret_cast<const unsigned*>(past + mx);
        }
    }
    __device__ __forceinline__ void fetch(Pair32 (&ahead)[2], int y, int padded_height, int j) const {
        const bool row = y >= 0 && y < padded_height;
        const int my = min(y, 2 * (height - 1) - y);
        ahead[0] = ahead[1] = Pair32{};
        if (!row) return;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            if (!in[i]) continue;
            const unsigned* const h = seen[i] + static_cast<ptrdiff_t>(my) * (2 * width);
            const Byte* const c = left[i] + static_cast<ptrdiff_t>(my) * pitch;
            if (j == 0) ahead[i] = *reinterpret_cast<const Pair32*>(h);
            else { ahead[i].v[0] = c[0]; ahead[i].v[1] = j == 2 ? c[1] : *h; }
        }
    }
    // The lift's A operand x[k chunk][pixel at, at + 8] from what fetch() read.
    template<class T> __device__ __forceinline__ void features(unsigned (&x)[2][2], const T (&row)[2], int y, int at, int padded_width, int j, bool in0, bool in1, unsigned conditioning_pair) const {
        constexpr float byte = 1.f / 255.f;                                                 // the same halves as a division, for all 256 values
        // One Gaussian pair a lane: noise 0, 1 (j even) or 2 of pixel g (j < 2) or g + 8; two lanes on sits its reader.
        const unsigned own = noise_pair(seed + static_cast<unsigned>(y * padded_width + at + 8 * (j >> 1)) * 4u + 2u * (j & 1), gain, j & 1);
        const unsigned other = __shfl_xor_sync(0xffffffffu, own, 2);
        const __half2 middle = __float2half2_rn(0.5f), eighth = __float2half2_rn(0.125f);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const unsigned a = row[i].v[0], b = row[i].v[1];
            const unsigned seen = j == 0 ? a >> 16 | b << 16 : bits(__floats2half2_rn(a * byte, b * byte));     // j = 2: the colour's r, g
            const unsigned mixed = (bits(__floats2half2_rn(a * byte, 0.f)) & 0xffffu) | b << 16;                       // j = 3: b, the history's r
            const unsigned value = bits(__hmul2(__hsub2(h2(j == 3 ? mixed : seen), middle), eighth)), made = i ? other : own;
            const unsigned chunk0 = j == 0 ? made : j == 1 ? (made & 0xffffu) | 0x3c000000u : value;
            const bool inside = i ? in1 : in0;                                              // outside the field every feature is zero, the constants too
            x[0][i] = inside ? chunk0 : 0u;
            x[1][i] = inside ? (j == 0 ? value : conditioning_pair) : 0u;
        }
    }
};

// MODE 3: `first`: `src` is the 16-byte feature field of features_h16, `dst` [rows][16], `pooled` [rows / 4][16].
// MODE 0: a block from `src` to `dst`. MODE 2: the same, and `pooled` as above.
// MODE 1: `last`: `src` the full-resolution skip, `low` [rows / 4][16] the decoder's state; writes the picture and the history.
// `start`: first row of the launch, even. A CTA writes INNER columns of `band` rows.
// `last` keeps E and C in shared memory but C's columns on x: 16 032 bytes a CTA, four of them in the 64 KB of a Turing SM.
// MODE 3, PLACE 1: no feature field: `src` is the warped history (warp_h), and the kernel reads the picture and makes the noise itself.
template<int WARPS, int HT, int MODE, int PLACE = 0>
__global__ void narrow16_h(const Half* src, Half* dst, Half* pooled, const Half* low, int width, int height, int band, Narrow16H w, int start, Compose32 io) {
    constexpr bool LAST = MODE == 1, POOL = MODE >= 2, FIRST = MODE == 3, DIRECT = FIRST && PLACE;
    constexpr int PX = 16 * WARPS, LEFT = POOL ? 2 : 1, INNER = POOL ? PX - 4 : PX - 2, CELL = 32, STRIDE = (PX + 2) * CELL;
    constexpr int KX = LAST ? 4 : 2, QUADS = narrow16h_quads(LAST, HT), SHARED = LAST ? QUADS - 4 : 0;
    static_assert(LAST ? HT % 4 == 0 : HT % 2 == 0, "whole k steps");
    __shared__ Quad32 table[LAST ? SHARED * 32 : 1];
    __shared__ Pair32 lows[LAST ? WARPS : 1][LAST ? 2 : 1][LAST ? 36 : 1];
    __shared__ alignas(16) Byte ring[2][STRIDE];          // value rows y - 1 and y: pixel p, lane j at (p + 1) * 32 + 8j
    __shared__ Pair32 taps[9][4];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int local = 16 * warp + g;                                   // strip coordinate of this lane's first pixel
    const int xs = static_cast<int>(blockIdx.x) * INNER - LEFT;           // field x of strip coordinate 0
    const int y0 = start + static_cast<int>(blockIdx.y) * band;
    const bool in0 = xs + local >= 0 && xs + local < width, in1 = xs + local + 8 >= 0 && xs + local + 8 < width;
    const Quad32* const from = reinterpret_cast<const Quad32*>(w.table);
    constexpr int BV = LAST ? 8 : 4 * HT + 4, BP = BV + 4;   // V and P (or the head) in W
    unsigned W[4 * (QUADS - SHARED)];                                  // LAST: C on x, V, head; otherwise the whole table
    #pragma unroll
    for (int q = 0; q < QUADS - SHARED; ++q) {
        const Quad32 v = from[(SHARED + q) * 32 + lane];
        #pragma unroll
        for (int i = 0; i < 4; ++i) W[4 * q + i] = v.v[i];
    }
    if constexpr (LAST) for (int i = threadIdx.x; i < SHARED * 32; i += blockDim.x) table[i] = from[i];
    const Quad32* const mine = table + (LAST ? lane : 0);
    if (threadIdx.x < 36) {
        const Half* t = w.taps + (threadIdx.x / 4) * 16 + 2 * (threadIdx.x % 4);
        taps[threadIdx.x / 4][threadIdx.x % 4] = Pair32{{word(t), word(t + 8)}};
    }
    for (int i = threadIdx.x; i < 2 * STRIDE / 16; i += blockDim.x) reinterpret_cast<Quad32*>(ring[0])[i] = Quad32{};
    const Pair32* const taps_mine = &taps[0][j];
    Byte* const cell = ring[0] + ((local + 1) * 4 + j) * (CELL / 4);
    __half2 centre[2][2], top[2][2];                                   // partial sums of the convolution (onepass32_h)
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int n = 0; n < 2; ++n) centre[h][n] = top[h][n] = __float2half2_rn(0.f);
    }
    // The source row of step s + 1 is read at the top of step s and waits in registers. FIRST: the feature pixel and the
    // constants of the frame as in onepass32_h MODE 3 with EDGE.
    unsigned conditioning_pair = 0;
    if constexpr (FIRST) {
        const Half* const lanes = io.slot->lanes;
        if (j) conditioning_pair = static_cast<unsigned>(__half_as_ushort(lanes[2 * j - 2])) | static_cast<unsigned>(__half_as_ushort(lanes[2 * j - 1])) << 16;
    }
    DirectFeatures direct;
    if constexpr (DIRECT) {
        direct.open(io, src);
        direct.columns(xs + local, width, j);
    }
    Pair32 ahead[2];
    auto fetch = [&](int y) {
        if constexpr (DIRECT) {
            direct.fetch(ahead, y, height, j);
            return;
        }
        const Pair32* const origin = reinterpret_cast<const Pair32*>(src) + (static_cast<ptrdiff_t>(y) * width + xs + local) * (FIRST ? 2 : 4) + (FIRST ? (j ? 1 : 0) : j);
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = xs + local + 8 * i;
            ahead[i] = Pair32{};
            if (y >= 0 && y < height && p >= 0 && p < width) ahead[i] = origin[(FIRST ? 16 : 32) * i];
        }
    };
    fetch(y0 - 1);
    // The low rows of the merge: read two steps before their use, the two current ones in shared memory; the horizontal
    // interpolation of a pair of them serves two rows and waits in registers (onepass32_h).
    const int sw = width / 2, sh = height / 2, first_low = (xs + 16 * warp - 1) >> 1;
    Pair32 low_ahead{};
    unsigned low_ahead9 = 0;
    int low_have = 0, merged_row = -1 << 30;
    __half2 low_top[2][2], low_rise[2][2];                             // [tile][pixel g, g + 8]
    auto fetch_low = [&](int n) {
        const Half* line = low + static_cast<ptrdiff_t>(min(max(n, 0), sh - 1)) * sw * 16;
        low_ahead = reinterpret_cast<const Pair32*>(line + min(max(first_low + g, 0), sw - 1) * 16)[j];
        if (lane < 8) low_ahead9 = word(line + min(max(first_low + 8, 0), sw - 1) * 16 + 2 * lane);
    };
    auto keep_low = [&](int n) {
        lows[warp][n & 1][lane] = low_ahead;
        if (lane < 8) reinterpret_cast<unsigned*>(lows[warp][n & 1] + 32)[lane] = low_ahead9;
    };
    if constexpr (LAST) {
        low_have = ((y0 - 2) >> 1) + 1;
        fetch_low(low_have - 1);
        keep_low(low_have - 1);
        fetch_low(low_have);
        keep_low(low_have);
        fetch_low(low_have + 1);
    }
    // LAST: lane (g, j) finishes half j & 1 of the pixel at strip coordinate local + 8 (j >> 1) (onepass32_h, COMPOSE).
    const int compose_at = local + 8 * (j >> 1);
    bool compose_put = false;
    const Byte* picture = nullptr;
    Byte* output = nullptr;
    int picture_pitch = 0, output_pitch = 0, history_at = 0, history_pitch = 0;
    unsigned compose_factors = 0, compose_byte0 = 0, compose_byte1 = 0, compose_seen = 0;
    if constexpr (LAST) {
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
    unsigned keep[2][2] = {}, above[POOL ? 2 : 1][2] = {};             // z1 of the row above (LAST: the head on it, in keep[0])
    __syncthreads();
    const bool idle = xs + 16 * warp >= width;                         // beyond the right edge: only keeps the barrier
    for (int step = 0; step < band + 2; ++step) {
        if (idle) {
            __syncthreads();
            continue;
        }
        const int y = y0 - 1 + step, rc = y - 1;                       // feed-forward row; the convolution is on y - 1
        unsigned x[KX][2];
        const Pair32 row[2] = {ahead[0], ahead[1]};
        if (step <= band) fetch(y + 1);
        if constexpr (LAST) {
            if (step >= 2 && compose_put && rc < io.g.height) {        // the row this step writes
                compose_byte0 = picture[0];
                compose_byte1 = picture[1];
                compose_seen = reinterpret_cast<const unsigned*>(io.warped)[history_at];
            }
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
                        low_rise[q][i] = __hsub2(__hfma2(fx, __hsub2(h2(f.v[q]), h2(e.v[q])), h2(e.v[q])), low_top[q][i]);
                    }
                }
                __syncwarp();
            }
            const __half2 fy = __float2half2_rn(y & 1 ? 0.25f : 0.75f);
            const bool rows_in = y >= 0 && y < height;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                x[q][0] = rows_in && in0 ? bits(__hfma2(fy, low_rise[q][0], low_top[q][0])) : 0u;
                x[q][1] = rows_in && in1 ? bits(__hfma2(fy, low_rise[q][1], low_top[q][1])) : 0u;
                x[2 + q][0] = row[0].v[q];
                x[2 + q][1] = row[1].v[q];
            }
        } else if constexpr (DIRECT) {
            const bool rows_in = y >= 0 && y < height;
            direct.features(x, row, y, xs + local, width, j, rows_in && in0, rows_in && in1, conditioning_pair);
        } else if constexpr (FIRST) {
            constexpr float byte = 1.f / 255.f;                                     // the same halves as a division, for all 256 values
            const bool rows_in = y >= 0 && y < height;
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                const unsigned a = row[i].v[0], b = row[i].v[1];                    // j = 0: words 0, 1 of the pixel; else words 2, 3
                const unsigned first_byte = j == 3 ? b >> 16 & 255u : b & 255u;
                const unsigned colour = bits(__hmul2(__hsub2(__floats2half2_rn(first_byte * byte, (b >> 8 & 255u) * byte), __float2half2_rn(0.5f)), __float2half2_rn(0.125f)));
                const unsigned chunk0 = j == 0 ? a : j == 1 ? (a & 0xffffu) | 0x3c000000u : j == 2 ? colour : (colour & 0xffffu) | (a & 0xffff0000u);
                const bool inside = rows_in && (i ? in1 : in0);                     // outside the field every feature is zero, the constants too
                x[0][i] = inside ? chunk0 : 0u;
                x[1][i] = inside ? (j == 0 ? b : conditioning_pair) : 0u;
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 2; ++q) { x[q][0] = row[0].v[q]; x[q][1] = row[1].v[q]; }
        }
        // Feed-forward: a group of hidden tiles (LAST: four, otherwise all) is expanded, activated and at once contracted.
        constexpr int TILES = LAST ? 4 : HT;
        unsigned d[2][2] = {};
        #pragma unroll
        for (int G = 0; G < HT / TILES; ++G) {
            unsigned hid[TILES][2];
            #pragma unroll
            for (int t = 0; t < TILES; ++t) hid[t][0] = hid[t][1] = 0;
            if constexpr (LAST) {
                Quad32 be[TILES];
                #pragma unroll
                for (int t = 0; t < TILES; ++t) be[t] = mine[(TILES * G + t) * 32];
                #pragma unroll
                for (int c = 0; c < KX; ++c) {
                    #pragma unroll
                    for (int t = 0; t < TILES; ++t) mma_chunk(hid[t][0], hid[t][1], x, be[t].v, c);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < KX; ++c) {
                    #pragma unroll
                    for (int t = 0; t < TILES; ++t) mma_chunk(hid[t][0], hid[t][1], x, &W[2 * t], c);
                }
            }
            // SiLU, one operation at a time over the registers: a warp issues in order and would wait for each result.
            __half2 bend[2 * TILES];
            const __half2 one = __float2half2_rn(1.f), slope = __float2half2_rn(-0.25f);
            #pragma unroll
            for (int t = 0; t < 2 * TILES; ++t) bend[t] = __hfma2_sat(__habs2(h2(hid[t / 2][t % 2])), slope, one);
            #pragma unroll
            for (int t = 0; t < 2 * TILES; ++t) bend[t] = __hfma2(__hneg2(bend[t]), bend[t], one);
            #pragma unroll
            for (int t = 0; t < 2 * TILES; ++t) hid[t / 2][t % 2] = bits(__hfma2(__habs2(h2(hid[t / 2][t % 2])), bend[t], h2(hid[t / 2][t % 2])));
            if constexpr (LAST) {
                const Quad32 bc[2] = {mine[(HT + 2 * G) * 32], mine[(HT + 2 * G + 1) * 32]};
                #pragma unroll
                for (int c = 0; c < TILES; ++c) {
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) mma_chunk(d[q][0], d[q][1], hid, bc[q].v, c);
                }
            } else {
                #pragma unroll
                for (int c = 0; c < TILES; ++c) {
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) mma_chunk(d[q][0], d[q][1], hid, &W[2 * HT + q * (HT + 2)], c);
                }
            }
        }
        if constexpr (LAST) {
            #pragma unroll
            for (int c = 0; c < KX; ++c) {
                #pragma unroll
                for (int q = 0; q < 2; ++q) mma_chunk(d[q][0], d[q][1], x, &W[4 * q], c);
            }
        } else {
            #pragma unroll
            for (int c = 0; c < KX; ++c) {
                #pragma unroll
                for (int q = 0; q < 2; ++q) mma_chunk(d[q][0], d[q][1], x, &W[2 * HT + q * (HT + 2) + HT], c);
            }
        }
        unsigned v[2][2] = {}, head_state[2] = {0u, 0u};
        #pragma unroll
        for (int c = 0; c < 2; ++c) {
            #pragma unroll
            for (int q = 0; q < 2; ++q) mma_chunk(v[q][0], v[q][1], d, &W[BV + 2 * q], c);
            if constexpr (LAST) mma_chunk(head_state[0], head_state[1], d, &W[BP + 2], c);
        }
        Byte* const line = cell + (step & 1) * STRIDE;
        *reinterpret_cast<Pair32*>(line) = Pair32{{v[0][0], v[1][0]}};
        *reinterpret_cast<Pair32*>(line + 8 * CELL) = Pair32{{v[0][1], v[1][1]}};
        __syncthreads();
        // Depthwise 3x3 of value row y at its three roles, the output row's first (onepass32_h).
        unsigned conv[2][2];
        {
            Pair32 side[2][2];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                side[h][0] = *reinterpret_cast<const Pair32*>(line + (8 * h - 1) * CELL);
                side[h][1] = *reinterpret_cast<const Pair32*>(line + (8 * h + 1) * CELL);
            }
            #pragma unroll
            for (int role = 2; role >= 0; --role) {
                const Pair32 ta = taps_mine[(3 * role) * 4], tb = taps_mine[(3 * role + 1) * 4], tc = taps_mine[(3 * role + 2) * 4];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    #pragma unroll
                    for (int n = 0; n < 2; ++n) {
                        const __half2 a = h2(side[h][0].v[n]);
                        __half2 sum = role == 0 ? __hmul2(h2(ta.v[n]), a) : __hfma2(h2(ta.v[n]), a, role == 2 ? centre[h][n] : top[h][n]);
                        sum = __hfma2(h2(tb.v[n]), h2(v[n][h]), sum);
                        sum = __hfma2(h2(tc.v[n]), h2(side[h][1].v[n]), sum);
                        if (role == 2) conv[n][h] = bits(sum);
                        else if (role == 1) centre[h][n] = sum;
                        else top[h][n] = sum;
                    }
                }
            }
        }
        if (step >= 2 && rc < height) {
            if constexpr (LAST) {
                unsigned out[2] = {keep[0][0], keep[0][1]};
                #pragma unroll
                for (int c = 0; c < 2; ++c) mma_chunk(out[0], out[1], conv, &W[BP], c);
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
                unsigned o[2][2] = {};
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) mma_chunk(o[q][0], o[q][1], conv, &W[BP + 4 * q], c);
                }
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) mma_chunk(o[q][0], o[q][1], keep, &W[BP + 4 * q + 2], c);
                }
                Pair32* const target = reinterpret_cast<Pair32*>(dst + (static_cast<ptrdiff_t>(rc) * width + xs + 16 * warp) * 16);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int s = local + 8 * h;
                    if (s >= LEFT && s < LEFT + INNER && xs + s < width) target[lane + 32 * h] = Pair32{{o[0][h], o[1][h]}};
                }
                if constexpr (POOL) {
                    // Pixel pairs (g, g + 1), g even, sit in lanes four apart; row pairs (rc - 1, rc), rc odd.
                    constexpr int LOW = FIRST ? 16 : 32;
                    unsigned mean[2][2];
                    #pragma unroll
                    for (int q = 0; q < 2; ++q) {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const unsigned u = (h ? in1 : in0) ? o[q][h] : 0u;
                            const unsigned pair = bits(__hadd2(h2(u), h2(__shfl_xor_sync(0xffffffffu, u, 4))));
                            if (rc & 1) mean[q][h] = bits(__hmul2(__hadd2(h2(above[q][h]), h2(pair)), __float2half2_rn(0.25f)));
                            else above[q][h] = pair;
                        }
                    }
                    if (rc & 1) {
                        Half* const line_low = pooled + (static_cast<ptrdiff_t>(rc / 2) * (width / 2) + (xs + 16 * warp) / 2) * LOW;
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            const int s = local + 8 * h;                    // both lanes of a pair are inside or outside: LEFT and INNER are even
                            if (s >= LEFT && s < LEFT + INNER && xs + s < width) {
                                Pair32* const put = reinterpret_cast<Pair32*>(line_low + (g / 2 + 4 * h) * LOW) + j;
                                if (!(g & 1)) *put = Pair32{{mean[0][h], mean[1][h]}};
                                else if constexpr (!FIRST) put[4] = Pair32{};
                            }
                        }
                    }
                }
            }
        }
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) keep[q][h] = LAST ? (q ? 0u : head_state[h]) : d[q][h];
        }
    }
}

// encoder.0.0 and encoder.0.1 with the pooling in one launch: row y of the first block and row y - 1 of the second in the same step, so
// that the state between them never leaves the registers (two reads and writes of 32 bytes a pixel). The same arithmetic, operation for
// operation, as two launches of narrow16_h (MODE 0, 2). A halo of two pixels and two rows, which MODE 2's strips have anyway.
struct Encoder16H { Narrow16H block[2]; };
struct Conv16H { __half2 centre[2][2], top[2][2]; };   // partial sums [pixel g, g + 8][tile]

// One step of the depthwise convolution: value row `line` of this lane's cell, its own value v; the row above the one stored is finished.
__device__ __forceinline__ void conv16h(const Byte* line, const Pair32* taps, const unsigned (&v)[2][2], Conv16H& sums, unsigned (&conv)[2][2]) {
    Pair32 side[2][2];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        side[h][0] = *reinterpret_cast<const Pair32*>(line + (8 * h - 1) * 32);
        side[h][1] = *reinterpret_cast<const Pair32*>(line + (8 * h + 1) * 32);
    }
    #pragma unroll
    for (int role = 2; role >= 0; --role) {
        const Pair32 ta = taps[(3 * role) * 4], tb = taps[(3 * role + 1) * 4], tc = taps[(3 * role + 2) * 4];
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            #pragma unroll
            for (int n = 0; n < 2; ++n) {
                const __half2 a = h2(side[h][0].v[n]);
                __half2 sum = role == 0 ? __hmul2(h2(ta.v[n]), a) : __hfma2(h2(ta.v[n]), a, role == 2 ? sums.centre[h][n] : sums.top[h][n]);
                sum = __hfma2(h2(tb.v[n]), h2(v[n][h]), sum);
                sum = __hfma2(h2(tc.v[n]), h2(side[h][1].v[n]), sum);
                if (role == 2) conv[n][h] = bits(sum);
                else if (role == 1) sums.centre[h][n] = sum;
                else sums.top[h][n] = sum;
            }
        }
    }
}

template<int WARPS>
__global__ void enc16_h(const Half* src, Half* dst, Half* pooled, int width, int height, int band, Encoder16H w, int start) {
    constexpr int HT = 6, PX = 16 * WARPS, LEFT = 2, INNER = PX - 4, CELL = 32, STRIDE = (PX + 2) * CELL, QUADS = narrow16h_quads(false, HT);
    __shared__ Quad32 table[2][QUADS * 32];
    __shared__ alignas(16) Byte ring[2][2][STRIDE];
    __shared__ Pair32 taps[2][9][4];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int local = 16 * warp + g, xs = static_cast<int>(blockIdx.x) * INNER - LEFT, y0 = start + static_cast<int>(blockIdx.y) * band;
    const bool in0 = xs + local >= 0 && xs + local < width, in1 = xs + local + 8 >= 0 && xs + local + 8 < width;
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        for (int i = threadIdx.x; i < QUADS * 32; i += blockDim.x) table[b][i] = reinterpret_cast<const Quad32*>(w.block[b].table)[i];
        if (threadIdx.x < 36) {
            const Half* t = w.block[b].taps + (threadIdx.x / 4) * 16 + 2 * (threadIdx.x % 4);
            taps[b][threadIdx.x / 4][threadIdx.x % 4] = Pair32{{word(t), word(t + 8)}};
        }
    }
    for (int i = threadIdx.x; i < 4 * STRIDE / 16; i += blockDim.x) reinterpret_cast<Quad32*>(ring[0][0])[i] = Quad32{};
    const __half2 none = __float2half2_rn(0.f);
    const int at = ((local + 1) * 4 + j) * (CELL / 4);
    Conv16H sums[2];
    #pragma unroll
    for (int b = 0; b < 2; ++b) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) sums[b].centre[i / 2][i % 2] = sums[b].top[i / 2][i % 2] = none;
    }
    Pair32 ahead[2];
    auto fetch = [&](int y) {
        const Pair32* const origin = reinterpret_cast<const Pair32*>(src) + (static_cast<ptrdiff_t>(y) * width + xs + local) * 4 + j;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const int p = xs + local + 8 * i;
            ahead[i] = Pair32{};
            if (y >= 0 && y < height && p >= 0 && p < width) ahead[i] = origin[32 * i];
        }
    };
    fetch(y0 - 2);
    unsigned keep[2][2][2] = {}, above[2][2] = {};
    __syncthreads();
    const bool idle = xs + 16 * warp >= width;
    for (int step = 0; step < band + 4; ++step) {
        if (idle) {
            __syncthreads();
            __syncthreads();
            continue;
        }
        const int y = y0 - 2 + step;                                   // row of the first block's feed-forward
        unsigned x[2][2] = {{ahead[0].v[0], ahead[1].v[0]}, {ahead[0].v[1], ahead[1].v[1]}};
        if (step <= band + 2) fetch(y + 1);
        #pragma unroll
        for (int b = 0; b < 2; ++b) {                                  // block b: feed-forward of row y - b, output of row y - b - 1
            const Quad32* const mine = table[b] + lane;
            unsigned hid[HT][2] = {}, d[2][2] = {}, v[2][2] = {}, W[16];
            auto take = [&](int first, int count) {
                #pragma unroll
                for (int q = 0; q < count; ++q) {
                    const Quad32 u = mine[(first + q) * 32];
                    #pragma unroll
                    for (int i = 0; i < 4; ++i) W[4 * q + i] = u.v[i];
                }
            };
            take(0, 3);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                #pragma unroll
                for (int t = 0; t < HT; ++t) mma_chunk(hid[t][0], hid[t][1], x, &W[2 * t], c);
            }
            #pragma unroll
            for (int t = 0; t < 2 * HT; ++t) {
                hid[t / 2][t % 2] = silu16h(hid[t / 2][t % 2]);
            }
            take(3, 4);
            #pragma unroll
            for (int c = 0; c < HT + 2; ++c) {
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    if (c < HT) mma_chunk(d[q][0], d[q][1], hid, &W[q * (HT + 2)], c);
                    else mma_chunk(d[q][0], d[q][1], x, &W[q * (HT + 2) + HT], c - HT);
                }
            }
            take(7, 1);
            #pragma unroll
            for (int c = 0; c < 2; ++c) {
                #pragma unroll
                for (int q = 0; q < 2; ++q) mma_chunk(v[q][0], v[q][1], d, &W[2 * q], c);
            }
            Byte* const line = ring[b][step & 1] + at;
            *reinterpret_cast<Pair32*>(line) = Pair32{{v[0][0], v[1][0]}};
            *reinterpret_cast<Pair32*>(line + 8 * CELL) = Pair32{{v[0][1], v[1][1]}};
            __syncthreads();
            unsigned conv[2][2], o[2][2] = {};
            conv16h(line, &taps[b][0][j], v, sums[b], conv);
            take(8, 2);
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    if (c < 2) mma_chunk(o[q][0], o[q][1], conv, &W[4 * q], c);
                    else mma_chunk(o[q][0], o[q][1], keep[b], &W[4 * q + 2], c - 2);
                }
            }
            const int rc = y - b - 1;                                  // outside the field a state is zero
            const bool row_in = rc >= 0 && rc < height;
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                keep[b][q][0] = d[q][0];
                keep[b][q][1] = d[q][1];
                x[q][0] = row_in && in0 ? o[q][0] : 0u;
                x[q][1] = row_in && in1 ? o[q][1] : 0u;
            }
        }
        const int rc = y - 2;
        if (step < 4 || rc >= height) continue;
        Pair32* const target = reinterpret_cast<Pair32*>(dst + (static_cast<ptrdiff_t>(rc) * width + xs + 16 * warp) * 16);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int s = local + 8 * h;
            if (s >= LEFT && s < LEFT + INNER && xs + s < width) target[lane + 32 * h] = Pair32{{x[0][h], x[1][h]}};
        }
        unsigned mean[2][2];
        #pragma unroll
        for (int q = 0; q < 2; ++q) {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const unsigned pair = bits(__hadd2(h2(x[q][h]), h2(__shfl_xor_sync(0xffffffffu, x[q][h], 4))));
                if (rc & 1) mean[q][h] = bits(__hmul2(__hadd2(h2(above[q][h]), h2(pair)), __float2half2_rn(0.25f)));
                else above[q][h] = pair;
            }
        }
        if (rc & 1) {
            Half* const line_low = pooled + (static_cast<ptrdiff_t>(rc / 2) * (width / 2) + (xs + 16 * warp) / 2) * 32;
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int s = local + 8 * h;
                if (s >= LEFT && s < LEFT + INNER && xs + s < width) {
                    Pair32* const put = reinterpret_cast<Pair32*>(line_low + (g / 2 + 4 * h) * 32) + j;
                    if (!(g & 1)) *put = Pair32{{mean[0][h], mean[1][h]}};
                    else put[4] = Pair32{};
                }
            }
        }
    }
}

// ---- Host: the table of a block from its matrices, [output][input] in natural channel order.
struct Matrix16 {
    int rows = 0, columns = 0;
    std::vector<float> v;
    float at(int r, int c) const { return r < rows ? v[static_cast<size_t>(r) * columns + c] : 0.f; }
};
// [a | b], a times `scale`.
inline Matrix16 beside(const Matrix16& a, const Matrix16& b, float scale = 1.f) {
    Matrix16 m{a.rows, a.columns + b.columns, {}};
    for (int r = 0; r < a.rows; ++r) {
        for (int c = 0; c < a.columns; ++c) m.v.push_back(a.at(r, c) * scale);
        for (int c = 0; c < b.columns; ++c) m.v.push_back(b.at(r, c));
    }
    return m;
}
// Word of lane (g, j) for the 8 k of chunk c and output tile t: columns 8c + 2j, 8c + 2j + 1 of row 8t + g.
inline unsigned narrow16h_word(const Matrix16& m, int tile, int chunk, int lane) {
    const Half a = __float2half(m.at(8 * tile + lane / 4, 8 * chunk + 2 * (lane % 4))), b = __float2half(m.at(8 * tile + lane / 4, 8 * chunk + 2 * (lane % 4) + 1));
    unsigned short u[2];
    std::memcpy(&u[0], &a, 2);
    std::memcpy(&u[1], &b, 2);
    return u[0] | static_cast<unsigned>(u[1]) << 16;
}
// expand [8 ht][k], contract [16][8 ht + k] with the SiLU's c2 on the hidden columns and the gain in the others, value [16][16],
// project [16][32] on [conv | z1]; `last`: project is the head, [4][32].
inline std::vector<unsigned> narrow16h_table(bool last, int ht, const Matrix16& expand, const Matrix16& contract, const Matrix16& value, const Matrix16& project) {
    const int quads = narrow16h_quads(last, ht), kx = last ? 4 : 2;
    std::vector<unsigned> table(static_cast<size_t>(quads) * 32 * 4);
    for (int lane = 0; lane < 32; ++lane) {
        int n = 0;
        auto put = [&](const Matrix16& m, int tile, int chunk) { table[(static_cast<size_t>(n / 4) * 32 + lane) * 4 + n % 4] = narrow16h_word(m, tile, chunk, lane); ++n; };
        for (int t = 0; t < ht; ++t) for (int c = 0; c < kx; ++c) put(expand, t, c);
        if (last) for (int G = 0; G <= ht / 4; ++G) for (int q = 0; q < 2; ++q) for (int c = 0; c < 4; ++c) put(contract, q, 4 * G + c);
        else for (int q = 0; q < 2; ++q) for (int c = 0; c < ht + 2; ++c) put(contract, q, c);
        for (int q = 0; q < 2; ++q) for (int c = 0; c < 2; ++c) put(value, q, c);
        for (int q = 0; q < (last ? 1 : 2); ++q) for (int c = 0; c < 4; ++c) put(project, q, c);
    }
    return table;
}
