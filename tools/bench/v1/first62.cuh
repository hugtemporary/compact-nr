// first32_e4 with one halo pixel a side instead of two (track v1, round 5): strips of 62 pixels, xs odd. Bench only.
// Rows [row0, row0 + bands * band) of the output, strips of 16 * WARPS - 4 pixels, one CTA per (strip, band); row0 and band even. Reads
// one row more of the field on each side. `field`: features16.cuh, as a linear texture of 4-byte texels.
template<int WARPS>
__global__ __maxnreg__(128) void first62_e4(cudaTextureObject_t field, Byte* skip, Half* pooled, int width, int height, int row0, int band, Block32 w, Taps32 small) {
#if NR_HAS_E4
    constexpr int PX = 16 * WARPS, LEFT = 1, INNER = PX - 2;
    __shared__ Quad32 table[20 * 32];                      // expand (entries 0 to 15), contract (16 to 31), value (32 to 35), project (36 to 39)
    __shared__ alignas(16) Byte ring[2][Line32<PX>::bytes];   // value rows y and y - 1
    __shared__ Quad32 lift_weights[2 * 32];
    __shared__ Quad32 firsts[2][32 * WARPS + 4];          // a lane's first pixel (odd) of rows of either parity: the pooling partner of the pixel before it
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int local = 16 * warp + 2 * g;                   // strip coordinate of this lane's first pixel; the second is its right neighbour
    const int xs = static_cast<int>(blockIdx.x) * INNER - LEFT, y0 = row0 + static_cast<int>(blockIdx.y) * band;
    // xs is odd: a lane's pixels are x odd and x + 1 even; the pooling pair is its second pixel and the next lane's first.
    const bool in0 = xs + local >= 0 && xs + local < width, in1 = xs + local + 1 >= 0 && xs + local + 1 < width;
    const bool put0 = local >= LEFT && in0, put1 = local + 1 < LEFT + INNER && in1;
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
        const bool inside = static_cast<unsigned>(next_row++) < static_cast<unsigned>(height);
        #pragma unroll
        for (int h = 0; h < 2; ++h) to[h] = inside && (h ? in1 : in0) ? tex1Dfetch<unsigned>(field, texel + 4 * h) : 0u;
        texel += width * 4;
    };
    unsigned state[2][4][2] = {}, ahead[2][2], next[4][2] = {}, last[4][2] = {}, above[4] = {}, second[4] = {};   // state, ahead: by the parity of the row
    Byte* target = skip + (static_cast<ptrdiff_t>(y0 - 2) * width + xs + local) * 32 + j * 8;
    Byte* target_low = reinterpret_cast<Byte*>(pooled) + (static_cast<ptrdiff_t>(y0 / 2 - 2) * (width / 2) + (xs + local + 1) / 2) * 64 + j * 16;
    // One step: feed-forward and value of row y, then convolution, projection and output of row y - 1. ODD: the parity of y.
    auto advance = [&](int y, bool writes, bool pools, auto odd) {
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
        // The pooling of row y - 2, whose first pixels were stored before this barrier.
        const Quad32 partner = firsts[ODD][threadIdx.x + 4];
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            const __half2 pair = __hadd2(h2(second[q]), h2(partner.v[q]));
            if constexpr (!ODD) above[q] = bits(pair);
            else above[q] = bits(__hmul2(__hadd2(h2(above[q]), pair), __float2half2_rn(0.25f)));
        }
        if constexpr (ODD) {
            if (pools && put1 && y - 2 < height) *reinterpret_cast<Quad32*>(target_low) = Quad32{{above[0], above[1], above[2], above[3]}};
            target_low += static_cast<ptrdiff_t>(width / 2) * 64;
        }
        scatter32<PX>(done, next, last, tap, line, d);
        fragment32(a, done);
        clear(d);
        mma_row(d, a, mine, 36);
        #pragma unroll
        for (int i = 0; i < 8; ++i) d[i / 2][i % 2] = bits(__hfma2(h2(keep[i / 2][i % 2]), h2(ag[i / 2]), __hmul2(h2(d[i / 2][i % 2]), project_inverse)));
        writes = writes && y - 1 < height;
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            const Pair32 codes{{e4four(d[0][h], d[1][h]), e4four(d[2][h], d[3][h])}};
            if (writes && (h ? put1 : put0)) *reinterpret_cast<Pair32*>(target + 32 * h) = codes;
        }
        target += static_cast<ptrdiff_t>(width) * 32;
        firsts[1 - ODD][threadIdx.x] = Quad32{{d[0][0], d[1][0], d[2][0], d[3][0]}};
        #pragma unroll
        for (int q = 0; q < 4; ++q) second[q] = d[q][1];
    };
    fetch(ahead[1]);
    __syncthreads();
    #pragma unroll 1
    for (int step = 0; step < band + 2; step += 2) {
        advance(y0 - 1 + step, step > 0, step > 2, std::integral_constant<int, 1>{});
        advance(y0 + step, step > 0, false, std::integral_constant<int, 0>{});
    }
    __syncthreads();
    const Quad32 partner = firsts[1][threadIdx.x + 4];
    #pragma unroll
    for (int q = 0; q < 4; ++q) above[q] = bits(__hmul2(__hadd2(h2(above[q]), __hadd2(h2(second[q]), h2(partner.v[q]))), __float2half2_rn(0.25f)));
    if (put1 && y0 + band - 1 < height) *reinterpret_cast<Quad32*>(target_low) = Quad32{{above[0], above[1], above[2], above[3]}};
#endif
}

