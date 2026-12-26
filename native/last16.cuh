// V1, SM89+: merge + `last` + head + compose of the narrow network (narrow16.cuh: states of 16 channels, refitted weights) in one kernel:
// skip and low-resolution state in, picture and history out. It computes what narrow16_e4 MODE 5 and compose4 behind it compute, bit
// for bit, from the same table and with the same layouts in global memory, with the row loop of last32_e4 (edges32.cuh has the reasons):
// - The convolution is a scatter: a value row goes into the sums of the three output rows it touches; a lane reads two neighbours a step
//   from shared memory instead of eighteen pixels. The additions come in the order of the gather, so the result is the same.
// - Rows g and g + 8 of an MMA's lane are the neighbouring pixels 2g and 2g + 1: one side of the convolution and the merge's
//   interpolation are in the lane's own registers.
// - Expand and contract weights in shared memory, two MMAs a load; taps by value; source rows through the texture unit, one ahead.
// - The compose runs on the lanes that hold the head's result: no head field and no kernel behind.
// The same loop for `first` and the encoder's two narrow blocks was built and gained nothing: they wait for memory (swarm/r4/narrow).

// Taps by value: [tap][j], the lane's two FP16 pairs (channels 2j and 8 + 2j), times the inverse scale of the value rows.
struct Taps16 { Pair32 v[9][4]; };

// Value rows in shared memory: the even pixels of the strip side by side, 32 bytes each, then the odd ones (Line32).
template<int PX> struct Line16 { static constexpr int bytes = (PX + 2) * 32, odd = (PX / 2 + 2) * 32; };

// Rows [row0, row0 + bands * band) of the picture (none past its height is written), strips of 16 * WARPS - 2 pixels, one CTA per (strip,
// band); row0 and band even. Reads one row more of the skip on each side and the low rows (y - 1) >> 1 and the next of those.
// `skip`: E4M3 [rows][16], linear texture of 4-byte texels; `low`: FP16 [rows / 2][16], 8-byte texels. HT: hidden units / 8.
template<int WARPS, int HT>
__global__ __maxnreg__(128) void last16_e4(cudaTextureObject_t skip, cudaTextureObject_t low, int width, int height, int row0, int band,
                                           Narrow16 w, Taps16 taps, Compose32 out) {
#if NR_HAS_E4
    static_assert(HT % 4 == 0, "whole k steps of hidden units");
    constexpr int PX = 16 * WARPS, LEFT = 1, INNER = PX - 2, KS = HT / 4 + 1;   // KS: k steps of the contract, the last one reads the operand again
    __shared__ Quad32 table[(HT / 2 + KS) * 32];
    __shared__ alignas(16) Byte ring[2][Line16<PX>::bytes];   // value rows y and y - 1
    __shared__ Pair32 inputs[2][32 * WARPS];               // for the pixel half a lane composes in row y (slot y & 1): input pixel, warped history
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int local = 16 * warp + 2 * g;                   // strip coordinate of this lane's first pixel; the second is its right neighbour
    const int xs = static_cast<int>(blockIdx.x) * INNER - LEFT, y0 = row0 + static_cast<int>(blockIdx.y) * band, x0 = xs + local;   // x0 is odd
    unsigned BV[2][2], BP[2][2];
    {
        const Pair32* own = reinterpret_cast<const Pair32*>(w.table) + lane + 32 * (HT + 2 * KS);
        auto take = [&](unsigned (&b)[2]) { const Pair32 v = *own; b[0] = v.v[0]; b[1] = v.v[1]; own += 32; };
        take(BV[0]); take(BV[1]); take(BP[0]); take(BP[1]);
    }
    pack_pairs(table, w.table, HT + 2 * KS);
    const __half2 gain[2] = {h2(word(w.gain + 2 * j)), h2(word(w.gain + 8 + 2 * j))};
    const Silu32 silu{both(w.silu[0]), both(w.silu[1]), both(w.silu[2])};
    const __half2 contract_inverse = both(w.contract_inverse), project_inverse = both(w.project_inverse);
    Byte* const cell = ring[0] + keep32((local / 2 * 4 + j) * 8, ring[0] + 4 * threadIdx.x);
    const Quad32* const mine = reinterpret_cast<const Quad32*>(reinterpret_cast<const Byte*>(table) + keep32(lane * 16, ring[0] + 4 * threadIdx.x));
    const bool in[2] = {x0 >= 0 && x0 < width, x0 + 1 >= 0 && x0 + 1 < width};
    int texel = ((y0 - 1) * width + x0) * 4 + j, next_row = y0 - 1;
    auto fetch = [&](unsigned (&to)[2]) {                  // the next row of the skip; zero outside the field
        const bool inside = static_cast<unsigned>(next_row++) < static_cast<unsigned>(height);
        #pragma unroll
        for (int h = 0; h < 2; ++h) to[h] = inside && in[h] ? tex1Dfetch<unsigned>(skip, texel + 4 * h) : 0u;
        texel += width * 4;
    };
    // Merge (last32_e4 has the geometry): both pixels read the low pixels (x0 - 1) >> 1 and the next, and so do rows.
    const int sw = width / 2, sh = height / 2;
    const int low_texel[2] = {min(max((x0 - 1) >> 1, 0), sw - 1) * 4 + j, min(max(((x0 - 1) >> 1) + 1, 0), sw - 1) * 4 + j};
    int low_row = (y0 - 2) >> 1;
    Pair32 raw[2], under[2], later[2];                     // `under`: the lower row of the pair in use, interpolated; `later`: row y + 1 of the merge
    auto fetch_low = [&]() {
        const int row = min(max(low_row++, 0), sh - 1) * sw * 4;
        #pragma unroll
        for (int i = 0; i < 2; ++i) {
            const uint2 v = tex1Dfetch<uint2>(low, row + low_texel[i]);
            raw[i] = Pair32{{v.x, v.y}};
        }
    };
    auto across = [&](Pair32 (&to)[2]) {
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const __half2 a = h2(raw[0].v[i % 2]), b = h2(raw[1].v[i % 2]);
            to[i / 2].v[i % 2] = bits(__hfma2(__float2half2_rn(i / 2 ? 0.75f : 0.25f), __hsub2(b, a), a));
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
    unsigned codes[2][4] = {}, next[2][2] = {}, last[2][2] = {}, ahead[2][2];   // codes, ahead: by the parity of the row
    // One step: feed-forward and value of row y, then convolution, head and compose of row y - 1. ODD: the parity of y.
    auto advance = [&](int y, bool writes, auto odd) {
        constexpr int ODD = decltype(odd)::value;
        unsigned (&code)[4] = codes[ODD], (&kept)[4] = codes[1 - ODD], a[4], x[2][2];
        Pair32 up[2];
        if constexpr (ODD) {                               // a new pair of low rows: rows y and y + 1 lie between them, weights 1/4 and 3/4
            Pair32 fresh[2];
            across(fresh);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2 top = h2(under[i / 2].v[i % 2]), rise = __hsub2(h2(fresh[i / 2].v[i % 2]), top);
                up[i / 2].v[i % 2] = bits(__hfma2(__float2half2_rn(0.25f), rise, top));
                later[i / 2].v[i % 2] = bits(__hfma2(__float2half2_rn(0.75f), rise, top));
            }
            under[0] = fresh[0];
            under[1] = fresh[1];
        } else {
            up[0] = later[0];
            up[1] = later[1];
        }
        const bool row_in = static_cast<unsigned>(y) < static_cast<unsigned>(height);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {                      // the operand: 16 channels of the merge's input, 16 of the skip
            x[0][h] = in[h] && row_in ? up[h].v[0] : 0u;
            x[1][h] = in[h] && row_in ? up[h].v[1] : 0u;
            a[h] = e4four(x[0][h], x[1][h]);
            a[2 + h] = ahead[ODD][h];
        }
        fetch(ahead[1 - ODD]);
        if constexpr (!ODD) fetch_low();
        unsigned H[KS][4], d[2][2] = {};
        #pragma unroll
        for (int t = 0; t < HT; t += 2) {                  // expand and SiLU, two tiles of hidden units
            unsigned e[2][2] = {};
            const Quad32 b = mine[t / 2 * 32];
            mma32(e[0][0], e[0][1], a[0], a[1], a[2], a[3], b.v[0], b.v[1]);
            mma32(e[1][0], e[1][1], a[0], a[1], a[2], a[3], b.v[2], b.v[3]);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const __half2 v = h2(e[i / 2][i % 2]), size = __habs2(v), u = __hmin2(size, silu.high);
                e[i / 2][i % 2] = bits(__hfma2(size, __hmul2(u, __hfma2(silu.c1, u, silu.c0)), v));
            }
            H[t / 4][t % 4] = e4four(e[0][0], e[1][0]);
            H[t / 4][t % 4 + 1] = e4four(e[0][1], e[1][1]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) H[KS - 1][i] = a[i];
        #pragma unroll
        for (int s = 0; s < KS; ++s) {                     // contract
            const Quad32 b = mine[(HT / 2 + s) * 32];
            mma32(d[0][0], d[0][1], H[s][0], H[s][1], H[s][2], H[s][3], b.v[0], b.v[1]);
            mma32(d[1][0], d[1][1], H[s][0], H[s][1], H[s][2], H[s][3], b.v[2], b.v[3]);
        }
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            x[i / 2][i % 2] = bits(__hfma2(h2(x[i / 2][i % 2]), gain[i / 2], __hmul2(h2(d[i / 2][i % 2]), contract_inverse)));
            d[i / 2][i % 2] = 0;
        }
        const __half2 sixteen = __float2half2_rn(16.f);
        #pragma unroll
        for (int h = 0; h < 2; ++h) {                      // the state as two E4M3 terms, the second times 16
            code[h] = e4four(x[0][h], x[1][h]);
            code[2 + h] = e4four(bits(__hmul2(__hsub2(h2(x[0][h]), h2(f16pair(code[h]))), sixteen)), bits(__hmul2(__hsub2(h2(x[1][h]), h2(f16pair(code[h] >> 16))), sixteen)));
        }
        mma32(d[0][0], d[0][1], code[0], code[1], code[2], code[3], BV[0][0], BV[0][1]);
        mma32(d[1][0], d[1][1], code[0], code[1], code[2], code[3], BV[1][0], BV[1][1]);
        Byte* const line = cell + ODD * Line16<PX>::bytes;
        *reinterpret_cast<Pair32*>(line) = Pair32{{d[0][0], d[1][0]}};
        *reinterpret_cast<Pair32*>(line + Line16<PX>::odd) = Pair32{{d[0][1], d[1][1]}};
        __syncthreads();
        unsigned done[2][2];                               // the scatter (scatter32): complete for row y - 1
        const Pair32 left = *reinterpret_cast<const Pair32*>(line + Line16<PX>::odd - 32), right = *reinterpret_cast<const Pair32*>(line + 32);
        #pragma unroll
        for (int dx = 0; dx < 3; ++dx) {
            const Pair32 below = taps.v[6 + dx][j], level = taps.v[3 + dx][j], above = taps.v[dx][j];
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int q = i / 2, h = i % 2, from = h + dx - 1;
                const __half2 value = h2(from < 0 ? left.v[q] : from > 1 ? right.v[q] : d[q][from & 1]);
                done[q][h] = bits(__hfma2(h2(below.v[q]), value, h2(dx == 0 ? next[q][h] : done[q][h])));
                next[q][h] = bits(__hfma2(h2(level.v[q]), value, h2(dx == 0 ? last[q][h] : next[q][h])));
                last[q][h] = bits(__hfma2(h2(above.v[q]), value, dx == 0 ? __float2half2_rn(0.f) : h2(last[q][h])));
            }
        }
        // The head on the convolution and on the state of row y - 1. Columns 0 to 3: its channels; 4 to 7: the rounding error of
        // their weights (lanes j = 2, 3). One exchange: lanes j < 2 finish the first pixel, j >= 2 the second.
        unsigned head[2] = {0u, 0u};
        mma32(head[0], head[1], e4four(done[0][0], done[1][0]), e4four(done[0][1], done[1][1]), kept[0], kept[1], BP[0][0], BP[0][1]);
        mma32(head[0], head[1], kept[2], kept[3], 0u, 0u, BP[1][0], BP[1][1]);
        const unsigned got = __shfl_xor_sync(0xffffffffu, j < 2 ? head[1] : head[0], 2);
        const unsigned value = bits(__hmul2(__hadd2(h2(j < 2 ? head[0] : got), h2(j < 2 ? got : head[1])), project_inverse));
        if (writes) {
            async_wait();
            const Pair32 input = inputs[1 - ODD][threadIdx.x];   // of row y - 1
            unsigned history, bytes2;
            compose_pair(value, input.v[1], input.v[0], factors, j & 1, history, bytes2);
            if (put && y - 1 < out.g.height) {
                *reinterpret_cast<unsigned short*>(output) = static_cast<unsigned short>(bytes2);
                reinterpret_cast<unsigned*>(out.history)[at] = history;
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
