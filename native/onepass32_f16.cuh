// V2, 32-channel DWConv blocks in one pass, FP16 end to end, for every image (NATIVE N8 "next" item 1, done for
// V1 in onepass32.cuh). Included after onepass32.cuh and resample.cuh.
//   sm_75        mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16   (two per mma16)
//   sm_80 and up mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16  (one per mma16)
// Both read the same words (mma16, fused.cuh), so there is one memory layout. FP16 operands, weights, state and
// accumulation; nothing newer than Turing in the sm_75 image (no ldmatrix is needed either: no operand is staged).
//
// One kernel runs a whole block (feed-forward, value projection, depthwise 3x3, output projection, both
// residuals) from a source state to a destination state, as onepass32_e4 does, with the same stages folded in:
// the lift in front of `first` (MODE 3), the 2x2 pooling behind `first` and behind the encoder's second block
// (MODE 2, 3), the bilinear merge in front of the decoder's first block and of `last` (Merge32), the head behind
// `last` (MODE 1). Geometry, halo, `band`, `order` and the read-ahead of the rows are those of onepass32.cuh.
//
// What is different from the E4M3 kernel, and why:
// - An FP16 accumulator tile (row g and g + 8, columns 8q + 2j, +1) IS the A operand of the next layer for the
//   8 k it covers: no conversion and no permutation. The state x[4][2] is the fragment of its own two k steps.
// - The hidden activation (128 channels, 32 registers per lane in FP16) is never held: the kernel walks the 16
//   hidden column tiles in groups of four; a group is expanded (8 mma16), activated, and at once contracted into
//   the four output accumulators (8 mma16). Eight registers of hidden activation.
// - The depthwise convolution is kept as two partial sums per lane (the row above and the centre row already
//   applied) instead of reading three value rows: the value ring is two rows, read at three positions per row
//   (6 loads of 16 bytes a step instead of 18), and it is strictly race-free with one barrier a step (a row is
//   overwritten two barriers after its last read). The taps are applied in the order of the reference kernel
//   (dw_project_reg): the convolution is bit-identical to it for the same value field.
// - Weights: 160 words per lane and block (expand 64, contract 64, value 16, project 16), twice the E4M3 table.
//   A table entry is the 16 bytes one lane needs for two mma16 (512 contiguous bytes per warp):
//     entries  0..15  expand, hidden tile t: k chunks 0..3 of weight rows 8t + g
//     entries 16..31  contract, hidden group G, output tile q (entry 16 + 4G + q): k chunks 4G..4G + 3
//     entries 32..35  project, output tile q: k chunks 0..3
//     entries 36..39  value, the same
//   (a k chunk is 8 columns; a lane holds columns 2j, 2j + 1 of it for weight row g of the tile).
//   PLACE bit 2 (r5/h32): the value row's neighbours come through warp shuffles, only a warp's two outer pixels through shared
//   memory: 6 912 bytes a CTA less with four warps. The same bits. With NR_V2_WIDE only (engine.cu), for a Turing SM, where PLACE 0
//   to 2 hold two CTAs of four warps: 1, eight warps, at most 128 registers and 23.6 to 30.9 KB, two CTAs; 2, four warps, three CTAs.
//   PLACE says where they live in the row loop: 0 all in shared memory (20 480 bytes a CTA); bit 0: expand in
//   registers (64 of them, 8 192 bytes less); bit 1: value in registers (16, 2 048 bytes less); 8 (diagnostic): all
//   read from global memory (measured slower: REPORT.md). The engine launches the placement that puts the most
//   CTAs on an SM of the card it runs on (Engine::onepass32h). The head kernel always has value in registers.
// - SiLU on the accumulator as in onepass32_e4, five instructions a register: x (c2 + t (c0 + c1 |t|)) with
//   c0 = c2 / 2, c1 = -c2 / 16 is c2 (x + |x| u (1/2 - u / 16)), u = min(|x|, 4); c2 is folded into the contract
//   weights when the table is packed.
//
// Shared memory of a CTA of four warps, MODE 0, PLACE 1: ring 8 448, table 12 288, taps 576, gains 128:
// 21 440 bytes static. Registers: ptxas -v (REPORT.md has the table for the sm_75 image).

struct Block32H {
    const unsigned* table;        // 40 entries x 32 lanes x 4 words (nullptr: not used)
    const Half *ffn_gain, *attention_gain;
    const Half* taps;             // FP16 [9][32]
    const unsigned* head_table;   // MODE 1: 2 entries: head * gain (on the state), head * project (on the convolution); 8 rows, 4 used
    // MODE 3: 10 entries over the 16 features (k chunks 0, 1). Entries 0, 1: the lift, output tiles 2m, 2m + 1.
    // Entries 2..9: expand * lift, hidden tiles 2n, 2n + 1: the first block's expand is applied to the features
    // themselves (2 k chunks instead of the state's 4: 32 m16n8k8 a step instead of 64), in place of entries 0..15.
    const unsigned* lift_table;
};

// Warp + features, one thread per padded pixel, FP16 [rows][16] stored as the lift's A operand: chunk j (8 bytes)
// of a pixel holds feature pairs j and 4 + j, which is what lane (g, j) needs of pixel g for one mma16.
__global__ void features_h(const FrameData* slot, Geometry g, Conditioning control, const Half* history, Half* warped, Half* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.padded_width * g.padded_height) return;
    unsigned f[8];
    pixel_features(slot, g, control, history, warped, i, f);
    uint4* out = reinterpret_cast<uint4*>(output + static_cast<size_t>(i) * 16);
    out[0] = make_uint4(f[0], f[4], f[1], f[5]);
    out[1] = make_uint4(f[2], f[6], f[3], f[7]);
}

// NR_V2_EDGE bit 1. Warp + features in 16 bytes per padded pixel instead of 32 (half the kernel's output, which is what
// bounds it): of the 16 features only nine differ from pixel to pixel, and the colour is an 8-bit value.
//   word 0: noise 0, 1    word 1: history g, b    word 2: noise 2, history r    word 3: the picture's r, g, b bytes
// (history: the feature, (warped - 1/2) / 8.) The constant 1 and the six conditioning values are put back by the first
// block's kernel (onepass32_h MODE 3 with EDGE), which builds from this the A operand features_h stores: the same
// bits. Lane j = 0 of that kernel needs words 0 and 1, the other three lanes words 2 and 3: one 8-byte load each. The arithmetic is feat32.cuh's (the library's routines without their branches for arguments that cannot
// occur, same results), so the padding must be smaller than the picture. The picture is read byte by byte, as
// pixel_features reads it: no alignment is asked of the host. `start`: the launch's first CTA.
__global__ void features_h16(const FrameData* slot, Geometry g, Conditioning control, const Half* history, Half* warped, Byte* output, int start) {
    const int i = (start + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= g.padded_width * g.padded_height) return;
    const FrameView view = view_frame(slot, g);
    const int px = i % g.padded_width, py = i / g.padded_width;
    const int x = min(px, 2 * (g.width - 1) - px), y = min(py, 2 * (g.height - 1) - py);
    const uint8_t* const src = view.f.input + static_cast<ptrdiff_t>(y) * view.f.input_pitch + x * 4;
    const unsigned red = src[0], green = src[1], blue = src[2];
    constexpr float byte = 1.f / 255.f;                                                 // the same halves as a division, for all 256 values
    __half2 past01, past2;
    warped_pixel<false>(view, g, history, x, y, __floats2half2_rn(red * byte, green * byte), blue * byte, past01, past2);
    if (px < g.width && py < g.height) {
        reinterpret_cast<uint2*>(warped)[static_cast<ptrdiff_t>(py) * g.width + px] = make_uint2(bits(past01), bits(past2));
    }
    float n[3];
    pixel_noise<false>(view.seed + static_cast<unsigned>(i) * 4, view.f.noise, n);
    const __half2 middle = __float2half2_rn(0.5f), eighth = __float2half2_rn(0.125f);
    const unsigned h01 = bits(__hmul2(__hsub2(past01, middle), eighth)), h2x = bits(__hmul2(__hsub2(past2, middle), eighth));
    reinterpret_cast<uint4*>(output)[i] = make_uint4(bits(__floats2half2_rn(n[0], n[1])), h01 >> 16 | h2x << 16,
                                                     (bits(__floats2half2_rn(n[2], 0.f)) & 0xffffu) | h01 << 16, red | green << 8 | blue << 16);
}

// NR_V2_EDGE bit 2. The compose (compose_pixel, resample.cuh) on half a pixel, inside the last block's kernel: `head`
// holds channels r, g (`odd` false) or b and the history's logit (`odd` true) as an FP16 pair; `seen` the same half of
// the warped history (its last half: 1 or 0 = valid); `pair` the two bytes of the input pixel (r, g or b, alpha);
// `factors` the frame's residual_scale and blend_cap. The two lanes of a pixel are neighbours, the odd one sends the
// weight. Out: this half of the new history and of the output pixel. The operations are compose_pixel's, on pairs.
__device__ __forceinline__ void compose_half16(unsigned head, unsigned seen, unsigned pair, unsigned factors, bool odd, unsigned& kept, unsigned& bytes2) {
    const Half scale = __ushort_as_half(static_cast<unsigned short>(factors)), cap = __ushort_as_half(static_cast<unsigned short>(factors >> 16));
    Half weight = half(0);
    if (seen >> 16) weight = clamp01(__hdiv(cap, __hadd(half(1), hexp(__hneg(__ushort_as_half(static_cast<unsigned short>(head >> 16)))))));
    const unsigned got = __shfl_sync(0xffffffffu, static_cast<unsigned>(__half_as_ushort(weight)), static_cast<int>(threadIdx.x % 32) | 1);
    const __half2 blend = both(__ushort_as_half(static_cast<unsigned short>(got)));
    constexpr float byte = 1.f / 255.f;                                                 // the same halves as a division, for all 256 values
    const __half2 image = __floats2half2_rn((pair & 255u) * byte, (pair >> 8 & 255u) * byte);
    const __half2 zero = __float2half2_rn(0.f), one = __float2half2_rn(1.f);
    __half2 rgb = __hmin2(__hmax2(__hadd2(image, __hmul2(h2(head), both(scale))), zero), one);
    rgb = __hmin2(__hmax2(__hfma2(blend, __hsub2(h2(seen), rgb), rgb), zero), one);
    const unsigned v = bits(rgb);
    const unsigned low = static_cast<unsigned>(__float2int_rn(__half2float(__ushort_as_half(static_cast<unsigned short>(v))) * 255.f));
    const unsigned high = odd ? pair >> 8 & 255u : static_cast<unsigned>(__float2int_rn(__half2float(__ushort_as_half(static_cast<unsigned short>(v >> 16))) * 255.f));
    kept = odd ? v & 0xffffu : v;
    bytes2 = low | high << 8;
}

// d += A * B over the 8 k of chunk c: a[c] is that chunk's A operand (an accumulator tile as it is), b[c] its B word.
// sm_75: one m16n8k8. sm_80 and newer: one m16n8k16 over chunks c - 1 and c when c is odd, nothing when it is even
// (the same words either way). The kernel walks "for chunk: for tile", so that consecutive MMAs of a warp never
// feed each other: a warp executes in order and would wait for each result.
// Ablation 6: a weight entry without its load, different for every entry so that no two MMAs are the same.
__device__ __forceinline__ Quad32 variant(const Quad32& fixed, unsigned e) {
    return Quad32{{fixed.v[0] ^ (e * 0x00010001u), fixed.v[1] ^ (e * 0x00030001u), fixed.v[2] ^ (e * 0x00050001u), fixed.v[3] ^ (e * 0x00070001u)}};
}

template<bool REAL = true>
__device__ __forceinline__ void mma_chunk(unsigned& d0, unsigned& d1, const unsigned (*a)[2], const unsigned* b, int c) {
    if constexpr (!REAL) {   // ablation: the dependencies of the MMA without the MMA
        d0 ^= a[c][0] ^ b[c];
        d1 ^= a[c][1] ^ b[c];
        return;
    }
#if NR_MMA_K16
    if (c & 1) mma16(d0, d1, a[c - 1][0], a[c - 1][1], a[c][0], a[c][1], b[c - 1], b[c]);
#else
    mma8(d0, d1, a[c][0], a[c][1], b[c]);
#endif
}

// MODE and `order` as onepass32_e4 (its bits from 8 up are the launch's first row), without the E4M3 skip (bits 2, 3), plus:
//   bit 4 (MODE 2, 3): the pooled field is in natural channel order although the destination state is not
//   bit 5 (merge):     merge.low is in natural channel order although the source state is in fragment order
// IDLE: a warp whose 16 pixels and both neighbours lie beyond the field's right edge only keeps the barrier.
// ABL (diagnostic, NR_V2_ABLATE builds): 1 no SiLU, 2 no convolution arithmetic, 3 no MMA, 4 the destination is
// written on the last step only, 5 the source is read on the first step only, 6 every weight entry is one register
// quadruple (no table loads in the row loop), 7 no barrier, 8 both 6 and 3.
// EDGE (NR_V2_EDGE; `io` is read only then). MODE 3: `src` is the 16-byte field of features_h16, from which the lanes
// build the lift's A operand as features_h stores it. MODE 1: the compose runs here, on the lanes that hold the
// head's result, and writes the picture and the history; `dst` is not written and compose4 does not run. Same bits.
// r5/h32: the same kernels with the frame's launch fixed at compile time (FIXED below), same bits, fewer instructions: MODE 0, EDGE 1
// without a merge and 3 with one; MODE 2, EDGE 1; MODE 1 and 3, EDGE 9 (1 with the bit of value 8).
// r5/h32: MODE 0 beside the 16-channel ends of narrow16_f16.cuh, states in fragment order. EDGE 2: `src`, the skip of the
// merge, is a 16-channel field, and merge.skip_gain points at the words of its 32 x 16 matrix (2 quads a lane: output tile q
// and k chunk c at word 2q + c). EDGE 4: `dst` is a 16-channel field; entries 32..35 of the table are its 16 x 64 matrix on
// [convolution | state after the feed-forward], output tile q and k chunks 4K..4K + 3 at entry 32 + 2K + q; no gain.
template<int WARPS, int MODE, int PLACE, int ABL = 0, int EDGE = 0>
__global__ __launch_bounds__(WARPS == 8 ? 256 : 0, WARPS == 8 ? 2 : 0) void onepass32_h(   // eight warps: at most 128 registers, two CTAs on any card (0: no bound)
    const Half* src, Half* dst, Half* pooled, int width, int height, int band, Block32H w, Merge32 merge, int order, Compose32 io) {
    constexpr bool HEAD = MODE == 1, POOL = MODE >= 2, LIFT = MODE == 3, MERGE = MODE < 2 && !(MODE == 0 && (EDGE == 1 || EDGE == 4));
    constexpr bool COMPACT = LIFT && (EDGE & 1), COMPOSE = HEAD && (EDGE & 1);
    constexpr bool SKIP16 = MODE == 0 && EDGE == 2, OUT16 = MODE == 0 && EDGE == 4;   // r5/h32
    // r5/h32: FIXED: the frame's own launch, known to the compiler: states in fragment order (`order` 0; the pooled field of MODE 2 and
    // the low rows of MODE 0 natural), a merge always (HEAD: with both gains; MODE 0: EDGE 2, 3, no up gain) or never.
    constexpr bool FIXED = HEAD || LIFT ? (EDGE & 8) != 0 : EDGE != 0;
    constexpr int PX = 16 * WARPS, LEFT = POOL ? 2 : 1, INNER = POOL ? PX - 4 : PX - 2, CELL = 64, STRIDE = (PX + 2) * CELL;
    constexpr bool GLOBAL = PLACE == 8, SHUFFLE = !GLOBAL && (PLACE & 4), E_REG = !GLOBAL && (PLACE & 1), V_REG = !GLOBAL && ((PLACE & 2) || HEAD);
    // Entries [FIRST, LAST) of the table are copied to shared memory. The head kernel has no project; the lift
    // kernel has its own expand (Block32H::lift_table).
    constexpr int FIRST = GLOBAL ? 40 : E_REG || LIFT ? 16 : 0, LAST = GLOBAL ? 40 : HEAD ? 32 : V_REG ? 36 : 40;
    constexpr int ENTRIES = LAST > FIRST ? LAST - FIRST : 1;
    extern __shared__ alignas(16) Byte launch_area[];
    __shared__ Quad32 lows_head[HEAD ? WARPS : 1][HEAD ? 2 : 1][HEAD ? 36 : 1];   // MODE 1 always merges: its rows are static
    __shared__ Quad32 gains[2][4];                        // skip and up gains
    __shared__ alignas(16) Byte ring[2][SHUFFLE ? 16 : STRIDE];   // value rows y - 1 and y: pixel p, lane j at (p + 1) * 64 + 16j
    __shared__ Quad32 ends[2][SHUFFLE ? WARPS + 2 : 1][2][4];     // SHUFFLE: of each row, a warp's pixels 0 and 15 (warp + 1), zero outside
    __shared__ Quad32 table[ENTRIES * 32];
    __shared__ Quad32 lift_weights[LIFT ? 10 * 32 : 1];
    __shared__ Quad32 taps[9][4];                         // [tap][j]: the lane's two columns of each of the four tiles
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int local = 16 * warp + g;                                   // strip coordinate of this lane's first pixel
    const int xs = static_cast<int>(blockIdx.x) * INNER - LEFT;           // field x of strip coordinate 0
    const int y0 = (order >> 8) + static_cast<int>(blockIdx.y) * band;   // order >> 8: the launch's first row (flow.cuh)
    const bool in0 = xs + local >= 0 && xs + local < width;
    const bool in1 = xs + local + 8 >= 0 && xs + local + 8 < width;
    const bool natural_in = !FIXED && (order & 1), natural_out = !FIXED && (order & 2);
    const bool natural_pool = FIXED ? MODE == 2 : natural_out || (order & 16), natural_low = FIXED ? MODE == 0 : natural_in || (order & 32);
    const bool merges = FIXED ? MERGE : merge.low != nullptr, raises = FIXED ? HEAD : merge.up_gain != nullptr;
    const Quad32* const global_table = reinterpret_cast<const Quad32*>(w.table) + lane;
    for (int i = threadIdx.x; i < (LAST - FIRST) * 32; i += blockDim.x) table[i] = reinterpret_cast<const Quad32*>(w.table)[FIRST * 32 + i];
    // Entry e of this lane, wherever it lives.
    const Quad32* const mine = GLOBAL ? global_table : table + lane - FIRST * 32;
    Quad32 BE[E_REG ? 16 : 1], BV[V_REG ? 4 : 1], BH[HEAD ? 2 : 1];
    if constexpr (E_REG && !LIFT) {
        #pragma unroll
        for (int t = 0; t < 16; ++t) BE[t] = global_table[t * 32];
    }
    if constexpr (V_REG) {
        #pragma unroll
        for (int q = 0; q < 4; ++q) BV[q] = global_table[(36 + q) * 32];
    }
    unsigned BN[SKIP16 ? 8 : 1];   // r5/h32
    if constexpr (SKIP16) {
        #pragma unroll
        for (int i = 0; i < 8; ++i) BN[i] = reinterpret_cast<const Quad32*>(merge.skip_gain)[(i / 4) * 32 + lane].v[i % 4];
    }
    if constexpr (HEAD) {
        BH[0] = reinterpret_cast<const Quad32*>(w.head_table)[lane];
        BH[1] = reinterpret_cast<const Quad32*>(w.head_table)[32 + lane];
    }
    // Dynamic shared memory (onepass32h_area): per warp a tile of 16 pixels for a state in natural order, or of 8
    // pixels when only the pooled field is; then the low rows of a MODE 0 merge.
    const int tile_bytes = natural_in || natural_out ? 1024 : natural_pool && POOL ? 512 : 0;
    Quad32* const tiles = reinterpret_cast<Quad32*>(launch_area + warp * tile_bytes);
    Quad32 (*const lows)[2][36] = HEAD ? reinterpret_cast<Quad32(*)[2][36]>(lows_head) : reinterpret_cast<Quad32(*)[2][36]>(launch_area + WARPS * tile_bytes);
    if constexpr (LIFT) {
        for (int i = threadIdx.x; i < 10 * 32; i += blockDim.x) lift_weights[i] = reinterpret_cast<const Quad32*>(w.lift_table)[i];
    }
    const Quad32* const lift_mine = lift_weights + (LIFT ? lane : 0);
    if (threadIdx.x < 36) {
        Quad32 tap;
        #pragma unroll
        for (int q = 0; q < 4; ++q) tap.v[q] = word(w.taps + (threadIdx.x / 4) * 32 + 8 * q + 2 * (threadIdx.x % 4));
        taps[threadIdx.x / 4][threadIdx.x % 4] = tap;
    }
    if constexpr (SHUFFLE) for (int i = threadIdx.x; i < 16 * (WARPS + 2); i += blockDim.x) ends[0][0][0][i] = Quad32{};
    else for (int i = threadIdx.x; i < 2 * STRIDE / 16; i += blockDim.x) reinterpret_cast<Quad32*>(ring[0])[i] = Quad32{};
    unsigned head_keep[2] = {0u, 0u};                                  // HEAD: the head of the previous row's state
    unsigned fg[4], ag[4], keep[4][2], above[POOL ? 4 : 1][2] = {};
    if constexpr (MERGE) {
        if (merges) {
            for (int i = threadIdx.x; i < 32; i += blockDim.x) {
                const int channel = natural_in ? i : fragment_channel32(i);
                reinterpret_cast<Half*>(gains[0])[i] = SKIP16 ? __float2half_rn(0.f) : merge.skip_gain[channel];
                reinterpret_cast<Half*>(gains[1])[i] = raises ? merge.up_gain[channel] : __float2half_rn(1.f);
            }
            __syncthreads();
        }
    }
    #pragma unroll
    for (int q = 0; q < 4; ++q) {
        fg[q] = word(w.ffn_gain + 8 * q + 2 * j);
        ag[q] = word(w.attention_gain + 8 * q + 2 * j);
        keep[q][0] = keep[q][1] = 0;
    }
    const __half2 silu_high = __float2half2_rn(4.f), silu_c1 = __float2half2_rn(-0.0625f), silu_c0 = __float2half2_rn(0.5f);
    Half* tile = reinterpret_cast<Half*>(tiles);
    const Quad32* const taps_mine = &taps[0][j];
    Byte* const cell = ring[0] + ((local + 1) * 4 + j) * (CELL / 4);             // this lane's eight channels (16 bytes) of its first pixel
    // Partial sums of the convolution, per pixel half and column tile: `centre` = taps of the row above on value
    // row y - 2 plus taps of the centre row on value row y - 1 (the output row's own); `top` = taps of the row
    // above on value row y - 1 (for the next output row).
    __half2 centre[2][4], top[2][4];
    #pragma unroll
    for (int h = 0; h < 2; ++h) {
        #pragma unroll
        for (int n = 0; n < 4; ++n) centre[h][n] = top[h][n] = __float2half2_rn(0.f);
    }
    // The source row of step s + 1 is read at the top of step s and waits in registers while step s computes.
    // LIFT: the field is 32 bytes per pixel, the lift's A operand itself (features_h): a lane reads its 8 bytes
    // of pixel g and of pixel g + 8.
    constexpr int CHUNKS = 2, FIELD = LIFT || SKIP16 ? 16 : 32;
    Quad32 ahead[CHUNKS];
    // COMPACT: the lane's second chunk is a pair of conditioning values (lanes j > 0), the same for every pixel of the
    // frame; its first chunk is noise 0, 1 (j = 0), noise 2 and the constant 1 (j = 1), the colour's r, g (j = 2), the
    // colour's b and the history's r (j = 3). The colour comes as bytes: (c / 255 - 1/2) / 8 as pixel_features does it.
    // The read is one 8-byte load per pixel, as for the 32-byte field, and nothing is computed from it before the row
    // is used a step later: an instruction behind the load would hold the warp until the memory answers.
    unsigned conditioning_pair = 0;
    if constexpr (COMPACT) {
        const Half* const lanes = io.slot->lanes;
        if (j) conditioning_pair = static_cast<unsigned>(__half_as_ushort(lanes[2 * j - 2])) | static_cast<unsigned>(__half_as_ushort(lanes[2 * j - 1])) << 16;
    }
    auto fetch = [&](int y) {
        if constexpr (COMPACT) {
            const Pair32* const origin = reinterpret_cast<const Pair32*>(src) + (static_cast<ptrdiff_t>(y) * width + xs + local) * 2 + (j ? 1 : 0);
            #pragma unroll
            for (int i = 0; i < CHUNKS; ++i) {
                const int p = xs + local + 8 * i;
                ahead[i] = Quad32{};
                if (y >= 0 && y < height && p >= 0 && p < width) {
                    const Pair32 pair = origin[16 * i];
                    ahead[i].v[0] = pair.v[0];
                    ahead[i].v[1] = pair.v[1];
                }
            }
            return;
        }
        const Half* origin = src + (static_cast<ptrdiff_t>(y) * width + xs + 16 * warp) * FIELD;
        #pragma unroll
        for (int i = 0; i < CHUNKS; ++i) {
            const int p = xs + local + 8 * i;
            ahead[i] = Quad32{};
            if (y >= 0 && y < height && p >= 0 && p < width) {
                if constexpr (LIFT || SKIP16) {
                    const Pair32 pair = reinterpret_cast<const Pair32*>(origin)[lane + 32 * i];
                    ahead[i].v[0] = pair.v[0];
                    ahead[i].v[1] = pair.v[1];
                } else ahead[i] = reinterpret_cast<const Quad32*>(origin)[lane + 32 * i];
            }
        }
    };
    fetch(y0 - 1);
    // The merge reads low rows r = (y - 1) >> 1 and r + 1 (clamped). A row is read from global memory once, two steps
    // before its first use, and waits in registers like the source row; when the pair of rows moves on it takes
    // the place of row r - 1 (slot n & 1 holds row n), so the two slots always hold exactly the current pair.
    const int sw = width / 2, sh = height / 2, first_low = (xs + 16 * warp - 1) >> 1;
    Quad32 low_ahead{};
    unsigned low_ahead9 = 0;
    int low_have = 0, merged_row = -1 << 30;
    // Rows 2r + 1 and 2r + 2 read the same two low rows at the same columns: where it pays (`last`, MODE 1) the
    // horizontal interpolation and the gain are done once for the pair and wait in registers (16 of them).
    constexpr bool CACHED = HEAD;
    Quad32 cached_top[2] = {}, cached_rise[2] = {};
    auto fetch_low = [&](int n) {
        const Half* line = merge.low + static_cast<ptrdiff_t>(min(max(n, 0), sh - 1)) * sw * 32;
        const Half* pixel = line + min(max(first_low + lane / 4, 0), sw - 1) * 32;
        const Half* ninth = line + min(max(first_low + 8, 0), sw - 1) * 32;
        if (natural_low && !natural_in) {
            // Chunk j of a pixel in fragment order is natural words j, 4 + j, 8 + j, 12 + j.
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
        if (merges) {
            low_have = ((y0 - 2) >> 1) + 1;
            fetch_low(low_have - 1);
            keep_low(low_have - 1);
            fetch_low(low_have);
            keep_low(low_have);
            fetch_low(low_have + 1);
        }
    }
    // COMPOSE: lane (g, j) finishes half j & 1 (r, g or b, weight) of the pixel at strip coordinate local + 8 (j >> 1).
    // Its two bytes of the input picture and its half of the warped history are read at the top of the step that
    // writes the row, beside the source row's read, and wait in registers. Byte accesses to the picture, as compose4.
    const int compose_at = local + 8 * (j >> 1);
    bool compose_put = false;
    const Byte* picture = nullptr;
    Byte* output = nullptr;
    int picture_pitch = 0, output_pitch = 0, history_at = 0, history_pitch = 0;
    unsigned compose_factors = 0, compose_byte0 = 0, compose_byte1 = 0, compose_seen = 0;
    if constexpr (COMPOSE) {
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
    __syncthreads();                                                   // tables, taps and the cleared ring are in place
    const Quad32 fixed = (ABL == 6 || ABL == 8) ? mine[0] : Quad32{};
    // A warp whose 16 pixels lie beyond the field's right edge computes nothing: its ring cells stay zero, which is
    // what its left neighbour must read there. It only keeps the barrier.
    const bool idle = xs + 16 * warp >= width;
    for (int step = 0; step < band + 2; ++step) {
        if (idle) {
            __syncthreads();
            continue;
        }
        const int y = y0 - 1 + step;                                   // feed-forward row; the convolution is on y - 1
        unsigned x[4][2], feature[2][2] = {};
        Quad32 row[CHUNKS];
        #pragma unroll
        for (int i = 0; i < CHUNKS; ++i) row[i] = ahead[i];
        if (ABL == 5 ? step == 0 : step <= band) fetch(y + 1);
        if constexpr (COMPOSE) {
            if (step >= 2 && compose_put && y - 1 < io.g.height) {         // the row this step writes
                compose_byte0 = picture[0];                                // nothing is computed from these three before the row's end
                compose_byte1 = picture[1];
                compose_seen = reinterpret_cast<const unsigned*>(io.warped)[history_at];
            }
        }
        if constexpr (MERGE) {
            if (merges && ((y - 1) >> 1) + 1 > low_have) {
                keep_low(++low_have);
                fetch_low(low_have + 1);
            }
        }
        if (y >= 0 && y < height) {
            if constexpr (COMPACT) {
                constexpr float byte = 1.f / 255.f;                                     // the same halves as a division, for all 256 values
                #pragma unroll
                for (int i = 0; i < CHUNKS; ++i) {
                    const unsigned a = row[i].v[0], b = row[i].v[1];                    // j = 0: words 0, 1 of the pixel; else words 2, 3
                    const unsigned first_byte = j == 3 ? b >> 16 & 255u : b & 255u;
                    const unsigned colour = bits(__hmul2(__hsub2(__floats2half2_rn(first_byte * byte, (b >> 8 & 255u) * byte), __float2half2_rn(0.5f)), __float2half2_rn(0.125f)));
                    const unsigned chunk0 = j == 0 ? a : j == 1 ? (a & 0xffffu) | 0x3c000000u : j == 2 ? colour : (colour & 0xffffu) | (a & 0xffff0000u);
                    const unsigned chunk1 = j == 0 ? b : conditioning_pair;
                    const bool inside = i ? in1 : in0;                                  // outside the field every feature is zero, the constants too
                    feature[0][i] = inside ? chunk0 : 0u;
                    feature[1][i] = inside ? chunk1 : 0u;
                }
            } else if constexpr (LIFT) {
                feature[0][0] = row[0].v[0]; feature[0][1] = row[1].v[0];
                feature[1][0] = row[0].v[1]; feature[1][1] = row[1].v[1];
            }
            if constexpr (LIFT) {
                const Quad32 lift[2] = {lift_mine[0], lift_mine[32]};
                #pragma unroll
                for (int q = 0; q < 4; ++q) x[q][0] = x[q][1] = 0;
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) mma_chunk<ABL != 3 && ABL != 8>(x[q][0], x[q][1], feature, &lift[q / 2].v[2 * (q % 2)], c);
                }
            } else {
                if constexpr (MERGE) {
                    if (merges) {
                        const int low_row = (y - 1) >> 1;
                        const Quad32 skip_gain = gains[0][j];
                        Quad32 fresh_top[2], fresh_rise[2];
                        Quad32 (&merge_top)[2] = CACHED ? cached_top : fresh_top;
                        Quad32 (&merge_rise)[2] = CACHED ? cached_rise : fresh_rise;
                        if (!CACHED || low_row != merged_row) {
                            merged_row = low_row;
                            const Quad32* upper = lows[warp][low_row & 1];
                            const Quad32* lower = lows[warp][(low_row + 1) & 1];
                            const Quad32 up_gain = gains[1][j];
                            #pragma unroll
                            for (int i = 0; i < CHUNKS; ++i) {
                                const int pixel = g + 8 * i, at = (pixel >> 1) * 4 + j;
                                const __half2 fx = __float2half2_rn(pixel & 1 ? 0.75f : 0.25f);
                                const Quad32 a = upper[at], b = upper[at + 4], e = lower[at], f = lower[at + 4];
                                #pragma unroll
                                for (int n = 0; n < 4; ++n) {
                                    __half2 above_row = __hfma2(fx, __hsub2(h2(b.v[n]), h2(a.v[n])), h2(a.v[n]));
                                    __half2 below_row = __hfma2(fx, __hsub2(h2(f.v[n]), h2(e.v[n])), h2(e.v[n]));
                                    __half2 rise = __hsub2(below_row, above_row);
                                    if (raises) {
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
                        for (int i = 0; i < CHUNKS; ++i) {
                            const int p = xs + local + 8 * i;
                            #pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                const __half2 up = __hfma2(fy, h2(merge_rise[i].v[n]), h2(merge_top[i].v[n]));
                                if constexpr (SKIP16) x[n][i] = p >= 0 && p < width ? bits(up) : 0u;   // r5/h32
                                else
                                row[i].v[n] = p >= 0 && p < width ? bits(__hfma2(h2(row[i].v[n]), h2(skip_gain.v[n]), up)) : 0u;
                            }
                        }
                    }
                }
                if constexpr (SKIP16) {   // r5/h32: up + matrix * skip
                    const unsigned skip[2][2] = {{row[0].v[0], row[1].v[0]}, {row[0].v[1], row[1].v[1]}};
                    #pragma unroll
                    for (int c = 0; c < 2; ++c) {
                        #pragma unroll
                        for (int q = 0; q < 4; ++q) mma_chunk(x[q][0], x[q][1], skip, &BN[2 * q], c);
                    }
                } else if (natural_in) {
                    #pragma unroll
                    for (int i = 0; i < CHUNKS; ++i) tiles[lane + 32 * i] = row[i];
                    __syncwarp();
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        x[q][0] = word(tile + g * 32 + 8 * q + 2 * j);
                        x[q][1] = word(tile + (g + 8) * 32 + 8 * q + 2 * j);
                    }
                    __syncwarp();
                } else {
                    // Fragment order: chunk j of a pixel holds this lane's two columns of each of the four tiles.
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        #pragma unroll
                        for (int i = 0; i < CHUNKS; ++i) x[q][i] = row[i].v[q];
                    }
                }
            }
        } else {
            #pragma unroll
            for (int q = 0; q < 4; ++q) x[q][0] = x[q][1] = 0;
        }
        // Feed-forward: the hidden tiles in groups of four, expanded, activated and contracted at once.
        unsigned d[4][2];
        #pragma unroll
        for (int q = 0; q < 4; ++q) d[q][0] = d[q][1] = 0;
        #pragma unroll
        for (int G = 0; G < 4; ++G) {
            unsigned hid[4][2];
            Quad32 be[4], bc[4];
            #pragma unroll
            for (int e = 0; e < 4; ++e) hid[e][0] = hid[e][1] = 0;
            if constexpr (LIFT) {
                // expand * lift on the features: two k chunks (outside the field the features are zero).
                const Quad32 folded[2] = {lift_mine[(2 + 2 * G) * 32], lift_mine[(3 + 2 * G) * 32]};
                #pragma unroll
                for (int c = 0; c < 2; ++c) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) mma_chunk<ABL != 3 && ABL != 8>(hid[e][0], hid[e][1], feature, &folded[e / 2].v[2 * (e % 2)], c);
                }
            } else {
                #pragma unroll
                for (int e = 0; e < 4; ++e) be[e] = (ABL == 6 || ABL == 8) ? variant(fixed, 4 * G + e) : E_REG ? BE[4 * G + e] : mine[(4 * G + e) * 32];
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    #pragma unroll
                    for (int e = 0; e < 4; ++e) mma_chunk<ABL != 3 && ABL != 8>(hid[e][0], hid[e][1], x, be[e].v, c);
                }
            }
            if constexpr (SKIP16 || OUT16) {
                // r5/h32: x + |x| (1 - t t), t = max(1 - |x| / 4, 0): the same polynomial in three operations, other roundings (narrow16_f16.cuh).
                __half2 bend[8];
                const __half2 one = __float2half2_rn(1.f), slope = __float2half2_rn(-0.25f);
                #pragma unroll
                for (int t = 0; t < 8; ++t) bend[t] = __hfma2_sat(__habs2(h2(hid[t / 2][t % 2])), slope, one);
                #pragma unroll
                for (int t = 0; t < 8; ++t) bend[t] = __hfma2(__hneg2(bend[t]), bend[t], one);
                #pragma unroll
                for (int t = 0; t < 8; ++t) hid[t / 2][t % 2] = bits(__hfma2(__habs2(h2(hid[t / 2][t % 2])), bend[t], h2(hid[t / 2][t % 2])));
            } else {
            // SiLU, one operation at a time over the eight registers (see mma_chunk on why).
            __half2 size[4][2], poly[4][2];
            #pragma unroll
            for (int e = 0; e < 4; ++e) { size[e][0] = __habs2(h2(hid[e][0])); size[e][1] = __habs2(h2(hid[e][1])); }
            #pragma unroll
            for (int e = 0; e < 4; ++e) { poly[e][0] = __hmin2(size[e][0], silu_high); poly[e][1] = __hmin2(size[e][1], silu_high); }
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                poly[e][0] = __hmul2(poly[e][0], __hfma2(silu_c1, poly[e][0], silu_c0));
                poly[e][1] = __hmul2(poly[e][1], __hfma2(silu_c1, poly[e][1], silu_c0));
            }
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                if constexpr (ABL == 1) continue;
                hid[e][0] = bits(__hfma2(size[e][0], poly[e][0], h2(hid[e][0])));
                hid[e][1] = bits(__hfma2(size[e][1], poly[e][1], h2(hid[e][1])));
            }
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) bc[q] = (ABL == 6 || ABL == 8) ? variant(fixed, 16 + 4 * G + q) : mine[(16 + 4 * G + q) * 32];
            #pragma unroll
            for (int e = 0; e < 4; ++e) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) mma_chunk<ABL != 3 && ABL != 8>(d[q][0], d[q][1], hid, bc[q].v, e);
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            x[q][0] = bits(__hfma2(h2(x[q][0]), h2(fg[q]), h2(d[q][0])));
            x[q][1] = bits(__hfma2(h2(x[q][1]), h2(fg[q]), h2(d[q][1])));
        }
        // Value projection; HEAD: the block's output is state * gain + project(convolution) and only the head reads
        // it, so the head is applied to the two operands the kernel holds as A fragments anyway: head * gain on the
        // state (kept one step), head * project on the convolution below, on the same accumulator. No 32-channel
        // output, no project.
        unsigned head_state[2] = {0u, 0u};
        {
            Quad32 bv[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                bv[q] = (ABL == 6 || ABL == 8) ? variant(fixed, 36 + q) : V_REG ? BV[q] : mine[(36 + q) * 32];
                d[q][0] = d[q][1] = 0;
            }
            #pragma unroll
            for (int c = 0; c < 4; ++c) {
                #pragma unroll
                for (int q = 0; q < 4; ++q) mma_chunk<ABL != 3 && ABL != 8>(d[q][0], d[q][1], x, bv[q].v, c);
                if constexpr (HEAD) mma_chunk<ABL != 3 && ABL != 8>(head_state[0], head_state[1], x, BH[0].v, c);
            }
        }
        Byte* const line = cell + (step & 1) * STRIDE;
        if constexpr (SHUFFLE) {
            if (g == 0) ends[step & 1][warp + 1][0][j] = Quad32{{d[0][0], d[1][0], d[2][0], d[3][0]}};
            if (g == 7) ends[step & 1][warp + 1][1][j] = Quad32{{d[0][1], d[1][1], d[2][1], d[3][1]}};
        } else {
        *reinterpret_cast<Quad32*>(line) = Quad32{{d[0][0], d[1][0], d[2][0], d[3][0]}};
        *reinterpret_cast<Quad32*>(line + 8 * CELL) = Quad32{{d[0][1], d[1][1], d[2][1], d[3][1]}};
        }
        if constexpr (ABL != 7) __syncthreads();
        const int rc = y - 1;                                          // convolution and output row
        // Depthwise 3x3 (FP16 taps and accumulation) of value row y at its three roles, in the reference's tap order.
        unsigned conv[4][2];
        {
            // One row of taps at a time (12 registers of taps instead of 36): the output row first, which frees
            // `centre` for the next row's sum, which frees `top`.
            Quad32 side[2][2];
            if constexpr (SHUFFLE) {
                // The neighbours g - 1 and g + 1 sit in the lanes four before and after; pixels 7 and 8 are neighbours across the two halves.
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    side[0][0].v[n] = __shfl_sync(0xffffffffu, d[n][0], lane + 28);
                    side[1][0].v[n] = __shfl_sync(0xffffffffu, g == 7 ? d[n][0] : d[n][1], lane + 28);
                    side[0][1].v[n] = __shfl_sync(0xffffffffu, g == 0 ? d[n][1] : d[n][0], lane + 4);
                    side[1][1].v[n] = __shfl_sync(0xffffffffu, d[n][1], lane + 4);
                }
                if (g == 0) side[0][0] = ends[step & 1][warp][1][j];
                if (g == 7) side[1][1] = ends[step & 1][warp + 2][0][j];
            } else {
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                side[h][0] = *reinterpret_cast<const Quad32*>(line + (8 * h - 1) * CELL);
                side[h][1] = *reinterpret_cast<const Quad32*>(line + (8 * h + 1) * CELL);
            }
            }
            if constexpr (ABL == 2) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) { conv[n][0] = d[n][0] ^ side[0][0].v[n]; conv[n][1] = d[n][1] ^ side[1][1].v[n]; }
            } else {
            #pragma unroll
            for (int role = 2; role >= 0; --role) {
                const Quad32 ta = taps_mine[(3 * role) * 4], tb = taps_mine[(3 * role + 1) * 4], tc = taps_mine[(3 * role + 2) * 4];
                __half2 sum[2][4];
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        const __half2 a = h2(side[h][0].v[n]);
                        sum[h][n] = role == 0 ? __hmul2(h2(ta.v[n]), a) : __hfma2(h2(ta.v[n]), a, role == 2 ? centre[h][n] : top[h][n]);
                    }
                }
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) sum[h][n] = __hfma2(h2(tb.v[n]), h2(d[n][h]), sum[h][n]);
                }
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        sum[h][n] = __hfma2(h2(tc.v[n]), h2(side[h][1].v[n]), sum[h][n]);
                        if (role == 2) conv[n][h] = bits(sum[h][n]);
                        else if (role == 1) centre[h][n] = sum[h][n];
                        else top[h][n] = sum[h][n];
                    }
                }
            }
            }
        }
        if (step >= 2 && rc < height && (ABL != 4 || step == band + 1)) {
            if constexpr (HEAD) {
                unsigned out[2] = {head_keep[0], head_keep[1]};
                #pragma unroll
                for (int c = 0; c < 4; ++c) mma_chunk<ABL != 3 && ABL != 8>(out[0], out[1], conv, BH[1].v, c);
                // Lanes j = 0, 1 hold channels 2j, 2j + 1 of pixels g and g + 8.
                if constexpr (COMPOSE) {
                    // Lanes j = 2, 3 take the second pixel's two halves, so that every lane composes one half.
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
                } else if (j < 2) {
                    Half* target = dst + (static_cast<ptrdiff_t>(rc) * width + xs + local) * 4 + 2 * j;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int s = local + 8 * h;
                        if (s >= LEFT && s < LEFT + INNER && xs + s < width) put_word(target + 32 * h, out[h]);
                    }
                }
            } else if constexpr (OUT16) {   // r5/h32
                unsigned o[2][2] = {};
                #pragma unroll
                for (int K = 0; K < 2; ++K) {
                    const Quad32 bo[2] = {mine[(32 + 2 * K) * 32], mine[(33 + 2 * K) * 32]};
                    #pragma unroll
                    for (int c = 0; c < 4; ++c) {
                        #pragma unroll
                        for (int q = 0; q < 2; ++q) mma_chunk(o[q][0], o[q][1], K ? keep : conv, bo[q].v, c);
                    }
                }
                Pair32* const target = reinterpret_cast<Pair32*>(dst + (static_cast<ptrdiff_t>(rc) * width + xs + 16 * warp) * 16);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int s = local + 8 * h;
                    if (s >= LEFT && s < LEFT + INNER && xs + s < width) target[lane + 32 * h] = Pair32{{o[0][h], o[1][h]}};
                }
            } else {
                Quad32 bp[4];
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    bp[q] = (ABL == 6 || ABL == 8) ? variant(fixed, 32 + q) : mine[(32 + q) * 32];
                    d[q][0] = d[q][1] = 0;
                }
                #pragma unroll
                for (int c = 0; c < 4; ++c) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) mma_chunk<ABL != 3 && ABL != 8>(d[q][0], d[q][1], conv, bp[q].v, c);
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    d[q][0] = bits(__hfma2(h2(keep[q][0]), h2(ag[q]), h2(d[q][0])));
                    d[q][1] = bits(__hfma2(h2(keep[q][1]), h2(ag[q]), h2(d[q][1])));
                }
                if (natural_out) {
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        put_word(tile + g * 32 + 8 * q + 2 * j, in0 ? d[q][0] : 0u);
                        put_word(tile + (g + 8) * 32 + 8 * q + 2 * j, in1 ? d[q][1] : 0u);
                    }
                    __syncwarp();
                }
                Quad32* target = reinterpret_cast<Quad32*>(dst + (static_cast<ptrdiff_t>(rc) * width + xs + 16 * warp) * 32);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int c = lane + 32 * h, s = local + 8 * h;
                    if (s >= LEFT && s < LEFT + INNER && xs + s < width) {
                        if (natural_out) target[c] = tiles[c];
                        else target[c] = Quad32{{d[0][h], d[1][h], d[2][h], d[3][h]}};
                    }
                }
                if (natural_out) __syncwarp();
                if constexpr (POOL) {
                    // Pixel pairs (g, g + 1), g even, sit in lanes four apart; row pairs (rc - 1, rc), rc odd.
                    unsigned mean[4][2];
                    #pragma unroll
                    for (int q = 0; q < 4; ++q) {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) {
                            unsigned v = in0 || h ? d[q][h] : 0u;
                            if (h && !in1) v = 0u;
                            unsigned pair = bits(__hadd2(h2(v), h2(__shfl_xor_sync(0xffffffffu, v, 4))));
                            if (rc & 1) mean[q][h] = bits(__hmul2(__hadd2(h2(above[q][h]), h2(pair)), __float2half2_rn(0.25f)));
                            else above[q][h] = pair;
                        }
                    }
                    if (rc & 1) {
                        Quad32* low = reinterpret_cast<Quad32*>(pooled + (static_cast<ptrdiff_t>(rc / 2) * (width / 2) + (xs + 16 * warp) / 2) * 32);
                        if (natural_pool) {
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                #pragma unroll
                                for (int h = 0; h < 2; ++h) {
                                    if (!(g & 1)) put_word(tile + (g / 2 + 4 * h) * 32 + 8 * q + 2 * j, mean[q][h]);
                                }
                            }
                            __syncwarp();
                            int s = 16 * warp + 2 * (lane / 4);               // strip coordinate of this lane's chunk: pooled pixel lane / 4
                            if (s >= LEFT && s < LEFT + INNER && xs + s < width) low[lane] = tiles[lane];
                            __syncwarp();
                        } else {
                            // Lanes of even g hold pooled pixels g / 2 and g / 2 + 4, chunk j of each.
                            #pragma unroll
                            for (int h = 0; h < 2; ++h) {
                                const int s = local + 8 * h;
                                if (!(g & 1) && s >= LEFT && s < LEFT + INNER && xs + s < width) {
                                    low[(g / 2 + 4 * h) * 4 + j] = Quad32{{mean[0][h], mean[1][h], mean[2][h], mean[3][h]}};
                                }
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
}

// Dynamic shared memory of a launch of onepass32_h<WARPS, ...>: the natural-order tile (`order` bits 0, 1), or the
// smaller one of a pooled field in natural order (bit 4 with `pooled`), and the low rows of a MODE 0 merge (MODE 1
// keeps them in static memory).
inline int onepass32h_area(int warps, int order, bool pooled, bool merge, bool head) {
    return warps * ((order & 3 ? 1024 : pooled && (order & 16) ? 512 : 0) + (merge && !head ? 2 * 576 : 0));
}
