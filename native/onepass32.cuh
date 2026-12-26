// V1, 32-channel DWConv blocks in one pass (NATIVE N8, "next" item 1), for the SM89+ images.
//   mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16, FP16 accumulation, as fp8.cuh.
//
// One kernel runs a whole block (feed-forward, value projection, depthwise 3x3, output projection, both
// residuals) from a source state to a destination state. Nothing else touches global memory: the value field
// lives in a three-row ring in shared memory and the state between the stages of the block stays in registers.
// The passes that sat between the 32-channel blocks are stages of the same kernel (MODE and Merge32 below): the
// lift in front of `first`, the 2x2 pooling behind `first` and behind the encoder's second block, the bilinear
// merge in front of the decoder's first block and of `last`, and the head behind `last`. At 32 channels a frame
// is then six kernels and nothing else.
//
// Geometry: a CTA owns a vertical strip of PX = 16 * WARPS pixels, each warp 16 consecutive pixels of a row, and
// marches down `band` rows. The 3x3 convolution of a row needs the value of the rows above and below and of the
// neighbouring pixels, so a strip overlaps its neighbours by one pixel on each side and a band by one row above
// and below: the only redundant work is that halo ((PX / (PX - 2)) * ((band + 2) / band)). The result does not
// depend on the geometry (checked bit for bit with two band heights).
// Per step the CTA runs the feed-forward and the value projection of row y, then the convolution, the output
// projection and the residual of row y - 1.
//
// What this kernel is built around (all measured on the RTX 5060 Laptop GPU, swarm/n32/REPORT.md for round one,
// swarm/r2/n32/REPORT.md for round two, swarm/r3/n32/REPORT.md for round three):
// - Reading the B registers from global memory was the largest single cost of the first version, so no weight is
//   read from global memory in the row loop: every table is read once per CTA, into registers or shared memory.
// - Four CTAs of four warps on an SM: at most 128 registers a thread and 24 576 bytes of shared memory a CTA,
//   static and dynamic (the SM has 100 KB, the driver keeps 1 KB per CTA). Against three CTAs that is 5 % of a
//   kernel's time, against two 15 %. So the B fragments of expand (and of the project, or of the head) stay in
//   registers, the contract table, the taps and the value table are read from shared memory in the row loop, and
//   what only some launches need is dynamic shared memory (`launch_area`). The split is the measured one: all
//   weights in registers (three CTAs) and all weights in shared memory (four CTAs, 24 more loads a step) are both
//   slower. The register count is the compiler's: check it with -Xptxas -v after a change, and the CTAs per SM
//   with cudaOccupancyMaxActiveBlocksPerMultiprocessor.
// - What a step costs is its MMAs first (about 2 % of a kernel each), then its shared-memory loads and its FP16
//   arithmetic; integer and address instructions are nearly free (a hundred fewer a step changed nothing).
// - A global read that the next instruction needs stalls the warp for the whole latency of the memory: every row
//   (source state, low-resolution rows of the merge) is read one or two steps before its use and waits in
//   registers. This alone was 0.75 ms of a 10.7 ms frame.
// - A state between two of these kernels is stored in fragment order (fragment_channel32): it is read and
//   written as the accumulators themselves, without a shared tile. `order` says which ends are in that order.
// - Every remaining memory access is one 8- or 16-byte load or store per lane, contiguous across the warp.
//
// Register layout: the state is held as four accumulator tiles (tile q: row g and g + 8, columns 8q + 2j, +1).
// to_fragment() turns them into an E4M3 A fragment whose k order is the fixed permutation of fp8.cuh
// (slot 4j + e of each 16 holds column 2j + e for e < 2 and 8 + 2j + e - 2 otherwise). Every E4M3 operand of this
// kernel is in that order, the convolution result included, so all weight matrices behind the table are
// quantized with their K axis permuted and nothing is ever shuffled. The value ring holds the FP16 accumulators
// of the value projection as they are, still times the weight scale, which the taps carry instead.
//
// Fields outside the image read as zero: with no bias anywhere a zero state gives a zero value, which is exactly
// Conv2d(padding=1).

// Weights of one block as the kernel reads them: for each layer, entry (m, lane) holds the B registers of MMA m
// for that lane, {b0, b1} per term. Layers in the order expand (m = t * 4 + q, 16), contract (m = s * 4 + q, 16),
// value (m = q, 4), project (m = q, 4); pack_table32 writes one layer.
struct Block32 {
    const unsigned* table;
    // contract_inverse includes the factor c2 s the SiLU leaves out (s = expand_inverse, see the kernel).
    Half expand_inverse, contract_inverse, value_inverse, project_inverse;
    Half silu[5];                             // -4 / s, 4 / s, -s^2 / 16, s / 2, c2 s for s = expand_inverse; the kernel reads [1..3]
    const Half *ffn_gain, *attention_gain;
    const Half* taps;                         // FP16 [9][32]
    // HEAD kernels only: three 8-column tiles of one MMA each, one scale: (head * gain) for the state's first E4M3
    // term, (head * project) for the convolution, (head * gain) / 16 for the state's second term. Columns 0 to 3
    // are the head's four outputs, columns 4 to 7 the rounding error of the weights of columns 0 to 3.
    const unsigned* head_table;
    Half head_inverse;
    // LIFT kernels only: the lift over the 16 k of the compact feature field (features16.cuh), K padded to 32, two terms.
    const unsigned* lift_table;
    Half lift_inverse;
};

// Optional input stage of a block (MODE 0 and 1): the block's input is skip * skip_gain + up * up_gain, where the
// skip is `src` and `up` the 2x bilinear upsampling (align_corners=False) of `low`, FP16 [rows / 4][32]. This is
// the decoder's merge, done on the row as it is loaded, with the FP16 formula of up_merge_e4.
struct Merge32 {
    const Half* low;         // nullptr: no merge
    const Half* skip_gain;
    const Half* up_gain;     // nullptr: one
    // The skip is a 16-channel state (narrow16.cuh) and its gain a 32 x 16 matrix (kernels with NARROW): B registers of four
    // MMAs, {b0, b1} per (tile, lane). skip_gain then holds the matrix's inverse scale (times the run-time factor), 32 times.
    const unsigned* narrow = nullptr;
};

// Optional output stage of the head kernel (MODE 1): the compose of resample.cuh on the head's four channels as
// they leave the tile, instead of a head field and a kernel that reads it back. slot == nullptr: write the field.
// Measured slower than the separate kernel (its per-pixel reads stall the warp, REPORT.md): off unless
// NR_ONEPASS_COMPOSE=1.
struct Compose32 {
    const FrameData* slot;
    Geometry g;
    Conditioning control;
    const Half* warped;
    Half* history;
};

__device__ __forceinline__ void compose_pixel(FrameData frame, Geometry g, Conditioning control, const Half* projected,
                                              const Half* warped, Half* history, int x, int y);

// [n][k] -> [n][32], zero beyond k: a narrow matrix as one k step.
__global__ void pad_k32(const Half* input, Half* output, int n, int k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n * 32) output[i] = i % 32 < k ? input[(i / 32) * k + i % 32] : __float2half_rn(0.f);
}

// Channel at position i of a 32-channel state stored in fragment order: chunk m (16 bytes) of a pixel holds, for
// each of the four column tiles q, the two columns 8q + 2m, 8q + 2m + 1, which is what lane (g, j = m) of a warp
// holds of pixel g in its accumulators. A state in that order is read and written straight from the registers.
__host__ __device__ inline int fragment_channel32(int i) { return 8 * ((i % 8) / 2) + 2 * (i / 8) + i % 2; }

struct alignas(16) Quad32 { unsigned v[4]; };
struct alignas(8) Pair32 { unsigned v[2]; };

// Second E4M3 term of a weight as the first term's rounding error itself, not 16 times it as in fp8.cuh, so that
// both terms accumulate in the same register (no combining fma). Errors below 2^-6 of the scaled weight use E4M3
// subnormals: at worst 2^-10 against a largest weight of 16. Same layout as pack_e4m3.
__global__ void pack_second32(const Half* input, const Byte* first, Byte* second, int count, int k, float scale, bool permute) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= count) return;
    int p = i % k, q = p % 16, slot = q % 4;
    int source = permute ? p - q + (q / 4) * 2 + (slot < 2 ? slot : 6 + slot) : p;
    float target = __half2float(input[i - p + source]) * scale;
    float error = target - __half2float(low_half(f16pair(first[i])));
    second[i] = static_cast<Byte>(e4pair(pack(__float2half_rn(error), __float2half_rn(0.f))));
}

// Table entries of one weight matrix (E4M3 [n][k], optional second term): out[(m * 32 + lane) * 2 * terms + ...].
// m walks the MMAs in kernel order: step-major (contract: every column tile of a k step, then the next step) or
// tile-major.
__global__ void pack_table32(const Byte* first, const Byte* second, unsigned* out, int n, int k, bool step_major) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int terms = second ? 2 : 1, tiles = n / 8, steps = k / 32, words = 2 * terms;
    if (i >= tiles * steps * 32 * words) return;
    int word = i % words, lane = (i / words) % 32, m = i / (32 * words), term = word / 2, half = word % 2;
    int tile = step_major ? m % tiles : m / steps, s = step_major ? m / tiles : m % steps;
    const Byte* source = (term ? second : first) + static_cast<size_t>(8 * tile + lane / 4) * k + 32 * s + 16 * half + 4 * (lane % 4);
    out[i] = *reinterpret_cast<const unsigned*>(source);
}

template<int T>
__device__ __forceinline__ void mma_terms(unsigned (&d)[2], const unsigned (&a)[4], const unsigned (&b)[T][2]) {
    #pragma unroll
    for (int term = 0; term < T; ++term) mma32(d[0], d[1], a[0], a[1], a[2], a[3], b[term][0], b[term][1]);
}

// This lane's B registers of the M MMAs of one layer; returns the next layer's table.
template<int M, int T>
__device__ __forceinline__ const unsigned* load_weights(unsigned (&b)[M][T][2], const unsigned* table) {
    const unsigned* mine = table + (threadIdx.x % 32) * (2 * T);
    #pragma unroll
    for (int m = 0; m < M; ++m) {
        #pragma unroll
        for (int i = 0; i < 2 * T; ++i) b[m][i / 2][i % 2] = mine[m * 64 * T + i];
    }
    return table + M * 64 * T;
}

// TE, TC, TA: E4M3 terms of expand, of contract, and of value and project. Measured on real frames, the second
// term of expand buys nothing and the ones of value and project buy the most (REPORT.md).
// MODE 0: a plain block, state to state.
// MODE 1 (head): the block is `last`; instead of its 32-channel output the kernel writes the head's four channels
// (FP16 [rows][4]) to `dst`. The block's output is state * gain + project(convolution) and nothing but the head
// reads it, so the head is applied to the two operands the kernel holds as A fragments anyway: (head * gain) to
// the fragment of the state, (head * project) to the fragment of the convolution, on one accumulator
// (Block32::head_table). The 32-channel output, the project MMAs and the output's conversions do not exist. The
// state goes in as two E4M3 terms, so that the image is not quantized to a 3-bit mantissa on its way out; the
// convolution has one term, as it has for the project of every block.
// MODE 2 (pool): the block is `first`; besides its output the kernel writes the 2x2 average of it (the encoder's
// input, FP16 [rows / 4][32]) to `pooled`, bit for bit what the pooling kernel computes. `band` must be even.
// MODE 3 (lift and pool): as 2, and `src` is the compact feature field (E4M3 [rows][16], features16.cuh) instead
// of a state: the kernel applies the lift itself, the field being its A operand as stored.
// `order`: bit 0, the source state is in natural channel order (otherwise fragment order); bit 1, the same for the
// destination state and the pooled field; bit 2 (MODE 2, 3), the destination state is E4M3 bytes in fragment
// order; bit 3 (MODE 1), the source state is. 3 is the layout every other kernel of the engine reads and writes.
// `compose` (MODE 1): see Compose32.
// MODE 4: a plain block whose output is a state of 16 channels (narrow16.cuh), FP16 [rows][16]: the projection to them is applied to
// the two operands of the output, as MODE 1 applies the head: out = O [conv | q1(state) | q2(state)], three k steps of two tiles
// (Block32::head_table, head_inverse), the state being the one behind the feed-forward. No project MMAs, no residual.
// HT: hidden units of the feed-forward, in tiles of 32 (4: the model's 128). A calibration file whose contract
// weights end in zero columns (hidden units removed, tools: swarm/r4/prune) runs with the tiles that are left: the
// MMAs of the zero columns and of the hidden units nobody reads are not issued, and the output is bit for bit that
// of HT = 4 on the same file.
// NARROW (MODE 0 and 1 with a merge): `src` is a state of 16 channels, FP16 in MODE 0 (two E4M3 terms fill the 32 k), E4M3 in
// MODE 1 (the codes twice, against two-term weights), and Merge32::narrow the matrix that takes it to the 32 channels.
template<int WARPS, int TE, int TC, int TA, int MODE, int HT = 4, bool NARROW = false>
__global__ void onepass32_e4(const Half* src, Half* dst, Half* pooled, int width, int height, int band, Block32 w, Merge32 merge, int order, Compose32 compose) {
#if NR_HAS_E4
    constexpr bool HEAD = MODE == 1, POOL = MODE == 2 || MODE == 3, LIFT = MODE == 3, OUT16 = MODE == 4;
    // POOL pairs pixels (x, x + 1), x even, inside a warp: the strip then starts on an even x and writes 60 pixels.
    constexpr int PX = 16 * WARPS, LEFT = POOL ? 2 : 1, INNER = POOL ? PX - 4 : PX - 2, CELL = 64, STRIDE = (PX + 2) * CELL;
    constexpr bool MERGE = MODE < 2;                      // the merge is a run-time option of modes 0 and 1
    // What only some launches need is dynamic shared memory (onepass32_area gives its size), so that the others
    // fit four CTAs on an SM instead of three: a tile of one row of 16 pixels per warp, FP16 [16][32], for a state
    // in natural order and for the compose; then, for the merge of a MODE 0 block, the two rows of nine
    // low-resolution pixels per warp. Four CTAs fit when static and dynamic shared memory are at most 24 576 bytes
    // (the SM has 100 KB and the driver keeps 1 KB per CTA): ask cudaOccupancyMaxActiveBlocksPerMultiprocessor.
    extern __shared__ alignas(16) Byte launch_area[];
    __shared__ Quad32 lows_head[HEAD ? WARPS : 1][HEAD ? 2 : 1][HEAD ? 36 : 1];   // MODE 1 always merges: its rows are static
    __shared__ Quad32 gains[2][4];                        // skip and up gains
    __shared__ alignas(16) Byte ring[3][STRIDE];          // value rows, FP16 accumulators as they are: pixel p, lane j at (p + 1) * 64 + 16j
    // The contract table and the taps are read from shared memory in the row loop, and in MODE 0 and 1 the value
    // table too (SHARED_AV: 1 value, 2 value and project): with that the compiler keeps each of the three one-term
    // kernels at 128 registers a thread, which four CTAs on an SM need (ptxas -v; MODE 3 gets there with the value
    // table in registers and goes to 132 without). Two-term kernels (no calibration file) stay at three CTAs.
    constexpr int SHARED_AV = HEAD ? 1 : LIFT ? 0 : 1;
    // The merge's horizontal interpolation is kept in registers from one row to the next where it pays (`last`);
    // in MODE 0 those 16 registers would cost every block its fourth CTA for the sake of one merge.
    constexpr bool CACHED = HEAD;
    constexpr bool HEAD_FINE = true;                      // the head reads the state as two E4M3 terms
    constexpr int V0 = 4 * HT * 64 * TC, P0 = V0 + 4 * 64 * TA, WORDS = SHARED_AV == 0 ? V0 : SHARED_AV == 1 || HEAD ? P0 : P0 + 4 * 64 * TA;
    __shared__ alignas(16) unsigned contract_table[WORDS];
    __shared__ Quad32 lift_weights[LIFT ? 4 * 32 : 1];     // LIFT: the lift table, {b0, b1} of both terms per (tile, lane)
    __shared__ Pair32 narrow_table[NARROW ? 4 * 32 : 1];
    __shared__ Quad32 taps[9][4];                         // [tap][j]: the lane's two columns of each of the four tiles, times the value scale
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const int local = 16 * warp + g;                                   // strip coordinate of this lane's first pixel
    const int xs = static_cast<int>(blockIdx.x) * INNER - LEFT;           // field x of strip coordinate 0
    const int y0 = (order >> 8) + static_cast<int>(blockIdx.y) * band;   // order >> 8: first row of this launch (a field split into launches)
    const bool in0 = xs + local >= 0 && xs + local < width;
    const bool in1 = xs + local + 8 >= 0 && xs + local + 8 < width;
    const bool natural_in = order & 1, natural_out = order & 2;
    const bool e4_out = order & 4, e4_in = order & 8;   // E4M3 state (fragment order): written by MODE 2 and 3, read by MODE 1
    unsigned BE[4 * HT][TE][2], BV[4][TA][2], BP[4][TA][2], BH[3][1][2], BO[6][1][2];
    const unsigned* next = load_weights<4 * HT, TE>(BE, w.table);
    for (int i = threadIdx.x; i < WORDS / 4; i += blockDim.x) {
        reinterpret_cast<Quad32*>(contract_table)[i] = reinterpret_cast<const Quad32*>(next)[i];
    }
    next += 4 * HT * 64 * TC;
    const bool tiled = natural_in || natural_out || (HEAD && compose.slot);
    Quad32 (*const tiles)[64] = reinterpret_cast<Quad32(*)[64]>(launch_area);
    Quad32 (*const lows)[2][36] = HEAD ? reinterpret_cast<Quad32(*)[2][36]>(lows_head) : reinterpret_cast<Quad32(*)[2][36]>(launch_area + (tiled ? WARPS * 1024 : 0));
    if constexpr (LIFT) {
        for (int i = threadIdx.x; i < 4 * 32; i += blockDim.x) lift_weights[i] = reinterpret_cast<const Quad32*>(w.lift_table)[i];
    }
    const Quad32* const lift_mine = lift_weights + (LIFT ? lane : 0);
    if constexpr (NARROW) {
        for (int i = threadIdx.x; i < 4 * 32; i += blockDim.x) narrow_table[i] = reinterpret_cast<const Pair32*>(merge.narrow)[i];
    }
    if (threadIdx.x < 36) {
        Quad32 tap;
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            tap.v[q] = bits(__hmul2(h2(word(w.taps + (threadIdx.x / 4) * 32 + 8 * q + 2 * (threadIdx.x % 4))), both(w.value_inverse)));
        }
        taps[threadIdx.x / 4][threadIdx.x % 4] = tap;
    }
    if constexpr (SHARED_AV < 1) load_weights<4, TA>(BV, next);
    next += 4 * 64 * TA;
    if constexpr (SHARED_AV < 2 && !HEAD && !OUT16) load_weights<4, TA>(BP, next);
    if constexpr (OUT16) load_weights<6, 1>(BO, w.head_table);
    if constexpr (HEAD) load_weights<3, 1>(BH, w.head_table);
    unsigned out_keep[2][2] = {};                                      // OUT16: the same for its two tiles
    unsigned head_keep[2] = {0u, 0u};                                  // HEAD: the head of the previous row's state
    FrameData frame{};
    if constexpr (HEAD) {
        if (compose.slot) frame = *compose.slot;
    }
    unsigned fg[4], ag[4], keep[4][2], above[POOL ? 4 : 1][2] = {};
    if constexpr (MERGE) {
        if (merge.low) {
            for (int i = threadIdx.x; i < 32; i += blockDim.x) {
                const int channel = natural_in ? i : fragment_channel32(i);
                reinterpret_cast<Half*>(gains[0])[i] = merge.skip_gain[channel];
                reinterpret_cast<Half*>(gains[1])[i] = merge.up_gain ? merge.up_gain[channel] : __float2half_rn(1.f);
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
    // SiLU on the accumulator as it is: with x = s d (s the inverse weight scale, a power of two),
    // x (c2 + t (c0 + c1 |t|)), t = clamp(x, -4, 4), is d (c2 s + u (c0 s^2 + c1 s^3 |u|)), u = clamp(d, -4 / s, 4 / s).
    // The model's constants are c0 = c2 / 2 and c1 = -c2 / 16 exactly, so this is
    //   c2 s (d + |d| u (s / 2 - (s^2 / 16) u)),  u = min(|d|, 4 / s):
    // four instructions per pair of values instead of five, the factor c2 s going into the contract's inverse scale
    // (Block32::silu, set by the engine). The hidden activation is then E4M3 of silu / (c2 s) instead of silu.
    const __half2 silu_high = both(w.silu[1]), silu_c1 = both(w.silu[2]), silu_c0 = both(w.silu[3]);
    const __half2 contract_inverse = both(w.contract_inverse);
    const __half2 project_inverse = both(w.project_inverse);
    Half* tile = reinterpret_cast<Half*>(tiles[warp]);
    const unsigned* const contract_mine = contract_table + lane * 2 * TC;
    const Quad32* const taps_mine = &taps[0][j];
    Byte* const cell = ring[0] + ((local + 1) * 4 + j) * (CELL / 4);             // this lane's eight channels (16 bytes) of its first pixel
    // The source row of step s + 1 is read at the top of step s and waits in registers while step s computes:
    // the kernel was bound by the latency of that read, not by its instructions (swarm/r2/n32/REPORT.md).
    // LIFT: the field is 16 bytes per pixel, the lift's A operand itself (features16.cuh): a lane reads its four
    // k of row g and of row g + 8 as two words.
    constexpr int CHUNKS = 2, FIELD = LIFT ? 8 : 32;
    Quad32 ahead[CHUNKS];
    auto fetch = [&](int y) {
        const Half* origin = src + (static_cast<ptrdiff_t>(y) * width + xs + 16 * warp) * (NARROW ? (HEAD ? 8 : 16) : HEAD && e4_in ? FIELD / 2 : FIELD);
        #pragma unroll
        for (int i = 0; i < CHUNKS; ++i) {
            const int p = xs + local + 8 * i;
            ahead[i] = Quad32{};
            if (y >= 0 && y < height && p >= 0 && p < width) {
                if constexpr (LIFT || (NARROW && HEAD)) ahead[i].v[0] = reinterpret_cast<const unsigned*>(origin)[lane + 32 * i];
                else if constexpr (NARROW) {
                    const Pair32 values = reinterpret_cast<const Pair32*>(origin)[lane + 32 * i];
                    ahead[i].v[0] = values.v[0];
                    ahead[i].v[1] = values.v[1];
                }
                else if (HEAD && e4_in) {
                    const Pair32 codes = reinterpret_cast<const Pair32*>(origin)[lane + 32 * i];
                    ahead[i].v[0] = codes.v[0];
                    ahead[i].v[1] = codes.v[1];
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
    Quad32 cached_top[CHUNKS] = {}, cached_step[CHUNKS] = {};   // of the cached pair of low rows: the upper one, lower - upper
    auto fetch_low = [&](int n) {
        const Half* line = merge.low + static_cast<ptrdiff_t>(min(max(n, 0), sh - 1)) * sw * 32;
        low_ahead = reinterpret_cast<const Quad32*>(line + min(max(first_low + lane / 4, 0), sw - 1) * 32)[lane % 4];
        if (lane < 16) low_ahead9 = word(line + min(max(first_low + 8, 0), sw - 1) * 32 + 2 * lane);
    };
    auto keep_low = [&](int n) {
        lows[warp][n & 1][lane] = low_ahead;
        if (lane < 16) reinterpret_cast<unsigned*>(lows[warp][n & 1] + 32)[lane] = low_ahead9;
    };
    if constexpr (MERGE) {
        if (merge.low) {
            low_have = ((y0 - 2) >> 1) + 1;
            fetch_low(low_have - 1);
            keep_low(low_have - 1);
            fetch_low(low_have);
            keep_low(low_have);
            fetch_low(low_have + 1);
        }
    }
    __syncthreads();                                                   // contract table and taps are in place
    for (int step = 0; step < band + 2; ++step) {
        const int y = y0 - 1 + step;                                   // feed-forward row; the convolution is on y - 1
        unsigned x[4][2];
        Quad32 row[CHUNKS];
        #pragma unroll
        for (int i = 0; i < CHUNKS; ++i) {
            row[i] = ahead[i];
            if (HEAD && !NARROW && e4_in) row[i] = Quad32{{f16pair(ahead[i].v[0]), f16pair(ahead[i].v[0] >> 16), f16pair(ahead[i].v[1]), f16pair(ahead[i].v[1] >> 16)}};
        }
        if constexpr (NARROW) {
            // The 16-channel skip to the block's 32 channels, in the channel order of the merge (the matrix's rows are).
            unsigned code[4];
            #pragma unroll
            for (int i = 0; i < 2; ++i) {
                if constexpr (HEAD) code[i] = code[2 + i] = row[i].v[0];
                else {
                    const unsigned lo = e4pair(row[i].v[0]), hi = e4pair(row[i].v[1]);
                    const __half2 sixteen = __float2half2_rn(16.f);
                    code[i] = lo | hi << 16;
                    code[2 + i] = e4pair(bits(__hmul2(__hsub2(h2(row[i].v[0]), h2(f16pair(lo))), sixteen))) |
                                  e4pair(bits(__hmul2(__hsub2(h2(row[i].v[1]), h2(f16pair(hi))), sixteen))) << 16;
                }
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                const Pair32 b = narrow_table[q * 32 + lane];
                unsigned wide[2] = {0u, 0u};
                mma32(wide[0], wide[1], code[0], code[1], code[2], code[3], b.v[0], b.v[1]);
                row[0].v[q] = wide[0];
                row[1].v[q] = wide[1];
            }
        }
        if (step <= band) fetch(y + 1);
        if constexpr (MERGE) {
            if (merge.low && ((y - 1) >> 1) + 1 > low_have) {
                keep_low(++low_have);
                fetch_low(low_have + 1);
            }
        }
        if (y >= 0 && y < height) {
            if constexpr (LIFT) {
                // The lift: 16 k of features (two E4M3 terms of the colours side by side, features16.cuh) against
                // two-term weights. The 16 features fill half of an MMA's 32 k, so the same 16 codes go in again as
                // k 16 to 31, against the second term of the weights: one MMA per column tile, four for the lift,
                // with the products of the two chained MMAs it replaces.
                const __half2 lift_inverse = both(w.lift_inverse);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const Quad32 b = lift_mine[q * 32];
                    x[q][0] = x[q][1] = 0;
                    mma32(x[q][0], x[q][1], row[0].v[0], row[1].v[0], row[0].v[0], row[1].v[0], b.v[0], b.v[2]);
                    x[q][0] = scaled(x[q][0], lift_inverse);
                    x[q][1] = scaled(x[q][1], lift_inverse);
                }
            } else {
                if constexpr (MERGE) {
                    if (merge.low) {
                        // Output pixel X reads low pixels (X - 1) >> 1 and the next one with weight 1/4 (X odd) or
                        // 3/4 (X even), clamped to the field: the same for rows. This warp's first pixel is odd.
                        // The merge is channel by channel, on the 16-byte chunks as they were read: skip, low and
                        // gains are in the same channel order.
                        // Rows 2r + 1 and 2r + 2 read the same two low rows r and r + 1 at the same columns: with
                        // CACHED the horizontal interpolation and the gain are done once for the pair and wait in
                        // registers (the result is the same either way).
                        const int low_row = (y - 1) >> 1;
                        const Quad32 skip_gain = gains[0][j];
                        Quad32 fresh_top[CHUNKS], fresh_step[CHUNKS];
                        Quad32 (&merge_top)[CHUNKS] = CACHED ? cached_top : fresh_top;
                        Quad32 (&merge_step)[CHUNKS] = CACHED ? cached_step : fresh_step;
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
                                    __half2 top = __hfma2(fx, __hsub2(h2(b.v[n]), h2(a.v[n])), h2(a.v[n]));
                                    __half2 bottom = __hfma2(fx, __hsub2(h2(f.v[n]), h2(e.v[n])), h2(e.v[n]));
                                    __half2 step = __hsub2(bottom, top);
                                    if (merge.up_gain) {
                                        top = __hmul2(top, h2(up_gain.v[n]));
                                        step = __hmul2(step, h2(up_gain.v[n]));
                                    }
                                    merge_top[i].v[n] = bits(top);
                                    merge_step[i].v[n] = bits(step);
                                }
                            }
                        }
                        const __half2 fy = __float2half2_rn(y & 1 ? 0.25f : 0.75f);
                        #pragma unroll
                        for (int i = 0; i < CHUNKS; ++i) {
                            const int p = xs + local + 8 * i;
                            #pragma unroll
                            for (int n = 0; n < 4; ++n) {
                                const __half2 up = __hfma2(fy, h2(merge_step[i].v[n]), h2(merge_top[i].v[n]));
                                row[i].v[n] = p >= 0 && p < width ? bits(__hfma2(h2(row[i].v[n]), h2(skip_gain.v[n]), up)) : 0u;
                            }
                        }
                    }
                }
                if (natural_in) {
                    #pragma unroll
                    for (int i = 0; i < CHUNKS; ++i) tiles[warp][lane + 32 * i] = row[i];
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
        unsigned a[4], H[HT][4], d[4][2];
        to_fragment(a, x);
        #pragma unroll
        for (int t = 0; t < HT; ++t) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                d[q][0] = d[q][1] = 0;
                mma_terms<TE>(d[q], a, BE[t * 4 + q]);
            }
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const __half2 v = h2(d[q][h]), size = __habs2(v), u = __hmin2(size, silu_high);
                    d[q][h] = bits(__hfma2(size, __hmul2(u, __hfma2(silu_c1, u, silu_c0)), v));
                }
            }
            to_fragment(H[t], d);
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) d[q][0] = d[q][1] = 0;
        #pragma unroll
        for (int s = 0; s < HT; ++s) {
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                unsigned b[TC][2];
                #pragma unroll
                for (int i = 0; i < 2 * TC; ++i) b[i / 2][i % 2] = contract_mine[(s * 4 + q) * 64 * TC + i];
                mma_terms<TC>(d[q], H[s], b);
            }
        }
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            x[q][0] = bits(__hfma2(h2(x[q][0]), h2(fg[q]), __hmul2(h2(d[q][0]), contract_inverse)));
            x[q][1] = bits(__hfma2(h2(x[q][1]), h2(fg[q]), __hmul2(h2(d[q][1]), contract_inverse)));
        }
        to_fragment(a, x);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            d[q][0] = d[q][1] = 0;
            if constexpr (SHARED_AV >= 1) {
                unsigned b[TA][2];
                #pragma unroll
                for (int i = 0; i < 2 * TA; ++i) b[i / 2][i % 2] = contract_mine[V0 + q * 64 * TA + i + (TA - TC) * 2 * lane];
                mma_terms<TA>(d[q], a, b);
            } else mma_terms<TA>(d[q], a, BV[q]);
        }
        // HEAD: the block's output is state * gain + project(convolution) and only the head reads it, so the head is
        // applied to the two operands the kernel holds as A fragments anyway: head * gain on this fragment of the
        // state (kept one step, like the state itself), head * project on the fragment of the convolution below,
        // chained on the same accumulator. No 32-channel output and no project MMAs.
        unsigned head_state[2] = {0u, 0u}, out_state[2][2] = {};
        if constexpr (OUT16) {
            const __half2 sixteen = __float2half2_rn(16.f);
            unsigned rest[4][2], fine[4];
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) rest[q][h] = bits(__hmul2(__hsub2(h2(x[q][h]), h2(f16pair(e4pair(x[q][h])))), sixteen));
            }
            to_fragment(fine, rest);
            #pragma unroll
            for (int q = 0; q < 2; ++q) {
                mma_terms<1>(out_state[q], a, BO[2 + q]);
                mma_terms<1>(out_state[q], fine, BO[4 + q]);
            }
        }
        if constexpr (HEAD) {
            mma_terms<1>(head_state, a, BH[0]);
            if constexpr (HEAD_FINE) {
                // The state as two E4M3 terms: what its first term left out, times 16, against (head * gain) / 16.
                // Round two measured the output 2.5e-6 to 3.3e-6 of MSE away with one term.
                unsigned rest[4][2], fine[4];
                const __half2 sixteen = __float2half2_rn(16.f);
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) rest[q][h] = bits(__hmul2(__hsub2(h2(x[q][h]), h2(f16pair(e4pair(x[q][h])))), sixteen));
                }
                to_fragment(fine, rest);
                mma_terms<1>(head_state, fine, BH[2]);
            }
        }
        // The value row goes to the ring as the accumulators themselves (FP16, still times the weight scale, which
        // the taps carry): no conversion on the way in or in the nine taps.
        const int slot = (y + 3) % 3;                                  // ring row of y; y - 1 and y - 2 are the two others
        const int slot_above = slot == 2 ? 0 : slot + 1, slot_below = slot == 0 ? 2 : slot - 1;   // rows y - 2 and y - 1
        *reinterpret_cast<Quad32*>(cell + slot * STRIDE) = Quad32{{d[0][0], d[1][0], d[2][0], d[3][0]}};
        *reinterpret_cast<Quad32*>(cell + slot * STRIDE + 8 * CELL) = Quad32{{d[0][1], d[1][1], d[2][1], d[3][1]}};
        __syncthreads();
        const int rc = y - 1;                                          // convolution and output row
        if (step >= 2 && rc < height) {
            // Depthwise 3x3 (FP16 taps and accumulation), straight into the projection's A fragment.
            __half2 sum[2][4];
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) sum[h][n] = __float2half2_rn(0.f);
            }
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                const Byte* line = cell + (dy == 1 ? slot : dy == 0 ? slot_below : slot_above) * STRIDE;   // row rc + dy = y - 1 + dy
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    const Quad32 tap_row = taps_mine[((dy + 1) * 3 + dx + 1) * 4];
                    const unsigned* tap = tap_row.v;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        Quad32 v = *reinterpret_cast<const Quad32*>(line + (8 * h + dx) * CELL);
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) sum[h][n] = __hfma2(h2(tap[n]), h2(v.v[n]), sum[h][n]);
                    }
                }
            }
            #pragma unroll
            for (int h = 0; h < 2; ++h) {
                a[h] = e4pair(bits(sum[h][0])) | e4pair(bits(sum[h][1])) << 16;
                a[h + 2] = e4pair(bits(sum[h][2])) | e4pair(bits(sum[h][3])) << 16;
            }
            if constexpr (HEAD) {
                // Columns 4 to 7 of the head tile hold the rounding error of the weights of columns 0 to 3 (the
                // second E4M3 term in the columns a 4 x 32 matrix leaves free): lanes j = 2, 3 hold them.
                unsigned out[2] = {head_keep[0], head_keep[1]};
                mma_terms<1>(out, a, BH[1]);
                #pragma unroll
                for (int h = 0; h < 2; ++h) out[h] = bits(__hadd2(h2(out[h]), h2(__shfl_down_sync(0xffffffffu, out[h], 2))));
                // Lanes j = 0, 1 hold channels 2j, 2j + 1 of pixels g and g + 8. The run-time intensity scales the
                // three colour channels here or in the compose; `head_inverse` is the one scale of all four.
                const __half2 head_inverse = both(w.head_inverse);
                out[0] = bits(__hmul2(h2(out[0]), head_inverse));
                out[1] = bits(__hmul2(h2(out[1]), head_inverse));
                if (compose.slot) {
                    if (j < 2) {
                        put_word(tile + g * 4 + 2 * j, out[0]);
                        put_word(tile + (g + 8) * 4 + 2 * j, out[1]);
                    }
                    __syncwarp();
                    // One lane per pixel of the row: lanes 0 to 15.
                    const int s = 16 * warp + lane;
                    if (lane < 16 && s >= LEFT && s < LEFT + INNER && xs + s < compose.g.width && rc < compose.g.height) {
                        compose_pixel(frame, compose.g, compose.control, tile + lane * 4, compose.warped, compose.history, xs + s, rc);
                    }
                    __syncwarp();
                } else if (j < 2) {
                    Half* target = dst + (static_cast<ptrdiff_t>(rc) * width + xs + local) * 4 + 2 * j;
                    #pragma unroll
                    for (int h = 0; h < 2; ++h) {
                        const int s = local + 8 * h;
                        if (s >= LEFT && s < LEFT + INNER && xs + s < width) put_word(target + 32 * h, out[h]);
                    }
                }
            } else if constexpr (OUT16) {
                const __half2 out_inverse = both(w.head_inverse);
                #pragma unroll
                for (int q = 0; q < 2; ++q) {
                    mma_terms<1>(out_keep[q], a, BO[q]);
                    out_keep[q][0] = scaled(out_keep[q][0], out_inverse);
                    out_keep[q][1] = scaled(out_keep[q][1], out_inverse);
                }
                Pair32* target = reinterpret_cast<Pair32*>(dst + (static_cast<ptrdiff_t>(rc) * width + xs + 16 * warp) * 16);
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int s = local + 8 * h;
                    if (s >= LEFT && s < LEFT + INNER && xs + s < width) target[lane + 32 * h] = Pair32{{out_keep[0][h], out_keep[1][h]}};
                }
            } else {
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    d[q][0] = d[q][1] = 0;
                    if constexpr (SHARED_AV >= 2) {
                        unsigned b[TA][2];
                        #pragma unroll
                        for (int i = 0; i < 2 * TA; ++i) b[i / 2][i % 2] = contract_mine[P0 + q * 64 * TA + i + (TA - TC) * 2 * lane];
                        mma_terms<TA>(d[q], a, b);
                    } else mma_terms<TA>(d[q], a, BP[q]);
                }
                #pragma unroll
                for (int q = 0; q < 4; ++q) {
                    d[q][0] = bits(__hfma2(h2(keep[q][0]), h2(ag[q]), __hmul2(h2(d[q][0]), project_inverse)));
                    d[q][1] = bits(__hfma2(h2(keep[q][1]), h2(ag[q]), __hmul2(h2(d[q][1]), project_inverse)));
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
                        if (natural_out) target[c] = tiles[warp][c];
                        else if (POOL && e4_out) {
                            reinterpret_cast<Pair32*>(dst + (static_cast<ptrdiff_t>(rc) * width + xs + 16 * warp) * 16)[c] = Pair32{{e4pair(d[0][h]) | e4pair(d[1][h]) << 16, e4pair(d[2][h]) | e4pair(d[3][h]) << 16}};
                        } else target[c] = Quad32{{d[0][h], d[1][h], d[2][h], d[3][h]}};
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
                        if (natural_out) {
                            #pragma unroll
                            for (int q = 0; q < 4; ++q) {
                                #pragma unroll
                                for (int h = 0; h < 2; ++h) {
                                    if (!(g & 1)) put_word(tile + (g / 2 + 4 * h) * 32 + 8 * q + 2 * j, mean[q][h]);
                                }
                            }
                            __syncwarp();
                            int s = 16 * warp + 2 * (lane / 4);               // strip coordinate of this lane's chunk: pooled pixel lane / 4
                            if (s >= LEFT && s < LEFT + INNER && xs + s < width) low[lane] = tiles[warp][lane];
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
        #pragma unroll
        for (int q = 0; q < 2; ++q) { out_keep[q][0] = out_state[q][0]; out_keep[q][1] = out_state[q][1]; }
        head_keep[0] = head_state[0];
        head_keep[1] = head_state[1];
    }
#endif
}
// Dynamic shared memory of a launch of onepass32_e4<WARPS, ...> (its `launch_area`): pass it as the launch's third
// argument. `head`: MODE 1, whose ring of low rows is static.
inline int onepass32_area(int warps, bool natural_or_compose, bool merge, bool head = false) {
    return warps * ((natural_or_compose ? 1024 : 0) + (merge && !head ? 2 * 576 : 0));
}
