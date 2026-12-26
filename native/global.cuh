// Global blocks (1024 channels) without cuBLAS: V1 kernels for the SM89+ images, in the style of fp8.cuh.
//   global_gemm_e4<..., MODE>   one dense layer over all tokens, E4M3 operands and weights,
//                               mma.sync.aligned.m16n8k32.row.col.f16.e4m3.e4m3.f16, FP16 accumulation,
//                               with the layer's epilogue fused (SiLU, residual, QKV normalization)
//   global_attention_e4         global attention of one head: Q.K, weights, P.V with the same instruction; the
//                               weights leave the Q.K accumulators as the A fragment of P.V (no memory)
//
// The field is small here (540 tokens at 1080p) and the weights are large (12 MB of E4M3 per block), so the
// GEMM is a tiled one: a CTA stages BK bytes of k of its A rows and of its weight rows in shared memory
// (cp.async, two buffers, so the next bytes arrive while the MMAs run), and every warp runs MT x NT
// accumulator tiles on them through ldmatrix.
//
// Formats:
// - The residual state stays FP16 in global memory (1 MB); an E4M3 image of it is kept next to it as the A
//   operand of `expand` and `qkv`. Hidden (4096 wide) and attention result: E4M3 bytes.
// - Every E4M3 activation written here has its columns in fragment order within each 16 (fp8.cuh header:
//   0 1 8 9 | 2 3 10 11 | 4 5 12 13 | 6 7 14 15), so that two neighbouring accumulator tiles are stored as one
//   32-bit word. The K axis of the weights is permuted to match when they are quantized (`permute`).
// - Q and K: E4M3 [head][token][32], normalized, both in that same column order (the dot product does not care).
//   V: E4M3 [head][32][token] of v / 16, transposed because it is the B operand of P.V, tokens in fragment order.

enum { GLOBAL_EXPAND, GLOBAL_CONTRACT, GLOBAL_QKV, GLOBAL_PROJECT };

struct GlobalArgs {
    Byte* out8;               // expand: hidden [rows][N]; contract, project: E4M3 image of the new state
    Half* state;              // contract, project: FP16 state [rows][N]
    const Half* gain;         // contract, project: residual gain [N]
    Byte *q, *k, *vt;         // qkv
    const Half* temperature;  // qkv: [heads]
    int padded;               // qkv: token count rounded up to 32 (row count of q, k; row length of vt)
};

// fragment_slot(i), the position of column (or token) `i` in fragment order, is defined in window_e4.cuh.

// FP16 [count] in natural order -> E4M3 in fragment order. One thread per output word.
__global__ void global_state_e4(const Half* input, Byte* output, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (4 * i >= count) return;
    int group = i / 4, j = i % 4;
    *reinterpret_cast<unsigned*>(output + 4 * i) =
        e4pair(word(input + 16 * group + 2 * j)) | e4pair(word(input + 16 * group + 8 + 2 * j)) << 16;
}

// Two B fragments (two neighbouring 8-column tiles) of the 32 k at byte `k` of a [..][stride] byte tile.
__device__ __forceinline__ void load_weights8(unsigned (&b)[4], const Byte* tile, int stride, int k) {
    int lane = threadIdx.x % 32, matrix = lane / 8;
    const Byte* p = tile + (lane % 8 + (matrix >> 1) * 8) * stride + k + (matrix & 1) * 16;
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(b[0]), "=r"(b[1]), "=r"(b[2]), "=r"(b[3]) : "r"(address));
}

__device__ __forceinline__ void copy16(Byte* shared, const Byte* global) {
#if NR_HAS_E4
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(shared));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(address), "l"(global) : "memory");
#endif
}

// y[rows][N] = a[rows][K] . w[N][K]^T. CTA: WM x WN warps, each 16*MT rows by 8*NT columns (NT: 4 or 8).
// Dynamic shared memory: global_gemm_bytes<...>.
template<int WM, int WN, int MT, int NT, int BK>
constexpr int global_gemm_bytes = 2 * (WM * MT * 16 + WN * NT * 8) * (BK + 16);

template<int WM, int WN, int MT, int NT, int BK, int MODE>
__global__ void global_gemm_e4(const Byte* a, int rows, int K, int N, QW w, GlobalArgs p) {
#if NR_HAS_E4
    constexpr int BM = WM * MT * 16, BN = WN * NT * 8, THREADS = WM * WN * 32;
    constexpr int SK = BK + 16;   // row stride in shared memory: 16 bytes of skew keep ldmatrix off one bank
    constexpr int BUFFER = (BM + BN) * SK;
    extern __shared__ alignas(16) Byte global_gemm_tiles[];
#ifdef NR_PROBE_EMPTY
    if (rows > 0) return;
#endif
    int tid = threadIdx.x, warp = tid / 32, lane = tid % 32, g = lane / 4, j = lane % 4;
    int wm = warp / WN, wn = warp % WN;
    int row0 = blockIdx.y * BM, col0 = blockIdx.x * BN;
    int wrow = row0 + wm * MT * 16, wcol = col0 + wn * NT * 8;
    int valid = (rows - wrow + 15) / 16;   // row tiles of this warp that hold tokens
    const Byte* ag = a + static_cast<size_t>(row0) * K;
    const Byte* bg = w.w + static_cast<size_t>(col0) * K;
    unsigned acc[MT][NT][2];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        #pragma unroll
        for (int n = 0; n < NT; ++n) acc[m][n][0] = acc[m][n][1] = 0;
    }
    auto stage = [&](int k0, Byte* buffer) {
        #pragma unroll 2
        for (int i = tid; i < BM * (BK / 16); i += THREADS) {
            int r = i / (BK / 16), c = i % (BK / 16);
            if (row0 + r < rows) copy16(buffer + r * SK + 16 * c, ag + static_cast<size_t>(r) * K + k0 + 16 * c);
        }
        #pragma unroll 2
        for (int i = tid; i < BN * (BK / 16); i += THREADS) {
            int r = i / (BK / 16), c = i % (BK / 16);
            copy16(buffer + (BM + r) * SK + 16 * c, bg + static_cast<size_t>(r) * K + k0 + 16 * c);
        }
        asm volatile("cp.async.commit_group;");
    };
    stage(0, global_gemm_tiles);
    for (int k0 = 0; k0 < K; k0 += BK) {
        int parity = (k0 / BK) & 1;
        asm volatile("cp.async.wait_group 0;");
        __syncthreads();   // this chunk is in, and every warp has left the other buffer
#ifndef NR_PROBE_NOSTAGE
        if (k0 + BK < K) stage(k0 + BK, global_gemm_tiles + (1 - parity) * BUFFER);
#endif
        const Byte* ta = global_gemm_tiles + parity * BUFFER + wm * MT * 16 * SK;
        const Byte* tb = global_gemm_tiles + parity * BUFFER + (BM + wn * NT * 8) * SK;
        if (valid > 0) {
            #pragma unroll
            for (int s = 0; s < BK / 32; ++s) {
                unsigned b[NT / 2][4];
                #pragma unroll
                for (int n = 0; n < NT / 2; ++n) load_weights8(b[n], tb + n * 16 * SK, SK, 32 * s);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    if (m < valid) {
                        unsigned x[4];
                        load_fragment8(x, ta + m * 16 * SK, SK, 32 * s);
                        #pragma unroll
                        for (int n = 0; n < NT / 2; ++n) {
                            mma32(acc[m][2 * n][0], acc[m][2 * n][1], x[0], x[1], x[2], x[3], b[n][0], b[n][1]);
                            mma32(acc[m][2 * n + 1][0], acc[m][2 * n + 1][1], x[0], x[1], x[2], x[3], b[n][2], b[n][3]);
                        }
                    }
                }
            }
        }
    }
#ifdef NR_PROBE_NOEPI
    if (acc[0][0][0] != 0x12345678u) return;
#endif
    // Epilogue. Lane (g, j) holds columns 8n + 2j and 8n + 2j + 1 of rows g and g + 8 of each tile: tiles 2u and
    // 2u + 1 make the 32-bit word at byte 16u + 4j of the row, in fragment order.
    __half2 inverse = both(w.inverse);
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            int row = wrow + m * 16 + g + 8 * h;
            bool live = row < rows;
            if constexpr (MODE == GLOBAL_EXPAND) {
                #pragma unroll
                for (int u = 0; u < NT / 2; ++u) {
                    unsigned codes = e4pair(silu2(scaled(acc[m][2 * u][h], inverse))) |
                                     e4pair(silu2(scaled(acc[m][2 * u + 1][h], inverse))) << 16;
                    if (live) *reinterpret_cast<unsigned*>(p.out8 + static_cast<size_t>(row) * N + wcol + 16 * u + 4 * j) = codes;
                }
            } else if constexpr (MODE == GLOBAL_CONTRACT || MODE == GLOBAL_PROJECT) {
                #pragma unroll
                for (int u = 0; u < NT / 2; ++u) {
                    if (live) {
                        int col = wcol + 16 * u + 2 * j;
                        Half* cell = p.state + static_cast<size_t>(row) * N + col;
                        unsigned y0 = bits(__hfma2(h2(word(cell)), h2(word(p.gain + col)), __hmul2(h2(acc[m][2 * u][h]), inverse)));
                        unsigned y1 = bits(__hfma2(h2(word(cell + 8)), h2(word(p.gain + col + 8)), __hmul2(h2(acc[m][2 * u + 1][h]), inverse)));
                        put_word(cell, y0);
                        put_word(cell + 8, y1);
                        *reinterpret_cast<unsigned*>(p.out8 + static_cast<size_t>(row) * N + wcol + 16 * u + 4 * j) =
                            e4pair(y0) | e4pair(y1) << 16;
                    }
                }
            } else {
                // Four tiles are one head of q, k or v: the 32 columns of a row sit in four lanes.
                #pragma unroll
                for (int group = 0; group < NT / 4; ++group) {
                    int channels = N / 3, part = wcol / channels, head = (wcol % channels) / 32 + group;
                    unsigned v[4];
                    float squares = 0.f;
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        v[n] = scaled(acc[m][4 * group + n][h], inverse);
                        float2 f = __half22float2(h2(v[n]));
                        squares += f.x * f.x + f.y * f.y;
                    }
                    squares += __shfl_xor_sync(0xffffffffu, squares, 1);
                    squares += __shfl_xor_sync(0xffffffffu, squares, 2);
                    if (part == 2) {
                        Byte* base = p.vt + static_cast<size_t>(head) * 32 * p.padded + fragment_slot(row);
                        #pragma unroll
                        for (int n = 0; n < 4; ++n) {
                            unsigned codes = e4pair(bits(__hmul2(h2(v[n]), __float2half2_rn(0.0625f))));
                            if (live) {
                                base[static_cast<size_t>(8 * n + 2 * j) * p.padded] = static_cast<Byte>(codes);
                                base[static_cast<size_t>(8 * n + 2 * j + 1) * p.padded] = static_cast<Byte>(codes >> 8);
                            }
                        }
                    } else {
                        float factor = 1.f / fmaxf(sqrtf(squares), 0.0078125f);
                        if (part == 0) factor *= __half2float(p.temperature[head]) * 5.65685424949f;
                        __half2 f = __float2half2_rn(factor);
                        Byte* base = (part == 0 ? p.q : p.k) + (static_cast<size_t>(head) * p.padded + row) * 32 + 4 * j;
                        #pragma unroll
                        for (int u = 0; u < 2; ++u) {
                            unsigned codes = e4pair(bits(__hmul2(h2(v[2 * u]), f))) | e4pair(bits(__hmul2(h2(v[2 * u + 1]), f))) << 16;
                            if (live) *reinterpret_cast<unsigned*>(base + 16 * u) = codes;
                        }
                    }
                }
            }
        }
    }
#endif
}

// attention_exp_half(score, true) on two halves.
__device__ __forceinline__ unsigned global_weight2(unsigned scores) {
    __half2 ramp = __hfma2(h2(scores), __float2half2_rn(0.08953947f), __float2half2_rn(1.70936143f));
    ramp = __hmin2(__hmax2(ramp, __float2half2_rn(1.439453125f)), __float2half2_rn(1.9775390625f));
    return (bits(ramp) & 0x03ff03ffu) << 4;
}

// Global attention of one head, E4M3 operands; each warp owns 16 * MT queries. q, k: [head][padded][32];
// vt: [head][32][padded], zero beyond `tokens`; padded: a multiple of 32, and q has 16 * MT spare rows.
// A step is 32 keys: four Q.K MMAs give the weights of 16 queries, which are scaled by 4 (so that the smallest,
// 2^-8, is a normal E4M3 value), converted in registers and used as the A fragment of four P.V MMAs.
// vt holds v / 16: the FP16 accumulator of P.V is then sum(p * v) / 4 with sum(p) up to 1.6 per token, which
// stays finite for any field (unscaled, 920 tokens at 1440p overflowed it: measured).
// Result [token][channels], E4M3 in fragment order.
template<int WARPS, int MT>
__global__ void global_attention_e4(const Byte* q, const Byte* k, const Byte* vt, Byte* out, int tokens, int padded,
                                    int channels) {
#if NR_HAS_E4
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    int head = blockIdx.y, row0 = (blockIdx.x * WARPS + warp) * 16 * MT;
    if (row0 >= tokens) return;
    const char* qh = reinterpret_cast<const char*>(q) + (static_cast<size_t>(head) * padded + row0 + g) * 32 + 4 * j;
    const char* kh = reinterpret_cast<const char*>(k) + (static_cast<size_t>(head) * padded + g) * 32 + 4 * j;
    const char* vh = reinterpret_cast<const char*>(vt) + (static_cast<size_t>(head) * 32 + g) * padded + 4 * j;
    unsigned qa[MT][4], acc[MT][4][2];
    __half2 sum[MT][2];
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        qa[m][0] = ldw(qh + m * 16 * 32);
        qa[m][1] = ldw(qh + (m * 16 + 8) * 32);
        qa[m][2] = ldw(qh + m * 16 * 32 + 16);
        qa[m][3] = ldw(qh + (m * 16 + 8) * 32 + 16);
        sum[m][0] = sum[m][1] = __float2half2_rn(0.f);
        #pragma unroll
        for (int n = 0; n < 4; ++n) acc[m][n][0] = acc[m][n][1] = 0;
    }
    __half2 four = __float2half2_rn(4.f);
    for (int key = 0; key < padded; key += 32) {
        unsigned kb[4][2], vb[4][2], mask[4];
        #pragma unroll
        for (int t = 0; t < 4; ++t) {
            kb[t][0] = ldw(kh + (key + 8 * t) * 32);
            kb[t][1] = ldw(kh + (key + 8 * t) * 32 + 16);
            vb[t][0] = ldw(vh + static_cast<size_t>(8 * t) * padded + key);
            vb[t][1] = ldw(vh + static_cast<size_t>(8 * t) * padded + key + 16);
            int first = key + 8 * t + 2 * j;
            mask[t] = (first < tokens ? 0xffffu : 0u) | (first + 1 < tokens ? 0xffff0000u : 0u);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            unsigned d[4][2];
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                d[t][0] = d[t][1] = 0;
                mma32(d[t][0], d[t][1], qa[m][0], qa[m][1], qa[m][2], qa[m][3], kb[t][0], kb[t][1]);
            }
            #pragma unroll
            for (int t = 0; t < 4; ++t) {
                #pragma unroll
                for (int h = 0; h < 2; ++h) {
                    __half2 weight = __hmul2(h2(global_weight2(d[t][h]) & mask[t]), four);
                    sum[m][h] = __hadd2(sum[m][h], weight);
                    d[t][h] = e4pair(bits(weight));
                }
            }
            unsigned a0 = d[0][0] | d[1][0] << 16, a1 = d[0][1] | d[1][1] << 16;
            unsigned a2 = d[2][0] | d[3][0] << 16, a3 = d[2][1] | d[3][1] << 16;
            #pragma unroll
            for (int n = 0; n < 4; ++n) mma32(acc[m][n][0], acc[m][n][1], a0, a1, a2, a3, vb[n][0], vb[n][1]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        #pragma unroll
        for (int h = 0; h < 2; ++h) {
            float2 parts = __half22float2(sum[m][h]);
            float total = parts.x + parts.y;
            total += __shfl_xor_sync(0xffffffffu, total, 1);
            total += __shfl_xor_sync(0xffffffffu, total, 2);
            __half2 inverse = __float2half2_rn(16.f / fmaxf(total, 0.000244140625f));
            int row = row0 + m * 16 + g + 8 * h;
            if (row >= tokens) continue;
            Byte* cell = out + static_cast<size_t>(row) * channels + head * 32 + 4 * j;
            #pragma unroll
            for (int u = 0; u < 2; ++u) {
                *reinterpret_cast<unsigned*>(cell + 16 * u) = e4pair(bits(__hmul2(h2(acc[m][2 * u][h]), inverse))) |
                                                               e4pair(bits(__hmul2(h2(acc[m][2 * u + 1][h]), inverse))) << 16;
            }
        }
    }
#endif
}

// Diagnostic (NR_Q_GLOBAL with NR_Q_DIFFUSE=1): E4M3 round trip of FP16 weights [rows][k] with the rounding
// error carried along each row (error diffusion), so that the errors of a row sum to less than one step.
__global__ void roundtrip_diffuse_e4m3(Half* data, int rows, int k, float scale) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    Half* w = data + static_cast<size_t>(row) * k;
    float carry = 0.f;
    for (int i = 0; i < k; ++i) {
        float target = __half2float(w[i]) * scale + carry;
        unsigned code = e4pair(pack(__float2half_rn(target), __float2half_rn(0.f)));
        float value = __half2float(low_half(f16pair(code)));
        carry = target - value;
        w[i] = __float2half_rn(value / scale);
    }
}

// Weights of the global blocks: FP16 [rows][k] -> E4M3 [rows][k] with the K axis in fragment order, scaled.
// The rounding error is carried along each row (error diffusion), so the errors of a row sum to less than one
// step: measured on six real frames, the 1024-wide dense layers lose 2.5 times less than with round-to-nearest
// (swarm/global/REPORT.md). One thread per row.
__global__ void pack_diffuse_e4m3(const Half* input, Byte* output, int rows, int k, float scale) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const Half* w = input + static_cast<size_t>(row) * k;
    Byte* out = output + static_cast<size_t>(row) * k;
    float carry = 0.f;
    for (int i = 0; i < k; ++i) {
        float target = __half2float(w[i]) * scale + carry;
        unsigned code = e4pair(pack(__float2half_rn(target), __float2half_rn(0.f)));
        carry = target - __half2float(low_half(f16pair(code)));
        out[fragment_slot(i)] = static_cast<Byte>(code);
    }
}

// The same with calibration (engine.cu, NR_GLOBAL_CALIB): mean[k] and variance[k] of the layer's input over
// calibration frames. The output error of a row is sum(e_i * x_i): its expectation is sum(e_i * mean_i), a fixed
// offset per output channel that no amount of averaging removes and that shows as a shift of the whole image.
// Each weight takes the neighbouring E4M3 value that minimizes (carried offset)^2 + e_i^2 * variance_i.
__global__ void pack_calibrated_e4m3(const Half* input, Byte* output, int rows, int k, float scale,
                                     const float* mean, const float* variance) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= rows) return;
    const Half* w = input + static_cast<size_t>(row) * k;
    Byte* out = output + static_cast<size_t>(row) * k;
    float carry = 0.f;
    for (int i = 0; i < k; ++i) {
        float target = __half2float(w[i]) * scale;
        unsigned code = e4pair(pack(__float2half_rn(target), __float2half_rn(0.f)));
        float error = __half2float(low_half(f16pair(code))) - target;
        // The neighbour on the other side of the target (codes are sign and magnitude; not across zero).
        unsigned magnitude = code & 0x7f;
        bool up = (error < 0.f) == (target >= 0.f);   // the other neighbour is larger in magnitude
        unsigned other = up ? (magnitude < 0x7e ? code + 1 : code) : (magnitude > 0 ? code - 1 : code);
        float other_error = __half2float(low_half(f16pair(other))) - target;
        float cost = (carry + error * mean[i]) * (carry + error * mean[i]) + error * error * variance[i];
        float other_cost = (carry + other_error * mean[i]) * (carry + other_error * mean[i]) + other_error * other_error * variance[i];
        if (other_cost < cost) { code = other; error = other_error; }
        carry += error * mean[i];
        out[fragment_slot(i)] = static_cast<Byte>(code);
    }
}
