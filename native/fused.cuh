// Fused kernels for the blocks of 64 channels and more (NATIVE §N8). They replace the cuBLAS route:
//   fused_ffn<C, ROWS>            feed-forward + residual (+ value projection for DWConv blocks)
//   fused_dw_project<C, ROWS>     3x3 depthwise convolution + output projection + residual
//   fused_window_head<C>          per window and head: QKV projection + window attention
//   fused_project_scatter<C>      output projection + residual, scattered back from window order
//
// One source, one MMA step of 16 in k, two encodings chosen by the architecture being compiled (KERNELS §K2):
//   SM75      two  mma.sync.aligned.m16n8k8.row.col.f16.f16.f16.f16
//   SM80+     one  mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16
// Both read the same four A words and two B words, so the memory layout is the same for the two.
// Accumulation is FP16 everywhere (R3), including the nine depthwise taps (fma.f16x2).
//
// Layout of every GEMM here: a CTA holds ROWS activation rows (16 * R); its four warps all work on those same
// rows and split the output columns, so each weight word is read once per CTA and feeds R MMAs.

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
#define NR_MMA_K16 1
#else
#define NR_MMA_K16 0
#endif

__device__ __forceinline__ void mma16(unsigned& d0, unsigned& d1, unsigned a0, unsigned a1,
                                      unsigned a2, unsigned a3, unsigned b0, unsigned b1) {
#if NR_MMA_K16
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};"
                 : "+r"(d0), "+r"(d1) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
    mma8(d0, d1, a0, a1, b0);
    mma8(d0, d1, a2, a3, b1);
#endif
}

__device__ __forceinline__ unsigned ldw(const char* p) { return *reinterpret_cast<const unsigned*>(p); }

__device__ __forceinline__ __half2 h2(unsigned w) { return *reinterpret_cast<const __half2*>(&w); }
__device__ __forceinline__ unsigned bits(__half2 v) { return *reinterpret_cast<const unsigned*>(&v); }

// Same polynomial as silu_half, on two halves at once.
__device__ __forceinline__ unsigned silu2(unsigned w) {
    __half2 x = h2(w);
    __half2 t = __hmin2(__hmax2(x, __float2half2_rn(-4.f)), __float2half2_rn(4.f));
    __half2 p = __hfma2(__float2half2_rn(-0.055908203125f), __habs2(t), __float2half2_rn(0.447265625f));
    return bits(__hmul2(x, __hfma2(t, p, __float2half2_rn(0.89453125f))));
}

// One warp: 16*R rows by 8*CN columns over KB bytes of k (two bytes per FP16 element).
// ar[2m], ar[2m+1]: this lane's two rows of row tile m, already offset to its k pair.
// bw[n]: this lane's weight row of column tile n, already offset to its k pair.
// emit(m, n, d0, d1): d0 is (row 16m + lane/4, columns 8n + 2*(lane%4) and +1), d1 the same columns of row + 8.
template<int R, int CN, int KB, class Emit>
__device__ __forceinline__ void warp_gemm(const char* const* ar, const char* const* bw, Emit&& emit) {
    unsigned acc[R][CN][2];
    #pragma unroll
    for (int m = 0; m < R; ++m) {
        #pragma unroll
        for (int n = 0; n < CN; ++n) acc[m][n][0] = acc[m][n][1] = 0;
    }
    for (int off = 0; off < KB; off += 32) {
        unsigned a[R][4];
        #pragma unroll
        for (int m = 0; m < R; ++m) {
            a[m][0] = ldw(ar[2 * m] + off);
            a[m][1] = ldw(ar[2 * m + 1] + off);
            a[m][2] = ldw(ar[2 * m] + off + 16);
            a[m][3] = ldw(ar[2 * m + 1] + off + 16);
        }
        #pragma unroll
        for (int n = 0; n < CN; ++n) {
            unsigned b0 = ldw(bw[n] + off), b1 = ldw(bw[n] + off + 16);
            #pragma unroll
            for (int m = 0; m < R; ++m) mma16(acc[m][n][0], acc[m][n][1], a[m][0], a[m][1], a[m][2], a[m][3], b0, b1);
        }
    }
    #pragma unroll
    for (int m = 0; m < R; ++m) {
        #pragma unroll
        for (int n = 0; n < CN; ++n) emit(m, n, acc[m][n][0], acc[m][n][1]);
    }
}

// Column tiles per warp pass: accumulators stay at 32 registers or fewer.
template<int R, int N> struct Tiles {
    static constexpr int per_warp = N / 4;
    static constexpr int limit = R == 4 ? 4 : 8;
    static constexpr int cn = per_warp / 8 < limit ? per_warp / 8 : limit;
};

// y = x * w^T for a CTA of four warps. x: 16*R rows, `stride` bytes apart, K halves used from each (regular rows,
// shared or global). w: [N][K] halves. emit(row, col, d0, d1): d0 is (row, col..col+1), d1 is (row + 8, same).
template<int R, int K, int N, class Emit>
__device__ __forceinline__ void cta_linear(const Half* x, int stride, const Half* w, Emit&& emit) {
    constexpr int CN = Tiles<R, N>::cn, per_warp = Tiles<R, N>::per_warp;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const char* xb = reinterpret_cast<const char*>(x);
    const char* wb = reinterpret_cast<const char*>(w);
    const char* ar[2 * R];
    #pragma unroll
    for (int m = 0; m < R; ++m) {
        ar[2 * m] = xb + (m * 16 + g) * stride + 4 * j;
        ar[2 * m + 1] = ar[2 * m] + 8 * stride;
    }
    for (int col0 = warp * per_warp; col0 < (warp + 1) * per_warp; col0 += 8 * CN) {
        const char* bw[CN];
        #pragma unroll
        for (int n = 0; n < CN; ++n) bw[n] = wb + static_cast<size_t>(col0 + n * 8 + g) * (2 * K) + 4 * j;
        warp_gemm<R, CN, 2 * K>(ar, bw, [&](int m, int n, unsigned d0, unsigned d1) {
            emit(m * 16 + g, col0 + n * 8 + 2 * j, d0, d1);
        });
    }
}

// Feed-forward, its residual and, when `value` is given, the DWConv value projection.
// One CTA per ROWS consecutive pixels. The grouped middle layer runs one group at a time, so the wide tensor is
// never larger than one group. C = 512 uses the split form: expand 512 -> 512, then eight 64 -> 256 -> 64 groups.
template<int C, int ROWS>
__global__ void fused_ffn(Half* state, Half* value, int rows, const Half* expand, const Half* expand_grouped,
                          const Half* mid, const Half* contract, const Half* gain, const Half* value_weight) {
    constexpr int R = ROWS / 16, WIDE = C == 512 ? 256 : 128;
    __shared__ alignas(16) Half x[ROWS * C], m[C == 32 ? 16 : ROWS * C], wide[ROWS * WIDE];
    int t = threadIdx.x;
    size_t base = static_cast<size_t>(blockIdx.x) * ROWS;
    Half* origin = state + base * C;
    for (int i = t; i < ROWS * C / 2; i += 128) {
        put_word(x + 2 * i, base + i / (C / 2) < rows ? word(origin + 2 * i) : 0u);
    }
    __syncthreads();
    auto to_wide = [&](int row, int col, unsigned d0, unsigned d1) {
        put_word(wide + row * WIDE + col, silu2(d0));
        put_word(wide + (row + 8) * WIDE + col, silu2(d1));
    };
    if constexpr (C == 32) {
        // One group and no middle layer: expand 32 -> 128, SiLU, contract 128 -> 32.
        cta_linear<R, C, 128>(x, 2 * C, expand, to_wide);
        __syncthreads();
    } else if constexpr (C == 512) {
        cta_linear<R, C, C>(x, 2 * C, expand, [&](int row, int col, unsigned d0, unsigned d1) {
            put_word(m + row * C + col, d0);
            put_word(m + (row + 8) * C + col, d1);
        });
        __syncthreads();
        for (int group = 0; group < 8; ++group) {
            cta_linear<R, 64, 256>(m + group * 64, 2 * C, expand_grouped + group * 256 * 64, to_wide);
            __syncthreads();
            // The group's 64 inputs are dead once `wide` holds its expansion: write the result over them.
            cta_linear<R, 256, 64>(wide, 2 * WIDE, mid + group * 64 * 256, [&](int row, int col, unsigned d0, unsigned d1) {
                put_word(m + row * C + group * 64 + col, d0);
                put_word(m + (row + 8) * C + group * 64 + col, d1);
            });
            __syncthreads();
        }
    } else {
        for (int group = 0; group < C / 32; ++group) {
            cta_linear<R, C, 128>(x, 2 * C, expand + group * 128 * C, to_wide);
            __syncthreads();
            cta_linear<R, 128, 32>(wide, 2 * WIDE, mid + group * 32 * 128, [&](int row, int col, unsigned d0, unsigned d1) {
                put_word(m + row * C + group * 32 + col, d0);
                put_word(m + (row + 8) * C + group * 32 + col, d1);
            });
            __syncthreads();
        }
    }
    auto residual = [&](int row, int col, unsigned d0, unsigned d1) {
        __half2 scale = h2(word(gain + col));
        unsigned r0 = bits(__hfma2(h2(word(x + row * C + col)), scale, h2(d0)));
        unsigned r1 = bits(__hfma2(h2(word(x + (row + 8) * C + col)), scale, h2(d1)));
        put_word(x + row * C + col, r0);
        put_word(x + (row + 8) * C + col, r1);
        if (base + row < rows) put_word(origin + row * C + col, r0);
        if (base + row + 8 < rows) put_word(origin + (row + 8) * C + col, r1);
    };
    if constexpr (C == 32) cta_linear<R, 128, C>(wide, 2 * WIDE, contract, residual);
    else cta_linear<R, C, C>(m, 2 * C, contract, residual);
    if (!value) return;
    __syncthreads();
    Half* target = value + base * C;
    cta_linear<R, C, C>(x, 2 * C, value_weight, [&](int row, int col, unsigned d0, unsigned d1) {
        if (base + row < rows) put_word(target + row * C + col, d0);
        if (base + row + 8 < rows) put_word(target + (row + 8) * C + col, d1);
    });
}

// Depthwise 3x3 of the value field (zero padding, FP16 fma on channel pairs), output projection, residual.
// taps: [9][C], tap-major, so a channel pair's tap is one word.
template<int C, int ROWS>
__global__ void fused_dw_project(Half* state, const Half* value, int width, int height,
                                 const Half* taps, const Half* project, const Half* gain) {
    constexpr int R = ROWS / 16;
    __shared__ alignas(16) Half conv[ROWS * C];
    int t = threadIdx.x, rows = width * height;
    int base = blockIdx.x * ROWS;
    for (int i = t; i < ROWS * C / 2; i += 128) {
        int r = base + i / (C / 2), pair = 2 * (i % (C / 2));
        __half2 sum = __float2half2_rn(0.f);
        if (r < rows) {
            int x = r % width, y = r / width;
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                int yy = y + dy;
                if (yy < 0 || yy >= height) continue;
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    int xx = x + dx;
                    if (xx < 0 || xx >= width) continue;
                    sum = __hfma2(h2(word(taps + ((dy + 1) * 3 + dx + 1) * C + pair)),
                                  h2(word(value + (static_cast<size_t>(yy) * width + xx) * C + pair)), sum);
                }
            }
        }
        put_word(conv + 2 * i, bits(sum));
    }
    __syncthreads();
    Half* origin = state + static_cast<size_t>(base) * C;
    cta_linear<R, C, C>(conv, 2 * C, project, [&](int row, int col, unsigned d0, unsigned d1) {
        __half2 scale = h2(word(gain + col));
        if (base + row < rows) {
            Half* cell = origin + row * C + col;
            put_word(cell, bits(__hfma2(h2(word(cell)), scale, h2(d0))));
        }
        if (base + row + 8 < rows) {
            Half* cell = origin + (row + 8) * C + col;
            put_word(cell, bits(__hfma2(h2(word(cell)), scale, h2(d1))));
        }
    });
}

// One CTA per (window, head): the head's 96 QKV columns straight from the state (tokens outside the field read a
// zero row), then the window attention. Output in window order: out[(window * 64 + token) * C + head * 32 ...].
template<int C>
__global__ void fused_window_head(const Half* state, Half* out, Windows geometry, const Half* qkv_weight,
                                  const Half* temperature, const Half* bias, const Half* zeros) {
    __shared__ alignas(16) Half raw[64 * 96];
    __shared__ Half q[64][32], k[64][32], v[64][32], scores[64][64];
    int window = blockIdx.x, head = blockIdx.y;
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    const char* ar[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        int pixel = window_pixel(geometry, window, (i / 2) * 16 + g + (i % 2) * 8);
        ar[i] = reinterpret_cast<const char*>(pixel >= 0 ? state + static_cast<size_t>(pixel) * C : zeros) + 4 * j;
    }
    // The windowed QKV weight is [head][Q 32, K 32, V 32][C]: a head's 96 rows are contiguous; each warp takes 24.
    const char* bw[3];
    #pragma unroll
    for (int n = 0; n < 3; ++n) {
        int weight_row = head * 96 + warp * 24 + n * 8 + g;
        bw[n] = reinterpret_cast<const char*>(qkv_weight) + static_cast<size_t>(weight_row) * (2 * C) + 4 * j;
    }
    warp_gemm<4, 3, 2 * C>(ar, bw, [&](int m, int n, unsigned d0, unsigned d1) {
        int at = (m * 16 + g) * 96 + warp * 24 + n * 8 + 2 * j;
        put_word(raw + at, d0);
        put_word(raw + at + 8 * 96, d1);
    });
    __syncthreads();
    tile_attention32(raw, out + (static_cast<size_t>(window) * 64 * C + head * 32), temperature + head,
                     bias + head * 64 * 64, q, k, v, scores, C);
}

// Output projection of the window-ordered attention result, residual, scatter to the field. One CTA per window.
template<int C>
__global__ void fused_project_scatter(Half* state, const Half* updates, Windows geometry,
                                      const Half* project, const Half* gain) {
    int window = blockIdx.x, g = threadIdx.x % 32 / 4;
    int pixels[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) pixels[i] = window_pixel(geometry, window, i * 8 + g);
    cta_linear<4, C, C>(updates + static_cast<size_t>(window) * 64 * C, 2 * C, project,
                        [&](int row, int col, unsigned d0, unsigned d1) {
        __half2 scale = h2(word(gain + col));
        int p0 = pixels[row / 8], p1 = pixels[row / 8 + 1];
        if (p0 >= 0) {
            Half* cell = state + static_cast<size_t>(p0) * C + col;
            put_word(cell, bits(__hfma2(h2(word(cell)), scale, h2(d0))));
        }
        if (p1 >= 0) {
            Half* cell = state + static_cast<size_t>(p1) * C + col;
            put_word(cell, bits(__hfma2(h2(word(cell)), scale, h2(d1))));
        }
    });
}

// [C][9] -> [9][C]
__global__ void transpose_taps(const Half* input, Half* output, int channels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < channels * 9) output[(i % 9) * channels + i / 9] = input[i];
}

// ---------------------------------------------------------------------------------------------------------------
// Register-chained kernels (C = 32 to 256). Measured on the smem kernels above: removing every MMA did not change
// their time; the scalar shared-memory loads of the A operand did. An m16n8 accumulator tile (row g, columns 2j
// and 2j+1 in d0, row g+8 in d1) is already half of the next layer's A fragment, so here activations never leave
// registers between layers: no shared memory, no barrier, each warp owns 16 consecutive rows.

// A[s][0..3]: the fragment of k step s (16 columns): (row g, k 16s+2j), (row g+8, same), then the same at k + 8.
// Column tile n of a previous layer's output is A[n / 2][(n & 1) * 2] and [.. + 1].
template<int STEPS>
__device__ __forceinline__ void tile_mma(unsigned& d0, unsigned& d1, const unsigned (*a)[4], const char* b) {
    #pragma unroll
    for (int s = 0; s < STEPS; ++s) {
        mma16(d0, d1, a[s][0], a[s][1], a[s][2], a[s][3], ldw(b + 32 * s), ldw(b + 32 * s + 16));
    }
}

// This lane's weight words for the column tile starting at `row` of a [N][K] matrix.
__device__ __forceinline__ const char* tile_weights(const Half* w, int row, int k) {
    int lane = threadIdx.x % 32;
    return reinterpret_cast<const char*>(w) + static_cast<size_t>(row + lane / 4) * (2 * k) + 4 * (lane % 4);
}

// Four registers of one k step for the whole warp in one instruction. `tile` is [16 rows][stride halves] in shared
// memory, 16-byte aligned; the result is the A fragment of the 16 columns starting at `k` (layout of tile_mma).
__device__ __forceinline__ void load_fragment(unsigned (&a)[4], const Half* tile, int stride, int k) {
    int lane = threadIdx.x % 32, matrix = lane / 8;
    const Half* p = tile + (lane % 8 + (matrix & 1) * 8) * stride + k + (matrix >> 1) * 8;
    unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(p));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                 : "=r"(a[0]), "=r"(a[1]), "=r"(a[2]), "=r"(a[3]) : "r"(address));
}

// Global memory is only touched 128 contiguous bytes per instruction: a warp's 16 rows go through its private
// shared tile. (Measured: storing fragments straight to global, 16 bytes on each of 16 rows per instruction, cost
// more than the whole arithmetic of the 32-channel blocks.)
template<int C>
__device__ __forceinline__ void tile_in(Half* tile, const Half* global, int valid_rows) {
    #pragma unroll 4
    for (int i = threadIdx.x % 32; i < 8 * C; i += 32) {
        put_word(tile + 2 * i, i / (C / 2) < valid_rows ? word(global + 2 * i) : 0u);
    }
    __syncwarp();
}

template<int C>
__device__ __forceinline__ void tile_out(const Half* tile, Half* global, int valid_rows) {
    __syncwarp();
    #pragma unroll 4
    for (int i = threadIdx.x % 32; i < 8 * C; i += 32) {
        if (i / (C / 2) < valid_rows) put_word(global + 2 * i, word(tile + 2 * i));
    }
    __syncwarp();
}

template<int C>
__global__ void ffn_reg(Half* state, Half* value, int rows, const Half* expand, const Half* mid,
                        const Half* contract, const Half* gain, const Half* value_weight) {
    constexpr int S = C / 16, G = C / 32, IN = C == 32 ? 8 : S;
    int lane = threadIdx.x % 32, g = lane / 4, j = lane % 4;
    size_t tile = (static_cast<size_t>(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32) * 16;
    if (tile >= rows) return;
    __shared__ alignas(16) Half tiles[4][16 * C];
    Half* local = tiles[threadIdx.x / 32];
    int valid = static_cast<int>(rows - tile < 16 ? rows - tile : 16);
    Half* p0 = local + g * C + 2 * j;
    Half* p1 = p0 + 8 * C;
    unsigned X[S][4], H[8][4], M[IN][4];
    tile_in<C>(local, state + tile * C, valid);
    #pragma unroll
    for (int s = 0; s < S; ++s) load_fragment(X[s], local, C, 16 * s);
    #pragma unroll
    for (int group = 0; group < G; ++group) {
        #pragma unroll
        for (int n = 0; n < 16; ++n) {
            unsigned d0 = 0, d1 = 0;
            tile_mma<S>(d0, d1, X, tile_weights(expand, group * 128 + n * 8, C));
            H[n / 2][(n & 1) * 2] = silu2(d0);
            H[n / 2][(n & 1) * 2 + 1] = silu2(d1);
        }
        if constexpr (C != 32) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                unsigned d0 = 0, d1 = 0;
                tile_mma<8>(d0, d1, H, tile_weights(mid + group * 32 * 128, n * 8, 128));
                int t = group * 4 + n;
                M[t / 2][(t & 1) * 2] = d0;
                M[t / 2][(t & 1) * 2 + 1] = d1;
            }
        }
    }
    // Contract and residual. The result replaces X tile by tile: it is the value projection's A operand.
    #pragma unroll
    for (int n = 0; n < C / 8; ++n) {
        unsigned d0 = 0, d1 = 0;
        if constexpr (C == 32) tile_mma<8>(d0, d1, H, tile_weights(contract, n * 8, 128));
        else tile_mma<S>(d0, d1, M, tile_weights(contract, n * 8, C));
        __half2 scale = h2(word(gain + n * 8 + 2 * j));
        unsigned& x0 = X[n / 2][(n & 1) * 2];
        unsigned& x1 = X[n / 2][(n & 1) * 2 + 1];
        x0 = bits(__hfma2(h2(x0), scale, h2(d0)));
        x1 = bits(__hfma2(h2(x1), scale, h2(d1)));
        put_word(p0 + 8 * n, x0);
        put_word(p1 + 8 * n, x1);
    }
    tile_out<C>(local, state + tile * C, valid);
    if (!value) return;
    #pragma unroll
    for (int n = 0; n < C / 8; ++n) {
        unsigned d0 = 0, d1 = 0;
        tile_mma<S>(d0, d1, X, tile_weights(value_weight, n * 8, C));
        put_word(p0 + 8 * n, d0);
        put_word(p1 + 8 * n, d1);
    }
    tile_out<C>(local, value + tile * C, valid);
}

// Depthwise 3x3 (zero padding, FP16 fma on channel pairs) into a warp-private shared tile with contiguous global
// reads, one ldmatrix per k step into A-fragment registers, then the output projection and the residual.
// No barrier: each warp owns 16 consecutive pixels and its own tile.
template<int C>
__global__ void dw_project_reg(Half* state, const Half* value, int width, int height,
                               const Half* taps, const Half* project, const Half* gain) {
    constexpr int S = C / 16;
    __shared__ alignas(16) Half tiles[4][16 * C];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, j = lane % 4, rows = width * height;
    int tile = (blockIdx.x * 4 + warp) * 16;
    if (tile >= rows) return;
    Half* conv = tiles[warp];
    int x0 = tile % width, y0 = tile / width;
    #pragma unroll 2
    for (int i = lane; i < 8 * C; i += 32) {
        int row = i / (C / 2), pair = 2 * (i % (C / 2));
        int x = x0 + row, y = y0;
        while (x >= width) { x -= width; ++y; }
        __half2 sum = __float2half2_rn(0.f);
        if (tile + row < rows) {
            const Half* w = taps + pair;
            const Half* v = value + static_cast<size_t>(tile + row) * C + pair;
            #pragma unroll
            for (int dy = -1; dy <= 1; ++dy) {
                if (y + dy < 0 || y + dy >= height) continue;
                #pragma unroll
                for (int dx = -1; dx <= 1; ++dx) {
                    if (x + dx < 0 || x + dx >= width) continue;
                    sum = __hfma2(h2(word(w + ((dy + 1) * 3 + dx + 1) * C)), h2(word(v + (dy * width + dx) * C)), sum);
                }
            }
        }
        put_word(conv + 2 * i, bits(sum));
    }
    __syncwarp();
    unsigned A[S][4];
    #pragma unroll
    for (int s = 0; s < S; ++s) load_fragment(A[s], conv, C, 16 * s);
    Half* p0 = conv + g * C + 2 * j;
    #pragma unroll
    for (int n = 0; n < C / 8; ++n) {
        unsigned d0 = 0, d1 = 0;
        tile_mma<S>(d0, d1, A, tile_weights(project, n * 8, C));
        put_word(p0 + 8 * n, d0);
        put_word(p0 + 8 * C + 8 * n, d1);
    }
    __syncwarp();
    // Residual on the way out, contiguous: state = projection + state * gain.
    Half* origin = state + static_cast<size_t>(tile) * C;
    #pragma unroll 4
    for (int i = lane; i < 8 * C; i += 32) {
        if (tile + i / (C / 2) >= rows) continue;
        __half2 scale = h2(word(gain + 2 * (i % (C / 2))));
        put_word(origin + 2 * i, bits(__hfma2(h2(word(origin + 2 * i)), scale, h2(word(conv + 2 * i)))));
    }
}
