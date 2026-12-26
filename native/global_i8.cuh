// Global blocks (1024 channels) in INT8, for the FP16 path on sm_80 and newer (int8.cuh has the numbers and the instruction).
// The kernels of global16.cuh with s8 operands; the 16-byte loads, one step ahead, and the launch shapes are those of global_fm.cuh.
//
// - The state is the FP16 path's: g16_state_, A-FM16. Beside it lies its image, the s8 operand of the next product, with that
//   product's steps: written by global_image8 in front of the first block, then by the epilogues of contract and project.
// - A tensor of s8 codes, "A-FM8": [k step of 32][row tile][lane][16 bytes], the A fragment. Weights: B-FM of global_fm.cuh.
// - Q, K and V are FP16 and the attention is global_attention_h's arithmetic; only its result is stored as s8 (global16.cuh, CODES).
// Rows past the last token are zero in the state and so in every tensor (code 0 is 0).

struct Global8 {
    Byte* image;              // expand: the hidden tensor; contract, project: image of the new state
    const Half* inverse;      // 1 / (254 step) of the product that reads `image`, [N]
    Global16 g;               // state, gain (contract, project); q, k, v, temperature (qkv)
};

// FP16 state, A-FM16 -> its s8 image. One thread per lane slot of a k step of 32.
__global__ void global_image8(const Half* state, Byte* image, const Half* inverse, int tiles, int C) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C * tiles) return;
    const int lane = i % 32, tile = i / 32 % tiles, group = i / 32 / tiles, j = lane % 4;
    const uint4* cell = reinterpret_cast<const uint4*>(state) + (static_cast<size_t>(2 * group) * tiles + tile) * 32 + lane;
    const uint4 lo = cell[0], hi = cell[static_cast<size_t>(tiles) * 32];
    const unsigned d[4][2] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
    __half2 inv[4];
    #pragma unroll
    for (int n = 0; n < 4; ++n) inv[n] = h2(word(inverse + 32 * group + 8 * n + 2 * j));
    reinterpret_cast<uint4*>(image)[(static_cast<size_t>(group) * tiles + tile) * 32 + lane] = to_fragment8(d, inv);
}

template<int MT, int P, int NB> constexpr int global8_bytes = P > 1 ? P * NB * global16_kept<MT, P> * 2048 : 0;

// y = a . w^T: MT row tiles by NB blocks of 32 columns a CTA, P warps that split K. MODE: G16_EXPAND .. G16_PROJECT.
template<int MT, int P, int NB, int MODE, bool JOBS>
__global__ void global_dense_i8(const Byte* a, int tiles, int K, int N, I8W w, Global8 p, const GlobalJob* jobs) {
#if NR_HAS_I8
    extern __shared__ alignas(16) unsigned global8_shared[];   // P > 1: [warp][column block][kept row tile][16][lane]
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, j = lane % 4;
    const int S = K / 32, steps = S / P, first = warp * steps;
    const size_t astride = static_cast<size_t>(tiles) * 512, bstride = static_cast<size_t>(S) * 1024;
    int group0 = blockIdx.x * NB, m0 = blockIdx.y * MT, valid = tiles - m0 < MT ? tiles - m0 : MT;
    if constexpr (JOBS) { const GlobalJob job = jobs[blockIdx.x]; group0 = job.group0; m0 = job.tile0; valid = job.count; }
    const char* bp = reinterpret_cast<const char*>(w.w) + (static_cast<size_t>(group0) * S + first) * 1024 + 16 * lane;
    const char* ap = reinterpret_cast<const char*>(a) + (static_cast<size_t>(first) * tiles + m0) * 512 + 16 * lane;
    unsigned acc[NB][MT][4][4];
    uint4 b[NB][2], x[MT];
    #pragma unroll
    for (int c = 0; c < NB; ++c) {
        b[c][0] = ldq(bp + c * bstride);
        b[c][1] = ldq(bp + c * bstride + 512);
        #pragma unroll
        for (int i = 0; i < 16 * MT; ++i) acc[c][i / 16][i / 4 % 4][i % 4] = 0;
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) x[m] = ldq(ap + 512 * (m < valid ? m : 0));
    for (int s = 0; s < steps; ++s) {
        const int ahead = s + 1 < steps ? s + 1 : s;
        uint4 nb[NB][2], y[MT];
        #pragma unroll
        for (int c = 0; c < NB; ++c) {
            nb[c][0] = ldq(bp + c * bstride + 1024 * ahead);
            nb[c][1] = ldq(bp + c * bstride + 1024 * ahead + 512);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) y[m] = ldq(ap + ahead * astride + 512 * (m < valid ? m : 0));
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m < valid) {
                #pragma unroll
                for (int c = 0; c < NB; ++c) {
                    mma8(acc[c][m][0], x[m], b[c][0].x, b[c][0].y);
                    mma8(acc[c][m][1], x[m], b[c][0].z, b[c][0].w);
                    mma8(acc[c][m][2], x[m], b[c][1].x, b[c][1].y);
                    mma8(acc[c][m][3], x[m], b[c][1].z, b[c][1].w);
                }
            }
        }
        #pragma unroll
        for (int c = 0; c < NB; ++c) { b[c][0] = nb[c][0]; b[c][1] = nb[c][1]; }
        #pragma unroll
        for (int m = 0; m < MT; ++m) x[m] = y[m];
    }
    constexpr int KEPT = global16_kept<MT, P>;
    if constexpr (P > 1) {
        #pragma unroll
        for (int c = 0; c < NB; ++c) {
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                if (P == 2 && m % 2 == warp) continue;
                const int kept = P == 2 ? m / 2 : m;
                #pragma unroll
                for (int i = 0; i < 16; ++i) global8_shared[(((warp * NB + c) * KEPT + kept) * 16 + i) * 32 + lane] = acc[c][m][i / 4][i % 4];
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int c = 0; c < NB; ++c) {
        const int group = group0 + c;
        float2 scale[4];
        __half2 inverse[4];
        unsigned gain[4] = {0u, 0u, 0u, 0u};
        #pragma unroll
        for (int n = 0; n < 4; ++n) {
            const int column = 32 * group + 8 * n + 2 * j;
            scale[n] = *reinterpret_cast<const float2*>(w.scale + column);
            if constexpr (MODE != G16_QKV) inverse[n] = h2(word(p.inverse + column));
            if constexpr (MODE == G16_CONTRACT || MODE == G16_PROJECT) gain[n] = word(p.g.gain + column);
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (m >= valid) continue;
            if (P > 1 && m % P != warp) continue;   // the row tiles are shared out among the P warps for the epilogue
            unsigned d[4][2];
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                unsigned sum[4];
                #pragma unroll
                for (int i = 0; i < 4; ++i) {
                    sum[i] = acc[c][m][n][i];
                    #pragma unroll
                    for (int o = 1; o < P; ++o) sum[i] += global8_shared[(((((warp + o) % P) * NB + c) * KEPT + (P == 2 ? m / 2 : m)) * 16 + 4 * n + i) * 32 + lane];
                }
                d[n][0] = i8_halves(sum[0], sum[1], scale[n]);
                d[n][1] = i8_halves(sum[2], sum[3], scale[n]);
            }
            const int tile = m0 + m;
            if constexpr (MODE == G16_QKV) global16_finish<G16_QKV>(d, group, tile, tiles, N, lane, gain, p.g);
            else {
                if constexpr (MODE == G16_EXPAND) {
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) { d[n][0] = silu2(d[n][0]); d[n][1] = silu2(d[n][1]); }
                } else {
                    uint4* cell = reinterpret_cast<uint4*>(p.g.state) + (static_cast<size_t>(2 * group) * tiles + tile) * 32 + lane;
                    const size_t next = static_cast<size_t>(tiles) * 32;
                    const uint4 lo = cell[0], hi = cell[next];
                    const unsigned old[4][2] = {{lo.x, lo.y}, {lo.z, lo.w}, {hi.x, hi.y}, {hi.z, hi.w}};
                    #pragma unroll
                    for (int n = 0; n < 4; ++n) {
                        #pragma unroll
                        for (int h = 0; h < 2; ++h) d[n][h] = bits(__hfma2(h2(old[n][h]), h2(gain[n]), h2(d[n][h])));
                    }
                    cell[0] = make_uint4(d[0][0], d[0][1], d[1][0], d[1][1]);
                    cell[next] = make_uint4(d[2][0], d[2][1], d[3][0], d[3][1]);
                }
                reinterpret_cast<uint4*>(p.image)[(static_cast<size_t>(group) * tiles + tile) * 32 + lane] = to_fragment8(d, inverse);
            }
        }
    }
#endif
}
