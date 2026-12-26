// V1, SM89+: dw_g (mid.cuh) for 64 and 128 channels, one warp per block of pixels (round four, track `mid`).
// The same arithmetic, bit for bit: 3x3 depthwise of the E4M3 value field, output projection, residual and, in the
// decoder, the up linear of the finer level.
//
// dw_g works on runs of 32 consecutive pixels: every value word is loaded for each of the three rows that use it, and
// a CTA waits for the second level cache several times in a row with few others to hide it. Here a warp owns R row
// tiles, a compact block (8x8 pixels for four), through the whole block: the words around a row tile (6x6) are
// requested together, then its sixteen pixels are computed; the operand of the projection and the state are staged
// in the same 4 KB. One warp per CTA, sixteen on an SM.
//
// project: unit order, K in natural order. up, up_second: unit order, K in fragment order.
// Launch: ceil(width / 8) * ceil(height / (2 * R)) CTAs of 32 threads, R * 16 * C bytes of dynamic shared memory.
// FM: `low_field` in fragment order (fragment_channel32, C = 64), as duo32.cuh reads it.
template<int C, int R, int UP, int LIMIT, bool FM = false>
__global__ void __launch_bounds__(32, LIMIT) dw_b(Byte* state, const Byte* value, int width, int height, const Half* taps, QW project, const Half* gain,
                                                  QW up, QW up_second, Half* low_field, int start) {   // start: index of the launch's first CTA in the field
#if NR_HAS_E4
    constexpr int S = C / 32, TB = 16 * C, WORDS = C / 4;
    extern __shared__ __align__(16) Byte dwb_shared[];
    Byte* const T = dwb_shared;
    const int lane = threadIdx.x % 32, g = lane / 4, j = lane % 4, across = (width + 7) / 8;
    const int block = start + blockIdx.x, bx = block % across * 8, by = block / across * (2 * R);   // first pixel; row tile m at (4 * (m % 2), 4 * (m / 2))
    auto next = [&](LevelAt p) { return [p](int) { return p; }; };
    uint4 v[1][4];
    level_block(v[0], level_unit<S>(project, 0));

    // ---- Convolution: a lane computes four channels of the sixteen pixels of a row tile ----
    #pragma unroll 1
    for (int i = lane; i < R * WORDS; i += 32) {
        const int m = i / WORDS, w = i % WORDS, x0 = bx + 4 * (m % 2), y0 = by + 4 * (m / 2);
        const Byte* field = value + 4 * w;
        unsigned codes[6][6];
        #pragma unroll
        for (int k = 0; k < 36; ++k) {
            const int x = x0 - 1 + k / 6, y = y0 - 1 + k % 6;
            codes[k / 6][k % 6] = x >= 0 && x < width && y >= 0 && y < height ? *reinterpret_cast<const unsigned*>(field + (static_cast<size_t>(y) * width + x) * C) : 0u;
        }
        __half2 tap[9][2], c[3][6][2];
        #pragma unroll
        for (int k = 0; k < 9; ++k) {
            tap[k][0] = h2(word(taps + k * C + 4 * w));
            tap[k][1] = h2(word(taps + k * C + 4 * w + 2));
        }
        auto convert = [&](int at, int column) {
            #pragma unroll
            for (int k = 0; k < 6; ++k) {
                c[at][k][0] = h2(f16pair(codes[column][k]));
                c[at][k][1] = h2(f16pair(codes[column][k] >> 16));
            }
        };
        convert(0, 0);
        convert(1, 1);
        #pragma unroll
        for (int dx = 0; dx < 4; ++dx) {
            const int l = dx % 3, o = (dx + 1) % 3, r = (dx + 2) % 3;
            convert(r, dx + 2);
            #pragma unroll
            for (int dy = 0; dy < 4; ++dy) {
                __half2 low = __float2half2_rn(0.f), high = low;
                #pragma unroll
                for (int k = 0; k < 3; ++k) {
                    low = __hfma2(tap[3 * k][0], c[l][dy + k][0], low);
                    high = __hfma2(tap[3 * k][1], c[l][dy + k][1], high);
                    low = __hfma2(tap[3 * k + 1][0], c[o][dy + k][0], low);
                    high = __hfma2(tap[3 * k + 1][1], c[o][dy + k][1], high);
                    low = __hfma2(tap[3 * k + 2][0], c[r][dy + k][0], low);
                    high = __hfma2(tap[3 * k + 2][1], c[r][dy + k][1], high);
                }
                *level_word(T + m * TB, 4 * dy + dx, w / 4, w % 4) = e4pair(bits(low)) | e4pair(bits(high)) << 16;
            }
        }
    }
    __syncwarp();
    uint4 A[R][S];   // operand of the projection, then of the up linear
    #pragma unroll
    for (int i = 0; i < R * S; ++i) A[i / S][i % S] = *level_cell<S>(T, i / S, i % S);
    __syncwarp();
    auto operand = [&](int m, int s) { return A[m][s]; };

    // ---- State into the tile, in fragment order ----
    auto pixel_of = [&](int m, int t) {
        const int x = bx + 4 * (m % 2) + t % 4, y = by + 4 * (m / 2) + t / 4;
        return x < width && y < height ? static_cast<long long>(y) * width + x : -1ll;
    };
    #pragma unroll 4
    for (int i = lane; i < R * C; i += 32) {
        const int m = i / C, t = i % C / (C / 16), chunk = i % (C / 16);
        const long long pixel = pixel_of(m, t);
        level_put(T + m * TB, t, chunk, pixel >= 0 ? to_fragment_order(ldq(reinterpret_cast<const char*>(state) + pixel * C + 16 * chunk)) : make_uint4(0, 0, 0, 0));
    }
    __syncwarp();

    // ---- Projection and residual ----
    unsigned d[1][R][4][2];
    const __half2 project_inverse = both(project.inverse);
    #pragma unroll 1
    for (int u = 0; u < S; ++u) {
        level_mma<1, R, S>(d, operand, next(level_unit<S>(project, u)), next(u + 1 < S ? level_unit<S>(project, u + 1) : level_unit<S>(UP ? up : project, 0)), v, R);
        #pragma unroll
        for (int m = 0; m < R; ++m) level_residual(level_cell<S>(T, m, u), d[0][m], gain, u, project_inverse);
    }
    __syncwarp();
    #pragma unroll 4
    for (int i = lane; i < R * C; i += 32) {
        const int m = i / C, t = i % C / (C / 16), chunk = i % (C / 16);
        const long long pixel = pixel_of(m, t);
        if (pixel >= 0) *reinterpret_cast<uint4*>(state + pixel * C + 16 * chunk) = to_column_order(level_get(T + m * TB, t, chunk));
    }

    // ---- Up linear: FP16 [token][C / 2] in the tile, then to its place ----
    if constexpr (UP) {
        #pragma unroll
        for (int i = 0; i < R * S; ++i) A[i / S][i % S] = *level_cell<S>(T, i / S, i % S);
        __syncwarp();
        const __half2 up_inverse = both(up.inverse), sixteenth = __float2half2_rn(0.0625f);
        #pragma unroll 1
        for (int u = 0; u < S / 2; ++u) {
            level_mma<1, R, S>(d, operand, next(level_unit<S>(up, u)), next(UP == 2 ? level_unit<S>(up_second, u) : level_unit<S>(up, u + 1 < S / 2 ? u + 1 : 0)), v, R);
            unsigned e[1][UP == 2 ? R : 1][4][2];
            if constexpr (UP == 2) level_mma<1, R, S>(e, operand, next(level_unit<S>(up_second, u)), next(level_unit<S>(up, u + 1 < S / 2 ? u + 1 : 0)), v, R);
            #pragma unroll
            for (int m = 0; m < R; ++m) {
                Half* out = reinterpret_cast<Half*>(T + m * TB) + g * (C / 2) + 32 * u + (FM ? 8 : 2) * j;
                #pragma unroll
                for (int i = 0; i < 8; ++i) {
                    unsigned sum = d[0][m][i / 2][i % 2];
                    if constexpr (UP == 2) sum = bits(__hfma2(h2(e[0][m][i / 2][i % 2]), sixteenth, h2(sum)));
                    put_word(out + (FM ? 2 : 8) * (i / 2) + (i % 2) * 8 * (C / 2), scaled(sum, up_inverse));
                }
            }
        }
        __syncwarp();
        #pragma unroll 4
        for (int i = lane; i < R * C; i += 32) {
            const int m = i / C, t = i % C / (C / 16), chunk = i % (C / 16);
            const long long pixel = pixel_of(m, t);
            if (pixel >= 0) *reinterpret_cast<uint4*>(reinterpret_cast<Byte*>(low_field) + pixel * C + 16 * chunk) = *reinterpret_cast<const uint4*>(T + m * TB + t * C + 16 * chunk);
        }
    }
#endif
}
