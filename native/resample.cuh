// Resampling and input/output, fused (NATIVE N8 item 3). Included after fp8.cuh.
//
//   features_fused        warp (five-tap Catmull-Rom) + feature build, one pass: the input of `first` when that
//                         block applies the lift itself (onepass32.cuh, MODE 3)
//   lift_fused<E4>        warp + feature build + lift, one pass, 32 pixels per warp
//   head_compose<E4>      head + compose, one pass, 32 output pixels per warp
//   compose4              compose from the head's four channels, when `last` applies the head itself (MODE 1)
//   pool2_f16             2x2 average of an FP16 field, 16 bytes per thread
//   pool_down_e4<C,...>   2x2 average + down linear (C -> 2C) + publication in the next level's format
//   up_linear_e4<K,...>   up linear (K -> K/2) straight from the level's state, FP16 result at low resolution
//   up_merge_quad<E4>     bilinear 2x upsample + merge into the skip; one thread per 2x2 output quad and 4 channels
//
// MMA (KERNELS K2): m16n8k32 e4m3 with FP16 accumulation in the E4 kernels (SM89+ images); the FP16 forms of
// lift and head go through mma16 (m16n8k16 on SM80+, two m16n8k8 on SM75).
//
// Formats:
// - History and warped history are [height][width][4] FP16 (r, g, b, and for the warped field 1 or 0 = valid):
//   one 8-byte access per texel instead of three 2-byte ones, and no separate validity plane.
// - Two-term activations (ATERMS = 2) where an E4M3 operand would carry the image itself or a 32-channel state:
//   x * s ~ q1 + q2 / 16, stored as [q1 (K bytes) | q2 (K bytes)] against weights [W | W / 16] (K doubles, one MMA
//   does both). Rounding error about 2^-8 relative instead of 2^-4.
// - Weights are quantized on the host (Engine::quantize_host): E4M3 [N][K * ATERMS], two terms, power-of-two scale.

__device__ __forceinline__ unsigned long long ldq(const void* p) { return *reinterpret_cast<const unsigned long long*>(p); }
__device__ __forceinline__ void stq(void* p, unsigned long long v) { *reinterpret_cast<unsigned long long*>(p) = v; }

__device__ __forceinline__ float3 texel4(const Half* history, int width, int x, int y) {
    unsigned long long v = ldq(history + (static_cast<size_t>(y) * width + x) * 4);
    return make_float3(__half2float(__ushort_as_half(static_cast<unsigned short>(v))),
                       __half2float(__ushort_as_half(static_cast<unsigned short>(v >> 16))),
                       __half2float(__ushort_as_half(static_cast<unsigned short>(v >> 32))));
}

__device__ __forceinline__ float3 lerp3(float3 a, float3 b, float f) {
    return make_float3(lerp32(a.x, b.x, f), lerp32(a.y, b.y, f), lerp32(a.z, b.z, f));
}

// history_at for the three channels at once. `whole_x` / `whole_y`: the coordinate is an integer (the outer taps
// of the Catmull-Rom cross), so the second texel of that axis has weight zero and is not read.
__device__ __forceinline__ float3 history_tap(const Half* history, Geometry g, float x, float y, bool whole_x, bool whole_y) {
    x = fminf(fmaxf(x, 0.f), g.width - 1.f);
    y = fminf(fmaxf(y, 0.f), g.height - 1.f);
    int x0 = static_cast<int>(x), y0 = static_cast<int>(y);
    int x1 = min(x0 + 1, g.width - 1), y1 = min(y0 + 1, g.height - 1);
    float fx = x - x0, fy = y - y0;
    float3 top = texel4(history, g.width, x0, y0);
    if (!whole_x) top = lerp3(top, texel4(history, g.width, x1, y0), fx);
    if (whole_y) return top;
    float3 bottom = texel4(history, g.width, x0, y1);
    if (!whole_x) bottom = lerp3(bottom, texel4(history, g.width, x1, y1), fx);
    return lerp3(top, bottom, fy);
}

// cubic_history for the three channels: 12 texel reads of 8 bytes.
__device__ __forceinline__ void cubic_history4(const Half* history, Geometry g, CubicAxis x, CubicAxis y, Half (&out)[3]) {
    float a = x.w0 * y.middle, b = y.w0 * x.middle, mid = x.middle * y.middle;
    float d = y.w3 * x.middle, e = x.w3 * y.middle;
    float3 ta = history_tap(history, g, x.lo, y.center, true, false);
    float3 tb = history_tap(history, g, x.center, y.lo, false, true);
    float3 tm = history_tap(history, g, x.center, y.center, false, false);
    float3 td = history_tap(history, g, x.center, y.hi, false, true);
    float3 te = history_tap(history, g, x.hi, y.center, true, false);
    float total = e + (d + (mid + (a + b)));
    float vx = fmaf(ta.x, a, tb.x * b), vy = fmaf(ta.y, a, tb.y * b), vz = fmaf(ta.z, a, tb.z * b);
    vx = fmaf(tm.x, mid, vx); vy = fmaf(tm.y, mid, vy); vz = fmaf(tm.z, mid, vz);
    vx = fmaf(td.x, d, vx); vy = fmaf(td.y, d, vy); vz = fmaf(td.z, d, vz);
    vx = fmaf(te.x, e, vx); vy = fmaf(te.y, e, vy); vz = fmaf(te.z, e, vz);
    out[0] = half(vx / total);
    out[1] = half(vy / total);
    out[2] = half(vz / total);
}

// x * scale -> two E4M3 terms (low 16 bits each): q1 = E4M3(x s), q2 = E4M3((x s - q1) * 16).
__device__ __forceinline__ void two_terms(unsigned f16x2, __half2 scale, unsigned& q1, unsigned& q2) {
    __half2 xs = __hmul2(h2(f16x2), scale);
    q1 = e4pair(bits(xs));
    q2 = e4pair(bits(__hmul2(__hsub2(xs, h2(f16pair(q1))), __float2half2_rn(16.f))));
}

// Feature scale of the E4 lift: colours are within 1/16, noise within about 6, so every feature times 16 sits in
// the normal E4M3 range. Folded into the inverse scale of the quantized lift weights.
constexpr float lift_scale = 16.f;
// Activation scale of the two-term 32-channel operands (head input, level-0 pooling): the state is of order 1.
constexpr float state_scale = 4.f;

// Warp and feature build of padded pixel i: the 16 features as eight FP16 pairs in f. Pixels inside the frame also
// publish the warped colour and its validity for compose.
__device__ __forceinline__ void pixel_features(const FrameData* slot, Geometry g, Conditioning control, const Half* history,
                                               Half* warped, int i, unsigned (&f)[8]) {
    FrameData frame = *slot;
    int px = i % g.padded_width, py = i / g.padded_width;
    int x = mirror(px, g.width), y = mirror(py, g.height);
    const uint8_t* src = frame.input + y * frame.input_pitch + x * 4;
    Half color[3], past[3];
    #pragma unroll
    for (int c = 0; c < 3; ++c) color[c] = past[c] = half(src[c] / 255.f);
    bool valid = false;
    if (frame.use_history) {
        float2 mv = motion_uv(frame, g, x, y);
        float ox = x + mv.x * g.width, oy = y + mv.y * g.height;
        if (ox >= -0.5f && ox <= g.width - 0.5f && oy >= -0.5f && oy <= g.height - 0.5f) {
            valid = true;
            cubic_history4(history, g, cubic_axis(ox), cubic_axis(oy), past);
        }
    }
    if (px < g.width && py < g.height) {
        stq(warped + (static_cast<size_t>(py) * g.width + px) * 4,
            static_cast<unsigned long long>(pack(past[0], past[1])) |
            static_cast<unsigned long long>(pack(past[2], half(valid ? 1.f : 0.f))) << 32);
    }
    unsigned seed = mix(frame.seed) + static_cast<unsigned>(i) * 4;
    float radius = sqrtf(-2.f * logf(uniform(seed)));
    float sine, cosine;
    sincosf(6.28318530718f * uniform(seed + 1), &sine, &cosine);
    Half v[16];
    v[0] = half(radius * cosine * frame.noise);
    v[1] = half(radius * sine * frame.noise);
    v[2] = half(sqrtf(-2.f * logf(uniform(seed + 2))) * cosf(6.28318530718f * uniform(seed + 3)) * frame.noise);
    v[3] = half(1);
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        v[4 + c] = __hmul(__hsub(color[c], half(0.5f)), half(0.125f));
        v[7 + c] = __hmul(__hsub(past[c], half(0.5f)), half(0.125f));
    }
    #pragma unroll
    for (int c = 0; c < 6; ++c) v[10 + c] = frame.lanes[c];
    #pragma unroll
    for (int k = 0; k < 8; ++k) f[k] = pack(v[2 * k], v[2 * k + 1]);
}

// Warp + features, one thread per padded pixel: FP16 [rows][16], 32 contiguous bytes per thread. The lift is applied
// by the first block's kernel (onepass32.cuh, MODE 3).
__global__ void features_fused(const FrameData* slot, Geometry g, Conditioning control, const Half* history,
                               Half* warped, Half* output) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.padded_width * g.padded_height) return;
    unsigned f[8];
    pixel_features(slot, g, control, history, warped, i, f);
    uint4* out = reinterpret_cast<uint4*>(output + static_cast<size_t>(i) * 16);
    out[0] = make_uint4(f[0], f[1], f[2], f[3]);
    out[1] = make_uint4(f[4], f[5], f[6], f[7]);
}

// Warp + features + lift. One lane per padded pixel, 32 pixels per warp: the lane warps its pixel (or the mirrored
// one in the padding), builds the 16 features into the warp's shared tile, the warp multiplies by the lift weights
// and writes its 32 rows of 64 bytes contiguously.
// w16: lift weights FP16 [32][16]. qw: E4M3 [32][32] = [W | W/16] over the two-term features (E4 only).
template<bool E4>
__global__ void lift_fused(const FrameData* slot, Geometry g, Conditioning control, const Half* history,
                           Half* warped, const Half* w16, QW qw, Half* full) {
    constexpr int WARPS = 4;
    __shared__ alignas(16) Half feature_tiles[WARPS][32 * 16];
    __shared__ alignas(16) Half out_tiles[WARPS][32 * 32];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, gq = lane / 4, j = lane % 4;
    int rows = g.padded_width * g.padded_height;
    int tile = (blockIdx.x * WARPS + warp) * 32;
    if (tile >= rows) return;
    int i = tile + lane;
    unsigned f[8];
    #pragma unroll
    for (int k = 0; k < 8; ++k) f[k] = 0;
    if (i < rows) pixel_features(slot, g, control, history, warped, i, f);
    Half* ft = feature_tiles[warp];
    Half* ot = out_tiles[warp];
    if constexpr (E4) {
#if NR_HAS_E4
        Byte* fb = reinterpret_cast<Byte*>(ft) + lane * 32;
        __half2 scale = __float2half2_rn(lift_scale);
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            unsigned q1, q2;
            two_terms(f[k], scale, q1, q2);
            st16(fb + 2 * k, q1);
            st16(fb + 16 + 2 * k, q2);
        }
        __syncwarp();
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const Byte* rows16 = reinterpret_cast<const Byte*>(ft) + m * 16 * 32;
            auto from_tile = [&](int, unsigned (&a)[4]) { load_fragment8(a, rows16, 32, 0); };
            unsigned d[4][2];
            batch4<1, 2>(d, from_tile, qw, 0, 0, 32);
            finish<false>(d, both(qw.inverse));
            #pragma unroll
            for (int q = 0; q < 4; ++q) {
                Half* cell = ot + (m * 16 + gq) * 32 + 8 * q + 2 * j;
                put_word(cell, d[q][0]);
                put_word(cell + 8 * 32, d[q][1]);
            }
        }
#endif
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) put_word(ft + lane * 16 + 2 * k, f[k]);
        __syncwarp();
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            unsigned A[1][4];
            load_fragment(A[0], ft + m * 16 * 16, 16, 0);
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                unsigned d0 = 0, d1 = 0;
                tile_mma<1>(d0, d1, A, tile_weights(w16, n * 8, 16));
                Half* cell = ot + (m * 16 + gq) * 32 + 8 * n + 2 * j;
                put_word(cell, d0);
                put_word(cell + 8 * 32, d1);
            }
        }
    }
    __syncwarp();
    Half* target = full + static_cast<size_t>(tile) * 32;
    #pragma unroll 4
    for (int n = lane; n < 32 * 16; n += 32) {
        if (tile + n / 16 < rows) put_word(target + 2 * n, word(ot + 2 * n));
    }
}

__device__ __forceinline__ void compose_pixel(FrameData frame, Geometry g, Conditioning control, const Half* projected,
                                              const Half* warped, Half* history, int x, int y);

// Head + compose. One lane per output pixel, 32 pixels per warp: the warp stages its 32 state rows (64 bytes
// each, contiguous), multiplies by the head weights (one column tile, four used columns), then each lane blends
// its pixel with the warped history and writes the output and the new history.
// w16: head weights FP16 padded to [8][32]. qw: E4M3 [8][64] = [W | W/16] over the two-term state (E4 only).
template<bool E4>
__global__ void head_compose(const FrameData* slot, Geometry g, Conditioning control, const Half* full,
                             const Half* w16, QW qw, const Half* warped, Half* history) {
    constexpr int WARPS = 4;
    __shared__ alignas(16) Half tiles[WARPS][32 * 32];
    __shared__ alignas(16) Half heads[WARPS][32 * 4];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, gq = lane / 4, j = lane % 4;
    int total = g.width * g.height;
    int tile = (blockIdx.x * WARPS + warp) * 32;
    if (tile >= total) return;
    Half* t = tiles[warp];
    Half* ht = heads[warp];
    int x0 = tile % g.width, y0 = tile / g.width;
    #pragma unroll 4
    for (int n = lane; n < 32 * 16; n += 32) {
        int row = n / 16, pair = n % 16;
        unsigned v = 0;
        if (tile + row < total) {
            int x = x0 + row, y = y0;
            while (x >= g.width) { x -= g.width; ++y; }
            v = word(full + (static_cast<size_t>(y) * g.padded_width + x) * 32 + 2 * pair);
        }
        if constexpr (E4) {
            unsigned q1, q2;
            two_terms(v, __float2half2_rn(state_scale), q1, q2);
            Byte* cell = reinterpret_cast<Byte*>(t) + row * 64 + 2 * pair;
            st16(cell, q1);
            st16(cell + 32, q2);
        } else {
            put_word(t + 2 * n, v);
        }
    }
    __syncwarp();
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        unsigned d0 = 0, d1 = 0;
        if constexpr (E4) {
#if NR_HAS_E4
            unsigned e0 = 0, e1 = 0;
            const char* b = reinterpret_cast<const char*>(qw.w) + gq * 64 + 4 * j;
            ptrdiff_t second = qw.second - qw.w;
            #pragma unroll
            for (int s = 0; s < 2; ++s) {
                unsigned a[4];
                load_fragment8(a, reinterpret_cast<const Byte*>(t) + m * 16 * 64, 64, 32 * s);
                mma32(d0, d1, a[0], a[1], a[2], a[3], ldw(b + 32 * s), ldw(b + 32 * s + 16));
                mma32(e0, e1, a[0], a[1], a[2], a[3], ldw(b + second + 32 * s), ldw(b + second + 32 * s + 16));
            }
            __half2 sixteenth = __float2half2_rn(0.0625f), inverse = both(qw.inverse);
            d0 = bits(__hmul2(__hfma2(h2(e0), sixteenth, h2(d0)), inverse));
            d1 = bits(__hmul2(__hfma2(h2(e1), sixteenth, h2(d1)), inverse));
#endif
        } else {
            unsigned A[2][4];
            load_fragment(A[0], t + m * 16 * 32, 32, 0);
            load_fragment(A[1], t + m * 16 * 32, 32, 16);
            tile_mma<2>(d0, d1, A, tile_weights(w16, 0, 32));
        }
        if (j < 2) {
            put_word(ht + (m * 16 + gq) * 4 + 2 * j, d0);
            put_word(ht + (m * 16 + gq + 8) * 4 + 2 * j, d1);
        }
    }
    __syncwarp();
    int i = tile + lane;
    if (i >= total) return;
    compose_pixel(*slot, g, control, ht + lane * 4, warped, history, i % g.width, i / g.width);
}

// Compose of one output pixel: `projected` is its four head outputs.
__device__ __forceinline__ void compose_pixel(FrameData frame, Geometry g, Conditioning control, const Half* projected,
                                              const Half* warped, Half* history, int x, int y) {
    int i = y * g.width + x;
    const uint8_t* src = frame.input + y * frame.input_pitch + x * 4;
    uint8_t* out = frame.output + y * frame.output_pitch + x * 4;
    unsigned long long past = ldq(warped + static_cast<size_t>(i) * 4);
    Half weight = half(0);
    if (past >> 48) {
        const Half denominator = __hadd(half(1), hexp(__hneg(projected[3])));
        weight = clamp01(__hdiv(control.residual_scale[1], denominator));
    }
    Half kept[3];
    #pragma unroll
    for (int c = 0; c < 3; ++c) {
        Half old = __ushort_as_half(static_cast<unsigned short>(past >> (16 * c)));
        Half rgb = clamp01(__hadd(half(src[c] / 255.f), __hmul(projected[c], *control.residual_scale)));
        rgb = clamp01(__hfma(weight, __hsub(old, rgb), rgb));
        kept[c] = rgb;
        out[c] = static_cast<uint8_t>(__float2int_rn(__half2float(rgb) * 255.f));
    }
    out[3] = src[3];
    stq(history + static_cast<size_t>(i) * 4,
        static_cast<unsigned long long>(pack(kept[0], kept[1])) | static_cast<unsigned long long>(pack(kept[2], half(0))) << 32);
}

// Compose from the head's four channels, FP16 [padded rows][4] (written by the last block's kernel, onepass32.cuh).
__global__ void compose4(const FrameData* slot, Geometry g, Conditioning control, const Half* head,
                         const Half* warped, Half* history, int start) {   // start: the launch's first CTA
    int i = (start + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= g.width * g.height) return;
    int x = i % g.width, y = i / g.width;
    compose_pixel(*slot, g, control, head + (static_cast<size_t>(y) * g.padded_width + x) * 4, warped, history, x, y);
}

__device__ __forceinline__ unsigned quarter_sum(unsigned a, unsigned b, unsigned c, unsigned d, __half2 quarter) {
    __half2 top = __hadd2(__hmul2(h2(a), quarter), __hmul2(h2(b), quarter));
    __half2 bottom = __hadd2(__hmul2(h2(c), quarter), __hmul2(h2(d), quarter));
    return bits(__hadd2(top, bottom));
}

// 2x2 average of an FP16 field, eight channels (16 bytes) per thread. channels % 8 == 0.
__global__ void pool2_f16(const Half* input, Half* output, int width, int height, int channels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int out_width = width / 2, groups = channels / 8;
    if (i >= out_width * (height / 2) * groups) return;
    int row = i / groups;
    const Half* src = input + (static_cast<size_t>(2 * (row / out_width)) * width + 2 * (row % out_width)) * channels + 8 * (i % groups);
    uint4 a = *reinterpret_cast<const uint4*>(src), b = *reinterpret_cast<const uint4*>(src + channels);
    uint4 c = *reinterpret_cast<const uint4*>(src + static_cast<size_t>(width) * channels);
    uint4 d = *reinterpret_cast<const uint4*>(src + static_cast<size_t>(width + 1) * channels);
    __half2 quarter = __float2half2_rn(0.25f);
    *reinterpret_cast<uint4*>(output + static_cast<size_t>(i) * 8) =
        make_uint4(quarter_sum(a.x, b.x, c.x, d.x, quarter), quarter_sum(a.y, b.y, c.y, d.y, quarter),
                   quarter_sum(a.z, b.z, c.z, d.z, quarter), quarter_sum(a.w, b.w, c.w, d.w, quarter));
}

// 2x2 average + down linear (C -> 2C), published in the next level's format (E4M3, or FP16 with OUT16 for the
// level that stays FP16). Input: FP16 when C == 32 (two-term operand, ATERMS = 2), E4M3 bytes otherwise.
// A CTA holds TILES tiles of 16 output pixels, pooled once by all its threads into shared memory as the E4M3 A
// operand; its TILES * CHUNKS warps each take one tile and one chunk of the output columns, and gridDim.y splits
// the columns further (the deep levels have few pixels and many columns: a warp that ran all of them alone was
// bound by its own latency, measured 0.36 ms for 540 pixels).
// FM: the weights are in the fragment-major order of batch4f (mid.cuh, declared below).
template<int STEPS, int TERMS, class Fragment>
__device__ __forceinline__ void batch4f(unsigned (&d)[4][2], Fragment&& fragment, const QW& w, size_t offset, int row, int k);
template<int C, int ATERMS, bool OUT16, int TILES, int CHUNKS, int TERMS, int FM = 0>
__global__ void pool_down_e4(const void* input, void* output, int width, int height, QW w) {
#if NR_HAS_E4
    constexpr int K = C * ATERMS, S = K / 32, N = 2 * C, WARPS = TILES * CHUNKS;
    __shared__ alignas(16) Byte pooled[TILES][16 * K];
    __shared__ alignas(16) Half emitted[WARPS][16 * 32];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, gq = lane / 4, j = lane % 4;
    int out_width = width / 2, rows = out_width * (height / 2);
    int base = blockIdx.x * TILES * 16;
    __half2 quarter = __float2half2_rn(ATERMS == 2 ? 0.25f * state_scale : 0.25f);
    for (int i = threadIdx.x; i < TILES * 4 * C; i += 32 * WARPS) {
        int row = i / (C / 4), channel = 4 * (i % (C / 4));
        unsigned low = 0, high = 0;
        if (base + row < rows) {
            int ox = (base + row) % out_width, oy = (base + row) / out_width;
            size_t at = (static_cast<size_t>(2 * oy) * width + 2 * ox) * C + channel;
            size_t down = static_cast<size_t>(width) * C;
            if constexpr (C == 32) {
                const Half* p = static_cast<const Half*>(input) + at;
                unsigned long long a = ldq(p), b = ldq(p + C), c = ldq(p + down), d = ldq(p + down + C);
                low = quarter_sum(static_cast<unsigned>(a), static_cast<unsigned>(b), static_cast<unsigned>(c), static_cast<unsigned>(d), quarter);
                high = quarter_sum(static_cast<unsigned>(a >> 32), static_cast<unsigned>(b >> 32),
                                   static_cast<unsigned>(c >> 32), static_cast<unsigned>(d >> 32), quarter);
            } else {
                const Byte* p = static_cast<const Byte*>(input) + at;
                unsigned a = *reinterpret_cast<const unsigned*>(p), b = *reinterpret_cast<const unsigned*>(p + C);
                unsigned c = *reinterpret_cast<const unsigned*>(p + down), d = *reinterpret_cast<const unsigned*>(p + down + C);
                low = quarter_sum(f16pair(a), f16pair(b), f16pair(c), f16pair(d), quarter);
                high = quarter_sum(f16pair(a >> 16), f16pair(b >> 16), f16pair(c >> 16), f16pair(d >> 16), quarter);
            }
        }
        Byte* cell = pooled[0] + row * K + channel;
        if constexpr (ATERMS == 2) {
            // `quarter` already carries the activation scale.
            unsigned q1 = e4pair(low), q3 = e4pair(high);
            __half2 sixteen = __float2half2_rn(16.f);
            unsigned q2 = e4pair(bits(__hmul2(__hsub2(h2(low), h2(f16pair(q1))), sixteen)));
            unsigned q4 = e4pair(bits(__hmul2(__hsub2(h2(high), h2(f16pair(q3))), sixteen)));
            *reinterpret_cast<unsigned*>(cell) = q1 | q3 << 16;
            *reinterpret_cast<unsigned*>(cell + C) = q2 | q4 << 16;
        } else {
            *reinterpret_cast<unsigned*>(cell) = e4pair(low) | e4pair(high) << 16;
        }
    }
    __syncthreads();
    int tile = base + warp / CHUNKS * 16;
    if (tile >= rows) return;
    const Byte* local = pooled[warp / CHUNKS];
    auto from_tile = [&](int s, unsigned (&a)[4]) { load_fragment8(a, local, K, 32 * s); };
    __half2 inverse = both(w.inverse);
    Half* et = emitted[warp];
    int batches = N / 32 / (CHUNKS * gridDim.y), first = (blockIdx.y * CHUNKS + warp % CHUNKS) * batches;
    for (int t = first; t < first + batches; ++t) {
        unsigned d[4][2];
        if constexpr (FM) batch4f<S, TERMS>(d, from_tile, w, 0, 32 * t, K);
        else batch4<S, TERMS>(d, from_tile, w, 0, 32 * t, K);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            int col = 8 * q + 2 * j;
            if constexpr (OUT16) {
                put_word(et + gq * 32 + col, scaled(d[q][0], inverse));
                put_word(et + (gq + 8) * 32 + col, scaled(d[q][1], inverse));
            } else {
                st16(reinterpret_cast<Byte*>(et) + gq * 32 + col, e4pair(scaled(d[q][0], inverse)));
                st16(reinterpret_cast<Byte*>(et) + (gq + 8) * 32 + col, e4pair(scaled(d[q][1], inverse)));
            }
        }
        __syncwarp();
        if constexpr (OUT16) {
            Half* target = static_cast<Half*>(output) + static_cast<size_t>(tile) * N + 32 * t;
            #pragma unroll
            for (int n = lane; n < 16 * 16; n += 32) {
                int row = n / 16;
                if (tile + row < rows) put_word(target + static_cast<size_t>(row) * N + 2 * (n % 16), word(et + 2 * n));
            }
        } else {
            Byte* target = static_cast<Byte*>(output) + static_cast<size_t>(tile) * N + 32 * t;
            #pragma unroll
            for (int n = lane; n < 16 * 8; n += 32) {
                int row = n / 8;
                if (tile + row < rows) {
                    *reinterpret_cast<unsigned*>(target + static_cast<size_t>(row) * N + 4 * (n % 8)) =
                        *reinterpret_cast<const unsigned*>(reinterpret_cast<const Byte*>(et) + 4 * n);
                }
            }
        }
        __syncwarp();
    }
#endif
}

// Up linear (K -> K/2) at the lower resolution, straight from that level's state: E4M3 bytes are the A operand as
// they are; IN16 converts an FP16 state (the level that stays FP16) on the way into the tile. FP16 result
// [rows][K/2]. Same CTA layout as pool_down_e4: TILES tiles staged once, TILES * CHUNKS warps, gridDim.y.
template<int K, bool IN16, int TILES, int CHUNKS, int TERMS, int FM = 0>
__global__ void up_linear_e4(const void* input, Half* output, int rows, QW w) {
#if NR_HAS_E4
    constexpr int S = K / 32, N = K / 2, WARPS = TILES * CHUNKS;
    __shared__ alignas(16) Byte tiles[TILES][16 * K];
    __shared__ alignas(16) Half emitted[WARPS][16 * 32];
    int warp = threadIdx.x / 32, lane = threadIdx.x % 32, gq = lane / 4, j = lane % 4;
    int base = blockIdx.x * TILES * 16;
    if constexpr (IN16) {
        const Half* source = static_cast<const Half*>(input) + static_cast<size_t>(base) * K;
        for (int i = threadIdx.x; i < TILES * 8 * K; i += 32 * WARPS) {
            st16(tiles[0] + 2 * i, base + i / (K / 2) < rows ? e4pair(word(source + 2 * i)) : 0u);
        }
    } else {
        const Byte* source = static_cast<const Byte*>(input) + static_cast<size_t>(base) * K;
        for (int i = threadIdx.x; i < TILES * 4 * K; i += 32 * WARPS) {
            *reinterpret_cast<unsigned*>(tiles[0] + 4 * i) = base + i / (K / 4) < rows ? *reinterpret_cast<const unsigned*>(source + 4 * i) : 0u;
        }
    }
    __syncthreads();
    int tile = base + warp / CHUNKS * 16;
    if (tile >= rows) return;
    int valid = rows - tile < 16 ? rows - tile : 16;
    const Byte* local = tiles[warp / CHUNKS];
    auto from_tile = [&](int s, unsigned (&a)[4]) { load_fragment8(a, local, K, 32 * s); };
    __half2 inverse = both(w.inverse);
    Half* et = emitted[warp];
    Half* target = output + static_cast<size_t>(tile) * N;
    int batches = N / 32 / (CHUNKS * gridDim.y), first = (blockIdx.y * CHUNKS + warp % CHUNKS) * batches;
    for (int t = first; t < first + batches; ++t) {
        unsigned d[4][2];
        if constexpr (FM) batch4f<S, TERMS>(d, from_tile, w, 0, 32 * t, K);
        else batch4<S, TERMS>(d, from_tile, w, 0, 32 * t, K);
        #pragma unroll
        for (int q = 0; q < 4; ++q) {
            put_word(et + gq * 32 + 8 * q + 2 * j, scaled(d[q][0], inverse));
            put_word(et + (gq + 8) * 32 + 8 * q + 2 * j, scaled(d[q][1], inverse));
        }
        __syncwarp();
        #pragma unroll
        for (int n = lane; n < 16 * 16; n += 32) {
            int row = n / 16;
            if (row < valid) put_word(target + static_cast<size_t>(row) * N + 32 * t + 2 * (n % 16), word(et + 2 * n));
        }
        __syncwarp();
    }
#endif
}

// Bilinear 2x upsample (align_corners=False) of `input` [height/2][width/2][channels] FP16, merged into the skip:
// skip = up * up_gain + skip * skip_gain. One thread per quad of four output pixels that share their four source
// texels, (2qx-1, 2qx) x (2qy-1, 2qy), and per four channels: the taps are read once for four outputs.
// E4: the skip is E4M3 bytes, otherwise FP16. channels % 4 == 0, width and height even.
template<bool E4>
__global__ void up_merge_quad(const Half* input, void* skip, int width, int height, int channels,
                              const Half* skip_gain, const Half* up_gain) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int sw = width / 2, sh = height / 2, groups = channels / 4, quads = sw + 1;
    if (i >= quads * (sh + 1) * groups) return;
    int quad = i / groups, c = 4 * (i % groups), qx = quad % quads, qy = quad / quads;
    int x0 = max(qx - 1, 0), x1 = min(qx, sw - 1), y0 = max(qy - 1, 0), y1 = min(qy, sh - 1);
    auto at = [&](int y, int x) { return ldq(input + (static_cast<size_t>(y) * sw + x) * channels + c); };
    unsigned long long ta = at(y0, x0), tb = at(y0, x1), tc = at(y1, x0), td = at(y1, x1);
    unsigned long long gains = ldq(skip_gain + c), ups = up_gain ? ldq(up_gain + c) : 0;
    __half2 near = __float2half2_rn(0.25f), far = __float2half2_rn(0.75f);
    unsigned result[2][2][2];   // [yy][xx][word]
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        __half2 a = h2(static_cast<unsigned>(ta >> (32 * k))), b = h2(static_cast<unsigned>(tb >> (32 * k)));
        __half2 cc = h2(static_cast<unsigned>(tc >> (32 * k))), d = h2(static_cast<unsigned>(td >> (32 * k)));
        __half2 across = __hsub2(b, a), below = __hsub2(d, cc);
        __half2 top[2] = {__hfma2(near, across, a), __hfma2(far, across, a)};
        __half2 bottom[2] = {__hfma2(near, below, cc), __hfma2(far, below, cc)};
        #pragma unroll
        for (int xx = 0; xx < 2; ++xx) {
            __half2 rise = __hsub2(bottom[xx], top[xx]);
            __half2 u0 = __hfma2(near, rise, top[xx]), u1 = __hfma2(far, rise, top[xx]);
            if (up_gain) {
                __half2 scale = h2(static_cast<unsigned>(ups >> (32 * k)));
                u0 = __hmul2(u0, scale);
                u1 = __hmul2(u1, scale);
            }
            result[0][xx][k] = bits(u0);
            result[1][xx][k] = bits(u1);
        }
    }
    __half2 g0 = h2(static_cast<unsigned>(gains)), g1 = h2(static_cast<unsigned>(gains >> 32));
    #pragma unroll
    for (int yy = 0; yy < 2; ++yy) {
        int y = 2 * qy - 1 + yy;
        if (y < 0 || y >= height) continue;
        #pragma unroll
        for (int xx = 0; xx < 2; ++xx) {
            int x = 2 * qx - 1 + xx;
            if (x < 0 || x >= width) continue;
            size_t cell = (static_cast<size_t>(y) * width + x) * channels + c;
            if constexpr (E4) {
                unsigned* p = reinterpret_cast<unsigned*>(static_cast<Byte*>(skip) + cell);
                unsigned old = *p;
                unsigned lo = bits(__hfma2(h2(f16pair(old)), g0, h2(result[yy][xx][0])));
                unsigned hi = bits(__hfma2(h2(f16pair(old >> 16)), g1, h2(result[yy][xx][1])));
                *p = e4pair(lo) | e4pair(hi) << 16;
            } else {
                Half* p = static_cast<Half*>(skip) + cell;
                unsigned long long old = ldq(p);
                unsigned lo = bits(__hfma2(h2(static_cast<unsigned>(old)), g0, h2(result[yy][xx][0])));
                unsigned hi = bits(__hfma2(h2(static_cast<unsigned>(old >> 32)), g1, h2(result[yy][xx][1])));
                stq(p, static_cast<unsigned long long>(lo) | static_cast<unsigned long long>(hi) << 32);
            }
        }
    }
}
