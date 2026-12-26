// Warp and feature build of one pixel, cheaper than pixel_features (resample.cuh) and with the same results bit for bit (round 4,
// track "edges"). Included after resample.cuh and features16.cuh.
// The library's logf, sqrtf, sincosf and divisions carry branches for arguments that cannot occur here (denormals, infinities, angles
// beyond 1e5); the same polynomials and corrections are written out without them. mirror() needs no modulo while the padding is
// smaller than the picture.
//
// FAST (NR_EDGE bit 8, off by default) goes further and is not bit for bit the same; what changes is within the rounding of what it feeds:
// - the noise's logarithm, root, sine and cosine are the card's approximations (relative error below 2^-20, for a code with a 3-bit
//   mantissa): one pixel in 5000 gets a neighbouring code;
// - the five bilinear taps of the warp are written as what they are, a 4x4 Catmull-Rom without its corners: twelve texels with the
//   products of the axis weights, summed in FP16, small weights first.

__device__ __forceinline__ float asf(unsigned v) { return __int_as_float(static_cast<int>(v)); }

// logf for u in [2^-26, 1] (math library, fast path).
__device__ __forceinline__ float log_unit(float u) {
    const int i = __float_as_int(u), e = (i - 0x3f2aaaab) & static_cast<int>(0xff800000);
    const float t = __int_as_float(i - e) - 1.f, k = static_cast<float>(e) * 1.1920928955078125e-7f;
    float p = fmaf(t, asf(0xBE055027u), asf(0x3E1039F6u));
    p = fmaf(p, t, asf(0xBDF8CDCCu));
    p = fmaf(p, t, asf(0x3E0F2955u));
    p = fmaf(p, t, asf(0xBE2AD8B9u));
    p = fmaf(p, t, asf(0x3E4CED0Bu));
    p = fmaf(p, t, asf(0xBE7FFF22u));
    p = fmaf(p, t, asf(0x3EAAAA78u));
    p = fmaf(p, t, -0.5f);
    return fmaf(k, asf(0x3F317218u), fmaf(t * p, t, t));
}

// sqrtf for normal positive arguments, 0 for 0: reciprocal root and one correction, correctly rounded.
__device__ __forceinline__ float root(float x) {
    x = fmaxf(x, 1e-30f);
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
    const float s = x * y;
    return fmaf(fmaf(-s, s, x), 0.5f * y, s);
}

// a / b for operands far from the ends of the range: correctly rounded.
struct Divisor { float b, y; };
__device__ __forceinline__ Divisor divisor(float b) {
    float y;
    asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(b));
    y = fmaf(fmaf(-y, b, 1.f), y, y);
    return {b, y};
}
__device__ __forceinline__ float divided(float a, Divisor d) {
    const float q = a * d.y;
    return fmaf(fmaf(-q, d.b, a), d.y, q);
}

// Sine and cosine of 2 pi u, u in [0, 1] (math library, fast path).
struct Angle { float r, s; int i; };
__device__ __forceinline__ Angle angle(float u) {
    const float x = 6.28318530718f * u;
    const int i = __float2int_rn(x * asf(0x3F22F983u));
    const float k = static_cast<float>(i);
    float r = fmaf(k, asf(0xBFC90FDAu), x);
    r = fmaf(k, asf(0xB3A22168u), r);
    r = fmaf(k, asf(0xA7C234C5u), r);
    return {r, r * r, i};
}
__device__ __forceinline__ float cosine_part(Angle a) {
    float p = fmaf(a.s, asf(0x37CBAC00u), asf(0xBAB607EDu));
    p = fmaf(p, a.s, asf(0x3D2AAABBu));
    p = fmaf(p, a.s, asf(0xBEFFFFFFu));
    return fmaf(p, a.s, 1.f);
}
__device__ __forceinline__ float sine_part(Angle a) {
    float p = fmaf(a.s, asf(0xB94D4153u), asf(0x3C0885E4u));
    p = fmaf(p, a.s, asf(0xBE2AAAA8u));
    return fmaf(p, a.s * a.r, a.r);
}
__device__ __forceinline__ float flip(float v, int bit) { return __int_as_float(__float_as_int(v) ^ (bit << 30 & static_cast<int>(0x80000000))); }

__device__ __forceinline__ float fast_log2(float v) { float r; asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v)); return r; }
__device__ __forceinline__ float fast_rsqrt(float v) { float r; asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v)); return r; }
__device__ __forceinline__ float fast_rcp(float v) { float r; asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v)); return r; }
__device__ __forceinline__ float fast_sin(float v) { float r; asm("sin.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v)); return r; }
__device__ __forceinline__ float fast_cos(float v) { float r; asm("cos.approx.ftz.f32 %0, %1;" : "=f"(r) : "f"(v)); return r; }

struct Weights4 { float w0, w1, w2, w3, outer; };
__device__ __forceinline__ Weights4 cubic_weights(float f) {
    const float square = f * f;
    return {f * fmaf(f, fmaf(f, -0.5f, 1.f), -0.5f), fmaf(square, fmaf(f, 1.5f, -2.5f), 1.f), f * fmaf(f, fmaf(f, -1.5f, 2.f), 0.5f), square * fmaf(f, 0.5f, -0.5f), 0.5f * f * (f - 1.f)};
}

// The two Gaussian pairs of a pixel; the fourth value is not used by the network.
template<bool FAST>
__device__ __forceinline__ void pixel_noise(unsigned seed, float gain, float (&n)[3]) {
    if constexpr (FAST) {
        // radius^2 = -2 ln u = -2 ln 2 log2 u; u = 1 gives 0.
        const float r0 = fmaxf(-1.38629436112f * fast_log2(uniform(seed)), 1e-30f), r1 = fmaxf(-1.38629436112f * fast_log2(uniform(seed + 2)), 1e-30f);
        const float radius = r0 * fast_rsqrt(r0) * gain, a0 = 6.28318530718f * uniform(seed + 1), a1 = 6.28318530718f * uniform(seed + 3);
        n[0] = radius * fast_cos(a0);
        n[1] = radius * fast_sin(a0);
        n[2] = r1 * fast_rsqrt(r1) * gain * fast_cos(a1);
    } else {
        const float radius = root(-2.f * log_unit(uniform(seed))), other = root(-2.f * log_unit(uniform(seed + 2)));
        const Angle a = angle(uniform(seed + 1)), b = angle(uniform(seed + 3));
        const float ca = cosine_part(a), sa = sine_part(a);
        const float cosine = flip(a.i & 1 ? sa : ca, a.i + 1), sine = flip(a.i & 1 ? ca : sa, a.i);
        const float cb = b.i & 1 ? sine_part(b) : cosine_part(b);
        n[0] = radius * cosine * gain;
        n[1] = radius * sine * gain;
        n[2] = other * flip(cb, b.i + 1) * gain;
    }
}

// What the kernels read once per thread from the frame slot.
struct FrameView {
    FrameData f;
    unsigned seed;                 // mixed
    Divisor over_width, over_height;
};
__device__ __forceinline__ FrameView view_frame(const FrameData* slot, Geometry g) {
    FrameView v;
    v.f = *slot;
    v.seed = mix(v.f.seed);
    v.over_width = divisor(static_cast<float>(g.width));
    v.over_height = divisor(static_cast<float>(g.height));
    return v;
}

struct Axis4 { int lo, c0, c1, hi; float f, w0, middle, w3; };   // texels of one axis, all clamped; f: the middle tap's fraction
__device__ __forceinline__ Axis4 warp_axis(float position, int size) {
    const float base = floorf(position), f = position - base, square = f * f, cube = f * square;
    const float w0 = fmaf(f + cube, -0.5f, square), w1 = 1.f + 1.5f * cube - 2.5f * square, w3 = 0.5f * (cube - square);
    const float w2 = ((1.f - w0) - w1) - w3, middle = w1 + w2;
    const float limit = size - 1.f, center = fminf(fmaxf(base + divided(w2, divisor(middle)), 0.f), limit);
    const int c0 = static_cast<int>(center), b = static_cast<int>(base);
    return {min(max(b - 1, 0), size - 1), c0, min(c0 + 1, size - 1), min(max(b + 2, 0), size - 1), center - c0, w0, middle, w3};
}

// The previous output at (ox, oy), five bilinear taps of a Catmull-Rom cross as cubic_history4 reads them.
__device__ __forceinline__ void warp_exact(const Half* history, Geometry g, float ox, float oy, __half2& past01, __half2& past2) {
    float past[3];
    const Axis4 ax = warp_axis(ox, g.width), ay = warp_axis(oy, g.height);
    const ptrdiff_t w = g.width;
    const auto texels = reinterpret_cast<const unsigned long long*>(history);
    const auto* const up = texels + ay.lo * w; const auto* const top = texels + ay.c0 * w;
    const auto* const bottom = texels + ay.c1 * w; const auto* const down = texels + ay.hi * w;
    const unsigned long long t[12] = {top[ax.lo], bottom[ax.lo], up[ax.c0], up[ax.c1], top[ax.c0], top[ax.c1], bottom[ax.c0], bottom[ax.c1],
                                      down[ax.c0], down[ax.c1], top[ax.hi], bottom[ax.hi]};
    const float wa = ax.w0 * ay.middle, wb = ay.w0 * ax.middle, wm = ax.middle * ay.middle, wd = ay.w3 * ax.middle, we = ax.w3 * ay.middle;
    const Divisor total = divisor(we + (wd + (wm + (wa + wb))));
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        float v[12];
        #pragma unroll
        for (int i = 0; i < 12; ++i) v[i] = __half2float(__ushort_as_half(static_cast<unsigned short>(t[i] >> (16 * k))));
        const float ta = lerp32(v[0], v[1], ay.f), tb = lerp32(v[2], v[3], ax.f);
        const float tm = lerp32(lerp32(v[4], v[5], ax.f), lerp32(v[6], v[7], ax.f), ay.f);
        const float td = lerp32(v[8], v[9], ax.f), te = lerp32(v[10], v[11], ay.f);
        past[k] = divided(fmaf(te, we, fmaf(td, wd, fmaf(tm, wm, fmaf(ta, wa, tb * wb)))), total);
    }
    past01 = __floats2half2_rn(past[0], past[1]);
    past2 = __floats2half2_rn(past[2], 1.f);
}

// The same as twelve texels with FP16 weights and sums.
__device__ __forceinline__ void warp_fast(const Half* history, Geometry g, float ox, float oy, __half2& past01, __half2& past2) {
    const float left = floorf(ox), up = floorf(oy);
    const int bx = static_cast<int>(left), by = static_cast<int>(up);
    const Weights4 x = cubic_weights(ox - left), y = cubic_weights(oy - up);
    const float n = fast_rcp(fmaf(-x.outer, y.outer, 1.f));                 // the weights without the corners sum to 1 - outer x * outer y
    const __half2 xa = __floats2half2_rn(x.w0, x.w1), xb = __floats2half2_rn(x.w2, x.w3), xm = __floats2half2_rn(x.w1, x.w2);
    const __half2 ya = __floats2half2_rn(y.w0 * n, y.w3 * n), yb = __floats2half2_rn(y.w1 * n, y.w2 * n);
    const __half2 w_up = __hmul2(xm, both(__low2half(ya))), w_down = __hmul2(xm, both(__high2half(ya)));
    const __half2 w_1a = __hmul2(xa, both(__low2half(yb))), w_1b = __hmul2(xb, both(__low2half(yb)));
    const __half2 w_2a = __hmul2(xa, both(__high2half(yb))), w_2b = __hmul2(xb, both(__high2half(yb)));
    const uint2* const texels = reinterpret_cast<const uint2*>(history);
    uint2 t[12];
    if (static_cast<unsigned>(bx - 1) < static_cast<unsigned>(g.width - 3) && static_cast<unsigned>(by - 1) < static_cast<unsigned>(g.height - 3)) {
        const unsigned pitch = g.width * 8u, r0 = static_cast<unsigned>(by - 1) * pitch + static_cast<unsigned>(bx - 1) * 8u, r1 = r0 + pitch, r2 = r1 + pitch, r3 = r2 + pitch;
        const auto read = [&](unsigned row, int column4) { return *reinterpret_cast<const uint2*>(reinterpret_cast<const char*>(texels) + row + 8 * column4); };
        t[0] = read(r0, 1); t[1] = read(r0, 2);
        t[4] = read(r1, 0); t[5] = read(r1, 1); t[6] = read(r1, 2); t[7] = read(r1, 3);
        t[8] = read(r2, 0); t[9] = read(r2, 1); t[10] = read(r2, 2); t[11] = read(r2, 3);
        t[2] = read(r3, 1); t[3] = read(r3, 2);
    } else {
        const auto read = [&](int yy, int xx) { return texels[static_cast<ptrdiff_t>(min(max(by + yy, 0), g.height - 1)) * g.width + min(max(bx + xx, 0), g.width - 1)]; };
        t[0] = read(-1, 0); t[1] = read(-1, 1);
        t[4] = read(0, -1); t[5] = read(0, 0); t[6] = read(0, 1); t[7] = read(0, 2);
        t[8] = read(1, -1); t[9] = read(1, 0); t[10] = read(1, 1); t[11] = read(1, 2);
        t[2] = read(2, 0); t[3] = read(2, 1);
    }
    const auto gather = [&](unsigned (&v)[12]) {
        __half2 s = __hmul2(h2(v[0]), both(__low2half(w_up)));
        s = __hfma2(h2(v[1]), both(__high2half(w_up)), s);
        s = __hfma2(h2(v[2]), both(__low2half(w_down)), s);
        s = __hfma2(h2(v[3]), both(__high2half(w_down)), s);
        s = __hfma2(h2(v[4]), both(__low2half(w_1a)), s);
        s = __hfma2(h2(v[7]), both(__high2half(w_1b)), s);
        s = __hfma2(h2(v[8]), both(__low2half(w_2a)), s);
        s = __hfma2(h2(v[11]), both(__high2half(w_2b)), s);
        s = __hfma2(h2(v[5]), both(__high2half(w_1a)), s);
        s = __hfma2(h2(v[6]), both(__low2half(w_1b)), s);
        s = __hfma2(h2(v[9]), both(__high2half(w_2a)), s);
        return bits(__hfma2(h2(v[10]), both(__low2half(w_2b)), s));
    };
    unsigned low[12], high[12];
    #pragma unroll
    for (int i = 0; i < 12; ++i) { low[i] = t[i].x; high[i] = t[i].y; }
    past01 = h2(gather(low));
    past2 = h2((gather(high) & 0xffffu) | 0x3c000000u);
}

// Pixel (x, y) of the picture: its colour, and the previous output at the place its motion vector points to (the colour where there is
// none), as FP16 pairs {r, g}, {b, 1 or 0 = valid}: what warp and pixel_features compute.
template<bool FAST>
__device__ __forceinline__ void warped_pixel(const FrameView& view, Geometry g, const Half* history, int x, int y, __half2 color01, float color2, __half2& past01, __half2& past2) {
    const FrameData& frame = view.f;
    past01 = color01;
    past2 = __floats2half2_rn(color2, 0.f);
    if (frame.use_history) {
        const float limit_x = frame.motion_width - 1.f, limit_y = frame.motion_height - 1.f;
        float mx = divided((x + 0.5f) * frame.motion_width, view.over_width) - 0.5f, my = divided((y + 0.5f) * frame.motion_height, view.over_height) - 0.5f;
        mx = fminf(fmaxf(mx, 0.f), limit_x);
        my = fminf(fmaxf(my, 0.f), limit_y);
        const int x0 = static_cast<int>(mx), y0 = static_cast<int>(my), x1 = min(x0 + 1, frame.motion_width - 1), y1 = min(y0 + 1, frame.motion_height - 1);
        const auto row0 = reinterpret_cast<const float2*>(reinterpret_cast<const char*>(frame.motion) + static_cast<ptrdiff_t>(y0) * frame.motion_pitch);
        const auto row1 = reinterpret_cast<const float2*>(reinterpret_cast<const char*>(frame.motion) + static_cast<ptrdiff_t>(y1) * frame.motion_pitch);
        const float2 a = row0[x0], b = row0[x1], c = row1[x0], d = row1[x1];
        const float fx = mx - x0, fy = my - y0;
        const float ox = x + lerp32(lerp32(a.x, b.x, fx), lerp32(c.x, d.x, fx), fy) * frame.scale_x * g.width;
        const float oy = y + lerp32(lerp32(a.y, b.y, fx), lerp32(c.y, d.y, fx), fy) * frame.scale_y * g.height;
        if (ox >= -0.5f && ox <= g.width - 0.5f && oy >= -0.5f && oy <= g.height - 0.5f) {
            if constexpr (FAST) warp_fast(history, g, ox, oy, past01, past2);
            else warp_exact(history, g, ox, oy, past01, past2);
        }
    }
}

// Pixel (px, py) of the padded field: its 16 feature codes (features16.cuh) and, for a pixel inside the frame, the warped history.
template<bool FAST>
__device__ __forceinline__ uint4 edge_features(const FrameView& view, Geometry g, const Half* history, Half* warped, int px, int py) {
    const FrameData& frame = view.f;
    const int x = min(px, 2 * (g.width - 1) - px), y = min(py, 2 * (g.height - 1) - py);
    const unsigned rgba = *reinterpret_cast<const unsigned*>(frame.input + static_cast<ptrdiff_t>(y) * frame.input_pitch + x * 4);
    constexpr float byte = 1.f / 255.f;                                                 // the same halves as a division, for all 256 values
    const float blue = (rgba >> 16 & 255u) * byte;
    const __half2 color01 = __floats2half2_rn((rgba & 255u) * byte, (rgba >> 8 & 255u) * byte), color2 = __floats2half2_rn(blue, 0.5f);
    __half2 past01, past2;
    warped_pixel<FAST>(view, g, history, x, y, color01, blue, past01, past2);
    if (px < g.width && py < g.height) {
        reinterpret_cast<uint2*>(warped)[static_cast<ptrdiff_t>(py) * g.width + px] = make_uint2(bits(past01), bits(past2));
    }
    float n[3];
    pixel_noise<FAST>(view.seed + static_cast<unsigned>(py * g.padded_width + px) * 4, frame.noise, n);
    // (v - 1/2) / 8 in two E4M3 terms; b of the colour and r of the history share a pair.
    const __half2 middle = __float2half2_rn(0.5f), eighth = __float2half2_rn(0.125f), sixteen = __float2half2_rn(16.f);
    const unsigned mixed = bits(color2) & 0xffffu | bits(past01) << 16, rest = bits(past01) >> 16 | bits(past2) << 16;
    const __half2 v[3] = {__hmul2(__hsub2(color01, middle), eighth), __hmul2(__hsub2(h2(mixed), middle), eighth), __hmul2(__hsub2(h2(rest), middle), eighth)};
    unsigned q1[3], q2[3];
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        q1[k] = e4pair(bits(v[k]));
        q2[k] = e4pair(bits(__hmul2(__hsub2(v[k], h2(f16pair(q1[k]))), sixteen)));
    }
    const unsigned noise = e4pair(bits(__floats2half2_rn(n[0], n[1]))) | (e4pair(bits(__floats2half2_rn(n[2], 0.f))) & 0xffu) << 16;
    const unsigned one = 0x38u;                                                         // E4M3 of 1
    return make_uint4(noise | q1[0] << 24, q1[0] >> 8 | q1[1] << 8 | q1[2] << 24, q1[2] >> 8 | q2[0] << 8 | q2[1] << 24, q2[1] >> 8 | q2[2] << 8 | one << 24);
}

// The arguments of features16 in the same order, and `start`, the launch's first CTA (a launch of some rows only; the graph of flow.cuh
// recognises the kernel by its name and these arguments). `control` is not used.
template<bool FAST>
__global__ void features16_edge(const FrameData* slot, Geometry g, Conditioning control, const Half* history, Half* warped, Byte* output, int start) {
#if NR_HAS_E4
    const int i = (start + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= g.padded_width * g.padded_height) return;
    const FrameView view = view_frame(slot, g);
    reinterpret_cast<uint4*>(output)[i] = edge_features<FAST>(view, g, history, warped, i % g.padded_width, i / g.padded_width);
#endif
}
