// Half resolution (NR_RESOLUTION=half; the merge with nr-dropin, DECISIONS D28 step 7: its "resolution = half"). Included after edges32.cuh.
//
// The network runs on a picture of half the width and half the height. What it needs of the full picture is made by the kernel in front of
// it, and what it gives is applied to the full picture by the kernel behind it. The history stays a full-size picture, warped pixel by
// pixel and blended pixel by pixel: that is what keeps the detail.
//   half_features<E4>   One thread per pixel of the network's padded field. The four pixels of the picture behind it are warped one by one,
//                       exactly as feat32.cuh warps them, and written to the full-size warped field for the compose; the network gets the
//                       mean of their colours and the mean of their warped histories, and its own noise.
//                       E4: the 16-byte pixel of features16.cuh (V1). Otherwise the 32-byte FP16 pixel of features_h (onepass32_f16.cuh).
//   half_compose        One thread per quad of four output pixels that share their four head pixels. The head's four channels (the colour
//                       change and the history's logit) are enlarged two times bilinearly (align_corners=False, the formula of the decoder's
//                       own merges), then the compose of compose_pixel (resample.cuh) runs on the full picture: output and new history.
// Neither holds a matrix product. flow.cuh does not know them by name: each is launched whole and waits for everything in front of it.
// `full`: the picture (width and height; its padded sizes are not read). `g`: the network's field, g.width == (full.width + 1) / 2 and
// g.height == (full.height + 1) / 2. A pixel past an odd width or height is the last one again, in the mean and nowhere else.

template<bool E4>
__global__ void half_features(const FrameData* slot, Geometry full, Geometry g, const Half* history, Half* warped, void* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.padded_width * g.padded_height) return;
    const int px = i % g.padded_width, py = i / g.padded_width;
    const int sx = mirror(px, g.width), sy = mirror(py, g.height);
    const bool inside = px < g.width && py < g.height;
    const FrameView view = view_frame(slot, full);
    const FrameData& frame = view.f;
    constexpr float byte = 1.f / 255.f;
    unsigned sum[3] = {0u, 0u, 0u};
    float past[3] = {0.f, 0.f, 0.f};
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        const int wx = 2 * sx + (k & 1), wy = 2 * sy + (k >> 1), x = min(wx, full.width - 1), y = min(wy, full.height - 1);
        const unsigned rgba = *reinterpret_cast<const unsigned*>(frame.input + static_cast<ptrdiff_t>(y) * frame.input_pitch + x * 4);
        const float blue = (rgba >> 16 & 255u) * byte;
        const __half2 color01 = __floats2half2_rn((rgba & 255u) * byte, (rgba >> 8 & 255u) * byte);
        __half2 past01, past2;
        warped_pixel<false>(view, full, history, x, y, color01, blue, past01, past2);
        if (inside && wx == x && wy == y) {
            reinterpret_cast<uint2*>(warped)[static_cast<ptrdiff_t>(y) * full.width + x] = make_uint2(bits(past01), bits(past2));
        }
        sum[0] += rgba & 255u;
        sum[1] += rgba >> 8 & 255u;
        sum[2] += rgba >> 16 & 255u;
        past[0] += __low2float(past01);
        past[1] += __high2float(past01);
        past[2] += __low2float(past2);
    }
    // (v - 1/2) / 8 of the means, as feat32.cuh has it for one pixel; b of the colour and r of the history share a pair.
    constexpr float mean = 1.f / 1020.f;
    const __half2 middle = __float2half2_rn(0.5f), eighth = __float2half2_rn(0.125f);
    const __half2 v[3] = {__hmul2(__hsub2(__floats2half2_rn(sum[0] * mean, sum[1] * mean), middle), eighth),
                          __hmul2(__hsub2(__floats2half2_rn(sum[2] * mean, past[0] * 0.25f), middle), eighth),
                          __hmul2(__hsub2(__floats2half2_rn(past[1] * 0.25f, past[2] * 0.25f), middle), eighth)};
    float n[3];
    pixel_noise<false>(view.seed + static_cast<unsigned>(i) * 4, frame.noise, n);
    if constexpr (E4) {
#if NR_HAS_E4
        const __half2 sixteen = __float2half2_rn(16.f);
        unsigned q1[3], q2[3];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            q1[k] = e4pair(bits(v[k]));
            q2[k] = e4pair(bits(__hmul2(__hsub2(v[k], h2(f16pair(q1[k]))), sixteen)));
        }
        const unsigned noise = e4pair(bits(__floats2half2_rn(n[0], n[1]))) | (e4pair(bits(__floats2half2_rn(n[2], 0.f))) & 0xffu) << 16;
        const unsigned one = 0x38u;                                                     // E4M3 of 1
        static_cast<uint4*>(output)[i] = make_uint4(noise | q1[0] << 24, q1[0] >> 8 | q1[1] << 8 | q1[2] << 24,
                                                    q1[2] >> 8 | q2[0] << 8 | q2[1] << 24, q2[1] >> 8 | q2[2] << 8 | one << 24);
#endif
    } else {
        // The 16 features as eight FP16 pairs f (pixel_features, resample.cuh), stored as features_h stores them.
        const unsigned f0 = bits(__floats2half2_rn(n[0], n[1])), f1 = bits(__floats2half2_rn(n[2], 1.f));
        const unsigned f5 = pack(frame.lanes[0], frame.lanes[1]), f6 = pack(frame.lanes[2], frame.lanes[3]), f7 = pack(frame.lanes[4], frame.lanes[5]);
        uint4* const out = static_cast<uint4*>(output) + 2 * static_cast<size_t>(i);
        out[0] = make_uint4(f0, bits(v[2]), f1, f5);
        out[1] = make_uint4(bits(v[0]), f6, bits(v[1]), f7);
    }
}

// compose_pixel (resample.cuh) of pixel (x, y) with whole words: the same halves, but one load and one store per pixel and field instead of
// one per byte. `head01`, `head23`: the head's {r, g} and {b, logit}; `factors`: the frame's residual_scale and blend_cap.
__device__ __forceinline__ void half_compose_pixel(const uint8_t* input, uint8_t* output, int input_pitch, int output_pitch, int width, unsigned factors,
                                                   __half2 head01, __half2 head23, const Half* warped, Half* history, int x, int y) {
    const ptrdiff_t i = static_cast<ptrdiff_t>(y) * width + x;
    const unsigned rgba = *reinterpret_cast<const unsigned*>(input + static_cast<ptrdiff_t>(y) * input_pitch + x * 4);
    const uint2 seen = reinterpret_cast<const uint2*>(warped)[i];                       // {r, g}, {b, 1 or 0 = valid}
    Half weight = half(0);
    if (seen.y >> 16) weight = clamp01(__hdiv(__ushort_as_half(static_cast<unsigned short>(factors >> 16)), __hadd(half(1), hexp(__hneg(__high2half(head23))))));
    constexpr float byte = 1.f / 255.f;                                                 // the same halves as a division, for all 256 values
    const __half2 zero = __float2half2_rn(0.f), one = __float2half2_rn(1.f), blend = both(weight), scale = both(__ushort_as_half(static_cast<unsigned short>(factors)));
    __half2 rg = __floats2half2_rn((rgba & 255u) * byte, (rgba >> 8 & 255u) * byte), b = __floats2half2_rn((rgba >> 16 & 255u) * byte, 0.f);
    rg = __hmin2(__hmax2(__hadd2(rg, __hmul2(head01, scale)), zero), one);
    b = __hmin2(__hmax2(__hadd2(b, __hmul2(head23, scale)), zero), one);                // its second half is not a colour and is not kept
    rg = __hmin2(__hmax2(__hfma2(blend, __hsub2(h2(seen.x), rg), rg), zero), one);
    b = __hmin2(__hmax2(__hfma2(blend, __hsub2(h2(seen.y), b), b), zero), one);
    const unsigned red = static_cast<unsigned>(__float2int_rn(__low2float(rg) * 255.f)), green = static_cast<unsigned>(__float2int_rn(__high2float(rg) * 255.f));
    const unsigned blue = static_cast<unsigned>(__float2int_rn(__low2float(b) * 255.f));
    *reinterpret_cast<unsigned*>(output + static_cast<ptrdiff_t>(y) * output_pitch + x * 4) = red | green << 8 | blue << 16 | (rgba & 0xff000000u);
    reinterpret_cast<uint2*>(history)[i] = make_uint2(bits(rg), bits(b) & 0xffffu);
}

__global__ void half_compose(const FrameData* slot, Geometry full, Geometry g, Conditioning control, const Half* head, const Half* warped, Half* history) {
    const int quads = g.width + 1, i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= quads * (g.height + 1)) return;
    // Output pixels (2 qx - 1, 2 qx) x (2 qy - 1, 2 qy) lie between the head pixels (qx - 1, qx) x (qy - 1, qy), a quarter of a head pixel
    // from the nearer one; at the border the nearer one is the only one.
    const int qx = i % quads, qy = i / quads;
    const int x0 = max(qx - 1, 0), x1 = min(qx, g.width - 1), y0 = max(qy - 1, 0), y1 = min(qy, g.height - 1);
    const auto at = [&](int y, int x) { return ldq(head + (static_cast<size_t>(y) * g.padded_width + x) * 4); };
    const unsigned long long ta = at(y0, x0), tb = at(y0, x1), tc = at(y1, x0), td = at(y1, x1);
    const __half2 near = __float2half2_rn(0.25f), far = __float2half2_rn(0.75f);
    unsigned result[2][2][2];   // [yy][xx][{r, g} or {b, logit}]
    #pragma unroll
    for (int k = 0; k < 2; ++k) {
        const __half2 a = h2(static_cast<unsigned>(ta >> (32 * k))), b = h2(static_cast<unsigned>(tb >> (32 * k)));
        const __half2 c = h2(static_cast<unsigned>(tc >> (32 * k))), d = h2(static_cast<unsigned>(td >> (32 * k)));
        const __half2 across = __hsub2(b, a), below = __hsub2(d, c);
        const __half2 top[2] = {__hfma2(near, across, a), __hfma2(far, across, a)};
        const __half2 bottom[2] = {__hfma2(near, below, c), __hfma2(far, below, c)};
        #pragma unroll
        for (int xx = 0; xx < 2; ++xx) {
            const __half2 rise = __hsub2(bottom[xx], top[xx]);
            result[0][xx][k] = bits(__hfma2(near, rise, top[xx]));
            result[1][xx][k] = bits(__hfma2(far, rise, top[xx]));
        }
    }
    const uint8_t* const input = slot->input;
    uint8_t* const output = slot->output;
    const int input_pitch = slot->input_pitch, output_pitch = slot->output_pitch;
    const unsigned factors = static_cast<unsigned>(__half_as_ushort(control.residual_scale[0])) | static_cast<unsigned>(__half_as_ushort(control.residual_scale[1])) << 16;
    #pragma unroll
    for (int yy = 0; yy < 2; ++yy) {
        const int y = 2 * qy - 1 + yy;
        if (y < 0 || y >= full.height) continue;
        #pragma unroll
        for (int xx = 0; xx < 2; ++xx) {
            const int x = 2 * qx - 1 + xx;
            if (x < 0 || x >= full.width) continue;
            half_compose_pixel(input, output, input_pitch, output_pitch, full.width, factors, h2(result[yy][xx][0]), h2(result[yy][xx][1]), warped, history, x, y);
        }
    }
}
