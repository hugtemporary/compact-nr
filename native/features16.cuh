// Compact feature field for the lift inside the first block's kernel (onepass32.cuh, MODE 3): 16 bytes per padded
// pixel instead of 16 halves, and already the lift's A operand, so that kernel neither converts nor stages it.
//
// Of the 16 features only nine vary from pixel to pixel: three of noise, the colour, the warped history. The
// constant 1 and the six conditioning values are the same everywhere, so their columns of the lift collapse into
// one bias column (lift16_matrix, on the host). The 16 k of a pixel:
//   0..2    noise, one E4M3 term (a 3-bit mantissa on a Gaussian sample is still a Gaussian sample)
//   3..8    colour and history, first term q1 = E4M3(x)
//   9..14   their second term q2 = E4M3((x - q1) * 16), against weights W / 16. These features are below 2^-4, where
//           E4M3 is fixed point with a step of 2^-9: the pair resolves 2^-14, an eighth of one 8-bit colour step
//   15      1.0, against the bias column
// Outside the field the kernel reads zeros, the constant included: a zero state, as before.

// Lift matrix over those 16 k, [32][32] with K padded to 32 (one k step), from the FP16 lift [32][16].
inline void lift16_matrix(const Half* lift, const Conditioning& control, Half* out, float& largest) {
    largest = 0;
    for (int n = 0; n < 32; ++n) {
        float row[32] = {};
        auto w = [&](int k) { return __half2float(lift[n * 16 + k]); };
        for (int k = 0; k < 3; ++k) row[k] = w(k);
        for (int k = 0; k < 6; ++k) {
            row[3 + k] = w(4 + k);
            row[9 + k] = w(4 + k) / 16.f;
        }
        row[15] = w(3);
        for (int c = 0; c < 6; ++c) row[15] += w(10 + c) * __half2float(control.lanes[c]);
        for (int k = 0; k < 32; ++k) {
            out[n * 32 + k] = __float2half(row[k]);
            largest = std::max(largest, std::fabs(row[k]));
        }
    }
}

// Warp + features, one thread per padded pixel, 16 contiguous bytes per thread.
__global__ void features16(const FrameData* slot, Geometry g, Conditioning control, const Half* history, Half* warped, Byte* output, int start) {   // start: the launch's first CTA
#if NR_HAS_E4
    int i = (start + blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= g.padded_width * g.padded_height) return;
    unsigned f[8];
    pixel_features(slot, g, control, history, warped, i, f);
    unsigned q1[3], q2[3];
    const __half2 sixteen = __float2half2_rn(16.f);
    #pragma unroll
    for (int k = 0; k < 3; ++k) {
        q1[k] = e4pair(f[2 + k]);
        q2[k] = e4pair(bits(__hmul2(__hsub2(h2(f[2 + k]), h2(f16pair(q1[k]))), sixteen)));
    }
    const unsigned noise = e4pair(f[0]) | (e4pair(f[1]) & 0xffu) << 16;                 // k 0, 1, 2
    const unsigned one = e4pair(pack(__float2half_rn(1.f), __float2half_rn(0.f))) & 0xffu;
    *reinterpret_cast<uint4*>(output + static_cast<size_t>(i) * 16) = make_uint4(
        noise | (q1[0] & 0xffu) << 24,                                                    // k 3
        q1[0] >> 8 | q1[1] << 8 | (q1[2] & 0xffu) << 24,                                  // k 4, 5 6, 7
        q1[2] >> 8 | q2[0] << 8 | (q2[1] & 0xffu) << 24,                                  // k 8, 9 10, 11
        q2[1] >> 8 | q2[2] << 8 | one << 24);                                             // k 12, 13 14, 15
#endif
}
