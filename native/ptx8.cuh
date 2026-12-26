// m2/p8: what NR_PTX8 needs beside nr-dropin's own kernels (ptx.cuh; the stages are in engine.cu, ptx8_*).
//
// nr-dropin's FP8 depthwise kernel (dwconv3x3_io8_e4m3_f16acc_ptx) runs the 3x3 convolution as a matrix product: 32
// bytes of K are ten pixels of three rows, and the B operand of a channel holds its nine taps at the places where a
// column of the output reads them. This kernel writes that operand from the taps, as toeplitz_lane() of
// vendor/nr-dropin/dll/src/nr_weights.cpp does on the host:
//   taps [C][9] FP16 (ky * 3 + kx)  ->  [C][32 lanes][8 E4M3 bytes]; lane = 4 * n + t: output column n, t < 3: the
//   pixels 0..7 of row t; t = 3: the pixels 8 and 9 of the three rows.
// One thread per lane. The taps are rounded to nearest E4M3, without a scale, like every weight of that path.
__global__ void ptx8_toeplitz(const Half* taps, Byte* output, int channels) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= channels * 32) return;
    const int c = i / 32, lane = i % 32, n = lane >> 2, t = lane & 3;
    const unsigned short* w = reinterpret_cast<const unsigned short*>(taps) + c * 9;
    Byte v[8];
    #pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int ky = t < 3 ? t : j >> 1, px = t < 3 ? j : 8 + (j & 1), kx = px - n;
        v[j] = (t < 3 || j < 6) && kx >= 0 && kx < 3 ? static_cast<Byte>(e4pair(w[ky * 3 + kx]) & 0xffu) : Byte(0);
    }
    #pragma unroll
    for (int j = 0; j < 8; ++j) output[static_cast<size_t>(i) * 8 + j] = v[j];
}
