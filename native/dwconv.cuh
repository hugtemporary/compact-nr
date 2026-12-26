// DWConv blocks of the distilled compact model: value projection -> 3x3 depthwise convolution -> output projection,
// in place of window attention. SM75 only: m16n8k8 FP16 MMA through tile_linear32, scalar FP32 for the nine taps.

// Generic path, any channel count. Zero padding at the field's edges, as Conv2d(padding=1).
__global__ void depthwise3x3(const Half* input, Half* output, const Half* weights,
                             int width, int height, int channels) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height * channels) return;
    int c = i % channels, pixel = i / channels, x = pixel % width, y = pixel / width;
    const Half* w = weights + c * 9;
    float sum = 0;
    #pragma unroll
    for (int dy = -1; dy <= 1; ++dy) {
        int yy = y + dy;
        if (yy < 0 || yy >= height) continue;
        #pragma unroll
        for (int dx = -1; dx <= 1; ++dx) {
            int xx = x + dx;
            if (xx < 0 || xx >= width) continue;
            sum += __half2float(w[(dy + 1) * 3 + dx + 1]) * __half2float(input[(yy * width + xx) * channels + c]);
        }
    }
    output[i] = __float2half_rn(sum);
}

// 2x bilinear upsample (align_corners=False) merged into the skip, as up_merge does for nearest neighbour.
__global__ void up_merge_bilinear(const Half* input, Half* skip, int width, int height, int channels,
                                  const Half* skip_gain, const Half* up_gain) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= width * height * channels) return;
    int row = i / channels, c = i % channels, x = row % width, y = row / width;
    int sw = width / 2, sh = height / 2;
    float sx = fmaxf(0.f, (x + 0.5f) * 0.5f - 0.5f), sy = fmaxf(0.f, (y + 0.5f) * 0.5f - 0.5f);
    int x0 = static_cast<int>(sx), y0 = static_cast<int>(sy);
    int x1 = min(x0 + 1, sw - 1), y1 = min(y0 + 1, sh - 1);
    float fx = sx - x0, fy = sy - y0;
    auto at = [&](int yy, int xx) { return __half2float(input[(yy * sw + xx) * channels + c]); };
    float top = at(y0, x0) + fx * (at(y0, x1) - at(y0, x0));
    float bottom = at(y1, x0) + fx * (at(y1, x1) - at(y1, x0));
    float up = top + fy * (bottom - top);
    if (up_gain) up *= __half2float(up_gain[c]);
    skip[i] = __float2half_rn(up + __half2float(skip[i]) * __half2float(skip_gain[c]));
}

// Fused 32-channel DWConv block, pass 1: feed-forward, its residual, and the value projection.
// One CTA per 64 consecutive pixels, four warps. Writes the updated state and the value field.
__global__ void fused_ffn_value32(Half* state, Half* value, int rows, const Half* expand,
                                  const Half* contract, const Half* ffn_gain, const Half* value_weight) {
    __shared__ alignas(16) Half x[64 * 32], temp[64 * 32], wide[64 * 128];
    int t = threadIdx.x, base = blockIdx.x * 64;
    #pragma unroll
    for (int i = t; i < 64 * 16; i += 128) {
        int r = base + i / 16;
        put_word(x + 2 * i, r < rows ? word(state + static_cast<size_t>(base) * 32 + 2 * i) : 0u);
    }
    __syncthreads();
    tile_linear32<32, 128, true>(x, expand, wide);
    tile_linear32<128, 32>(wide, contract, temp);
    // Thread t always lands on the same channel pair: 2 * (t % 16).
    Half g0 = ffn_gain[2 * (t % 16)], g1 = ffn_gain[2 * (t % 16) + 1];
    #pragma unroll
    for (int i = t; i < 64 * 16; i += 128) {
        Half a = __hadd(temp[2 * i], __hmul(x[2 * i], g0));
        Half b = __hadd(temp[2 * i + 1], __hmul(x[2 * i + 1], g1));
        unsigned packed = pack(a, b);
        put_word(x + 2 * i, packed);
        if (base + i / 16 < rows) put_word(state + static_cast<size_t>(base) * 32 + 2 * i, packed);
    }
    __syncthreads();
    tile_linear32<32, 32>(x, value_weight, temp);
    #pragma unroll
    for (int i = t; i < 64 * 16; i += 128) {
        if (base + i / 16 < rows) put_word(value + static_cast<size_t>(base) * 32 + 2 * i, word(temp + 2 * i));
    }
}

// Pass 2: the depthwise convolution of the value field, the output projection and the block's residual.
__global__ void fused_dw_project32(Half* state, const Half* value, int width, int height,
                                   const Half* depthwise, const Half* project, const Half* gain) {
    __shared__ alignas(16) Half conv[64 * 32], out[64 * 32];
    int t = threadIdx.x, base = blockIdx.x * 64, rows = width * height;
    // Thread t always lands on channel t % 32: its nine taps stay in registers.
    int c = t % 32;
    float w[9];
    #pragma unroll
    for (int k = 0; k < 9; ++k) w[k] = __half2float(depthwise[c * 9 + k]);
    #pragma unroll
    for (int i = t; i < 64 * 32; i += 128) {
        int r = base + i / 32;
        float sum = 0;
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
                    sum += w[(dy + 1) * 3 + dx + 1] * __half2float(value[(static_cast<size_t>(yy) * width + xx) * 32 + c]);
                }
            }
        }
        conv[i] = __float2half_rn(sum);
    }
    __syncthreads();
    tile_linear32<32, 32>(conv, project, out);
    Half g0 = gain[2 * (t % 16)], g1 = gain[2 * (t % 16) + 1];
    #pragma unroll
    for (int i = t; i < 64 * 16; i += 128) {
        if (base + i / 16 >= rows) continue;
        Half* cell = state + static_cast<size_t>(base) * 32 + 2 * i;
        unsigned old = word(cell);
        Half a = __hadd(out[2 * i], __hmul(low_half(old), g0));
        Half b = __hadd(out[2 * i + 1], __hmul(high_half(old), g1));
        put_word(cell, pack(a, b));
    }
}
