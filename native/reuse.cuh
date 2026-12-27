// NR_REUSE=1: half of the eight global blocks each frame, the other half from the frame before (docs/reports/lab/cache.md). Another
// picture than the default's, off by default.
//
// A block is x = ffn(x) + x * gain, then x = attn(x) + x * gain. Four blocks in a row therefore are x_out = D + x_in * G, with G the
// product of their eight gains. D is what is kept from one frame to the next, never x: the state always carries this frame's encoder.
// Three graphs over the same buffers: full (both halves computed, both D written), even (blocks 0 to 3 computed, 4 to 7 as D + x * G)
// and odd (the reverse). enqueue() picks one with a counter; nothing is copied and nothing waits. A picture that jumps (a cut the host
// does not flag) is seen on the card by global_moved; the CPU reads that at the next frame, which then is a full one, and the one after.

struct Reuse {
    Half* state;                  // [cells], the global stage's FP16 state in its own order
    Byte* image;                  // the FP8 path's A-FM image of the new state, or null
    Half* entry;                  // the state in front of the four blocks that are computed
    Half* store;                  // null, or the D to write: state - entry * store_gain
    const float* store_gain;      // [1024]
    const Half* apply;            // null, or the D to read: the new state is apply + state * apply_gain
    const float* apply_gain;
    bool keep;                    // the (new) state goes to `entry`
};

// How far the state in front of the first block has moved since the frame before, |now - before|^2 / |now|^2, and `before` renewed. The
// order of the cells does not matter. Its answer goes to memory the CPU reads without waiting: the frame's number and the ratio in one word.
__global__ void global_moved(const Half* state, Half* before, float2* sums, int count) {
    float d = 0, s = 0;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < static_cast<size_t>(count); i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const float now = __half2float(state[i]), e = now - __half2float(before[i]);
        before[i] = state[i];
        d += e * e;
        s += now * now;
    }
    for (int w = 1; w < 32; w *= 2) {
        d += __shfl_xor_sync(0xffffffffu, d, w);
        s += __shfl_xor_sync(0xffffffffu, s, w);
    }
    if (threadIdx.x % 32 == 0) {
        atomicAdd(&sums->x, d);
        atomicAdd(&sums->y, s);
    }
}
__global__ void global_moved_tell(float2* sums, unsigned* frame, unsigned long long* host) {
    const float ratio = sums->y > 0 ? sums->x / sums->y : 0.f;
    *sums = make_float2(0.f, 0.f);
    *host = static_cast<unsigned long long>(++*frame) << 32 | __float_as_uint(ratio);
}

// One thread per lane slot. FM: the S-FM state of global_fm.cuh, two uint4 a slot (32 columns); else A-FM16 of global16.cuh, one (16 columns).
// In both, word w of a slot holds two neighbouring channels of one row.
template<bool FM>
__global__ void global_reuse(Reuse r, int tiles, int C) {
    constexpr int columns = FM ? 32 : 16, words = FM ? 8 : 4;
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= C / columns * tiles * 32) return;
    const int lane = i % 32, group = i / 32 / tiles, j = lane % 4;
    const size_t at = static_cast<size_t>(i) * words;
    unsigned* const state = reinterpret_cast<unsigned*>(r.state) + at;
    unsigned d[8];
    #pragma unroll
    for (int w = 0; w < words; ++w) {
        const int c = columns * group + 8 * (w / 2) + 2 * j;
        __half2 x = h2(state[w]);
        float a = __half2float(__low2half(x)), b = __half2float(__high2half(x));
        if (r.store) {
            const __half2 e = h2(reinterpret_cast<const unsigned*>(r.entry)[at + w]);
            reinterpret_cast<unsigned*>(r.store)[at + w] = bits(__floats2half2_rn(a - __half2float(__low2half(e)) * r.store_gain[c],
                                                                                 b - __half2float(__high2half(e)) * r.store_gain[c + 1]));
        }
        if (r.apply) {
            const __half2 k = h2(reinterpret_cast<const unsigned*>(r.apply)[at + w]);
            a = __half2float(__low2half(k)) + a * r.apply_gain[c];
            b = __half2float(__high2half(k)) + b * r.apply_gain[c + 1];
            x = __floats2half2_rn(a, b);
            state[w] = bits(x);
        }
        d[w] = bits(x);
        if (r.keep) reinterpret_cast<unsigned*>(r.entry)[at + w] = d[w];
    }
    if constexpr (FM) {
        if (r.apply && r.image) {
            const unsigned pairs[4][2] = {{d[0], d[1]}, {d[2], d[3]}, {d[4], d[5]}, {d[6], d[7]}};
            unsigned f[4];
            to_fragment(f, pairs);
            reinterpret_cast<uint4*>(r.image)[i] = make_uint4(f[0], f[1], f[2], f[3]);
        }
    }
}
