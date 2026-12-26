// nr-dropin's 32-channel blocks of its FP16 paths inside this engine: NR_PTX bit 64 (the four half-resolution blocks)
// and bit 128 (`first` and `last`). DECISIONS D28 step 4; merge swarm 2, track p32 (docs/reports/merge/p32.md).
// Included behind onepass32_f16.cuh. The kernels are nr-dropin's text, unchanged (ptx.cuh); this file holds what the
// stage needs around them: the feature kernel in nr-dropin's pixel order and the tensors its kernels read, derived on
// the host as nr_prepare_fp16_pack() does (vendor/nr-dropin/dll/src/nr_weights.cpp). tools/ptx/check_c32.py runs the
// same kernels with the same derivation (its derive()) outside the engine, against NumPy.
//
//   ptx_v2 (m16n8k16), one kernel a block (block_f16.py), 32 x 16 pixels a CTA:
//     block_c32_lift_avg_f16_k16   `first`: lift, block, and the 2x2 average of its output
//     block_c32_std_f16_k16        encoder.0.0, encoder.0.1, decoder.0.1
//     block_c32_up_f16_k16         decoder.0.0: bilinear upsample + skip * gain in front
//     block_c32_up_head_f16_k16    `last`: the same in front, the head behind
//   ptx_v2_k8 (m16n8k8), two kernels a block (v2_f16.py, v2_lr.py): the feed-forward with the block's input stage, 512
//   pixels a CTA, then value + depthwise 3x3 + projection, 16 x 8 pixels a CTA:
//     ffn_c32_lift_folded_lr_f16_k8, ffn_c32_std_f16_k8, ffn_c32_up_lr_f16_k8
//     dwblk_c32_avg_lr_f16_k8 (also writes the 2x2 average), dwblk_c32_std_lr_f16_k8, dwblk_c32_head_lr_f16_k8
//
// Formats at the stage's boundaries:
// - A 32-channel state is [rows][width][32] FP16 in both engines, 64 bytes a pixel. nr-dropin's kernels take the
//   channels in natural order; this engine's one-pass kernels keep them in fragment order (memory word 4j + q is the
//   channel pair 8q + 2j: onepass32_f16.cuh). That is a permutation of the channels only, and a block keeps the order
//   of its input (both residuals), so nr-dropin's kernels run on a state in any order when their weights are permuted
//   on the host: `order` below. Nothing is converted on the card.
//     bit 64: natural, because the fields around the stage are natural already (pool_, up_scratch_ of mid16.cuh); this
//             engine's `first` writes its pooled field in natural order (`order` bit 16) and its `last` reads the low
//             rows in natural order (bit 32).
//     bit 128 alone: fragment order, so that this engine's half-resolution blocks read and write what they always do.
// - The feature pixel of nr-dropin's first kernel (preprocess_v1.comp, short form) is this engine's features_h16 pixel
//   with words 1 and 2 exchanged: ptx32_features below.
// - Its first kernel takes the constant features 10 to 15 as launch parameters. A launch parameter is fixed in the
//   captured graph and these follow nr_set_params, so they are folded into the column of the constant feature 3 (which
//   is 1 inside the field and 0 outside, like the others), as the FP8 lift's table does (features16.cuh), and the kernel
//   is given zeros. fold_lift() is run again when they change (Engine::apply_params).
// - The head's four channels go to head_ as this engine's own `last` writes them; compose4 reads them.
#pragma once

// nr-dropin's 16-byte feature pixel, one thread per padded pixel:
//   word 0: noise 0, 1    word 1: noise 2, history r    word 2: history g, b    word 3: the picture's r, g, b bytes
// (history: the feature, (warped - 1/2) / 8). The arithmetic is features_h16's (onepass32_f16.cuh), value for value;
// the padding must be smaller than the picture, as there.
__global__ void ptx32_features(const FrameData* slot, Geometry g, const Half* history, Half* warped, Byte* output) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= g.padded_width * g.padded_height) return;
    const FrameView view = view_frame(slot, g);
    const int px = i % g.padded_width, py = i / g.padded_width;
    const int x = min(px, 2 * (g.width - 1) - px), y = min(py, 2 * (g.height - 1) - py);
    const uint8_t* const src = view.f.input + static_cast<ptrdiff_t>(y) * view.f.input_pitch + x * 4;
    const unsigned red = src[0], green = src[1], blue = src[2];
    constexpr float byte = 1.f / 255.f;
    __half2 past01, past2;
    warped_pixel<false>(view, g, history, x, y, __floats2half2_rn(red * byte, green * byte), blue * byte, past01, past2);
    if (px < g.width && py < g.height) {
        reinterpret_cast<uint2*>(warped)[static_cast<ptrdiff_t>(py) * g.width + px] = make_uint2(bits(past01), bits(past2));
    }
    float n[3];
    pixel_noise<false>(view.seed + static_cast<unsigned>(i) * 4, view.f.noise, n);
    const __half2 middle = __float2half2_rn(0.5f), eighth = __float2half2_rn(0.125f);
    const unsigned h01 = bits(__hmul2(__hsub2(past01, middle), eighth)), h2x = bits(__hmul2(__hsub2(past2, middle), eighth));
    reinterpret_cast<uint4*>(output)[i] = make_uint4(bits(__floats2half2_rn(n[0], n[1])), (bits(__floats2half2_rn(n[2], 0.f)) & 0xffffu) | h01 << 16,
                                                     h01 >> 16 | h2x << 16, red | green << 8 | blue << 16);
}

namespace ptx32 {

using Words = std::vector<uint16_t>;   // FP16 values as they lie in memory

inline double value_of(uint16_t v) { Half h; std::memcpy(&h, &v, sizeof(h)); return __half2float(h); }
inline uint16_t half_of(double v) { const Half h = __float2half(static_cast<float>(v)); uint16_t r; std::memcpy(&r, &h, sizeof(r)); return r; }

// This engine's fragment order: memory channel m of a pixel is the model's channel fragment_channel(m).
inline int fragment_channel(int m) { return 8 * (m / 2 % 4) + 2 * (m / 8) + m % 2; }
struct Order {
    int channel[32];
    explicit Order(bool fragment) { for (int m = 0; m < 32; ++m) channel[m] = fragment ? fragment_channel(m) : m; }
};

// A block's tensors as the model has them.
struct Source { Words expand, contract, value, dwconv, project, ffn_gain, attention_gain; };   // [128][32], [32][128], [32][32], [32][9], [32][32], [32], [32]

// The same as nr-dropin's kernels read them, for a state whose channels are in `order`.
struct Block {
    Words expand;     // [128][32], columns in the state's order (pW1; `first` reads Lift::expand instead)
    Words contract;   // m16n8k16: contract.frag [hidden / 32][32][hidden % 32]; m16n8k8: [32][128]. Rows in the state's order (pW2)
    Words value;      // [32][32], columns in the state's order (pWv)
    Words taps;       // m16n8k16: dwconv.toep [32][32 lanes][8]; m16n8k8: dwconv.taps [channel / 8][9][channel % 8]
    Words project;    // [32][32], rows in the state's order (pWo; `last` reads Head::project instead)
    Words ffn_gain, attention_gain;
};

inline Words permuted(const Words& gain, const Order& order) {
    Words out(32);
    for (int m = 0; m < 32; ++m) out[m] = gain[order.channel[m]];
    return out;
}

inline Block derive(const Source& s, const Order& order, bool k8) {
    Block b;
    b.expand.resize(128 * 32);
    for (int h = 0; h < 128; ++h) for (int m = 0; m < 32; ++m) b.expand[h * 32 + m] = s.expand[h * 32 + order.channel[m]];
    b.contract.resize(32 * 128);
    for (int m = 0; m < 32; ++m) {
        for (int h = 0; h < 128; ++h) {
            const uint16_t v = s.contract[order.channel[m] * 128 + h];
            if (k8) b.contract[m * 128 + h] = v;
            else b.contract[(h / 32) * 1024 + m * 32 + h % 32] = v;
        }
    }
    b.value.resize(32 * 32);
    b.project.resize(32 * 32);
    for (int n = 0; n < 32; ++n) {
        for (int m = 0; m < 32; ++m) {
            b.value[n * 32 + m] = s.value[n * 32 + order.channel[m]];
            b.project[m * 32 + n] = s.project[order.channel[m] * 32 + n];
        }
    }
    if (k8) {
        b.taps.resize(32 * 9);
        for (int c = 0; c < 32; ++c) for (int k = 0; k < 9; ++k) b.taps[(c / 8) * 72 + k * 8 + c % 8] = s.dwconv[c * 9 + k];
    } else {
        // Row-Toeplitz fragments (block_f16.py, toeplitz_fragment_f16_block): for output pixel n of a tile of 8, word q < 3
        // of lane t holds the taps on input row q, pixels 2t and 2t + 1; word 3 those on pixels -1 and 8 of row t.
        b.taps.assign(32 * 32 * 8, 0);
        for (int c = 0; c < 32; ++c) {
            for (int lane = 0; lane < 32; ++lane) {
                const int n = lane >> 2, t = lane & 3;
                auto at = [&](int ky, int x) -> uint16_t {
                    const int kx = x - n + 1;
                    return kx >= 0 && kx < 3 ? s.dwconv[c * 9 + ky * 3 + kx] : uint16_t(0);
                };
                uint16_t* o = &b.taps[(c * 32 + lane) * 8];
                for (int q = 0; q < 3; ++q) {
                    o[2 * q] = at(q, 2 * t);
                    o[2 * q + 1] = at(q, 2 * t + 1);
                }
                if (t < 3) {
                    o[6] = at(t, -1);
                    o[7] = at(t, 8);
                }
            }
        }
    }
    b.ffn_gain = permuted(s.ffn_gain, order);
    b.attention_gain = permuted(s.attention_gain, order);
    return b;
}

// `first`: the lift [32][16] with its rows in the state's order, and expand x lift [128][16], both before the constant
// features are folded in (kept on the host for fold_lift).
struct Lift { std::vector<double> lift, expand; };

inline Lift lift_of(const Words& lift, const Words& expand, const Order& order) {
    Lift out;
    out.lift.resize(32 * 16);
    for (int m = 0; m < 32; ++m) for (int k = 0; k < 16; ++k) out.lift[m * 16 + k] = value_of(lift[order.channel[m] * 16 + k]);
    out.expand.assign(128 * 16, 0.0);
    for (int h = 0; h < 128; ++h) {
        for (int k = 0; k < 16; ++k) {
            double sum = 0;
            for (int c = 0; c < 32; ++c) sum += value_of(expand[h * 32 + c]) * value_of(lift[c * 16 + k]);
            out.expand[h * 16 + k] = sum;
        }
    }
    return out;
}

// The two tensors of `first` for the constant features `lanes` (features 10 to 15), folded into feature 3:
// `lift` [32][16] (pLift) and `expand`: m16n8k16 expand.lifted [16 tiles][32 lanes][4], m16n8k8 expand.folded [128][16] (pW1).
inline void fold_lift(const Lift& source, const float lanes[6], bool k8, Words& lift, Words& expand) {
    auto folded = [&](const std::vector<double>& matrix, int row, int k) {
        double v = matrix[row * 16 + k];
        if (k == 3) for (int c = 0; c < 6; ++c) v += matrix[row * 16 + 10 + c] * lanes[c];
        return half_of(v);
    };
    lift.resize(32 * 16);
    for (int m = 0; m < 32; ++m) for (int k = 0; k < 16; ++k) lift[m * 16 + k] = folded(source.lift, m, k);
    expand.resize(128 * 16);
    if (k8) {
        for (int h = 0; h < 128; ++h) for (int k = 0; k < 16; ++k) expand[h * 16 + k] = folded(source.expand, h, k);
        return;
    }
    for (int tile = 0; tile < 16; ++tile) {
        for (int lane = 0; lane < 32; ++lane) {
            const int g = lane >> 2, row = 32 * (tile / 4) + 8 * (g >> 1) + (g & 1) + 2 * (tile % 4);
            for (int j = 0; j < 4; ++j) expand[(tile * 32 + lane) * 4 + j] = folded(source.expand, row, 4 * (lane & 3) + j);
        }
    }
}

// `last`: the head [4][32] with its columns in the state's order (pHead), and head x project: m16n8k16
// project.headed [32 lanes][8], m16n8k8 project.headrow [8][32] (pWo), both with four of the eight rows.
struct Head { Words head, project; };

inline Head head_of(const Words& head, const Words& project, const Order& order, bool k8) {
    Head out;
    out.head.resize(4 * 32);
    for (int n = 0; n < 4; ++n) for (int m = 0; m < 32; ++m) out.head[n * 32 + m] = head[n * 32 + order.channel[m]];
    uint16_t headed[4][32];
    for (int n = 0; n < 4; ++n) {
        for (int k = 0; k < 32; ++k) {
            double sum = 0;
            for (int c = 0; c < 32; ++c) sum += value_of(head[n * 32 + c]) * value_of(project[c * 32 + k]);
            headed[n][k] = half_of(sum);
        }
    }
    out.project.assign(32 * 8, 0);
    if (k8) {
        for (int n = 0; n < 4; ++n) for (int k = 0; k < 32; ++k) out.project[n * 32 + k] = headed[n][k];
    } else {
        for (int lane = 0; lane < 16; ++lane) {
            for (int i = 0; i < 8; ++i) out.project[lane * 8 + i] = headed[lane >> 2][8 * (i >> 1) + 2 * (lane & 3) + (i & 1)];
        }
    }
    return out;
}

}   // namespace ptx32
