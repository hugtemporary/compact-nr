// INT8 operands for the FP16 path of the RTX 30 (QUANTIZATION Q6, DECISIONS D57):
//   mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32   sm_80 and newer: twice the products of f16 m16n8k16 in the same four clocks.
// What every INT8 kernel shares. State, gains, depthwise convolutions and activation functions stay FP16; only the operands of an MMA
// are s8 and only its sums are s32.
//
// Numbers. Activation: x[k] = step[k] * q[k], one step per input channel (<weights>.i8cal, tools/qcal/int8cal.py). Weight:
// w[n][k] * step[k] = scale[n] * p[n][k], one scale per output channel, the row's peak over 127. So sum(q p) * scale[n] is the product:
// the steps cost nothing in the MMA, and the epilogue that writes an operand multiplies by the reader's 1 / step.
// Integer sums do not depend on their order: any launch shape, any split of K, any band gives the same bytes.
//
// Layout. An s8 fragment has the shape of an E4M3 one: A four words, k step 32; B two. Lane (g, j) of an accumulator holds
// rows g and g + 8 of columns 2j and 2j + 1, as f16 does, in four words instead of two. to_fragment8 joins two neighbouring column
// tiles into A words as to_fragment (fp8.cuh) does, with the same permutation of the next layer's K axis: the weights' orders and their
// repacking kernels (global_weights_fm, repack_units of window_e4.cuh) hold for s8 as they are.
#pragma once
#if __CUDA_ARCH__ >= 800 || !defined(__CUDA_ARCH__)
#define NR_HAS_I8 1
#else
#define NR_HAS_I8 0
#endif

struct I8W {                      // the weights of one product
    const Byte* w = nullptr;      // s8, in the order of its kernel
    const float* scale = nullptr; // [N]
};

#if NR_HAS_I8
__device__ __forceinline__ void mma8(unsigned (&d)[4], const uint4& a, unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3]) : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
#else
__device__ __forceinline__ void mma8(unsigned (&)[4], const uint4&, unsigned, unsigned) {}   // the sm_75 image never launches these kernels
#endif

// Two sums -> two halves: sum * scale, rounded once from FP32.
__device__ __forceinline__ unsigned i8_halves(unsigned s0, unsigned s1, const float2& scale) {
    return bits(__floats2half2_rn(static_cast<float>(static_cast<int>(s0)) * scale.x, static_cast<float>(static_cast<int>(s1)) * scale.y));
}
// The same without a conversion for K <= 256, where |sum| <= 256 * 127^2 < 2^22 whatever the operands: a sum started at i8_start IS
// the FP32 value 1.5 * 2^23 + sum.
constexpr unsigned i8_start = 0x4B400000u;
__device__ __forceinline__ unsigned i8_halves_short(unsigned s0, unsigned s1, const float2& scale) {
    return bits(__floats2half2_rn((__uint_as_float(s0) - 12582912.f) * scale.x, (__uint_as_float(s1) - 12582912.f) * scale.y));
}

// Two halves -> two codes in the low bytes of the two halves of a word: t = sat(x * inverse + 0.5), t * 254 + 1409 = 1536 + q, whose low
// byte is q in -127..127 (nr-dropin's quantiser, vendor/nr-dropin/tools/ptx_gen/v2_i8.py, MIT). `inverse` = 1 / (254 step).
__device__ __forceinline__ unsigned i8_code2(unsigned x, __half2 inverse) {
    unsigned t;
    asm("fma.rn.sat.f16x2 %0, %1, %2, %3;" : "=r"(t) : "r"(x), "r"(bits(inverse)), "r"(0x38003800u));
    return bits(__hfma2(h2(t), h2(0x5BF05BF0u), h2(0x65816581u)));
}
__device__ __forceinline__ unsigned i8_join(unsigned a, unsigned b) {   // the low bytes of four halves
    unsigned r;
    asm("prmt.b32 %0, %1, %2, 0x6420;" : "=r"(r) : "r"(a), "r"(b));
    return r;
}
// d: [column tile][row half], halves of columns 2j, 2j + 1; inverse: per column tile -> the A fragment of the next layer's k step.
__device__ __forceinline__ uint4 to_fragment8(const unsigned (&d)[4][2], const __half2 (&inverse)[4]) {
    return make_uint4(i8_join(i8_code2(d[0][0], inverse[0]), i8_code2(d[1][0], inverse[1])), i8_join(i8_code2(d[0][1], inverse[0]), i8_code2(d[1][1], inverse[1])),
                      i8_join(i8_code2(d[2][0], inverse[2]), i8_code2(d[3][0], inverse[3])), i8_join(i8_code2(d[2][1], inverse[2]), i8_code2(d[3][1], inverse[3])));
}

// Weights [N][K] in natural order -> s8 codes [N][K] in natural order and scale[N]. One CTA of 32 threads per row. The source is FP16
// (`half`) or E4M3 bytes on the grid 2^-exponent (`codes`, factor = 2^-exponent); step == nullptr: ones.
__device__ __forceinline__ float i8_source(const Half* half, const Byte* codes, float factor, size_t at) {
    if (half) return __half2float(half[at]);
    const unsigned c = codes[at], e = c >> 3 & 15u, m = c & 7u;
    const float a = e ? __uint_as_float((e + 120u) << 23 | m << 20) : m * 0.001953125f;
    return (c & 128u ? -a : a) * factor;
}
__global__ void i8_pack(const Half* half, const Byte* codes, float factor, const float* step, Byte* out, float* scale, int k) {
    const int n = blockIdx.x, lane = threadIdx.x;
    float peak = 0.f;
    for (int i = lane; i < k; i += 32) peak = fmaxf(peak, fabsf(i8_source(half, codes, factor, static_cast<size_t>(n) * k + i) * (step ? step[i] : 1.f)));
    for (int d = 16; d; d >>= 1) peak = fmaxf(peak, __shfl_xor_sync(0xffffffffu, peak, d));
    const float s = fmaxf(peak, 1e-20f) / 127.f;
    if (!lane) scale[n] = s;
    for (int i = lane; i < k; i += 32) {
        const float v = i8_source(half, codes, factor, static_cast<size_t>(n) * k + i) * (step ? step[i] : 1.f);
        out[static_cast<size_t>(n) * k + i] = static_cast<Byte>(max(-127, min(127, __float2int_rn(v / s))));
    }
}

// The scales' file. Host side.
struct I8Scales {
    std::unordered_map<std::string, std::vector<float>> step;
    bool read(std::istream& file) {
        char magic[8];
        unsigned count = 0;
        if (!file.read(magic, 8) || std::memcmp(magic, "CNRI8C1", 8) || !file.read(reinterpret_cast<char*>(&count), 4) || count > 4096) return false;
        for (unsigned i = 0; i < count; ++i) {
            unsigned length = 0, channels = 0;
            if (!file.read(reinterpret_cast<char*>(&length), 4) || !length || length > 120) return false;
            std::string name(length, '\0');
            if (!file.read(name.data(), length) || !file.read(reinterpret_cast<char*>(&channels), 4) || !channels || channels > 8192) return false;
            std::vector<float> values(channels);
            if (!file.read(reinterpret_cast<char*>(values.data()), channels * sizeof(float))) return false;
            // A channel that is always zero has no step of its own; 1 / (254 step) has to be a half.
            for (float& v : values) { if (!std::isfinite(v)) return false; v = std::max(v, 1e-6f); }
            step.emplace(std::move(name), std::move(values));
        }
        return !step.empty();
    }
};
