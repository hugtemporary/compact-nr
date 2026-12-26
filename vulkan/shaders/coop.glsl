@include "common.glsl"
#extension GL_KHR_cooperative_matrix : require
#extension GL_KHR_memory_scope_semantics : require
#extension GL_KHR_shader_subgroup_basic : require
@if T != "f16" {
#extension GL_EXT_float_e4m3 : require
#extension GL_EXT_shader_explicit_arithmetic_types_int8 : require
@}
// Cooperative matrices of 16 x 16 x ${KF} at subgroup scope. A workgroup is one subgroup and owns 16 rows of activations: one block of
// 4 x 4 pixels in the layout of common.glsl. Shared memory is private to it, so a barrier costs nothing between groups.
//   T    f16   FP16 operands (AMD RDNA3 and newer)      e4m3  FP8 operands (RDNA4: K = 16; NVIDIA: K = 32)
//        q16   FP16 matrices whose operands are rounded to E4M3 first: the arithmetic of e4m3 with K = 16, on a card that does
//              not list that shape. For tests.
//   ACC  the accumulator the driver lists for the shape, f16 or f32
// Activations are FP16 in the buffers. Weights: [N / 16][K / ${KF}][16 outputs][${KF}], operand B by columns, so that the values one
// lane needs lie side by side. In E4M3 a matrix is one byte a value at the scale 2^-e (pc.*scale).
// The element order inside a matrix is the driver's own: whatever needs coordinates goes through shared memory.
layout(local_size_x_id = 0) in;
layout(constant_id = 1) const uint SG = 32;
#define LANE gl_LocalInvocationID.x
#define ROW gl_CooperativeMatrixLayoutRowMajor
#define COL gl_CooperativeMatrixLayoutColumnMajor
#define MAT(type, rows, cols, use) coopmat<type, gl_ScopeSubgroup, rows, cols, use>
@if ACC == "f32" {
#define ACC MAT(float, 16, 16, gl_MatrixUseAccumulator)
#define FA float
@else
#define ACC MAT(float16_t, 16, 16, gl_MatrixUseAccumulator)
#define FA float16_t
@}
#define ACC16 MAT(float16_t, 16, 16, gl_MatrixUseAccumulator)
#define A16 MAT(float16_t, 16, $KF, gl_MatrixUseA)
@if T == "e4m3" {
#define OP floate4m3_t
#define UNIT 8u                 // operand values in 8 bytes
#define CELL uvec2              // 8 bytes of operands
layout(std430, set = 0, binding = 1) readonly buffer WeightCells { uvec2 WT[]; };
@else
#define OP float16_t
#define UNIT 4u
#define CELL F4
layout(std430, set = 0, binding = 1) readonly buffer WeightCells { F4 WT[]; };
@}
#define AT MAT(OP, 16, $KF, gl_MatrixUseA)
#define BT MAT(OP, $KF, 16, gl_MatrixUseB)
#define ST MAT(OP, 16, 16, gl_MatrixUseAccumulator)     // operands on their way to shared memory
const uint FK = ${KF}u / UNIT;       // cells in a fragment's row of K
const uint TILE = 16u * FK;          // cells of a weight fragment

@if T == "q16" {
float16_t rounded(float16_t v) { floate4m3_t q; saturatedConvertEXT(q, v); return float16_t(q); }
F4 rounded(F4 v) { fe4m3vec4 q; saturatedConvertEXT(q, v); return F4(q); }
@}
// FP16 to E4M3 on the cooperative-matrix level. The clamp and an ordinary conversion instead of saturatedConvertEXT, which AMD's
// compiler makes into three instructions a value for the sake of NaN; what leaves the clamp is always in range.
AT operand(A16 v) {
@if T == "f16" {
    return v;
@}
@if T == "e4m3" {
    for (uint i = 0u; i < v.length(); ++i) v[i] = clamp(v[i], -448.0hf, 448.0hf);
    return AT(v);
@}
@if T == "q16" {
    for (uint i = 0u; i < v.length(); ++i) v[i] = rounded(v[i]);
    return v;
@}
}
// For values known to stay within +-448.
AT operand_small(A16 v) {
@if T == "e4m3" {
    return AT(v);
@else
    return operand(v);
@}
}
ST operand_acc(ACC16 v) {
@if T == "f16" {
    return v;
@}
@if T == "e4m3" {
    for (uint i = 0u; i < v.length(); ++i) v[i] = clamp(v[i], -448.0hf, 448.0hf);
    return ST(v);
@}
@if T == "q16" {
    for (uint i = 0u; i < v.length(); ++i) v[i] = rounded(v[i]);
    return v;
@}
}
// The attentions' queries, keys and values lie in their buffer as operands already (c_gemm.comp, NORM): every block of keys is read
// by all the queries that see it, and converted once. K = 32 has no attention of its own and leaves them in FP16.
@if T == "e4m3" and KF == 16 {
#define QCELL uvec2
#define QUNIT 8u
@else
#define QCELL F4
#define QUNIT 4u
@}
// The model's attention "exp" (common.glsl) on a matrix, times `up`.
ACC16 exp_acc(ACC s, float16_t slope, float16_t offset, float16_t low, float16_t high, uint shift, float16_t up) {
    ACC16 e = ACC16(s);
    for (uint i = 0u; i < e.length(); i += 2u) {
        const f16vec2 ramp = clamp(fma(f16vec2(e[i], e[i + 1u]), f16vec2(slope), f16vec2(offset)), f16vec2(low), f16vec2(high));
        const f16vec2 y = unpackFloat2x16((packFloat2x16(ramp) & 0x03ff03ffu) << shift) * up;
        e[i] = y.x;
        e[i + 1u] = y.y;
    }
    return e;
}
// Eight FP16 values as cells of operands: one cell (e4m3) or two.
@if T == "e4m3" {
uvec2 cells(F4 a, F4 b) {
    const fe4m3vec4 p = fe4m3vec4(clamp(a, F4(-448.0hf), F4(448.0hf))), q = fe4m3vec4(clamp(b, F4(-448.0hf), F4(448.0hf)));
    return uvec2(pack32(floate4m3BitsToUintEXT(p)), pack32(floate4m3BitsToUintEXT(q)));
}
@}
// Element by element two at a time: AMD then has one packed instruction for both.
ACC16 silu_acc(ACC a) {
    ACC16 v = ACC16(a);
    for (uint i = 0u; i < v.length(); i += 2u) {
        const f16vec2 x = f16vec2(v[i], v[i + 1u]), t = clamp(x, f16vec2(-4.0hf), f16vec2(4.0hf));
        const f16vec2 y = x * fma(t, fma(abs(t), f16vec2(-0.055908203125hf), f16vec2(0.447265625hf)), f16vec2(0.89453125hf));
        v[i] = y.x;
        v[i + 1u] = y.y;
    }
    return v;
}
// v + r * g
ACC16 residual(ACC16 v, ACC16 r, ACC16 g) {
    for (uint i = 0u; i < v.length(); i += 2u) {
        const f16vec2 y = fma(f16vec2(r[i], r[i + 1u]), f16vec2(g[i], g[i + 1u]), f16vec2(v[i], v[i + 1u]));
        v[i] = y.x;
        v[i + 1u] = y.y;
    }
    return v;
}
// The activation of h * scale as operands. By way of an FP16 matrix: AMD's offline compiler (LLPC of Radeon GPU Analyzer 2.15.1)
// drops most of the elements when a matrix goes from FP32 to E4M3 in one conversion (2 of 8 a lane were left; seen in the machine
// code, tools/vulkan/isa.py). No shader here may convert ACC (f32) to ST directly.
ST silu_operand(ACC h, float scale) {
@if T != "f16" {
    h = h * FA(scale);
@}
    return operand_acc(silu_acc(h));
}
