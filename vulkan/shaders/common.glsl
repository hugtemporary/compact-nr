#version 460
#extension GL_EXT_shader_16bit_storage : require
#extension GL_EXT_shader_explicit_arithmetic_types_float16 : require
#extension GL_EXT_control_flow_attributes : require
// Shared by every shader of the Vulkan backend. Layout of the activations: a level of W x H pixels is stored in blocks of
// 4 x 4 pixels, the blocks row by row, BW = ceil(W / 4) of them in a row; the 16 pixels of a block row by row; the channels
// of a pixel together. So 16 consecutive rows of the matrix are one block, an 8 x 8 attention window is four blocks in
// the order the model's bias uses, and every shift of the model (0 or 4) is a whole block. Cells of the last blocks that lie
// outside the picture hold anything: whoever reads across pixels tests the coordinates.
// Weights of a linear layer: [N / 32][K][32 outputs], FP16: the outputs of one step of K lie together.
// The same buffer under four sizes of element: an index inside an element is a constant offset, which the compilers join into wide
// loads (AMD: one 64-byte scalar load per step of K); an index into an array of small elements is an addition each.
#define F4 f16vec4
#define F1 float16_t
struct Row { F4 v[8]; };          // 32 channels of a pixel, or 32 outputs of one step of K
struct Quad { F4 w[4][8]; };      // four steps of K
struct Tile { F4 w[32][8]; };     // 32 steps of K
layout(std430, set = 0, binding = 1) readonly buffer WeightBuf { F4 W[]; };
layout(std430, set = 0, binding = 1) readonly buffer WeightRows { Row R1[]; };
layout(std430, set = 0, binding = 1) readonly buffer WeightQuads { Quad Q4[]; };
layout(std430, set = 0, binding = 1) readonly buffer WeightTiles { Tile T32[]; };

uint cell(uint x, uint y, uint bw) { return (((y >> 2u) * bw + (x >> 2u)) << 4u) | ((y & 3u) << 2u) | (x & 3u); }
uvec2 pixel(uint r, uint bw) { const uint b = r >> 4u; return uvec2((b % bw) * 4u + (r & 3u), (b / bw) * 4u + ((r >> 2u) & 3u)); }
// More than 65535 workgroups along the pixels continue on another axis (z, 32768 at a time).
#define GROUP (gl_WorkGroupID.z * 32768u + gl_WorkGroupID.x)

F4 silu(F4 x) {
    const F4 t = clamp(x, F4(-4.0hf), F4(4.0hf));
    return x * fma(t, fma(abs(t), F4(-0.055908203125hf), F4(0.447265625hf)), F4(0.89453125hf));
}
// The model's attention "exp": a clamped ramp whose ten mantissa bits, moved up, are the FP16 result.
F4 attention_exp(F4 s, F1 slope, F1 offset, F1 low, F1 high, uint shift) {
    const F4 ramp = clamp(fma(s, F4(slope), F4(offset)), F4(low), F4(high));
    const uvec2 bits = (uvec2(packFloat2x16(ramp.xy), packFloat2x16(ramp.zw)) & 0x03ff03ffu) << shift;
    return F4(unpackFloat2x16(bits.x), unpackFloat2x16(bits.y));
}
