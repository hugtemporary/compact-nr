// One feed-forward block of 32 channels on the row x[8], in registers: x = contract(silu(expand(x))) + x * gain.
// pc.ffn1: expand, 4 tiles; pc.ffn2: contract, 4 tiles; pc.gain: a row.
void ffn32(inout F4 x[8]) {
    F4 o[8];
@for i in 8 {
    o[$i] = x[$i] * R1[pc.gain].v[$i];
@}
    [[dont_unroll]] for (uint c = 0u; c < 4u; ++c) {
        F4 h[8];
        const uint a = pc.ffn1 + c, b = pc.ffn2 + c;
@for i in 8 {
        h[$i] = x[0].x * T32[a].w[0][$i];
@}
@for k in 1..32 {
@for i in 8 {
        h[$i] = fma(F4(x[${k//4}][${k%4}]), T32[a].w[$k][$i], h[$i]);
@}
@}
@for i in 8 {
        h[$i] = silu(h[$i]);
@}
@for k in 32 {
@for i in 8 {
        o[$i] = fma(F4(h[${k//4}][${k%4}]), T32[b].w[$k][$i], o[$i]);
@}
@}
    }
    x = o;
}
// o = M x + o for a 32 x 32 matrix, the tile `at`.
void linear32(const F4 x[8], uint at, inout F4 o[8]) {
@for k in 32 {
@for i in 8 {
    o[$i] = fma(F4(x[${k//4}][${k%4}]), T32[at].w[$k][$i], o[$i]);
@}
@}
}
