// Bilinear 2x upsampling (align_corners = false) of LOW at the pixel p of the larger level, eight channels-of-four at a time:
// the two coordinates and the weight of the nearer one are the same for every channel.
struct Up { uvec4 at; };   // cells of (near, near), (far x, near y), (near x, far y), (far, far)
Up up_cells(uvec2 p, uint w, uint h, uint bw) {
    const uvec2 near = p >> 1u, last = uvec2(w, h) - 1u;
    // An even coordinate lies a quarter before the centre of its low pixel, an odd one a quarter after.
    const uvec2 far = uvec2((p.x & 1u) == 0u ? max(near.x, 1u) - 1u : min(near.x + 1u, last.x),
                            (p.y & 1u) == 0u ? max(near.y, 1u) - 1u : min(near.y + 1u, last.y));
    return Up(uvec4(cell(near.x, near.y, bw), cell(far.x, near.y, bw), cell(near.x, far.y, bw), cell(far.x, far.y, bw)));
}
