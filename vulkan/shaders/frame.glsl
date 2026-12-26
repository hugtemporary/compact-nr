// The frame's own data (vulkan/src/network.cpp, FrameData), one uniform buffer.
layout(std140, set = 0, binding = 10) uniform FrameBuf {
    uint W, H, PW, PH;                      // the picture; the network's padded field
    uint in_pitch, out_pitch;               // in pixels
    uint motion_w, motion_h, motion_pitch;  // texels; the pitch in 32-bit words
    uint motion_half;                       // 1: two FP16 a texel, 0: two FP32
    uint seed, use_history;
    float scale_x, scale_y, residual_scale, blend_cap;
    vec4 lanes0;                            // conditioning lanes 0 to 3
    vec2 lanes1; float noise; float pad0;
    uint NW, NH, pad1, pad2;                // the network's own size: the picture's, or half of it (NR_RESOLUTION=half)
} frame;
