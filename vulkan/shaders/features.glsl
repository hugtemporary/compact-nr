// The 16 features of a padded pixel (MODEL M5): the same arithmetic as native/kernels.cuh, so that the noise and the
// warped history are the CUDA engine's. Writes the warped history (rgb, valid) for the compose pass.
layout(std430, set = 0, binding = 0) readonly buffer PictureBuf { uint picture[]; };
layout(std430, set = 0, binding = 4) readonly buffer MotionBuf { uint motion[]; };
layout(std430, set = 0, binding = 5) readonly buffer HistoryBuf { F4 history[]; };
layout(std430, set = 0, binding = 6) writeonly buffer WarpedBuf { F4 warped[]; };
@include "frame.glsl"

int mirror(int c, int size) {
    const int edge = max(1, size - 1);
    return min(edge - abs(c % (2 * edge) - edge), size - 1);
}
uint mix32(uint x) {
    x ^= x >> 16; x *= 0x7feb352du; x ^= x >> 15; x *= 0x846ca68bu;
    return x ^ (x >> 16);
}
float uniform01(uint x) { return (float(mix32(x) >> 8) + 0.5) * (1.0 / 16777216.0); }

vec2 motion_at(uint x, uint y) {
    if (frame.motion_half != 0u) return unpackHalf2x16(motion[y * frame.motion_pitch + x]);
    const uint at = y * frame.motion_pitch + x * 2u;
    return vec2(uintBitsToFloat(motion[at]), uintBitsToFloat(motion[at + 1u]));
}
vec2 motion_uv(ivec2 p) {
    const vec2 size = vec2(frame.motion_w, frame.motion_h);
    const vec2 m = clamp((vec2(p) + 0.5) * size / vec2(frame.W, frame.H) - 0.5, vec2(0.0), size - 1.0);
    const uvec2 a = uvec2(m), b = min(a + 1u, uvec2(frame.motion_w, frame.motion_h) - 1u);
    const vec2 f = m - vec2(a);
    return mix(mix(motion_at(a.x, a.y), motion_at(b.x, a.y), f.x), mix(motion_at(a.x, b.y), motion_at(b.x, b.y), f.x), f.y)
           * vec2(frame.scale_x, frame.scale_y);
}
vec3 history_at(float x, float y) {
    x = clamp(x, 0.0, float(frame.W - 1u));
    y = clamp(y, 0.0, float(frame.H - 1u));
    const uint x0 = uint(x), y0 = uint(y), x1 = min(x0 + 1u, frame.W - 1u), y1 = min(y0 + 1u, frame.H - 1u);
    const vec3 a = vec3(history[y0 * frame.W + x0].xyz), b = vec3(history[y0 * frame.W + x1].xyz);
    const vec3 c = vec3(history[y1 * frame.W + x0].xyz), d = vec3(history[y1 * frame.W + x1].xyz);
    return mix(mix(a, b, x - float(x0)), mix(c, d, x - float(x0)), y - float(y0));
}
struct Axis { float lo, center, hi, w0, middle, w3; };
Axis cubic_axis(float position) {
    const float base = floor(position), f = position - base, square = f * f, cube = f * square;
    const float w0 = fma(f + cube, -0.5, square), w1 = 1.0 + 1.5 * cube - 2.5 * square, w3 = 0.5 * (cube - square);
    const float w2 = ((1.0 - w0) - w1) - w3, middle = w1 + w2;
    return Axis(base - 1.0, base + w2 / middle, base + 2.0, w0, middle, w3);
}
// Five-tap Catmull-Rom with bilinear middle taps.
vec3 cubic_history(Axis x, Axis y) {
    const float a = x.w0 * y.middle, b = y.w0 * x.middle, m = x.middle * y.middle, d = y.w3 * x.middle, e = x.w3 * y.middle;
    const vec3 v = history_at(x.lo, y.center) * a + history_at(x.center, y.lo) * b + history_at(x.center, y.center) * m
                 + history_at(x.center, y.hi) * d + history_at(x.hi, y.center) * e;
    return v / (e + (d + (m + (a + b))));
}

// The history (rgb, 1), or the colour itself (rgb, 0) where there is none.
F4 past_at(ivec2 at, F4 color) {
    if (frame.use_history != 0u) {
        const vec2 to = vec2(at) + motion_uv(at) * vec2(frame.W, frame.H);
        if (all(greaterThanEqual(to, vec2(-0.5))) && all(lessThanEqual(to, vec2(frame.W, frame.H) - 0.5)))
            return F4(f16vec3(cubic_history(cubic_axis(to.x), cubic_axis(to.y))), 1.0hf);
    }
    return F4(color.xyz, 0.0hf);
}

void features(uint r, uvec2 p, out F4 f[4]) {
    const ivec2 at = ivec2(mirror(int(p.x), int(frame.NW)), mirror(int(p.y), int(frame.NH)));
    const bool inside = p.x < frame.NW && p.y < frame.NH;
@if HALF {
    // Half resolution (native/halfres.cuh): the network gets the mean of 2 x 2 pixels of the picture and of their histories, each
    // warped by itself and kept for the compose at the picture's size. A pixel past an odd edge is the last one again.
    vec3 colors = vec3(0.0), pasts = vec3(0.0);
@for k in 4 {
    {
        const ivec2 want = at * 2 + ivec2(${k&1}, ${k>>1}), here = min(want, ivec2(frame.W, frame.H) - 1);
        const vec4 c = unpackUnorm4x8(picture[uint(here.y) * frame.in_pitch + uint(here.x)]);
        const F4 h = past_at(here, F4(c));
        if (inside && want == here) warped[uint(here.y) * frame.W + uint(here.x)] = h;
        colors += c.xyz;
        pasts += vec3(h.xyz);
    }
@}
    const F4 color = F4(f16vec3(colors * 0.25), 0.0hf), past = F4(f16vec3(pasts * 0.25), 0.0hf);
@else
    const F4 color = F4(unpackUnorm4x8(picture[uint(at.y) * frame.in_pitch + uint(at.x)]));
    const F4 past = past_at(at, color);
    if (inside) warped[r] = past;
@}
    const uint seed = mix32(frame.seed) + (p.y * frame.PW + p.x) * 4u;
    const float tau = 6.28318530718, radius = sqrt(-2.0 * log(uniform01(seed))), angle = tau * uniform01(seed + 1u);
    const vec3 noise = vec3(radius * cos(angle), radius * sin(angle),
                            sqrt(-2.0 * log(uniform01(seed + 2u))) * cos(tau * uniform01(seed + 3u))) * frame.noise;
    const f16vec3 now = (color.xyz - 0.5hf) * 0.125hf, before = (past.xyz - 0.5hf) * 0.125hf;
    f[0] = F4(f16vec3(noise), 1.0hf);
    f[1] = F4(now, before.x);
    f[2] = F4(before.yz, f16vec2(frame.lanes0.xy));
    f[3] = F4(f16vec2(frame.lanes0.zw), f16vec2(frame.lanes1));
}
