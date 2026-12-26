// Of the picture's pixel p, with `seen` its bytes, `at` its place in the warped history and `head` the network's answer.
    const F4 color = F4(unpackUnorm4x8(seen)), past = warped[at];
    const F1 weight = past.w == 0.0hf ? 0.0hf : clamp(F1(frame.blend_cap) / (1.0hf + exp(-head.w)), 0.0hf, 1.0hf);
    f16vec3 rgb = clamp(color.xyz + head.xyz * F1(frame.residual_scale), 0.0hf, 1.0hf);
    rgb = clamp(fma(f16vec3(weight), past.xyz - rgb, rgb), 0.0hf, 1.0hf);
    history[p.y * frame.W + p.x] = F4(rgb, 0.0hf);
    const uvec3 code = uvec3(roundEven(vec3(rgb) * 255.0));
    picture_out[p.y * frame.out_pitch + p.x] = code.x | code.y << 8u | code.z << 16u | (seen & 0xff000000u);
