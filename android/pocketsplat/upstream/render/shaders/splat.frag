#version 460
// Pass: splat draw (fragment) — mediump FP16 shading + exact unit-circle early discard before exp2.
// Preserves the exact shifted/renormalized truncated-Gaussian kernel (PlayCanvas / S10 streak fix).

precision mediump float;
precision highp int;

layout(constant_id = 0) const uint kProbe = 0u;

layout(location = 0) in mediump vec2 v_uv;
layout(location = 1) flat in mediump vec4 v_color;
layout(location = 2) flat in mediump float v_k;

layout(location = 0) out mediump vec4 out_color;

void main() {
    if (kProbe == 5u && v_color.a >= 0.0) discard;
    mediump float r2 = dot(v_uv, v_uv);
    if (r2 > 1.0) discard;
    const mediump float kExp4 = 0.01831564;
    const mediump float kInvOneMinusExp4 = 1.01865736;
    mediump float g = max(0.0, (exp2(v_k * r2) - kExp4) * kInvOneMinusExp4);
    mediump float alpha = min(0.99, v_color.a * g);
    out_color = vec4(v_color.rgb * alpha, alpha);
}
