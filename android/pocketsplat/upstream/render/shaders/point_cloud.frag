#version 460
// Pass: opaque hardware-depth point-cloud draw (fragment, Track A).
// Uses circular point-sprite cutout only when point diameter > 2.2 px; smaller points skip
// discard to maximize Early-Z throughput on mobile TBDR GPUs.

precision mediump float;
precision highp int;

layout(location = 0) in mediump vec3 v_color;
layout(location = 1) flat in mediump float v_pt_size;

layout(location = 0) out mediump vec4 out_color;

void main() {
    if (v_pt_size > 2.2) {
        mediump vec2 d = gl_PointCoord * 2.0 - 1.0;
        if (dot(d, d) > 1.0) discard;
    }
    out_color = vec4(v_color, 1.0);
}
