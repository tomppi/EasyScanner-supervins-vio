#version 460
// Pass: splat draw (vertex) — 16 B uvec4 NDC records (1x LDG.128 per vertex), unit-circle v_uv,
//       mediump outputs, exact s_cut reconstructed from unorm8 alpha.
// kProbe == 1 (kSequential) is also used by view-direction sort reuse (splat_reproject.comp),
// reading records[sorted_pos] sequentially with zero order[] gather.

layout(constant_id = 0) const uint kDrawMode = 0u;
layout(constant_id = 1) const uint kQuadsPerBatch = 1024u;
layout(constant_id = 2) const uint kProbe = 0u;

layout(std430, set = 0, binding = 0) readonly buffer Records { uvec4 records[]; };
layout(std430, set = 0, binding = 1) readonly buffer Order { uint order[]; };
layout(std430, set = 0, binding = 2) readonly buffer DrawCmd {
    uint draw_args[5];
    uint visible_count;
};

layout(location = 0) out mediump vec2 v_uv;         // unit-circle coords: dot(v_uv, v_uv) == 1 at s_cut
layout(location = 1) flat out mediump vec4 v_color;
layout(location = 2) flat out mediump float v_k;    // (-0.5 / ln 2) * s_cut^2 for exp2(v_k * r2)

vec2 corner(uint i, uint x_mask, uint y_mask) {
    return vec2(float((x_mask >> i) & 1u), float((y_mask >> i) & 1u)) * 2.0 - 1.0;
}

void clip_vertex() {
    gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
    v_uv = vec2(0.0);
    v_color = vec4(0.0);
    v_k = 0.0;
}

void main() {
    uint sorted_pos;
    vec2 c;
    if (kDrawMode == 1u) {
        sorted_pos = uint(gl_InstanceIndex);
        c = corner(uint(gl_VertexIndex) & 3u, 0xAu, 0xCu);
    } else if (kDrawMode == 2u) {
        sorted_pos = uint(gl_InstanceIndex) * kQuadsPerBatch + uint(gl_VertexIndex) / 4u;
        c = corner(uint(gl_VertexIndex) & 3u, 0x6u, 0xCu);
        if (sorted_pos >= visible_count) {
            clip_vertex();
            return;
        }
    } else if (kDrawMode == 3u) {
        sorted_pos = uint(gl_VertexIndex) / 3u;
        uint i = uint(gl_VertexIndex) % 3u;  // equilateral triangle around unit circle
        c = i == 0u ? vec2(0.0, 2.0) : vec2(i == 1u ? 1.7320508 : -1.7320508, -1.0);
    } else {
        sorted_pos = uint(gl_VertexIndex) / 6u;
        c = corner(uint(gl_VertexIndex) % 6u, 0x16u, 0x34u);
    }

    uint rec_id = (kProbe == 1u || kProbe == 6u) ? sorted_pos : order[sorted_pos];
    uvec4 rec = records[rec_id];

    vec2 center_ndc = unpackSnorm2x16(rec.x) * 2.0;
    vec2 a1_ndc = unpackHalf2x16(rec.y);
    vec2 a2_ndc = unpackHalf2x16(rec.z);
    vec4 col = unpackUnorm4x8(rec.w);

    const float kExp4 = 0.0183156393;
    float a_safe = max(col.a, 1.0 / 255.0);
    float t_cut = min(kExp4 + (1.0 - kExp4) / (255.0 * a_safe), 1.0);
    float s_cut2 = max(-2.0 * log(t_cut), 0.0);

    float extent = kProbe == 2u ? 1e-3 : 1.0;
    vec2 ndc = center_ndc + extent * (c.x * a1_ndc + c.y * a2_ndc);
    if (kProbe == 3u) ndc = vec2(3.0 + 1e-6 * ndc.x, ndc.y);

    gl_Position = vec4(ndc, 0.0, 1.0);
    v_uv = c;
    v_color = col;
    v_k = -0.72134752 * s_cut2;
}
