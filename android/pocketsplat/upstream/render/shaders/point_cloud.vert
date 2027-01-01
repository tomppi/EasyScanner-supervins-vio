#version 460
// Pass: opaque hardware-depth point-cloud draw (vertex, Track A).
// Inputs:  points[] = 16 B PointCloudVertex (vec4: xyz float32 RUB, w = uint32 rgba8 bitcast),
//          chunk_list[] = front-to-back sorted visible local chunk indices for this segment,
//          Camera UBO (view, proj_view, cam_pos, focal_viewport), push constants.
// Draws visible_chunks * 256 points via VK_PRIMITIVE_TOPOLOGY_POINT_LIST with zero compute passes,
// zero sort passes, and zero point drops at any zoom level.

layout(std430, set = 0, binding = 0) readonly buffer Points { vec4 points[]; };
layout(std430, set = 0, binding = 1) readonly buffer ChunkList { uint chunk_list[]; };

layout(std140, set = 0, binding = 2) uniform Camera {
    mat4 view;
    mat4 proj_view;
    vec4 cam_pos;
    vec4 focal_viewport;  // fx, fy (pixels), viewport width, height
};

layout(push_constant) uniform Push {
    uint point_count;        // valid points in this segment
    uint chunk_list_offset;  // first index in chunk_list[] for this segment
    float point_radius_m;    // natural point radius in meters
    float point_size_scale;  // user scale multiplier
} push;

layout(location = 0) out mediump vec3 v_color;
layout(location = 1) flat out mediump float v_pt_size;

void main() {
    uint v = uint(gl_VertexIndex);
    uint chunk_id = chunk_list[push.chunk_list_offset + (v >> 8u)];
    uint local = v & 255u;
    uint pt_idx = (chunk_id << 8u) | local;
    if (pt_idx >= push.point_count) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        v_color = vec3(0.0);
        v_pt_size = 0.0;
        return;
    }

    vec4 raw = points[pt_idx];
    vec3 p = raw.xyz;
    float depth = -(view[0][2] * p.x + view[1][2] * p.y + view[2][2] * p.z + view[3][2]);
    if (depth <= 0.005) {
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
        gl_PointSize = 0.0;
        v_color = vec3(0.0);
        v_pt_size = 0.0;
        return;
    }

    gl_Position = proj_view * vec4(p, 1.0);
    float pt_size = clamp(push.point_radius_m * push.point_size_scale * focal_viewport.y / depth * 2.0,
                          1.5, 18.0);
    gl_PointSize = pt_size;
    v_pt_size = pt_size;
    v_color = unpackUnorm4x8(floatBitsToUint(raw.w)).rgb;
}
