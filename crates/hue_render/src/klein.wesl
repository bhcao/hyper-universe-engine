// Copyright (C) 2026 HUE Authors
//
// This program is free software: you can redistribute it and/or modify
// it under the terms of the GNU Affero General Public License as published by
// the Free Software Foundation, either version 3 of the License, or
// (at your option) any later version.
//
// This program is distributed in the hope that it will be useful,
// but WITHOUT ANY WARRANTY; without even the implied warranty of
// MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE. See the
// GNU Affero General Public License for more details.
//
// You should have received a copy of the GNU Affero General Public License
// along with this program. If not, see <http://www.gnu.org/licenses/>.

import bevy_pbr::render::{mesh_functions::get_tag, view_transformations::position_world_to_clip};
@if(PREPASS_PIPELINE)
import bevy_pbr::prepass::io::{Vertex, VertexOutput, decompress_vertex};
@else
import bevy_pbr::render::forward_io::{Vertex, VertexOutput, decompress_vertex};

@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<storage, read> hue: array<vec4<f32>>;

@vertex
fn vertex(input: Vertex) -> VertexOutput {
    let vertex_data = decompress_vertex(input, input.instance_index);
    // The mesh tag addresses four frame columns followed by the blend target.
    let offset = get_tag(input.instance_index);
    let frame = mat4x4<f32>(
            hue[offset],
            hue[offset + 1u],
            hue[offset + 2u],
            hue[offset + 3u],
        );
    let center = hue[offset + 4u];
    let local = vec4<f32>(
            sqrt(1.0 + dot(vertex_data.position, vertex_data.position)),
            vertex_data.position,
        );
    let projected = frame * local;
    let xyz = mix(center.xyz, projected.yzw * (hue[0].x / projected.x), center.w);
    var result: VertexOutput;
    result.world_position = vec4<f32>(xyz, 1.0);
    result.position = position_world_to_clip(xyz);
    @if(VERTEX_NORMALS && (!PREPASS_PIPELINE || NORMAL_PREPASS_OR_DEFERRED_PREPASS)) {
        let normal = vec4<f32>(dot(vertex_data.normal, local.yzw) / local.x, vertex_data.normal);
        result.world_normal = normalize((frame * normal).yzw);
    }
    @if(VERTEX_UVS_A)
    result.uv = vertex_data.uv;
    @if(VERTEX_UVS_B)
    result.uv_b = vertex_data.uv_b;
    @if(VERTEX_COLORS)
    result.color = vertex_data.color;
    @if(VERTEX_OUTPUT_INSTANCE_INDEX)
    result.instance_index = input.instance_index;
    @if(MOTION_VECTOR_PREPASS && PREPASS_PIPELINE)
    result.previous_world_position = result.world_position;
    @if(UNCLIPPED_DEPTH_ORTHO_EMULATION && PREPASS_PIPELINE) {
        result.unclipped_depth = result.position.z;
        result.position.z = min(1.0, result.position.z);
    }
    return result;
}
