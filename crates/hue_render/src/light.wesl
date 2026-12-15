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

import bevy_pbr::render::{
    forward_io::{FragmentOutput, VertexOutput},
    mesh_functions::get_tag,
    pbr_fragment::pbr_input_from_standard_material,
    pbr_functions::{alpha_discard, apply_pbr_lighting, main_pass_post_lighting_processing},
    pbr_types::STANDARD_MATERIAL_FLAGS_UNLIT_BIT
};
import bevy_pbr::render::{
    clustered_forward as clusters,
    mesh_view_bindings as bindings,
    mesh_view_types,
    shadows,
    pbr_types::PbrInput
};

// Header: radius, light count, extinction, minimum flux.
// Each emitter occupies four rows: source, power/range, axis and cone parameters.
@group(constants::MATERIAL_BIND_GROUP) @binding(100)
var<storage, read> hue: array<vec4<f32>>;

fn lorentz(a: vec4<f32>, b: vec4<f32>) -> f32 {
    return dot(a.yzw, b.yzw) - a.x * b.x;
}

fn unit_tangent(v: vec4<f32>) -> vec4<f32> {
    return v * inverseSqrt(max(lorentz(v, v), 1e-12));
}

// Klein geodesic segments are straight chords. A cube shadow lookup tests
// visibility on that chord, independent of the radiometric distance law.
fn visibility(p: PbrInput, source: vec3<f32>) -> f32 {
    let z = (bindings::view.view_from_world * p.world_position).z;
    let cluster = clusters::view_fragment_cluster_index(p.frag_coord.xy, z, p.is_orthographic);
    let spans = clusters::unpack_clusterable_object_index_ranges(cluster);
    for(
        var i = spans.first_point_light_index_offset;
        i < spans.first_spot_light_index_offset;
        i++
    ) {
        let id = clusters::get_clusterable_object_id(i);
        let light = bindings::clustered_lights.data[id];
        let error = light.position_radius.xyz - source;
        if dot(error, error) < 0.000001
            && (light.flags & mesh_view_types::POINT_LIGHT_FLAGS_SHADOWS_ENABLED_BIT) != 0u {
            return shadows::fetch_point_shadow(
                    id,
                    p.world_position,
                    p.world_normal,
                    p.frag_coord.xy,
                );
        }
    }
    return 1.0;
}

// Evaluate GGX in the tangent space shared by the eye and light directions.
fn surface_brdf(
    p: PbrInput,
    normal: vec4<f32>,
    eye: vec4<f32>,
    incoming: vec4<f32>,
    nl: f32,
) -> vec3<f32> {
    let nv = clamp(lorentz(normal, eye), 0.0001, 1.0);
    let albedo = p.material.base_color.rgb;
    let metal = p.material.metallic;
    let rough = max(0.045, p.material.perceptual_roughness);
    let a2 = rough * rough * rough * rough;
    let h = unit_tangent(eye + incoming);
    let nh = clamp(lorentz(normal, h), 0.0, 1.0);
    let vh = clamp(lorentz(eye, h), 0.0, 1.0);
    let f0 = mix(vec3<f32>(0.04), albedo, metal);
    let fresnel = f0 + (vec3<f32>(1.0) - f0) * pow(1.0 - vh, 5.0);
    let den = nh * nh * (a2 - 1.0) + 1.0;
    let distribution = a2 / (3.14159265 * den * den);
    let geometry = 0.5
        / max(nl * sqrt(nv * nv * (1.0 - a2) + a2) + nv * sqrt(nl * nl * (1.0 - a2) + a2), 0.00001);
    return (vec3<f32>(1.0) - fresnel) * (1.0 - metal) * albedo / 3.14159265
        + fresnel * distribution * geometry;
}

fn transport_light(p: PbrInput) -> vec3<f32> {
    let r = hue[0].x;
    let k = p.world_position.xyz / r;
    let position = vec4<f32>(1.0, k) * inverseSqrt(max(1.0 - dot(k, k), 0.000001));
    let normal = unit_tangent(vec4<f32>(dot(k, p.N), p.N));
    let eye = unit_tangent(vec4<f32>(1.0, 0.0, 0.0, 0.0) - position.x * position);
    var radiance = vec3<f32>(0.0);
    let count = u32(hue[0].y);
    let header = 1u + 4u * count;
    let n = u32(hue[header].x);
    var start = 0u;
    var end = count;
    if n > 0u {
        let cell =
            vec3<u32>(clamp((k + 1.0) * (0.5 * f32(n)), vec3<f32>(0.0), vec3<f32>(f32(n - 1u))));
        let bin = hue[header + 1u + cell.x + n * (cell.y + n * cell.z)];
        start = u32(bin.x);
        end = start + u32(bin.y);
    }
    for(var slot = start; slot < end; slot++) {
        var i = slot;
        if n > 0u {
            let ids = hue[header + 1u + n * n * n + slot / 4u];
            i = u32(ids[slot % 4u]);
        }
        let j = 1u + i * 4u;
        let source = hue[j];
        let power = hue[j + 1u];
        let axis = hue[j + 2u];
        let params = hue[j + 3u];
        // For a source at infinity the limit of the inverse wavefront
        // area ratio is 1 / (-<position, ideal>)^2, normalized at the eye.
        let sky = power.w < 0.0;
        let boundary = max(0.00001, -lorentz(position, source));
        let delta = source - position;
        let half_sinh = 0.5 * sqrt(max(lorentz(delta, delta), 1e-14));
        let area = select(
                4.0 * r * r * half_sinh * half_sinh * (1.0 + half_sinh * half_sinh),
                boundary * boundary,
                sky,
            );
        // Conservative rejection before evaluating angles, GGX and shadow taps.
        if max(max(power.r, power.g), power.b) < hue[0].w * area {
            continue;
        }
        let dist = select(2.0 * r * asinh(half_sinh), 0.0, sky);
        if !sky && dist >= power.w {
            continue;
        }
        let cosine = select(1.0 + 2.0 * half_sinh * half_sinh, boundary, sky);
        let incoming = unit_tangent(source - cosine * position);
        let nl = clamp(lorentz(normal, incoming), 0.0, 1.0);
        if nl <= 0.0 {
            continue;
        }
        var cone = 1.0;
        if params.x > -1.0 {
            let outgoing = unit_tangent(position - cosine * source);
            cone = smoothstep(
                    params.x,
                    max(params.x + 0.000001, params.y),
                    lorentz(axis, outgoing),
                );
            if cone <= 0.0 {
                continue;
            }
        }
        let falloff = 1.0 / max(area, params.z);
        let flux = power.rgb * falloff * cone * exp(-hue[0].z * dist);
        if max(max(flux.r, flux.g), flux.b) < hue[0].w {
            continue;
        }
        var shade = 1.0;
        if params.w > 0.5 {
            shade = visibility(p, r * source.yzw / source.x);
        }
        let brdf = surface_brdf(p, normal, eye, incoming, nl);
        radiance += flux * shade * nl * brdf;
    }
    return radiance * bindings::view.exposure * exp(-hue[0].z * r * acosh(max(position.x, 1.0)));
}

@fragment
fn fragment(input: VertexOutput, @builtin(front_facing) front: bool) -> FragmentOutput {
    var p = pbr_input_from_standard_material(input, front);
    p.material.base_color = alpha_discard(
            p.material.flags,
            p.material.alpha_cutoff,
            p.material.base_color,
        );
    var out: FragmentOutput;
    out.color = p.material.base_color;
    if (p.material.flags & STANDARD_MATERIAL_FLAGS_UNLIT_BIT) == 0u {
        var irradiance = transport_light(p);
        @if(VERTEX_OUTPUT_INSTANCE_INDEX) {
            let indirect = hue[get_tag(input.instance_index) + 5u].xyz;
            irradiance += indirect * p.material.base_color.rgb * (1.0 - p.material.metallic)
                * bindings::view.exposure / 3.14159265;
        }
        out.color = apply_pbr_lighting(p) + vec4<f32>(irradiance, 0.0);
    }
    out.color = main_pass_post_lighting_processing(p, out.color);
    return out;
}
