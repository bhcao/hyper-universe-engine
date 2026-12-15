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

//! Camera-relative Klein projection. Keep source assets immutable and
//! reuse one transient Bevy mesh per visible deck image.
use bevy::{
    camera::visibility::NoFrustumCulling,
    math::{DMat4, DVec3, DVec4},
    mesh::VertexAttributeValues,
    prelude::*,
};
use hue_math::quotient::{Domain, distance};
use std::{
    collections::{HashMap, HashSet},
    sync::Arc,
};

use crate::emitters::{Emitter, Lamps, LightPool};
#[path = "projection_visibility.rs"]
mod visibility;
use visibility::{Cone, Tree};
pub use visibility::{ScreenLod, VisibilityStats};
/// Optional full pose for meshes and lights outside the authoring chart.
#[derive(Component, Clone, Copy, Debug)]
pub struct SpatialFrame(pub DMat4);

#[derive(Resource)]
pub struct HyperView {
    pub(crate) domain: Domain,
    pub eye: DMat4,
    pub(crate) radius: f64,
    pub range: f64,
    pub culling: bool,
    pub budget: usize,
    pub fade_start: Option<f64>,
    pub extinction: f32,
    pub min_irradiance: f32,
    /// Bin curved lights in the camera's Klein ball.
    pub clustered: bool,
    pub curved_lighting: bool,
    chart: Arc<dyn Fn(DVec3) -> DMat4 + Send + Sync>,
}

impl HyperView {
    pub fn new(
        domain: Domain,
        radius: f64,
        range: f64,
        chart: impl Fn(DVec3) -> DMat4 + Send + Sync + 'static,
    ) -> Self {
        Self {
            domain,
            eye: chart(DVec3::ZERO),
            radius,
            range,
            chart: Arc::new(chart),
            budget: 2048,
            culling: true,
            fade_start: None,
            extinction: 0.,
            min_irradiance: 0.,
            clustered: true,
            curved_lighting: true,
        }
    }
    pub fn domain(&self) -> &Domain {
        &self.domain
    }
    pub fn radius(&self) -> f64 {
        self.radius
    }
    pub fn frame_at(&self, basis: Option<&SpatialFrame>, offset: DVec3) -> DMat4 {
        match basis {
            None => (self.chart)(offset),
            Some(SpatialFrame(f)) => {
                hue_math::transport(*f, hue_math::exp(*f, offset, self.radius))
            }
        }
    }
    pub fn fade(&self, d: f64) -> f32 {
        if d >= self.range {
            return 0.;
        }
        match self.fade_start {
            Some(start) if start < self.range => ((self.range - d) / (self.range - start))
                .clamp(0., 1.)
                .powi(2) as f32,
            _ => 1.,
        }
    }
    pub fn look_from(&mut self, p: DVec3) {
        self.eye = (self.chart)(p)
    }
    pub fn project(&self, p: DVec3) -> Vec3 {
        klein(
            hue_math::quotient::inverse(self.eye) * (self.chart)(p).x_axis,
            self.radius,
        )
    }
}

/// Observer-centred Klein coordinates preserve geodesic lines and viewing angles.
pub fn klein(p: DVec4, r: f64) -> Vec3 {
    (DVec3::new(p.y, p.z, p.w) * (r / p.x)).as_vec3()
}

#[derive(Component)]
#[require(Transform, Visibility)]
pub struct HyperMesh(pub Handle<Mesh>, pub Handle<StandardMaterial>);

/// Insert before adding ProjectionPlugin to force the reference backend.
#[derive(Resource)]
pub struct CpuProjection;
pub struct ProjectionPlugin;
impl Plugin for ProjectionPlugin {
    fn build(&self, app: &mut App) {
        app.add_message::<AssetEvent<Mesh>>();
        app.init_resource::<VisibilityStats>();
        if app.get_sub_app(bevy::render::RenderApp).is_some()
            && !app.world().contains_resource::<CpuProjection>()
        {
            crate::gpu::install(app);
            app.add_systems(
                PostUpdate,
                crate::gpu::upload
                    .after(project)
                    .before(bevy::transform::TransformSystems::Propagate)
                    .before(bevy::camera::visibility::VisibilitySystems::CalculateBounds),
            );
        }
        app.add_systems(
            PostUpdate,
            (crate::camera::sync, project)
                .chain()
                .before(bevy::transform::TransformSystems::Propagate)
                .before(bevy::camera::visibility::VisibilitySystems::CalculateBounds),
        );
    }
}

#[derive(Default)]
struct Source {
    dynamic: bool,
    shared: [Option<Handle<Mesh>>; 2],
    draws: Vec<(DMat4, f32)>,
    lod: Option<ScreenLod>,
    center: DVec4,
    active: bool,
    dirty: bool,
    extent: f64,
    points: Vec<DVec4>,
    normals: Vec<DVec4>,
    images: Vec<(Entity, Handle<Mesh>, bool)>,
    basis: Option<DMat4>,
    orientation: f64,
}

impl Source {
    fn bake(
        &mut self,
        view: &HyperView,
        tr: &Transform,
        mesh: &Mesh,
        basis: Option<&SpatialFrame>,
    ) -> Result<(), String> {
        let Some(VertexAttributeValues::Float32x3(vertices)) =
            mesh.attribute(Mesh::ATTRIBUTE_POSITION)
        else {
            return Err("missing vertex positions".into());
        };
        let normals = mesh
            .attribute(Mesh::ATTRIBUTE_NORMAL)
            .and_then(|v| v.as_float3());
        if normals.is_some_and(|ns| ns.len() != vertices.len()) {
            return Err("invalid mesh normals".into());
        }
        let anchor = view.frame_at(basis, tr.translation.as_dvec3());
        if !hue_math::is_frame(anchor) || tr.scale.abs().min_element() < 1e-9 {
            return Err("invalid mesh pose".into());
        }
        let center = anchor.x_axis;
        self.basis = basis.map(|b| b.0);
        let (_, fold) = view.domain.representative(center)?;
        self.orientation = (fold * anchor).determinant() * f64::from(tr.scale.element_product());
        self.center = fold * center;
        self.points.clear();
        self.normals.clear();
        self.extent = 0.;
        for (i, &v) in vertices.iter().enumerate() {
            let frame = fold * view.frame_at(basis, tr.transform_point(Vec3::from(v)).as_dvec3());
            self.points.push(frame.x_axis);
            self.extent = self
                .extent
                .max(distance(view.radius, self.center, frame.x_axis));
            if let Some(ns) = normals {
                let n = (tr.rotation * (Vec3::from(ns[i]) / tr.scale))
                    .normalize_or_zero()
                    .as_dvec3();
                self.normals.push(frame * DVec4::new(0., n.x, n.y, n.z));
            }
        }
        Ok(())
    }
    fn encode(&self, mesh: &mut Mesh) {
        for (attribute, data) in [
            (Mesh::ATTRIBUTE_POSITION, &self.points),
            (Mesh::ATTRIBUTE_NORMAL, &self.normals),
        ] {
            if let Some(VertexAttributeValues::Float32x3(values)) = mesh.attribute_mut(attribute) {
                for (dst, q) in values.iter_mut().zip(data) {
                    *dst = [q.y as f32, q.z as f32, q.w as f32];
                }
            }
        }
    }
    fn update(&self, mesh: &mut Mesh, relative: DMat4, r: f64, fade: f32) {
        if let Some(VertexAttributeValues::Float32x3(vertices)) =
            mesh.attribute_mut(Mesh::ATTRIBUTE_POSITION)
        {
            for (v, p) in vertices.iter_mut().zip(&self.points) {
                *v = klein(relative * self.center, r)
                    .lerp(klein(relative * *p, r), fade)
                    .to_array();
            }
        }
        if let Some(VertexAttributeValues::Float32x3(ns)) =
            mesh.attribute_mut(Mesh::ATTRIBUTE_NORMAL)
        {
            for (v, n) in ns.iter_mut().zip(&self.normals) {
                let q = relative * *n;
                *v = DVec3::new(q.y, q.z, q.w)
                    .normalize_or_zero()
                    .as_vec3()
                    .to_array();
            }
        }
    }
    fn trim(&mut self, n: usize, commands: &mut Commands) {
        while self.images.len() > n {
            commands.entity(self.images.pop().unwrap().0).despawn();
        }
    }
}

type Sources<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        Ref<'static, HyperMesh>,
        Ref<'static, Transform>,
        &'static Visibility,
        Option<&'static SpatialFrame>,
        Option<&'static ScreenLod>,
    ),
>;

#[derive(Default)]
struct ProjectionCache {
    sources: HashMap<Entity, Source>,
    lights: LightPool,
    last: Option<(DMat4, f64, usize, Option<f64>)>,
    chart: Option<Arc<dyn Fn(DVec3) -> DMat4 + Send + Sync>>,
    cells: Vec<DMat4>,
    coverage: f64,
    tree: Tree,
    moving: Tree,
    cover: visibility::Cover,
    portals: Vec<Vec<DVec4>>,
    cone: Cone,
    culling: bool,

    light_range: f64,
}

#[derive(bevy::ecs::system::SystemParam)]
struct ViewInputs<'w, 's> {
    gpu: Option<Res<'w, crate::gpu::Gpu>>,
    cameras:
        Query<'w, 's, (&'static Transform, &'static Projection, &'static Camera), With<Camera3d>>,
    suns: Query<'w, 's, (&'static Transform, &'static DirectionalLight)>,
    points: Query<'w, 's, &'static PointLight>,
    spots: Query<'w, 's, &'static SpotLight>,
    stats: ResMut<'w, VisibilityStats>,
}

fn project(
    mut commands: Commands,
    view: Res<HyperView>,
    mut meshes: ResMut<Assets<Mesh>>,
    (sources, lamps): (Sources, Lamps),
    mut changes: MessageReader<AssetEvent<Mesh>>,
    mut state: Local<ProjectionCache>,
    inputs: ViewInputs,
) {
    let started = std::time::Instant::now();
    let ViewInputs {
        gpu,
        cameras,
        mut stats,
        suns,
        points,
        spots,
    } = inputs;
    let ProjectionCache {
        sources: cache,
        lights,
        last,
        chart,
        cells,
        coverage,
        tree,
        moving,
        cover,
        portals,
        cone,
        culling,
        light_range,
    } = &mut *state;
    if chart
        .as_ref()
        .is_none_or(|old| !Arc::ptr_eq(old, &view.chart))
    {
        for s in cache.values_mut() {
            s.trim(0, &mut commands);
        }
        cache.clear();
        *cover = default();
        *portals = view
            .domain
            .polygons()
            .into_iter()
            .map(|p| {
                p.into_iter()
                    .map(|v| DVec4::new(1., v.x, v.y, v.z) / (1. - v.length_squared()).sqrt())
                    .collect()
            })
            .collect();
        *last = None;
        *chart = Some(view.chart.clone());
    }
    let mut rebuild = last.is_none_or(|l| l.1 != view.range);
    let mut refit = false;
    cache.retain(|e, s| {
        let live = sources.contains(*e);
        if !live {
            rebuild = true;
            s.trim(0, &mut commands)
        }
        live
    });
    let reach = lamps
        .iter()
        .filter(|(_, _, _, v, _)| **v != Visibility::Hidden)
        .map(|(_, l, _, _, _)| l.reach())
        .fold(0., f64::max);
    let key = (view.eye, view.range, view.budget, view.fade_start);
    let moved = *last != Some(key);
    let shadows = lamps.iter().any(|(_, light, _, visible, _)| {
        *visible != Visibility::Hidden
            && match light {
                Emitter::Sky(l) => l.shadow_maps_enabled,
                Emitter::Point(l) => l.shadow_maps_enabled,
                Emitter::Spot(l) => l.shadow_maps_enabled,
            }
    });
    let current = if view.culling
        && !points.iter().any(|l| l.shadow_maps_enabled)
        && !spots.iter().any(|l| l.shadow_maps_enabled)
        && !shadows
        && let Ok((tr, p, c)) = cameras.single()
    {
        let mut frustum = Cone::camera(tr, p, c);
        for (light, sun) in &suns {
            if sun.shadow_maps_enabled {
                frustum.include_casters(light.rotation * Vec3::Z);
            }
        }
        frustum
    } else {
        Cone::default()
    };
    let changed = moved || *cone != current || *culling != view.culling;
    *culling = view.culling;
    *cone = current;
    let mut extent: f64 = 0.;

    // A hot reload can replace indices and attributes without changing the handle.
    let modified: HashSet<_> = changes
        .read()
        .filter_map(|event| match *event {
            AssetEvent::Modified { id } | AssetEvent::Removed { id } => Some(id),
            _ => None,
        })
        .collect();
    for (e, model, tr, visible, basis, lod) in &sources {
        let s = cache.entry(e).or_default();
        let lod_changed = s.lod != lod.copied();
        s.lod = lod.copied();
        if model.is_changed() || modified.contains(&model.0.id()) || !meshes.contains(&model.0) {
            s.trim(0, &mut commands);
            s.points.clear();
            s.shared = default();
            s.active = false;
            rebuild = true;
        }
        if *visible == Visibility::Hidden {
            if s.active {
                rebuild = true;
                s.trim(0, &mut commands);
                s.active = false;
            }
            continue;
        }
        s.dirty = changed || !s.active || lod_changed;
        if s.points.is_empty() || tr.is_changed() || !s.active || s.basis != basis.map(|b| b.0) {
            if s.active && s.dynamic {
                refit = true;
            } else {
                rebuild = true;
                if s.active {
                    s.dynamic = true;
                }
            }
            let Some(mesh) = meshes.get(&model.0) else {
                continue;
            };
            if let Err(err) = s.bake(&view, &tr, mesh, basis) {
                s.trim(0, &mut commands);
                s.active = false;
                s.points.clear();
                rebuild = true;
                warn!("{err}");
                continue;
            }
            // GPU buffers depend only on the baked source and parity.
            for h in s.shared.iter().flatten() {
                if let Some(mesh) = meshes.get_mut(h) {
                    s.encode(mesh.into_inner());
                }
            }
            s.dirty = true;
        }
        extent = extent.max(s.extent);

        s.active = true;
    }
    if rebuild {
        tree.rebuild(cache, &view, false);
        moving.rebuild(cache, &view, true);
        stats.rebuilds += 1;
    } else if refit {
        moving.refit(cache, &view);
        stats.refits += 1;
    }
    if changed || *coverage != extent || *light_range != reach {
        stats.portals_rejected = 0;
        match cover.update(&view, extent.max(reach)) {
            Ok(hit) => {
                stats.cache_hits += u64::from(hit);
                stats.cached_cells = cover.cells.len();
                cover.visible(&view, *cone, extent, portals, cells, &mut stats);
            }
            Err(e) => {
                // Keeping the old cover would display stale geometry and lights
                // in the new eye frame. Retry with fresh images next update.
                for source in cache.values_mut() {
                    source.trim(0, &mut commands);
                    source.active = false;
                }
                lights.clear(&mut commands);
                *last = None;
                error!("Projection paused: {e}");
                return;
            }
        };
        *coverage = extent;
        *last = Some(key);
    }
    *light_range = reach;
    lights.sync(
        &mut commands,
        &view,
        &cover.cells,
        &lamps,
        gpu.is_some() && view.curved_lighting,
    );
    if changed || rebuild || cache.values().any(|s| s.active && s.dirty) {
        stats.cells = cells.len();
        stats.nodes = 0;
        stats.tested = 0;
        stats.visible = 0;
        stats.lod_rejected = 0;
        for s in cache.values_mut() {
            s.draws.clear();
        }
        visibility::query_cells([tree, moving], cells, *cone, &view, cache, &mut stats);
    }
    for (e, model, _, visible, _, _) in &sources {
        let s = cache.get_mut(&e).unwrap();
        if !s.dirty || *visible == Visibility::Hidden || s.points.is_empty() {
            continue;
        }
        let mut count = 0;
        for &(relative, fade) in &s.draws {
            let mirrored = relative.determinant() * s.orientation < 0.;
            let parity = usize::from(mirrored);
            if gpu.is_some() {
                if s.shared[parity].is_none() {
                    let Some(mut mesh) = meshes.get(&model.0).cloned() else {
                        break;
                    };
                    mesh.remove_attribute(Mesh::ATTRIBUTE_TANGENT);
                    s.encode(&mut mesh);
                    if mirrored {
                        let _ = mesh.invert_winding();
                    }
                    s.shared[parity] = Some(meshes.add(mesh));
                }
                let h = s.shared[parity].as_ref().unwrap();
                if count == s.images.len() {
                    let id = commands
                        .spawn((
                            Mesh3d(h.clone()),
                            bevy::camera::visibility::NoAutoAabb,
                            bevy::camera::visibility::NoCpuCulling,
                        ))
                        .id();
                    s.images.push((id, h.clone(), mirrored));
                }
                let (id, old, winding) = &mut s.images[count];
                let mut entity = commands.entity(*id);
                if old != h {
                    entity.insert(Mesh3d(h.clone()));
                    *old = h.clone();
                    *winding = mirrored;
                }
                let center = klein(relative * s.center, view.radius);
                // The Klein differential contracts distances. The projected
                // metric ball lies inside this Euclidean box even during fade.
                let half = Vec3::splat((s.extent as f32 * fade) + 1e-5 * view.radius as f32);
                entity.insert((
                    bevy::camera::primitives::Aabb::from_min_max(center - half, center + half),
                    crate::gpu::ImageData {
                        source: e,
                        matrix: relative,
                        center,
                        fade,
                        material: model.1.clone(),
                    },
                ));
                if view.culling {
                    entity.remove::<NoFrustumCulling>();
                } else {
                    entity.insert(NoFrustumCulling);
                }
            } else {
                if count == s.images.len() {
                    let Some(mut mesh) = meshes.get(&model.0).cloned() else {
                        break;
                    };
                    mesh.remove_attribute(Mesh::ATTRIBUTE_TANGENT);
                    let h = meshes.add(mesh);
                    let id = commands
                        .spawn((
                            Mesh3d(h.clone()),
                            NoFrustumCulling,
                            MeshMaterial3d(model.1.clone()),
                        ))
                        .id();
                    s.images.push((id, h, false));
                }
                let (_, h, old) = &s.images[count];
                if let Some(mut mesh) = meshes.get_mut(h) {
                    if mirrored != *old && mesh.invert_winding().is_ok() {
                        s.images[count].2 = mirrored;
                    }
                    s.update(&mut mesh, relative, view.radius, fade);
                }
            }
            count += 1;
        }
        s.trim(count, &mut commands);
    }
    stats.shared_meshes = cache
        .values()
        .map(|s| s.shared.iter().flatten().count())
        .sum();
    stats.projection_us = started.elapsed().as_micros();
}

#[test]
fn projection_is_invariant_under_change_of_lift() {
    let domain = Domain::census("m003(-3,1)").unwrap();
    let f = DMat4::IDENTITY;
    let g = domain.generator();
    let v = DVec3::new(2., 1., -4.);
    let p = hue_math::exp(f, v, 32.);
    let q = klein(p, 32.);
    assert!(q.abs_diff_eq(klein(hue_math::quotient::inverse(g) * (g * p), 32.), 1e-6));
    assert!(q.normalize().abs_diff_eq(v.normalize().as_vec3(), 1e-6));
    assert!(q.length() < v.length() as f32);
}
