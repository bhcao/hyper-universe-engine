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

use crate::emitters::{Lamps, LightPool};
/// Optional full pose for meshes and lights outside the authoring chart.
#[derive(Component, Clone, Copy, Debug)]
pub struct SpatialFrame(pub DMat4);

#[derive(Resource)]
pub struct HyperView {
    pub(crate) domain: Domain,
    pub eye: DMat4,
    pub(crate) radius: f64,
    pub range: f64,
    pub budget: usize,
    pub fade_start: Option<f64>,
    pub extinction: f32,
    pub min_irradiance: f32,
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
            fade_start: None,
            extinction: 0.,
            min_irradiance: 0.,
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
        klein(self.eye.inverse() * (self.chart)(p).x_axis, self.radius)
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
}
fn project(
    mut commands: Commands,
    view: Res<HyperView>,
    mut meshes: ResMut<Assets<Mesh>>,
    (sources, lamps): (Sources, Lamps),
    mut changes: MessageReader<AssetEvent<Mesh>>,
    mut state: Local<ProjectionCache>,
    gpu: Option<Res<crate::gpu::Gpu>>,
) {
    let ProjectionCache {
        sources: cache,
        lights,
        last,
        chart,
        cells,
        coverage,
    } = &mut *state;
    if chart
        .as_ref()
        .is_none_or(|old| !Arc::ptr_eq(old, &view.chart))
    {
        for s in cache.values_mut() {
            s.trim(0, &mut commands);
        }
        cache.clear();
        *last = None;
        *chart = Some(view.chart.clone());
    }
    cache.retain(|e, s| {
        let live = sources.contains(*e);
        if !live {
            s.trim(0, &mut commands)
        }
        live
    });
    let mut extent = lamps
        .iter()
        .filter(|(_, _, _, v, _)| **v != Visibility::Hidden)
        .map(|(_, l, _, _, _)| l.reach())
        .fold(0., f64::max);
    let key = (view.eye, view.range, view.budget, view.fade_start);
    let changed = *last != Some(key);

    // A hot reload can replace indices and attributes without changing the handle.
    let modified: HashSet<_> = changes
        .read()
        .filter_map(|event| match *event {
            AssetEvent::Modified { id } | AssetEvent::Removed { id } => Some(id),
            _ => None,
        })
        .collect();
    for (e, model, tr, visible, basis) in &sources {
        let s = cache.entry(e).or_default();
        if model.is_changed() || modified.contains(&model.0.id()) || !meshes.contains(&model.0) {
            s.trim(0, &mut commands);
            s.points.clear();
        }
        if *visible == Visibility::Hidden {
            if s.active {
                s.trim(0, &mut commands);
                s.active = false;
            }
            continue;
        }
        s.dirty = changed || !s.active;
        if s.points.is_empty() || tr.is_changed() || !s.active || s.basis != basis.map(|b| b.0) {
            let Some(mesh) = meshes.get(&model.0) else {
                continue;
            };
            if let Err(err) = s.bake(&view, &tr, mesh, basis) {
                s.trim(0, &mut commands);
                s.active = false;
                s.points.clear();
                warn!("{err}");
                continue;
            }
            if gpu.is_some() {
                for (_, h, _) in &s.images {
                    if let Some(mut mesh) = meshes.get_mut(h) {
                        s.encode(&mut mesh);
                    }
                }
            }
            s.dirty = true;
        }
        extent = extent.max(s.extent);

        s.active = true;
    }
    if changed || *coverage < view.range + extent {
        *cells = match view.domain.nearby(
            view.eye.x_axis,
            view.range + extent,
            view.radius,
            view.budget,
        ) {
            Ok(c) => c,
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
        *coverage = view.range + extent;
        *last = Some(key);
    }
    lights.sync(
        &mut commands,
        &view,
        cells,
        &lamps,
        gpu.is_some() && view.curved_lighting,
    );
    let inverse = view.eye.inverse();
    for (e, model, _, visible, _) in &sources {
        let s = cache.get_mut(&e).unwrap();
        if !s.dirty || *visible == Visibility::Hidden || s.points.is_empty() {
            continue;
        }
        let mut count = 0;
        for &cell in cells.iter() {
            let d = distance(view.radius, view.eye.x_axis, cell * s.center);
            if d > view.range + s.extent {
                continue;
            }
            if s.images.len() == count {
                let Some(mut mesh) = meshes.get(&model.0).cloned() else {
                    break;
                };
                mesh.remove_attribute(Mesh::ATTRIBUTE_TANGENT);
                if gpu.is_some() {
                    s.encode(&mut mesh);
                }
                let handle = meshes.add(mesh);
                let mut image = commands.spawn((Mesh3d(handle.clone()), NoFrustumCulling));
                if gpu.is_none() {
                    image.insert(MeshMaterial3d(model.1.clone()));
                }
                let id = image.id();
                s.images.push((id, handle, false));
            }
            let relative = inverse * cell;
            let mirrored = relative.determinant() * s.orientation < 0.;
            let fade = view.fade((d - s.extent).max(0.));
            let (id, h, old) = &s.images[count];
            if gpu.is_some() {
                commands.entity(*id).insert(crate::gpu::ImageData {
                    source: e,
                    matrix: relative,
                    center: klein(relative * s.center, view.radius),
                    fade,
                    material: model.1.clone(),
                });
            }
            if (gpu.is_none() || mirrored != *old)
                && let Some(mut mesh) = meshes.get_mut(h)
            {
                if mirrored != *old && mesh.invert_winding().is_ok() {
                    s.images[count].2 = mirrored;
                }
                if gpu.is_none() {
                    s.update(&mut mesh, relative, view.radius, fade);
                }
            }
            count += 1;
        }
        s.trim(count, &mut commands);
    }
}
#[test]
fn projection_is_invariant_under_change_of_lift() {
    let domain = Domain::census("m003(-3,1)").unwrap();
    let f = DMat4::IDENTITY;
    let g = domain.generator();
    let v = DVec3::new(2., 1., -4.);
    let p = hue_math::exp(f, v, 32.);
    let q = klein(p, 32.);
    assert!(q.abs_diff_eq(klein(g.inverse() * (g * p), 32.), 1e-6));
    assert!(q.normalize().abs_diff_eq(v.normalize().as_vec3(), 1e-6));
    assert!(q.length() < v.length() as f32);
}
