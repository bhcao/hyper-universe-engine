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

mod broad;
mod character;
pub use character::Character;
mod query;
pub use query::{NearestPoint, SweepHit};
mod bvh;
mod world;
pub use broad::BroadPhaseStats;
use rigid::Convex;
use std::sync::OnceLock;
pub use world::{CollisionEvent, CollisionFilter, Layers, Phase};
mod pair;
pub use pair::{Impact, Sphere};
mod dynamics;
mod hull;
pub use dynamics::{Body, Step};
use glam::DVec3;
use hull::Hull;
#[derive(Clone, Copy, Debug)]
pub struct Solid {
    pub min: DVec3,
    pub max: DVec3,
}

impl Solid {
    /// Single-obstacle slide in a certified local projective chart.
    pub fn slide(
        self,
        mut pos: DVec3,
        mut delta: DVec3,
        mut report: impl FnMut(f64, DVec3, f64),
    ) -> DVec3 {
        for _ in 0..3 {
            if delta.length_squared() < 1e-16 {
                break;
            }
            // A segment lying in a boundary plane is a grazing hit for
            // occlusion, but it must not block tangential motion.
            if (0..3)
                .any(|i| delta[i].abs() < 1e-12 && (pos[i] == self.min[i] || pos[i] == self.max[i]))
            {
                return pos + delta;
            }
            let Some((t, n)) = self.hit(pos, delta) else {
                return pos + delta;
            };
            pos += delta * (t - 0.0001 / delta.length()).max(0.);
            delta = (delta - n * delta.dot(n)) * (1. - t);
            report(t, n, delta.length());
        }
        pos
    }

    pub fn contains(self, p: DVec3) -> bool {
        p.cmpge(self.min).all() && p.cmple(self.max).all()
    }

    pub fn hit(self, start: DVec3, delta: DVec3) -> Option<(f64, DVec3)> {
        let mut enter = f64::NEG_INFINITY;
        let mut exit: f64 = 1.0;
        let mut normal = DVec3::ZERO;
        for axis in 0..3 {
            if delta[axis].abs() < 1e-12 {
                if start[axis] < self.min[axis] || start[axis] > self.max[axis] {
                    return None;
                }
                continue;
            }
            let a = (self.min[axis] - start[axis]) / delta[axis];
            let b = (self.max[axis] - start[axis]) / delta[axis];
            if a.min(b) > enter {
                enter = a.min(b);
                normal = DVec3::ZERO;
                normal[axis] = -delta[axis].signum();
            }
            exit = exit.min(a.max(b));
        }
        (enter <= exit && exit > 1e-10).then_some((enter.max(0.0), normal))
    }

    pub fn body_bounds(self, radius: f64, height: f64) -> Self {
        let horizontal = DVec3::new(radius, 0.0, radius);
        Self {
            min: self.min - horizontal - DVec3::Y * height,
            max: self.max + horizontal,
        }
    }
}

use glam::{DMat4, DVec4};
use hue_math::quotient::{Domain, distance, dot};

/// A geodesic box in a local Klein chart. Keep one canonical frame per solid.
struct Collider {
    filter: CollisionFilter,
    shape: Convex,
    frame: DMat4,
    hull: Hull,
    extent: f64,
}
pub mod gravity;
pub struct Scene {
    pub gravity: Vec<Box<dyn gravity::GravityField>>,
    radius: f64,
    objects: Vec<Collider>,
    boxes: Vec<usize>,
    box_tree: OnceLock<bvh::Tree>,
    moving: world::Moving,
    trees: Vec<(bvh::Tree, bvh::Bounds)>,
    mesh_tree: OnceLock<bvh::Tree>,
    reach: f64,
    pub cell_budget: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub object: usize,
    pub fraction: f64,
    pub image: DMat4,
    pub normal: DVec4,
}

#[derive(Clone, Copy, Debug)]
pub struct Capsule {
    pub radius: f64,
    pub height: f64,
}
impl Capsule {
    pub fn valid(self) -> bool {
        self.radius >= 0. && self.height.is_finite() && self.height >= 2. * self.radius
    }

    pub const RAY: Self = Self {
        radius: 0.,
        height: 0.,
    };
    fn axis(self, frame: DMat4, r: f64) -> [DVec4; 2] {
        [self.radius, self.height - self.radius]
            .map(|h| frame.x_axis * (h / r).cosh() + frame.z_axis * (h / r).sinh())
    }
}

impl Scene {
    pub fn radius(&self) -> f64 {
        self.radius
    }
    pub fn new(radius: f64) -> Result<Self, String> {
        if !radius.is_finite() || radius <= 0. {
            return Err("invalid radius".into());
        }
        Ok(Self {
            radius,
            gravity: vec![],
            objects: vec![],
            boxes: vec![],
            box_tree: OnceLock::new(),
            moving: world::Moving::default(),
            trees: vec![],
            mesh_tree: OnceLock::new(),
            reach: 0.,
            cell_budget: 1024,
        })
    }
    pub fn insert(
        &mut self,
        domain: &Domain,
        frame: DMat4,
        bounds: Solid,
    ) -> Result<usize, String> {
        let shape = Convex::cuboid(bounds)?;
        let object = Collider::new(domain, self.radius, frame, shape)?;
        self.reach = self.reach.max(object.extent);
        self.box_tree.take();
        self.wake_all();
        self.boxes.push(self.objects.len());
        self.objects.push(object);
        Ok(self.objects.len() - 1)
    }
    /// Register a two-sided triangle soup in metres in a single Klein chart.
    /// Each face gets a stable contact ID. Invalid input leaves the scene intact.
    pub fn insert_mesh(
        &mut self,
        domain: &Domain,
        frame: DMat4,
        vertices: &[DVec3],
        indices: &[[usize; 3]],
    ) -> Result<std::ops::Range<usize>, String> {
        if !hue_math::is_frame(frame) || indices.is_empty() {
            return Err("invalid mesh or frame".into());
        }
        let (_, fold) = domain.representative(frame.x_axis)?;
        let mut pending = Vec::with_capacity(indices.len());
        let mut bounds = Vec::with_capacity(indices.len());
        for &ids in indices {
            if ids.iter().any(|&i| i >= vertices.len()) {
                return Err("bad triangle index".into());
            }
            let points = ids.map(|i| vertices[i]);
            if points
                .iter()
                .any(|v| !v.is_finite() || v.length() >= self.radius)
            {
                return Err("mesh leaves Klein chart".into());
            }
            let size = points.iter().map(|v| v.length()).fold(0., f64::max);
            let extent = self.radius * (size / self.radius).atanh();
            bounds.push(bvh::bounds(&points));
            pending.push(Collider {
                filter: CollisionFilter::default(),
                frame: fold * frame,
                hull: Hull::triangle(points)?,
                shape: Convex::triangle(points, size),
                extent,
            });
        }
        let first = self.objects.len();
        let extent = pending.iter().map(|c| c.extent).fold(0., f64::max);
        let root = bvh::ball((fold * frame).x_axis, self.radius, extent);
        self.mesh_tree.take();
        self.trees
            .push((bvh::Tree::new(fold * frame, first, bounds), root));
        self.reach = self.reach.max(extent);
        self.wake_all();
        self.objects.extend(pending);
        Ok(first..self.objects.len())
    }

    /// Continuous conservative capsule cast. Interpolate the endpoints of the
    /// spine homogeneously. A Klein ball lies inside a Euclidean ball of the
    /// same metric radius. Clip the whole segment against each expanded slab.
    /// Fraction is the projective parameter, not elapsed arc length.
    pub fn cast(
        &self,
        domain: &Domain,
        a: DMat4,
        b: DMat4,
        body: Capsule,
    ) -> Result<Option<Contact>, String> {
        self.cast_where(domain, a, b, body, |_, f| f.blocks(Layers::default()))
    }
    /// Query predicate replaces the default solid-only filter.
    pub fn cast_where(
        &self,
        domain: &Domain,
        a: DMat4,
        b: DMat4,
        body: Capsule,
        include: impl FnMut(usize, CollisionFilter) -> bool,
    ) -> Result<Option<Contact>, String> {
        let mut best: Option<Contact> = None;
        self.visit_cast(domain, a, b, body, include, |hit| {
            if best.is_none_or(|old| hit.fraction < old.fraction) {
                best = Some(hit)
            }
        })?;
        Ok(best)
    }
    /// One entry per intersected object image, sorted along the ray.
    pub fn ray_all(
        &self,
        domain: &Domain,
        a: DMat4,
        b: DMat4,
        include: impl FnMut(usize, CollisionFilter) -> bool,
    ) -> Result<Vec<Contact>, String> {
        let mut hits = Vec::new();
        self.visit_cast(domain, a, b, Capsule::RAY, include, |hit| hits.push(hit))?;
        hits.sort_by(|x, y| {
            x.fraction
                .total_cmp(&y.fraction)
                .then(x.object.cmp(&y.object))
        });
        Ok(hits)
    }
    fn visit_cast(
        &self,
        domain: &Domain,
        a: DMat4,
        b: DMat4,
        body: Capsule,
        mut include: impl FnMut(usize, CollisionFilter) -> bool,
        mut visit: impl FnMut(Contact),
    ) -> Result<(), String> {
        if !(body.valid() && hue_math::is_frame(a) && hue_math::is_frame(b)) {
            return Err("invalid cast".into());
        }
        let r = self.radius;
        let span = distance(r, a.x_axis, b.x_axis) + body.height;
        let start = body.axis(a, r);
        let end = body.axis(b, r);
        let ends = [start[0], start[1], end[0], end[1]];
        self.visit_candidates(
            domain,
            a.x_axis,
            span,
            ends,
            body.radius,
            |object, image| {
                let c = &self.objects[object];
                if !include(object, c.filter) {
                    return Ok(());
                }

                let frame = image * c.frame;
                if -hue_math::quotient::dot(a.x_axis, frame.x_axis)
                    > ((span + c.extent + 1e-7) / r).cosh()
                {
                    return Ok(());
                }
                let Some((fraction, normal)) = c.hull.clip(frame, start, end, body.radius, r)
                else {
                    return Ok(());
                };

                let point = a.x_axis.lerp(b.x_axis, fraction);
                let point = point / (-dot(point, point)).sqrt();
                let tangent = normal + point * dot(point, normal);
                visit(Contact {
                    object,
                    fraction,
                    image,
                    normal: tangent / dot(tangent, tangent).sqrt(),
                });
                Ok(())
            },
        )
    }

    fn visit_candidates(
        &self,
        domain: &Domain,
        origin: glam::DVec4,
        span: f64,
        ends: [glam::DVec4; 4],
        padding: f64,
        mut visit: impl FnMut(usize, DMat4) -> Result<(), String>,
    ) -> Result<(), String> {
        let mut ids = Vec::new();
        for image in domain.nearby(
            origin,
            span + self.reach.max(self.moving.reach),
            self.radius,
            self.cell_budget,
        )? {
            ids.clear();
            broad::static_candidates(self, image, ends, padding, &mut ids);
            self.moving
                .tree
                .get_or_init(|| self.object_tree(&self.moving.ids))
                .query(image, ends, self.radius, padding, &mut ids);
            ids.sort_unstable();
            for &id in &ids {
                visit(id, image)?;
            }
        }
        Ok(())
    }
}

impl Scene {
    /// Resolve against successive contact planes in a parametrized chart.
    pub fn slide(
        &self,
        domain: &Domain,
        frame: impl Fn(DVec3) -> DMat4,
        pos: DVec3,
        delta: DVec3,
        body: Capsule,
    ) -> Result<DVec3, String> {
        self.slide_filtered(domain, frame, pos, delta, body, Layers::default())
    }
    pub fn slide_filtered(
        &self,
        domain: &Domain,
        frame: impl Fn(DVec3) -> DMat4,
        mut pos: DVec3,
        mut delta: DVec3,
        body: Capsule,
        layers: Layers,
    ) -> Result<DVec3, String> {
        if !body.valid() || !pos.is_finite() || !delta.is_finite() || !(pos + delta).is_finite() {
            return Err("invalid slide".into());
        }
        for _ in 0..4 {
            if delta.length() < 1e-9 {
                break;
            }
            let Some(hit) =
                self.cast_where(domain, frame(pos), frame(pos + delta), body, |_, f| {
                    f.blocks(layers)
                })?
            else {
                return Ok(pos + delta);
            };
            // The cast parameter interpolates homogeneous endpoints. Recover
            // chart travel by intersecting the path with the contact plane
            // through the swept foot. The plane normal points to free space.
            let mut safe = 0.;
            let mut blocked = 1.;
            if hit.fraction > 0. && dot(frame(pos).x_axis, hit.normal) > 0. {
                for _ in 0..32 {
                    let t = (safe + blocked) * 0.5;
                    if dot(frame(pos + delta * t).x_axis, hit.normal) > 0. {
                        safe = t;
                    } else {
                        blocked = t;
                    }
                }
            }
            let travel = (safe - 0.0001 / delta.length()).max(0.);
            pos += delta * travel;
            delta *= 1. - travel;
            let gradient = |axis: DVec3| {
                dot(
                    frame(pos + axis * 0.0001).x_axis - frame(pos).x_axis,
                    hit.normal,
                )
            };
            let n = DVec3::new(gradient(DVec3::X), gradient(DVec3::Y), gradient(DVec3::Z))
                .normalize_or_zero();
            delta -= n * delta.dot(n).min(0.);
        }
        Ok(pos)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hue_math::{exp, transport};
    #[test]
    fn neighbour_wall_stops_capsule_and_ray() {
        let space = Domain::census("m003(-3,1)").unwrap();
        let r = 32.;
        let chart = space
            .clone()
            .seam(r, DVec3::splat(-2.), DVec3::splat(2.), 0.001)
            .unwrap();
        let at = |x| chart.frame(DVec3::X * x);
        let from = at(-1.);
        let to = at(1.5);
        let wall = at(0.8);
        let mut scene = Scene::new(r).unwrap();
        let half = DVec3::new(0.05, 2.0, 2.0);
        scene
            .insert(
                &space,
                wall,
                Solid {
                    min: -half,
                    max: half,
                },
            )
            .unwrap();
        let ray = scene.cast(&space, from, to, Capsule::RAY).unwrap().unwrap();
        let body = Capsule {
            radius: 0.3,
            height: 1.8,
        };
        let hit = scene.cast(&space, from, to, body).unwrap().unwrap();
        assert!(hit.fraction > 0. && hit.fraction < ray.fraction);
        assert!(!hit.image.abs_diff_eq(DMat4::IDENTITY, 1e-8));
        let g = space.generator();
        let twin = scene.cast(&space, g * from, g * to, body).unwrap().unwrap();
        assert!(twin.normal.abs_diff_eq(g * hit.normal, 1e-7));
        assert!((twin.fraction - hit.fraction).abs() < 1e-8);
        let away = transport(from, exp(from, DVec3::Y * 0.2, r));
        assert!(scene.cast(&space, from, away, body).unwrap().is_none());
        scene.cell_budget = 1;
        assert!(scene.cast(&space, from, to, body).is_err());
    }
}

pub mod rigid;
