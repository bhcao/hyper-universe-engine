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

//! Convex queries and conservative advancement in a common lift.
use crate::{
    CollisionFilter, Scene,
    broad::{Index, static_candidates},
    rigid::{ContactSolver, Convex, RigidBody},
};
use glam::{DMat4, DQuat, DVec3, DVec4};
use hue_math::{
    motion::{boost, rotate},
    quotient::{Domain, distance},
};

#[derive(Clone, Copy, Debug)]
pub struct SweepHit {
    pub object: usize,
    pub image: DMat4,
    /// Fraction of geodesic travel, unlike a ray's homogeneous fraction.
    pub fraction: f64,
    pub contact: crate::rigid::Contact,
}
#[derive(Clone, Copy, Debug)]
pub struct NearestPoint {
    pub object: usize,
    pub image: DMat4,
    pub point: DVec4,
    pub distance: f64,
}

#[derive(Clone, Copy)]
struct Motion<'a> {
    shape: &'a Convex,
    frame: DMat4,
    travel: DVec3,
    turn: DVec3,
}
impl<'a> Motion<'a> {
    fn fixed(shape: &'a Convex, frame: DMat4) -> Self {
        Self {
            shape,
            frame,
            travel: DVec3::ZERO,
            turn: DVec3::ZERO,
        }
    }
    fn body(shape: &'a Convex, b: &RigidBody, frame: DMat4, h: f64) -> Self {
        if b.inverse_mass == 0. && !b.is_kinematic() {
            return Self::fixed(shape, frame);
        }
        Self {
            shape,
            frame,
            travel: b.pose.velocity * h,
            turn: b.spin * h,
        }
    }
    fn at(self, t: f64, r: f64) -> Result<DMat4, String> {
        Ok(rotate(
            self.frame * boost(self.travel * t, r)?,
            DQuat::from_scaled_axis(self.turn * t),
        ))
    }
    // A boost scales transverse point speed by at most cosh(radius/R).
    fn bound(self, r: f64) -> Result<f64, String> {
        let size = self.shape.radius(r)? / r;
        Ok(self.travel.length() * size.cosh() + self.turn.length() * r * size.sinh())
    }
    fn impact(self, other: Self, r: f64, limit: f64, initial: bool) -> Result<Option<f64>, String> {
        let speed = self.bound(r)? + other.bound(r)?;
        if !speed.is_finite() {
            return Err("invalid sweep".into());
        }
        let mut t = 0.;
        for iteration in 0..128 {
            if iteration == 8
                && other.travel == DVec3::ZERO
                && other.turn == DVec3::ZERO
                && other.shape.separates(
                    other.frame,
                    [self.at(t, r)?.x_axis, self.at(limit, r)?.x_axis],
                    self.shape.radius(r)?,
                    self.travel.length() * (limit - t),
                    r,
                )
            {
                return Ok(None);
            }
            let frames = [self.at(t, r)?, other.at(t, r)?];
            let gap = self.shape.gap(other.shape, frames, r)?;
            if !gap.is_finite() {
                return Err("invalid convex distance".into());
            }
            if gap <= 1e-6 {
                // A pre-existing pair has already been handled by the discrete solver.
                return Ok((initial || t > 0.).then_some(t));
            }
            if speed == 0. || gap > speed * (limit - t) + 1e-10 {
                return Ok(None);
            }
            t = (t + gap / speed).min(limit);
        }
        Err("convex sweep did not converge; reduce the time step".into())
    }
}
impl Scene {
    fn candidates(
        &self,
        domain: &Domain,
        frame: DMat4,
        reach: f64,
        include: impl Fn(usize, CollisionFilter) -> bool,
        mut visit: impl FnMut(usize, DMat4, Motion) -> Result<(), String>,
    ) -> Result<(), String> {
        if !hue_math::is_frame(frame) || !reach.is_finite() || reach < 0. {
            return Err("invalid query".into());
        }
        let start = frame.x_axis;
        self.visit_candidates(domain, start, reach, [start; 4], reach, |id, image| {
            let c = &self.objects[id];
            if include(id, c.filter) {
                visit(id, image, Motion::fixed(&c.shape, image * c.frame))?
            }
            Ok(())
        })
    }
    /// Nearest point on or inside a solid within a metric search radius.
    pub fn nearest_point(
        &self,
        domain: &Domain,
        frame: DMat4,
        range: f64,
        include: impl Fn(usize, CollisionFilter) -> bool,
    ) -> Result<Option<NearestPoint>, String> {
        let mut best: Option<NearestPoint> = None;
        self.candidates(domain, frame, range, include, |object, image, target| {
            let point = target.shape.nearest(frame, target.frame, self.radius)?;
            let d = distance(self.radius, frame.x_axis, point);
            if d <= range && best.is_none_or(|hit| d < hit.distance) {
                best = Some(NearestPoint {
                    object,
                    image,
                    point,
                    distance: d,
                })
            }
            Ok(())
        })?;
        Ok(best)
    }
    pub fn overlaps(
        &self,
        domain: &Domain,
        frame: DMat4,
        shape: &Convex,
        include: impl Fn(usize, CollisionFilter) -> bool,
    ) -> Result<Vec<SweepHit>, String> {
        let mut hits = Vec::new();
        self.candidates(
            domain,
            frame,
            shape.radius(self.radius)?,
            include,
            |object, image, target| {
                if let Some(contact) = shape
                    .contacts(target.shape, [frame, target.frame], self.radius, 0.)?
                    .into_iter()
                    .min_by(|a, b| a.separation.total_cmp(&b.separation))
                {
                    hits.push(SweepHit {
                        object,
                        image,
                        fraction: 0.,
                        contact,
                    });
                }
                Ok(())
            },
        )?;
        Ok(hits)
    }
    /// Translate a convex shape along a local tangent displacement in metres.
    /// The orientation is parallel transported. Scene targets use the latest snapshot.
    pub fn sweep(
        &self,
        domain: &Domain,
        frame: DMat4,
        shape: &Convex,
        travel: DVec3,
        include: impl Fn(usize, CollisionFilter) -> bool,
    ) -> Result<Option<SweepHit>, String> {
        let motion = Motion {
            travel,
            ..Motion::fixed(shape, frame)
        };
        let mut best: Option<SweepHit> = None;
        self.candidates(
            domain,
            frame,
            travel.length() + shape.radius(self.radius)?,
            include,
            |object, image, target| {
                let r = self.radius;
                if let Some(fraction) =
                    motion.impact(target, r, best.map_or(1., |h| h.fraction), true)?
                {
                    let contact = shape
                        .contacts(
                            target.shape,
                            [motion.at(fraction, r)?, target.frame],
                            r,
                            0.0005,
                        )?
                        .into_iter()
                        .min_by(|a, b| a.separation.total_cmp(&b.separation))
                        .ok_or("unresolved sweep contact")?;
                    best = Some(SweepHit {
                        object,
                        image,
                        fraction,
                        contact,
                    });
                }
                Ok(())
            },
        )?;
        Ok(best)
    }
}

impl ContactSolver {
    pub(crate) fn impact_time(
        &mut self,
        bodies: &[RigidBody],
        domain: &Domain,
        r: f64,
        h: f64,
        scene: Option<&Scene>,
    ) -> Result<f64, String> {
        if !bodies.iter().any(|b| b.ccd) {
            return Ok(h);
        }
        let index = Index::build(domain, r, bodies, &self.colliders)?;
        let mut earliest = 1f64;
        let travel = bodies
            .iter()
            .map(|b| b.pose.velocity.length() * h)
            .fold(0., f64::max);
        let mut ids = Vec::new();
        for (i, a) in bodies.iter().enumerate() {
            if !a.ccd {
                continue;
            }
            let Some(shape) = &self.colliders[i] else {
                continue;
            };
            let mover = Motion::body(shape, a, a.pose.frame, h);
            let reach = mover.travel.length() + shape.radius(r)?;
            let start = a.pose.frame.x_axis;
            let filter = scene
                .map(|s| s.objects[s.moving.ids[i]].filter)
                .unwrap_or_default();
            if filter.sensor {
                continue;
            }
            let radius = reach + (index.reach + travel).max(scene.map_or(0., |s| s.reach));
            for lift in domain.nearby(start, radius, r, self.image_budget)? {
                ids.clear();
                index
                    .tree
                    .query(lift, [start; 4], r, reach + travel, &mut ids);
                for &j in &ids {
                    let b = &bodies[j];
                    if i == j || (b.ccd && j < i) || (a.inverse_mass == 0. && b.inverse_mass == 0.)
                    {
                        continue;
                    }
                    if scene
                        .is_some_and(|s| !s.objects[s.moving.ids[j]].filter.blocks(filter.layers))
                    {
                        continue;
                    }
                    let frame = lift * index.proxies[j].as_ref().unwrap().frame;
                    let target = Motion::body(self.colliders[j].as_ref().unwrap(), b, frame, h);
                    if let Some(t) = mover.impact(target, r, earliest, false)? {
                        earliest = t;
                    }
                }
                if let Some(s) = scene
                    && a.inverse_mass > 0.
                {
                    ids.clear();
                    static_candidates(s, lift, [start; 4], reach, &mut ids);
                    for &id in &ids {
                        let c = &s.objects[id];
                        if !c.filter.blocks(filter.layers) {
                            continue;
                        }
                        if let Some(t) = mover.impact(
                            Motion::fixed(&c.shape, lift * c.frame),
                            r,
                            earliest,
                            false,
                        )? {
                            earliest = t;
                        }
                    }
                }
            }
        }
        if earliest < 1. {
            self.stats.ccd_splits += 1;
        }
        Ok(h * earliest)
    }
}
