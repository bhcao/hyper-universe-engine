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

//! Scene owns the query geometry, evolving poses, joints and warm-start cache.
use super::{
    BroadPhaseStats, Collider, Scene,
    bvh::Tree,
    rigid::{Contact, ContactSolver, Convex, Joint, Mechanism, RigidBody},
};
use glam::{DMat4, DVec3};
use hue_math::{is_frame, quotient::Domain};
use std::sync::OnceLock;

#[derive(Default)]
pub(super) struct Moving {
    mechanism: Mechanism,
    solver: ContactSolver,
    pub ids: Vec<usize>,
    pub reach: f64,
    pub tree: OnceLock<Tree>,
}

impl Default for ContactSolver {
    fn default() -> Self {
        Self::new(Vec::new())
    }
}

impl Collider {
    pub(super) fn new(
        domain: &Domain,
        r: f64,
        frame: DMat4,
        shape: Convex,
    ) -> Result<Self, String> {
        if !is_frame(frame) {
            return Err("invalid collider frame".into());
        }
        let extent = shape.radius(r)?;
        let (_, fold) = domain.representative(frame.x_axis)?;
        Ok(Self {
            filter: CollisionFilter::default(),
            frame: fold * frame,
            extent,
            hull: shape.cast_hull(r),
            shape,
        })
    }
}

impl Scene {
    pub(super) fn object_tree(&self, ids: &[usize]) -> Tree {
        Tree::indexed(
            DMat4::IDENTITY,
            ids.iter()
                .map(|&id| {
                    let c = &self.objects[id];
                    (id, crate::bvh::ball(c.frame.x_axis, self.radius, c.extent))
                })
                .collect(),
        )
    }

    /// Register a fixed or dynamic rigid body. The returned index addresses
    /// bodies and joints. Use body_object to get its stable scene collider ID.
    pub fn insert_body(
        &mut self,
        domain: &Domain,
        body: RigidBody,
        shape: Convex,
    ) -> Result<usize, String> {
        if !body.valid() {
            return Err("invalid body".into());
        }
        let object = Collider::new(domain, self.radius, body.pose.frame, shape.clone())?;
        self.wake_all();
        let moving = &mut self.moving;
        let index = moving.ids.len();
        moving.reach = moving.reach.max(object.extent);
        moving.tree.take();
        moving.ids.push(self.objects.len());
        self.objects.push(object);
        let mut body = body;
        body.wake();
        moving.mechanism.bodies.push(body);
        moving.solver.colliders.push(Some(shape));
        Ok(index)
    }

    pub fn insert_dynamic(
        &mut self,
        domain: &Domain,
        frame: DMat4,
        shape: &Convex,
        density: f64,
    ) -> Result<usize, String> {
        let (body, collider) = shape.dynamic(frame, self.radius, density)?;
        self.insert_body(domain, body, collider)
    }
    pub fn bodies(&self) -> &[RigidBody] {
        &self.moving.mechanism.bodies
    }

    pub fn body_object(&self, index: usize) -> Option<usize> {
        self.moving.ids.get(index).copied()
    }

    /// Replace a body atomically, including its canonical query image.
    pub fn set_body(
        &mut self,
        domain: &Domain,
        index: usize,
        body: RigidBody,
    ) -> Result<(), String> {
        let id = self.body_object(index).ok_or("invalid body index")?;
        if !body.valid() {
            return Err("invalid body".into());
        }
        let frame = body.pose.frame;
        let (_, fold) = domain.representative(frame.x_axis)?;
        self.objects[id].frame = fold * frame;
        self.moving.tree.take();
        self.moving.mechanism.bodies[index] = body;
        self.moving.solver.clear_cache();
        self.wake_all();
        Ok(())
    }

    /// Accumulate body-local loads for the next successful step.
    pub fn load_body(&mut self, index: usize, force: DVec3, torque: DVec3) -> Result<(), String> {
        let body = self
            .moving
            .mechanism
            .bodies
            .get_mut(index)
            .ok_or("invalid body index")?;
        if !(body.force + force).is_finite() || !(body.torque + torque).is_finite() {
            return Err("invalid load".into());
        }
        body.force += force;
        body.torque += torque;
        Ok(())
    }

    pub fn add_joint(&mut self, joint: Joint) {
        self.moving.mechanism.joints.push(joint);
        self.wake_all();
    }

    /// Advance all rigid shapes against each other and static geometry.
    /// Queries see the previous snapshot until the entire step succeeds.
    pub fn step(
        &mut self,
        domain: &Domain,
        dt: f64,
        substeps: u32,
        iterations: u32,
    ) -> Result<BroadPhaseStats, String> {
        let mut solver = self.moving.solver.clone();
        solver.image_budget = self.cell_budget;
        let next = self.moving.mechanism.advance(
            domain,
            self.radius,
            dt,
            substeps,
            iterations,
            Some((&mut solver, Some(self))),
        )?;
        let frames = next
            .bodies
            .iter()
            .map(|b| {
                let f = b.pose.frame;
                domain.representative(f.x_axis).map(|(_, fold)| fold * f)
            })
            .collect::<Result<Vec<_>, _>>()?;
        for (&id, frame) in self.moving.ids.iter().zip(frames) {
            self.objects[id].frame = frame;
        }
        self.moving.tree.take();
        self.moving.mechanism = next;
        self.moving.solver = solver;
        Ok(self.moving.solver.stats)
    }

    /// Last substep's manifold points and normal impulses, keyed by scene object IDs.
    pub fn contacts(&self) -> impl Iterator<Item = ([usize; 2], &Contact, f64)> {
        self.moving.solver.contacts()
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Layers {
    pub membership: u32,
    pub mask: u32,
}
impl Default for Layers {
    fn default() -> Self {
        Self {
            membership: u32::MAX,
            mask: u32::MAX,
        }
    }
}
impl Layers {
    pub fn matches(self, other: Self) -> bool {
        self.membership & other.mask != 0 && other.membership & self.mask != 0
    }
}
#[derive(Default, Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollisionFilter {
    pub layers: Layers,
    pub sensor: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    Started,
    Stayed,
    Ended,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct CollisionEvent {
    /// Sorted scene object IDs, independent of lift and contact count.
    pub objects: [usize; 2],
    pub sensor: bool,
    pub phase: Phase,
    pub substep: u32,
}
impl Scene {
    pub fn set_filter(&mut self, object: usize, filter: CollisionFilter) -> Result<(), String> {
        let c = self.objects.get_mut(object).ok_or("invalid collider")?;
        if c.filter != filter {
            c.filter = filter;
            self.moving.solver.clear_cache();
            self.wake_all();
        }
        Ok(())
    }
    pub fn filter(&self, object: usize) -> Option<CollisionFilter> {
        self.objects.get(object).map(|o| o.filter)
    }
    /// Events from the last successful step. A trigger is a sensor with a Started handler.
    pub fn events(&self) -> &[CollisionEvent] {
        self.moving.solver.events()
    }
    pub fn wake_all(&mut self) {
        for b in &mut self.moving.mechanism.bodies {
            b.wake();
        }
    }
    pub fn wake(&mut self, index: usize) -> Result<(), String> {
        self.moving
            .mechanism
            .bodies
            .get_mut(index)
            .ok_or("invalid body")?
            .wake();
        Ok(())
    }
    pub fn drive(&mut self, index: usize, velocity: DVec3, spin: DVec3) -> Result<(), String> {
        let b = self
            .moving
            .mechanism
            .bodies
            .get_mut(index)
            .ok_or("invalid body")?;
        if !b.is_kinematic() || !velocity.is_finite() || !spin.is_finite() {
            return Err("expected kinematic body and finite velocities".into());
        }
        b.pose.velocity = velocity;
        b.spin = spin;
        Ok(())
    }
}

impl CollisionFilter {
    pub fn blocks(self, layers: Layers) -> bool {
        !self.sensor && self.layers.matches(layers)
    }
}
