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

//! Persistent contact constraints and sequential impulses.
use super::{Contact, Convex, RigidBody, jacobian};
use crate::{CollisionEvent, Phase};
use crate::{
    Scene,
    broad::{BroadPhaseStats, Index, static_candidates},
};
use glam::{DMat4, DVec3, DVec4};
use hue_math::{
    motion::{components, tangent},
    quotient::Domain,
    transport,
};
use std::{
    collections::{BTreeMap, BTreeSet},
    sync::Arc,
};
type Touch = ([usize; 2], bool);
#[derive(Default, Clone)]
struct History {
    active: BTreeSet<Touch>,
    events: Vec<CollisionEvent>,
    substep: u32,
}
impl History {
    fn update(&mut self, current: BTreeSet<Touch>) {
        for &(objects, sensor) in self.active.difference(&current) {
            self.events.push(CollisionEvent {
                objects,
                sensor,
                phase: Phase::Ended,
                substep: self.substep,
            });
        }
        for &(objects, sensor) in &current {
            let phase = if !self.active.contains(&(objects, sensor)) {
                Phase::Started
            } else if self.substep == 0 {
                Phase::Stayed
            } else {
                continue;
            };
            self.events.push(CollisionEvent {
                objects,
                sensor,
                phase,
                substep: self.substep,
            });
        }
        self.active = current;
        self.substep += 1;
    }
}

// A constraint row maps each body's local twist to a speed at the shared contact.
#[derive(Clone, Copy)]
struct Row {
    linear: [DVec3; 2],
    angular: [DVec3; 2],
    mass: f64,
}

impl Row {
    fn new(
        bodies: [&RigidBody; 2],
        frames: [DMat4; 2],
        arms: [DVec3; 2],
        axis: DVec4,
        r: f64,
    ) -> Self {
        let [(la, wa), (lb, wb)] =
            [0, 1].map(|i| jacobian(arms[i], components(frames[i], axis), r));
        let linear = [-la, lb];
        let angular = [-wa, wb];
        let k: f64 = (0..2)
            .map(|i| {
                bodies[i].inverse_mass * linear[i].length_squared()
                    + angular[i].dot(bodies[i].inverse_inertia * angular[i])
            })
            .sum();
        Self {
            linear,
            angular,
            mass: k.recip(),
        }
    }

    fn speed(self, bodies: [&RigidBody; 2]) -> f64 {
        (0..2)
            .map(|i| {
                self.linear[i].dot(bodies[i].pose.velocity) + self.angular[i].dot(bodies[i].spin)
            })
            .sum()
    }

    fn apply(self, bodies: [&mut RigidBody; 2], impulse: f64) {
        for (i, b) in bodies.into_iter().enumerate() {
            b.pose.velocity += self.linear[i] * (impulse * b.inverse_mass);
            b.spin += self.angular[i] * b.inverse_inertia * impulse;
        }
    }
}

#[derive(Clone)]
struct ConstraintPoint {
    pair: Pair,
    contact: Contact,
    axes: glam::DMat3,
    rows: [Row; 3],
    target: f64,
    friction: f64,
    impulse: DVec3,
}

// Object IDs key the manifold cache. Only movable endpoints require body slots.
#[derive(Clone, Copy)]
struct Pair {
    objects: [usize; 2],
    first: usize,
    second: Option<usize>,
}

struct ContactPair<'a> {
    pair: Pair,
    bodies: [&'a RigidBody; 2],
    shapes: [&'a Convex; 2],
    frames: [DMat4; 2],
}

impl ContactPair<'_> {
    fn constraint(&self, contact: Contact, r: f64, h: f64, slop: f64) -> ConstraintPoint {
        let pair = self.bodies;
        let [sa, sb] = self.shapes;
        let frames = self.frames.map(|f| transport(f, contact.point));
        let normal = components(frames[0], contact.normal).normalize();
        let (u, v) = normal.any_orthonormal_pair();
        let axes = glam::DMat3::from_cols(normal, u, v);
        let rows = [normal, u, v]
            .map(|axis| Row::new(pair, frames, contact.arms, tangent(frames[0], axis), r));
        let closing = -rows[0].speed(pair);
        let bounce = if closing > 1. && closing * h >= contact.separation {
            closing * sa.restitution.max(sb.restitution)
        } else {
            0.
        };
        let target = if contact.separation > 0. && bounce == 0. {
            -contact.separation / h
        } else {
            (0.2 * (-contact.separation - slop) / h).min(2.).max(bounce)
        };
        ConstraintPoint {
            pair: self.pair,
            contact,
            axes,
            rows,
            target,
            friction: sa.friction.sqrt() * sb.friction.sqrt(),
            impulse: DVec3::ZERO,
        }
    }
}

// Static objects have no velocity state. Use a zero-mass endpoint without
// allocating a rigid body for every terrain triangle.
fn endpoints<'a>(
    bodies: &'a mut [RigidBody],
    pair: Pair,
    fixed: &'a mut RigidBody,
) -> [&'a mut RigidBody; 2] {
    match pair.second {
        Some(b) => bodies.get_disjoint_mut([pair.first, b]).unwrap(),
        None => [&mut bodies[pair.first], fixed],
    }
}

impl ConstraintPoint {
    fn solve(&mut self, bodies: &mut [RigidBody]) {
        let mut fixed = RigidBody::fixed(DMat4::IDENTITY);
        let [a, b] = endpoints(bodies, self.pair, &mut fixed);
        let [normal, u, v] = self.rows;
        let previous = self.impulse;
        self.impulse.x = (previous.x + (self.target - normal.speed([a, b])) * normal.mass).max(0.);
        normal.apply([a, b], self.impulse.x - previous.x);

        // Project the accumulated tangential impulse onto the Coulomb disk.
        let friction = DVec3::new(
            0.,
            previous.y - u.speed([a, b]) * u.mass,
            previous.z - v.speed([a, b]) * v.mass,
        )
        .clamp_length_max(self.friction * self.impulse.x);
        self.impulse.y = friction.y;
        self.impulse.z = friction.z;
        u.apply([a, b], friction.y - previous.y);
        v.apply([a, b], friction.z - previous.z);
    }

    fn warm_start(&mut self, old: &mut Vec<&Self>, bodies: &mut [RigidBody]) {
        let nearest = old
            .iter()
            .enumerate()
            .filter(|(_, p)| p.axes.x_axis.dot(self.axes.x_axis) > 0.95)
            .map(|(i, p)| {
                (
                    i,
                    (0..2)
                        .map(|j| p.contact.arms[j].distance_squared(self.contact.arms[j]))
                        .sum::<f64>(),
                )
            })
            .filter(|(_, d)| *d < 2. * 0.02_f64.powi(2))
            .min_by(|a, b| a.1.total_cmp(&b.1));
        if let Some((index, _)) = nearest {
            let cached = old.swap_remove(index);
            self.impulse = self.axes.transpose() * (cached.axes * cached.impulse);
            let mut fixed = RigidBody::fixed(DMat4::IDENTITY);
            let [a, b] = endpoints(bodies, self.pair, &mut fixed);
            for i in 0..3 {
                self.rows[i].apply([a, b], self.impulse[i]);
            }
        }
    }
}

/// Keep one solver per mechanism. Collider slots follow body indices.
#[derive(Clone)]
pub struct ContactSolver {
    pub colliders: Vec<Option<Convex>>,
    pub margin: f64,
    pub slop: f64,
    pub image_budget: usize,
    points: Arc<Vec<ConstraintPoint>>,
    history: History,
    active_rows: Vec<usize>,
    pub stats: BroadPhaseStats,
}

impl ContactSolver {
    pub fn new(colliders: Vec<Option<Convex>>) -> Self {
        Self {
            colliders,
            margin: 0.003,
            slop: 0.0005,
            image_budget: 128,
            history: History::default(),
            active_rows: Vec::new(),
            points: Arc::default(),
            stats: BroadPhaseStats::default(),
        }
    }

    /// Last substep's pre-integration contacts, with accumulated normal impulses.
    pub fn contacts(&self) -> impl Iterator<Item = ([usize; 2], &Contact, f64)> {
        self.points
            .iter()
            .map(|p| (p.pair.objects, &p.contact, p.impulse.x))
    }

    pub fn events(&self) -> &[CollisionEvent] {
        &self.history.events
    }
    pub(super) fn begin(&mut self) {
        self.history.events.clear();
        self.history.substep = 0;
    }
    pub fn clear_cache(&mut self) {
        self.points = Arc::default();
        self.active_rows.clear();
    }

    pub(super) fn prepare(
        &mut self,
        bodies: &mut [RigidBody],
        domain: &Domain,
        r: f64,
        h: f64,
        scene: Option<&Scene>,
        joints: &[super::Joint],
    ) -> Result<bool, String> {
        if bodies.len() != self.colliders.len()
            || self.image_budget == 0
            || !(self.margin.is_finite()
                && self.margin >= 0.
                && self.slop.is_finite()
                && self.slop >= 0.)
        {
            return Err("invalid contact solver settings or collider count".into());
        }
        self.active_rows.clear();
        if scene.is_some()
            && bodies.iter().any(RigidBody::sleeping)
            && !bodies.iter().any(RigidBody::awake)
        {
            self.history.update(self.history.active.clone());
            return Ok(false);
        }
        let index = Index::build(domain, r, bodies, &self.colliders)?;
        let mut old = BTreeMap::new();
        // The committed snapshot stays shared until the step succeeds.
        // Match references instead of copying full rows into each cache bucket.
        let mut points = Vec::with_capacity(self.points.len());
        for point in self.points.iter() {
            old.entry(point.pair.objects)
                .or_insert_with(Vec::new)
                .push(point);
        }
        let object = |index: usize| scene.map_or(index, |s| s.moving.ids[index]);
        let mut current = BTreeSet::new();
        let mut append = |pair: ContactPair<'_>| -> Result<(), String> {
            let mut objects = pair.pair.objects;
            objects.sort_unstable();
            let mut sensor = false;
            if let Some(scene) = scene {
                let [a, b] = objects.map(|i| scene.objects[i].filter);
                if !a.layers.matches(b.layers) {
                    return Ok(());
                }
                sensor = a.sensor || b.sensor;
            }
            if !sensor && pair.bodies.iter().all(|b| b.inverse_mass == 0.) {
                return Ok(());
            }
            self.stats.narrow_pairs += 1;
            let [a, b] = pair.shapes;
            for contact in a.manifold(b, pair.frames, r, if sensor { 0. } else { self.margin })? {
                if contact.separation <= if sensor { 0. } else { self.slop } {
                    current.insert((objects, sensor));
                }
                if !sensor {
                    points.push(pair.constraint(contact, r, h, self.slop));
                }
            }
            Ok(())
        };
        let mut ids = Vec::new();
        for (a, proxy) in index.proxies.iter().enumerate() {
            let Some(pa) = proxy else { continue };
            let fa = bodies[a].pose.frame;
            let sa = self.colliders[a].as_ref().unwrap();
            let terrain = scene.filter(|s| s.reach > 0.);
            if a + 1 == bodies.len() && terrain.is_none() {
                continue;
            }
            let pad = pa.radius + self.margin;
            let reach = index.reach.max(terrain.map_or(0., |s| s.reach));
            let lifts = domain.nearby(fa.x_axis, pad + reach, r, self.image_budget)?;
            self.stats.lifts += lifts.len();
            for lift in lifts {
                let ends = [fa.x_axis; 4];
                ids.clear();
                index.tree.query(lift, ends, r, pad, &mut ids);
                ids.sort_unstable();
                self.stats.candidates += ids.len();
                for &b in &ids {
                    if b <= a {
                        continue;
                    }
                    let pb = index.proxies[b].as_ref().unwrap();
                    let fb = lift * pb.frame;
                    if -hue_math::quotient::dot(fa.x_axis, fb.x_axis)
                        > ((pad + pb.radius) / r).cosh()
                    {
                        continue;
                    }
                    let pair = ContactPair {
                        pair: Pair {
                            objects: [object(a), object(b)],
                            first: a,
                            second: Some(b),
                        },
                        bodies: [&bodies[a], &bodies[b]],
                        shapes: [sa, self.colliders[b].as_ref().unwrap()],
                        frames: [fa, fb],
                    };
                    append(pair)?;
                }
                let Some(scene) = terrain else { continue };
                ids.clear();
                static_candidates(scene, lift, ends, pad, &mut ids);
                ids.sort_unstable();
                self.stats.candidates += ids.len();
                for &id in &ids {
                    let object = &scene.objects[id];
                    let fb = lift * object.frame;
                    if -hue_math::quotient::dot(fa.x_axis, fb.x_axis)
                        > ((pad + object.extent) / r).cosh()
                    {
                        continue;
                    }
                    let fixed = RigidBody::fixed(fb);
                    let pair = ContactPair {
                        pair: Pair {
                            objects: [scene.moving.ids[a], id],
                            first: a,
                            second: None,
                        },
                        bodies: [&bodies[a], &fixed],
                        shapes: [sa, &object.shape],
                        frames: [fa, fb],
                    };
                    append(pair)?;
                }
            }
        }
        self.history.update(current);
        Self::propagate(bodies, &points, joints);
        // Compute all restitution targets before applying any cached impulse.
        for (row, point) in points.iter_mut().enumerate() {
            if !point.pair.awake(bodies) {
                if let Some(p) = old.get_mut(&point.pair.objects).and_then(|v| v.pop()) {
                    point.impulse = p.impulse;
                }
                continue;
            }
            self.active_rows.push(row);
            if let Some(previous) = old.get_mut(&point.pair.objects) {
                point.warm_start(previous, bodies);
            }
        }
        self.points = Arc::new(points);
        Ok(true)
    }

    pub(super) fn solve(&mut self, bodies: &mut [RigidBody]) {
        if self.active_rows.is_empty() {
            return;
        }
        let points = Arc::make_mut(&mut self.points);
        for &i in &self.active_rows {
            points[i].solve(bodies);
        }
    }
}

impl Pair {
    fn awake(self, bodies: &[RigidBody]) -> bool {
        bodies[self.first].awake() || self.second.is_some_and(|b| bodies[b].awake())
    }
}
impl ContactSolver {
    // Sleep connected dynamic endpoints together. A shared static floor must
    // never connect otherwise independent stacks.
    fn propagate(bodies: &mut [RigidBody], points: &[ConstraintPoint], joints: &[super::Joint]) {
        let mut changed = true;
        while changed {
            changed = false;
            let edges = points
                .iter()
                .filter_map(|p| Some((p.pair.first, p.pair.second?)))
                .chain(joints.iter().map(|j| (j.a, j.b)));
            for (a, b) in edges {
                let Ok([a, b]) = bodies.get_disjoint_mut([a, b]) else {
                    continue;
                };
                let time = if a.driven() || b.driven() {
                    0.
                } else if a.inverse_mass > 0. && b.inverse_mass > 0. {
                    a.quiet.min(b.quiet)
                } else {
                    continue;
                };
                for body in [a, b] {
                    if body.inverse_mass > 0. && body.quiet > time {
                        body.quiet = time;
                        changed = true;
                    }
                }
            }
        }
    }
    pub(super) fn rest(&self, bodies: &mut [RigidBody], joints: &[super::Joint], h: f64) {
        // A free body can move arbitrarily slowly without being at rest.
        let mut constrained = vec![false; bodies.len()];
        for p in self.points.iter() {
            constrained[p.pair.first] = true;
            if let Some(i) = p.pair.second {
                constrained[i] = true;
            }
        }
        for j in joints {
            constrained[j.a] = true;
            constrained[j.b] = true;
        }
        for (b, constrained) in bodies.iter_mut().zip(constrained) {
            if b.inverse_mass == 0. {
                continue;
            }
            if !b.allow_sleep
                || (!constrained && (b.pose.velocity != DVec3::ZERO || b.spin != DVec3::ZERO))
                || b.pose.velocity.length_squared() > 0.0004
                || b.spin.length_squared() > 0.0004
            {
                b.wake()
            } else {
                b.quiet = (b.quiet + h).min(0.5);
            }
        }
        Self::propagate(bodies, &self.points, joints);
        for b in bodies.iter_mut().filter(|b| b.sleeping()) {
            b.pose.velocity = DVec3::ZERO;
            b.spin = DVec3::ZERO;
        }
    }
}
