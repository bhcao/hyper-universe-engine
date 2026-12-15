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

//! Sequential impulses in body-local tangent frames. Joint images are persistent.
use glam::{DMat3, DMat4, DQuat, DVec3};
use hue_math::{
    is_frame, log,
    motion::{Pose, boost, components},
    quotient::Domain,
    transport,
};

mod contacts;
mod convex;
pub use contacts::ContactSolver;
pub use convex::{Contact, Convex, MassProperties};

#[derive(Clone, Copy, Debug)]
pub struct RigidBody {
    kinematic: bool,
    quiet: f64,
    previous_load: [DVec3; 2],
    previous_gravity: DVec3,
    /// Opt in to time-of-impact splitting for solid contacts.
    pub ccd: bool,
    pub allow_sleep: bool,
    pub pose: Pose,
    pub spin: DVec3,
    pub inverse_mass: f64,
    /// Principal inverse moments about the local axes.
    pub inverse_inertia: DVec3,
    pub force: DVec3,
    pub torque: DVec3,
}

impl RigidBody {
    pub fn kinematic(frame: DMat4) -> Self {
        Self {
            kinematic: true,
            ..Self::fixed(frame)
        }
    }
    pub fn is_kinematic(&self) -> bool {
        self.kinematic
    }
    pub fn sleeping(&self) -> bool {
        self.inverse_mass > 0. && self.allow_sleep && self.quiet >= 0.5
    }
    pub fn wake(&mut self) {
        self.quiet = 0.;
    }
    fn driven(&self) -> bool {
        self.kinematic && (self.pose.velocity != DVec3::ZERO || self.spin != DVec3::ZERO)
    }
    fn awake(&self) -> bool {
        self.driven() || (self.inverse_mass > 0. && !self.sleeping())
    }

    pub fn fixed(frame: DMat4) -> Self {
        Self {
            kinematic: false,
            quiet: 0.,
            previous_load: [DVec3::ZERO; 2],
            previous_gravity: DVec3::ZERO,
            ccd: false,
            allow_sleep: true,
            pose: Pose {
                frame,
                velocity: DVec3::ZERO,
            },
            spin: DVec3::ZERO,
            inverse_mass: 0.,
            inverse_inertia: DVec3::ZERO,
            force: DVec3::ZERO,
            torque: DVec3::ZERO,
        }
    }
    pub fn dynamic(frame: DMat4, mass: f64, inertia: DVec3) -> Result<Self, String> {
        let body = Self {
            inverse_mass: mass.recip(),
            inverse_inertia: inertia.recip(),
            ..Self::fixed(frame)
        };
        if !body.valid() || body.inverse_mass == 0. {
            return Err("invalid mass, frame or inertia".into());
        }
        Ok(body)
    }
    pub(crate) fn valid(&self) -> bool {
        (!self.kinematic || self.inverse_mass == 0.)
            && (self.kinematic
                || self.inverse_mass > 0.
                || (self.pose.velocity == DVec3::ZERO && self.spin == DVec3::ZERO))
            && is_frame(self.pose.frame)
            && self.spin.is_finite()
            && self.pose.velocity.is_finite()
            && self.force.is_finite()
            && self.torque.is_finite()
            && self.inverse_mass.is_finite()
            && self.inverse_inertia.is_finite()
            && ((self.inverse_mass > 0. && self.inverse_inertia.min_element() > 0.)
                || (self.inverse_mass == 0. && self.inverse_inertia == DVec3::ZERO))
    }
    pub fn impulse(&mut self, arm: DVec3, impulse: DVec3) {
        self.wake();
        self.pose.velocity += impulse * self.inverse_mass;
        self.spin += self.inverse_inertia * arm.cross(impulse);
    }
    pub fn force_at(&mut self, arm: DVec3, force: DVec3) {
        self.force += force;
        self.torque += arm.cross(force);
    }
    fn accelerate(&mut self, dt: f64) {
        if self.inverse_mass == 0. || self.sleeping() {
            return;
        }
        self.pose.velocity += self.force * (dt * self.inverse_mass);
        let momentum = self.spin / self.inverse_inertia;
        let mid = self.spin
            + (self.torque - self.spin.cross(momentum)) * self.inverse_inertia * (0.5 * dt);
        self.spin +=
            (self.torque - mid.cross(mid / self.inverse_inertia)) * self.inverse_inertia * dt;
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Constraint {
    Ball,
    Distance(f64),
    /// Positive axes must line up. Rotation about the axis remains free.
    Hinge {
        axis_a: DVec3,
        axis_b: DVec3,
    },
    /// Locks the relative orientation recorded on creation.
    Fixed,
}

#[derive(Clone, Copy, Debug)]
pub struct Joint {
    a: usize,
    b: usize,
    arm_a: DVec3,
    arm_b: DVec3,
    kind: Constraint,
    image: DMat4,
    rest: DMat3,
}

fn basis(a: DMat4, b: DMat4) -> DMat3 {
    let bt = transport(b, a.x_axis);
    DMat3::from_cols(
        components(a, bt.y_axis),
        components(a, bt.z_axis),
        components(a, bt.w_axis),
    )
}

// Jacobi fields along the geodesic from centre to anchor.
// A transverse translation grows by cosh(l/R), while angular
// velocity acts with lever R*sinh(l/R). Apply J^T to both bodies.
fn jacobian(arm: DVec3, n: DVec3, r: f64) -> (DVec3, DVec3) {
    let axis = arm.normalize_or_zero();
    let u = arm.length() / r;
    let axial = axis * n.dot(axis);
    (
        axial + (n - axial) * u.cosh(),
        axis.cross(n) * (r * u.sinh()),
    )
}

impl Joint {
    /// image maps the chosen lift of B into A's continuous cover.
    pub fn new(
        bodies: &[RigidBody],
        indices: [usize; 2],
        arms: [DVec3; 2],
        kind: Constraint,
        image: DMat4,
    ) -> Result<Self, String> {
        let [a, b] = indices;
        let [arm_a, arm_b] = arms;
        if a == b
            || a >= bodies.len()
            || b >= bodies.len()
            || !is_frame(image)
            || !arm_a.is_finite()
            || !arm_b.is_finite()
        {
            return Err("invalid joint".into());
        }
        let rest = basis(bodies[a].pose.frame, image * bodies[b].pose.frame);
        if rest.determinant() < 0. {
            return Err("joint frames must have matching handedness in the chosen lift".into());
        }
        match kind {
            Constraint::Distance(v) if !v.is_finite() || v < 0. => {
                return Err("invalid length".into());
            }
            Constraint::Hinge { axis_a, axis_b }
                if !axis_a.is_normalized() || !axis_b.is_normalized() =>
            {
                return Err("invalid hinge axis".into());
            }
            _ => {}
        }
        Ok(Self {
            a,
            b,
            arm_a,
            arm_b,
            kind,
            image,
            rest,
        })
    }
    pub fn image(&self) -> DMat4 {
        self.image
    }
    fn solve(&self, bodies: &mut [RigidBody], r: f64, bias: f64) -> Result<(), String> {
        let [a, b] = bodies
            .get_disjoint_mut([self.a, self.b])
            .map_err(|_| "invalid body index")?;
        if !a.awake() && !b.awake() {
            return Ok(());
        }
        let fa = a.pose.frame;
        let fb = self.image * b.pose.frame;
        let anchor_a = fa * boost(self.arm_a, r)?;
        let anchor_b = fb * boost(self.arm_b, r)?;
        let rel = basis(anchor_a, anchor_b);
        let delta = log(anchor_a, anchor_b.x_axis, r);
        let mut linear = |n: DVec3, err: f64| {
            let (la, wa) = jacobian(self.arm_a, n, r);
            let (lb, wb) = jacobian(self.arm_b, rel.transpose() * n, r);
            let k = a.inverse_mass * la.length_squared()
                + wa.dot(wa * a.inverse_inertia)
                + b.inverse_mass * lb.length_squared()
                + wb.dot(wb * b.inverse_inertia);
            if k <= 0. {
                return;
            }
            let va = a.pose.velocity.dot(la) + a.spin.dot(wa);
            let vb = b.pose.velocity.dot(lb) + b.spin.dot(wb);
            let impulse = (vb - va + err * bias) / k;
            a.pose.velocity += la * (impulse * a.inverse_mass);
            a.spin += wa * a.inverse_inertia * impulse;
            b.pose.velocity -= lb * (impulse * b.inverse_mass);
            b.spin -= wb * b.inverse_inertia * impulse;
        };
        if let Constraint::Distance(length) = self.kind {
            linear(
                delta.try_normalize().unwrap_or(DVec3::X),
                delta.length() - length,
            );
        } else {
            for n in [DVec3::X, DVec3::Y, DVec3::Z] {
                linear(n, n.dot(delta))
            }
        }
        let rot = basis(fa, fb);
        let mut angular = |n: DVec3, err: f64| {
            let m = rot.transpose() * n;
            let k = n.dot(n * a.inverse_inertia) + m.dot(m * b.inverse_inertia);
            if k <= 0. {
                return;
            }
            let j = (b.spin.dot(m) - a.spin.dot(n) + bias * err) / k;
            a.spin += a.inverse_inertia * n * j;
            b.spin -= b.inverse_inertia * m * j;
        };
        match self.kind {
            Constraint::Hinge { axis_a, axis_b } => {
                let error =
                    DQuat::from_rotation_arc(axis_a, (rot * axis_b).normalize()).to_scaled_axis();
                let (x, y) = axis_a.any_orthonormal_pair();
                angular(x, x.dot(error));
                angular(y, y.dot(error));
            }
            Constraint::Fixed => {
                let mut q = DQuat::from_mat3(&(rot * self.rest.transpose())).normalize();
                if q.w < 0. {
                    q = -q
                }
                let error = q.to_scaled_axis();
                for n in [DVec3::X, DVec3::Y, DVec3::Z] {
                    angular(n, n.dot(error))
                }
            }
            _ => {}
        }
        Ok(())
    }
}

/// Fixed substeps with an explicit velocity-iteration budget. All poses,
/// constraints and accumulated loads commit together.
#[derive(Clone, Default)]
pub struct Mechanism {
    pub bodies: Vec<RigidBody>,
    pub joints: Vec<Joint>,
}

impl Mechanism {
    pub fn step(
        &mut self,
        domain: &Domain,
        r: f64,
        dt: f64,
        substeps: u32,
        iterations: u32,
    ) -> Result<(), String> {
        *self = self.advance(domain, r, dt, substeps, iterations, None)?;
        Ok(())
    }

    /// Interleave automatic contacts with joint iterations. Commit the cache only on success.
    pub fn step_with_contacts(
        &mut self,
        domain: &Domain,
        r: f64,
        dt: f64,
        substeps: u32,
        iterations: u32,
        solver: &mut ContactSolver,
    ) -> Result<(), String> {
        let mut candidate = solver.clone();
        *self = self.advance(
            domain,
            r,
            dt,
            substeps,
            iterations,
            Some((&mut candidate, None)),
        )?;
        *solver = candidate;
        Ok(())
    }

    pub(crate) fn advance(
        &self,
        domain: &Domain,
        r: f64,
        dt: f64,
        substeps: u32,
        iterations: u32,
        mut solver: Option<(&mut ContactSolver, Option<&crate::Scene>)>,
    ) -> Result<Self, String> {
        if !(r > 0. && r.is_finite() && dt > 0. && dt.is_finite() && substeps > 0 && iterations > 0)
            || self.bodies.iter().any(|b| !b.valid())
        {
            return Err("invalid rigid step".into());
        }
        if let Some((solver, _)) = &mut solver {
            solver.stats = Default::default();
            solver.begin();
        }
        let mut next = self.clone();
        let h = dt / f64::from(substeps);
        let mut folds = vec![DMat4::IDENTITY; next.bodies.len()];
        for b in &mut next.bodies {
            let loads = [b.force, b.torque];
            if loads != b.previous_load
                || (b.sleeping() && (b.pose.velocity != DVec3::ZERO || b.spin != DVec3::ZERO))
            {
                b.wake();
            }
            b.previous_load = loads;
        }
        for _ in 0..substeps {
            if let Some((_, Some(scene))) = &solver
                && (!scene.gravity.is_empty()
                    || next
                        .bodies
                        .iter()
                        .any(|b| b.previous_gravity != DVec3::ZERO))
            {
                let dynamic = |b: &RigidBody| b.inverse_mass > 0.;
                let frames: Vec<_> = next
                    .bodies
                    .iter()
                    .filter(|b| dynamic(b))
                    .map(|b| b.pose.frame)
                    .collect();
                let accelerations = scene.gravity_batch(domain, &frames)?;
                for (body, a) in next
                    .bodies
                    .iter_mut()
                    .filter(|b| dynamic(b))
                    .zip(accelerations)
                {
                    if body.sleeping() && !body.previous_gravity.abs_diff_eq(a, 1e-9) {
                        body.wake();
                    }
                    body.previous_gravity = a;
                    if !body.sleeping() {
                        body.pose.velocity += a * h;
                    }
                }
            }
            for b in &mut next.bodies {
                b.accelerate(h);
            }
            let mut remaining = h;
            let mut splits = 0;
            while remaining > 0. {
                folds.fill(DMat4::IDENTITY);
                if let Some((s, scene)) = &mut solver
                    && !s.prepare(&mut next.bodies, domain, r, remaining, *scene, &next.joints)?
                {
                    break;
                }
                for _ in 0..iterations {
                    if let Some((s, _)) = &mut solver {
                        s.solve(&mut next.bodies);
                    }
                    for joint in &next.joints {
                        joint.solve(&mut next.bodies, r, 0.2 / remaining)?
                    }
                }
                let interval = if let Some((s, scene)) = &mut solver {
                    s.impact_time(&next.bodies, domain, r, remaining, *scene)?
                } else {
                    remaining
                };
                if interval <= 0. || splits >= 32 {
                    return Err("CCD split budget exceeded".into());
                }
                remaining -= interval;
                splits += 1;
                for (b, fold) in next.bodies.iter_mut().zip(&mut folds) {
                    if !b.awake() {
                        continue;
                    }
                    let trace = b.pose.advance(domain, r, interval)?;
                    *fold = trace.transform;
                    b.pose.turn(DQuat::from_scaled_axis(b.spin * interval))?;
                    if !b.valid() {
                        return Err("invalid rigid motion".into());
                    }
                }
                if let Some((s, Some(_))) = &solver {
                    s.rest(&mut next.bodies, &next.joints, interval);
                }
                for joint in &mut next.joints {
                    joint.image =
                        folds[joint.a] * joint.image * hue_math::quotient::inverse(folds[joint.b]);
                    if !is_frame(joint.image) {
                        return Err("lost joint lift".into());
                    }
                }
            }
        }
        for b in &mut next.bodies {
            b.force = DVec3::ZERO;
            b.torque = DVec3::ZERO;
        }
        Ok(next)
    }
}
