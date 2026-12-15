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

//! Fixed-step kinematics. Motion is measured in the transported frame.
use super::{Capsule, Contact, Scene};
use glam::DVec3;
use hue_math::{
    motion::{Pose, boost, components},
    quotient::Domain,
};

#[derive(Clone, Copy, Debug)]
pub struct Body {
    pub pose: Pose,
    pub shape: Capsule,
    /// Fraction of incoming normal velocity restored after impact.
    pub restitution: f64,
    /// Coulomb coefficient applied to tangential velocity.
    pub friction: f64,
}

#[derive(Default, Debug)]
pub struct Step {
    pub contacts: Vec<Contact>,
    pub crossings: Vec<usize>,
    pub grounded: bool,
    pub remaining_seconds: f64,
}

impl Scene {
    /// Semi-implicit Euler for local acceleration, with continuous sweeps.
    /// Commit only after every neighbourhood and trace query succeeds.
    pub fn integrate(
        &self,
        space: &Domain,
        body: &mut Body,
        acceleration: DVec3,
        dt: f64,
    ) -> Result<Step, String> {
        self.integrate_filtered(space, body, acceleration, dt, crate::Layers::default())
    }
    pub fn integrate_filtered(
        &self,
        space: &Domain,
        body: &mut Body,
        acceleration: DVec3,
        dt: f64,
        layers: crate::Layers,
    ) -> Result<Step, String> {
        if !(dt > 0.
            && dt.is_finite()
            && acceleration.is_finite()
            && (0.0..=1.).contains(&body.restitution)
            && body.friction.is_finite()
            && body.friction >= 0.
            && body.pose.velocity.is_finite()
            && body.shape.valid()
            && hue_math::is_frame(body.pose.frame))
        {
            return Err("invalid body or time step".into());
        }
        let mut pose = body.pose;
        pose.velocity += (acceleration + self.gravity_at(space, pose.frame)?.acceleration) * dt;
        let mut step = Step::default();
        let mut time = dt;
        for _ in 0..6 {
            let speed = pose.velocity.length();
            if speed < 1e-10 || time <= 1e-10 {
                time = 0.;
                break;
            }
            let length = speed * time;
            let start = pose.frame;
            let end = start * boost(pose.velocity * time, self.radius)?;
            let Some(hit) =
                self.cast_where(space, start, end, body.shape, |_, f| f.blocks(layers))?
            else {
                step.crossings
                    .extend(pose.advance(space, self.radius, time)?.faces);
                time = 0.;
                break;
            };
            // Convert homogeneous interpolation to geodesic arc length.
            let arc = hit.travel(length, self.radius);
            let contact_frame = start * boost(pose.velocity * (arc / speed), self.radius)?;
            let n = components(contact_frame, hit.normal).normalize_or_zero();
            let used = ((arc - 0.0001).max(0.) / speed).min(time);
            step.crossings
                .extend(pose.advance(space, self.radius, used)?.faces);
            time = (time - arc / speed).max(0.);
            step.contacts.push(hit);
            step.grounded |= n.y > 0.65;
            let incoming = -pose.velocity.dot(n);
            if incoming <= 1e-10 {
                break;
            }
            let tangent = pose.velocity + n * incoming;
            let loss = body.friction * incoming * (1. + body.restitution);
            pose.velocity = tangent.normalize_or_zero() * (tangent.length() - loss).max(0.)
                + n * incoming * body.restitution;
        }
        step.remaining_seconds = time;
        body.pose = pose;
        Ok(step)
    }
}
