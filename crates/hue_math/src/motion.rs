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

//! Motion in local metres. Velocity components remain in the transported frame.
use crate::{
    exp, is_frame,
    quotient::{Domain, Trace, dot},
    transport,
};
use glam::{DMat4, DQuat, DVec3, DVec4};

pub fn tangent(frame: DMat4, v: DVec3) -> DVec4 {
    frame * DVec4::new(0., v.x, v.y, v.z)
}

pub fn components(frame: DMat4, v: DVec4) -> DVec3 {
    DVec3::new(
        dot(frame.y_axis, v),
        dot(frame.z_axis, v),
        dot(frame.w_axis, v),
    )
}

pub fn boost(offset: DVec3, r: f64) -> Result<DMat4, String> {
    if !offset.is_finite() || !r.is_finite() || r <= 0. {
        return Err("invalid displacement".into());
    }
    let f = transport(DMat4::IDENTITY, exp(DMat4::IDENTITY, offset, r));
    if !is_frame(f) {
        return Err("boost exceeds precision".into());
    }
    Ok(f)
}

pub fn rotate(frame: DMat4, q: DQuat) -> DMat4 {
    DMat4::from_cols(
        frame.x_axis,
        tangent(frame, q * DVec3::X),
        tangent(frame, q * DVec3::Y),
        tangent(frame, q * DVec3::Z),
    )
}

#[derive(Clone, Copy, Debug)]
pub struct Pose {
    pub frame: DMat4,
    pub velocity: DVec3,
}

impl Default for Pose {
    fn default() -> Self {
        Self {
            frame: DMat4::IDENTITY,
            velocity: DVec3::ZERO,
        }
    }
}

impl Pose {
    /// Rotate local axes, preserving the world velocity.
    pub fn turn(&mut self, q: DQuat) -> Result<(), String> {
        if !q.is_normalized() {
            return Err("invalid rotation".into());
        }
        self.frame = rotate(self.frame, q);
        self.velocity = q.inverse() * self.velocity;
        Ok(())
    }
    pub fn advance(&mut self, domain: &Domain, r: f64, dt: f64) -> Result<Trace, String> {
        if !dt.is_finite() || dt < 0. {
            return Err("invalid time".into());
        }
        let target = self.frame * boost(self.velocity * dt, r)?;
        let trace = domain.trace(self.frame.x_axis, target.x_axis)?;
        let frame = trace.transform * target;
        if !is_frame(frame) {
            return Err("transport lost precision".into());
        }
        self.frame = frame;
        Ok(trace)
    }
}
