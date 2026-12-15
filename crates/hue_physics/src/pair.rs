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

//! Discrete sphere contacts. A sphere pose is anchored at its centre.
use crate::Scene;
use glam::DMat4;
use hue_math::{
    log,
    motion::{Pose, boost},
    quotient::{Domain, distance},
};

#[derive(Clone, Copy, Debug)]
pub struct Sphere {
    pub pose: Pose,
    pub radius: f64,
    /// Set to zero for an immovable body.
    pub inverse_mass: f64,
}

#[derive(Clone, Copy, Debug)]
pub struct Impact {
    /// Maps the corrected B pose into the corrected A cover.
    pub image: DMat4,
    pub depth: f64,
    pub impulse: f64,
}

impl Scene {
    /// Resolve the nearest overlap once, with a normal impulse and mass-weighted
    /// separation. Call on unordered pairs after short substeps.
    pub fn resolve_pair(
        &self,
        space: &Domain,
        a: &mut Sphere,
        b: &mut Sphere,
        restitution: f64,
    ) -> Result<Option<Impact>, String> {
        for body in [&*a, &*b] {
            if !(body.inverse_mass >= 0.
                && body.inverse_mass.is_finite()
                && body.radius > 0.
                && body.radius.is_finite()
                && hue_math::is_frame(body.pose.frame)
                && body.pose.velocity.is_finite())
            {
                return Err("invalid sphere".into());
            }
        }
        let mass = a.inverse_mass + b.inverse_mass;
        if !(0.0..=1.).contains(&restitution) || !mass.is_finite() {
            return Err("invalid impact parameters".into());
        }
        if mass == 0. {
            return Ok(None);
        }
        let reach = a.radius + b.radius;
        let fa = a.pose.frame;
        let (_, fold) = space.representative(b.pose.frame.x_axis)?;
        let cells = space.nearby(fa.x_axis, reach, self.radius, self.cell_budget)?;
        let (d, image) = cells
            .into_iter()
            .map(|cell| {
                let g = cell * fold;
                (distance(self.radius, fa.x_axis, g * b.pose.frame.x_axis), g)
            })
            .min_by(|a, b| a.0.total_cmp(&b.0))
            .ok_or("empty neighbourhood")?;
        if d > reach {
            return Ok(None);
        }
        let fb = image * b.pose.frame;
        if d < 1e-10 {
            return Err("coincident sphere centres".into());
        }
        let na = log(fa, fb.x_axis, self.radius).normalize();
        let nb = log(fb, fa.x_axis, self.radius).normalize();
        let closing = a.pose.velocity.dot(na) + b.pose.velocity.dot(nb);
        let impulse = closing.max(0.) * (1. + restitution) / mass;
        let depth = reach - d;
        let mut left = *a;
        let mut right = *b;
        let mut folds = [DMat4::IDENTITY; 2];
        for ((body, n), fold) in [(&mut left, na), (&mut right, nb)]
            .into_iter()
            .zip(&mut folds)
        {
            if body.inverse_mass == 0. {
                continue;
            }
            body.pose.velocity -= n * (impulse * body.inverse_mass);
            let shifted =
                body.pose.frame * boost(-n * (depth * body.inverse_mass / mass), self.radius)?;
            let (_, f) = space.representative(shifted.x_axis)?;
            *fold = f;
            body.pose.frame = f * shifted;
            if !body.pose.velocity.is_finite() || !hue_math::is_frame(body.pose.frame) {
                return Err("unstable sphere correction".into());
            }
        }
        let image = folds[0] * image * hue_math::quotient::inverse(folds[1]);
        if !hue_math::is_frame(image) || !impulse.is_finite() {
            return Err("invalid corrected sphere impact".into());
        }
        *a = left;
        *b = right;
        Ok(Some(Impact {
            image,
            depth,
            impulse,
        }))
    }
}
