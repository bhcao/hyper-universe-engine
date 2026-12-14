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

use crate::quotient::dot as minkowski;
use glam::{DMat4, DVec3, DVec4};

fn unit(v: DVec4) -> DVec4 {
    v / minkowski(v, v).abs().sqrt()
}

#[derive(Clone, Copy, Debug)]
pub struct Tube {
    period: f64,
    offset: f64,
    origin: DVec4,
    tangent: DVec4,
    up: DVec4,
    right: DVec4,
    twist: f64,
    pub radius: f64,
}

impl Tube {
    pub fn new(g: DMat4, period: f64, offset: f64) -> Result<Self, String> {
        if !period.is_finite()
            || period <= 0.
            || !offset.is_finite()
            || !crate::is_frame(g)
            || g.determinant() <= 0.
        {
            return Err("invalid axis parameters".into());
        }
        // Power iteration finds the two null endpoints of the invariant geodesic.
        let endpoint = |matrix: DMat4| {
            let mut p = DVec4::X;
            for _ in 0..90 {
                p = matrix * p;
                p /= p.x;
            }
            p
        };
        let a = endpoint(g);
        let b = endpoint(g.inverse());
        let radius = period / (g * a).x.ln();
        let origin = unit(a + b);
        let tangent = unit(a - b);
        let normal = |v| v + origin * minkowski(origin, v) - tangent * minkowski(tangent, v);
        let mut y = normal(DVec4::Z);
        if minkowski(y, y) < 1e-10 {
            y = normal(DVec4::Y);
        }
        let up = unit(y);
        let reject = |v| normal(v) - up * minkowski(up, v);
        let mut z = reject(DVec4::W);
        if minkowski(z, z) < 1e-10 {
            z = reject(DVec4::Y);
            if minkowski(z, z) < 1e-10 {
                z = reject(DVec4::Z);
            }
        }
        let right = unit(z);
        let twist = minkowski(g * up, right).atan2(minkowski(g * up, up));
        let route = Self {
            period,
            offset,
            origin,
            tangent,
            up,
            right,
            twist,
            radius,
        };
        let start = route.lift(0.);
        let end = route.lift(period);
        if !radius.is_finite()
            || radius <= 0.
            || !twist.is_finite()
            || !(g * start).abs_diff_eq(end, 1e-9)
            || start.abs_diff_eq(end, 1e-6)
        {
            return Err("invalid route holonomy".into());
        }
        Ok(route)
    }
    pub fn lift(&self, s: f64) -> DVec4 {
        let t = (s - self.offset) / self.radius;
        self.origin * t.cosh() + self.tangent * t.sinh()
    }

    /// Distribute the holonomy over the entire route, including the normal frame.
    pub fn embed(&self, local: DVec3) -> DVec4 {
        let center = self.lift(local.x);
        let (sin, cos) = (self.twist * local.x / self.period).sin_cos();
        let radial = self.up * (cos * local.y - sin * local.z)
            + self.right * (sin * local.y + cos * local.z);
        let metres = local.y.hypot(local.z);
        if metres < 1e-10 {
            return center;
        }
        let r = metres / self.radius;
        center * r.cosh() + radial * (r.sinh() / metres)
    }
}

impl Tube {
    /// Orthonormal local axes at the centre line, transported radially.
    pub fn frame(&self, p: DVec3) -> DMat4 {
        let origin = self.lift(p.x);
        let point = self.embed(p);
        let transport =
            |v| v + (point + origin) * (minkowski(v, point) / (1. - minkowski(origin, point)));
        let t = (p.x - self.offset) / self.radius;
        let (s, c) = (self.twist * p.x / self.period).sin_cos();
        DMat4::from_cols(
            point,
            transport(self.origin * t.sinh() + self.tangent * t.cosh()),
            transport(self.up * c + self.right * s),
            transport(self.right * c - self.up * s),
        )
    }
    pub fn coordinates(&self, p: DVec4) -> DVec3 {
        let x = self.offset
            + self.radius * (minkowski(p, self.tangent) / -minkowski(p, self.origin)).atanh();
        let (s, c) = (self.twist * x / self.period).sin_cos();
        let y = minkowski(p, self.up);
        let z = minkowski(p, self.right);
        let d = y.hypot(z);
        let k = if d < 1e-12 {
            self.radius
        } else {
            self.radius * d.asinh() / d
        };
        DVec3::new(x, k * (c * y + s * z), k * (c * z - s * y))
    }
}
