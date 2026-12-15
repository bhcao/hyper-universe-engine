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

//! Convex clipping in a collider's local Klein chart.
use glam::{DMat4, DVec3, DVec4};
use hue_math::quotient::dot;

pub(crate) enum Hull {
    Planes(Vec<(DVec3, f64)>),
    Sphere(f64),
}

impl Hull {
    pub fn triangle([a, b, c]: [DVec3; 3]) -> Result<Self, String> {
        let n = (b - a)
            .cross(c - a)
            .try_normalize()
            .ok_or("degenerate triangle")?;
        let mut planes = vec![(n, n.dot(a)), (-n, -n.dot(a))];
        for (p, q) in [(a, b), (b, c), (c, a)] {
            let out = (q - p).cross(n).normalize();
            planes.push((out, out.dot(p)));
        }
        Ok(Self::Planes(planes))
    }

    pub fn clip(
        &self,
        frame: DMat4,
        a: [DVec4; 2],
        b: [DVec4; 2],
        padding: f64,
        r: f64,
    ) -> Option<(f64, DVec4)> {
        let mut enter = f64::NEG_INFINITY;
        let mut exit: f64 = 1.;
        let mut normal = DVec4::ZERO;
        let mut nearest = f64::NEG_INFINITY;
        let mut initial = DVec4::ZERO;
        let mut separating = false;
        let planes = match self {
            Self::Planes(planes) => planes,
            Self::Sphere(radius) => return clip_ball(frame, a, b, radius + padding, r),
        };
        for &(axis, offset) in planes {
            let n = frame * DVec4::new((offset + padding) / r, axis.x, axis.y, axis.z);
            // The minimum of two affine functions is concave. Its chord
            // bounds it from below, including while the capsule rotates.
            let d = |p: [DVec4; 2]| dot(p[0], n).min(dot(p[1], n));
            let u = d(a);
            let v = d(b);
            if u > nearest {
                nearest = u;
                initial = n;
                separating = v > u + 1e-12;
            }
            if u > 1e-12 && v > 1e-12 {
                return None;
            }
            if u - v > 1e-12 {
                let t = u / (u - v);
                if t > enter {
                    enter = t;
                    normal = n;
                }
            } else if v - u > 1e-12 {
                exit = exit.min(u / (u - v));
            }
            if enter > exit + 1e-10 {
                return None;
            }
        }
        if exit <= 1e-10 || enter > 1. + 1e-10 {
            return None;
        }
        if enter < -1e-10 {
            if separating || nearest >= -1e-12 {
                return None;
            }
            return Some((0., initial));
        }
        Some((enter.clamp(0., 1.), normal))
    }
}

// Advance to the supporting plane of the ball facing the closest point
// on the projected spine. Neither endpoint can cross it before that time.
fn clip_ball(
    frame: DMat4,
    a: [DVec4; 2],
    b: [DVec4; 2],
    radius: f64,
    r: f64,
) -> Option<(f64, DVec4)> {
    let local = hue_math::quotient::inverse(frame);
    let project = |q: DVec4| DVec3::new(q.y, q.z, q.w) * (r / q.x);
    let a = a.map(|p| local * p);
    let b = b.map(|p| local * p);
    let mut t = 0.;
    let mut normal = DVec4::ZERO;
    for _ in 0..32 {
        let [p, q] = [0, 1].map(|i| project(a[i].lerp(b[i], t)));
        let axis = q - p;
        let closest = p + axis * (-p.dot(axis) / axis.length_squared().max(1e-24)).clamp(0., 1.);
        let n = closest.try_normalize().unwrap_or(DVec3::Y);
        normal = DVec4::new(radius / r, n.x, n.y, n.z);
        if closest.length() <= radius + 1e-9 {
            if t == 0. && (0..2).all(|i| dot(b[i] - a[i], normal) >= 0.) {
                return None;
            }
            break;
        }
        let mut next = f64::INFINITY;
        for i in 0..2 {
            let u = dot(a[i], normal);
            let v = dot(b[i], normal);
            if v <= 0. && v < u {
                next = next.min(u / (u - v));
            }
        }
        if next > 1. {
            return None;
        }
        if next <= t + 1e-13 {
            break;
        }
        t = next;
    }
    Some((t, frame * normal))
}
