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

//! Double precision hyperboloid geometry and compact quotients.
pub mod asset;
pub mod motion;
pub mod quotient;
pub mod tube;

use glam::{DMat4, DVec3, DVec4};
use quotient::dot;

pub fn is_frame(f: DMat4) -> bool {
    let metric = DMat4::from_diagonal(DVec4::new(-1., 1., 1., 1.));
    f.x_axis.x > 0. && (f.transpose() * metric * f).abs_diff_eq(metric, 1e-7)
}

pub fn exp(frame: DMat4, offset: DVec3, radius: f64) -> DVec4 {
    let d = offset.length();
    if d < 1e-12 {
        return frame.x_axis;
    }
    let v = offset / d;
    frame * DVec4::new((d / radius).cosh(), 0., 0., 0.)
        + frame * DVec4::new(0., v.x, v.y, v.z) * (d / radius).sinh()
}

pub fn log(frame: DMat4, point: DVec4, radius: f64) -> DVec3 {
    let v = motion::components(frame, point);
    v.normalize_or_zero() * (radius * v.length().asinh())
}

pub fn transport(frame: DMat4, point: DVec4) -> DMat4 {
    let origin = frame.x_axis;
    let move_axis = |v| v + (point + origin) * (dot(v, point) / (1. - dot(origin, point)));
    DMat4::from_cols(
        point,
        move_axis(frame.y_axis),
        move_axis(frame.z_axis),
        move_axis(frame.w_axis),
    )
}
