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

//! One observer per projected scene. Local forward is negative Z.
use crate::projection::HyperView;
use bevy::{
    math::{DMat4, DVec3},
    prelude::*,
};
use hue_math::{exp, is_frame, transport};

#[derive(Component, Clone, Copy, Debug)]
pub struct Observer {
    pub anchor: DMat4,
    /// Metres along local axes. A positive Z offset is a chase boom.
    pub offset: DVec3,
    pub rotation: Quat,
    pub track_anchor: bool,
    pub fov_y: f32,
    pub near: f32,
    pub far: f32,
}

impl Default for Observer {
    fn default() -> Self {
        Self {
            anchor: DMat4::IDENTITY,
            offset: DVec3::ZERO,
            rotation: Quat::IDENTITY,
            track_anchor: false,
            fov_y: 60_f32.to_radians(),
            near: 0.02,
            far: 1000.,
        }
    }
}

impl Observer {
    pub fn zoom(&mut self, factor: f32) {
        if factor.is_finite() && factor > 0. {
            self.fov_y = (2. * ((self.fov_y * 0.5).tan() / factor).atan()).clamp(0.01, 3.12)
        }
    }
    pub fn dolly(&mut self, metres: f64) {
        self.offset += (self.rotation * Vec3::NEG_Z).as_dvec3() * metres;
    }
    pub fn resolve(&self, r: f64) -> Result<(DMat4, Transform), String> {
        if !(self.near > 0.
            && self.far > self.near
            && self.far.is_finite()
            && self.fov_y > 0.
            && self.fov_y < std::f32::consts::PI
            && self.rotation.is_normalized()
            && r > 0.
            && r.is_finite()
            && self.offset.is_finite()
            && is_frame(self.anchor))
        {
            return Err("invalid observer".into());
        }
        let point = exp(self.anchor, self.offset, r);
        let frame = transport(self.anchor, point);
        if !is_frame(frame) {
            return Err("camera offset exceeds precision".into());
        }
        let rotation = if self.track_anchor && self.offset.length_squared() > 1e-12 {
            Transform::IDENTITY
                .looking_to(-self.offset.normalize().as_vec3(), self.rotation * Vec3::Y)
        } else {
            Transform::from_rotation(self.rotation)
        };
        Ok((frame, rotation))
    }
}

pub(crate) fn sync(
    mut view: ResMut<HyperView>,
    mut cameras: Query<(&Observer, &mut Transform, &mut Projection), With<Camera3d>>,
) {
    let Ok((observer, mut tr, mut projection)) = cameras.single_mut() else {
        return;
    };
    let Ok((eye, transform)) = observer.resolve(view.radius) else {
        warn!("Invalid observer");
        return;
    };
    view.eye = eye;
    tr.set_if_neq(transform);
    if let Projection::Perspective(ref mut p) = *projection {
        p.near = observer.near;
        p.far = observer.far;
        p.fov = observer.fov_y;
    }
}
