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

//! Foot-anchored kinematic movement with local +Y up.
use crate::{Capsule, Contact, Layers, Scene};
use glam::{DMat4, DVec3, DVec4};
use hue_math::{
    log,
    motion::{boost, components},
    quotient::{Domain, distance, inverse},
};

const SKIN: f64 = 0.001;

impl Contact {
    /// Convert the homogeneous fraction of a geodesic cast to metres.
    pub fn travel(self, length: f64, r: f64) -> f64 {
        let u = length / r;
        let t = self.fraction;
        r * (t * u.sinh() / (1. - t + t * u.cosh())).atanh()
    }
}

#[derive(Clone, Copy, Debug)]
pub struct Character {
    pub frame: DMat4,
    pub shape: Capsule,
    pub layers: Layers,
    /// Maximum uphill angle in radians.
    pub slope: f64,
    pub step_height: f64,
    pub snap: f64,
    support: Option<(usize, DVec4)>,
}

impl Character {
    pub fn new(frame: DMat4, shape: Capsule) -> Self {
        Self {
            frame,
            shape,
            layers: Layers::default(),
            slope: std::f64::consts::FRAC_PI_4,
            step_height: 0.3,
            snap: 0.35,
            support: None,
        }
    }
    pub fn ground(&self) -> Option<usize> {
        self.support.map(|s| s.0)
    }
    pub fn teleport(&mut self, frame: DMat4) {
        self.frame = frame;
        self.support = None;
    }
    /// Call after the physics step. Supply local displacement including jumps
    /// and gravity. Only grounded, non-rising movement may step or snap.
    pub fn walk(&mut self, scene: &Scene, domain: &Domain, delta: DVec3) -> Result<(), String> {
        if !self.shape.valid()
            || !hue_math::is_frame(self.frame)
            || !delta.is_finite()
            || !(0.0..std::f64::consts::FRAC_PI_2).contains(&self.slope)
            || ![self.step_height, self.snap]
                .iter()
                .all(|v| v.is_finite() && *v >= 0.)
        {
            return Err("invalid character motion".into());
        }
        let r = scene.radius();
        let cast = |frame: DMat4, v: DVec3, ignore: Option<usize>| {
            let end = frame * boost(v, r)?;
            let hit = scene.cast_where(domain, frame, end, self.shape, |id, f| {
                Some(id) != ignore && f.blocks(self.layers)
            })?;
            if let Some(hit) = hit {
                let length = v.length();
                let used = (hit.travel(length, r) - SKIN).clamp(0., length);
                let shift = v.normalize_or_zero() * used;
                Ok::<_, String>((frame * boost(shift, r)?, Some(hit), v - shift))
            } else {
                Ok((end, None, DVec3::ZERO))
            }
        };
        let ground = |frame: DMat4, depth: f64| -> Result<Option<(DMat4, Contact)>, String> {
            let (foot, hit, _) = cast(frame, -DVec3::Y * depth, None)?;
            Ok(hit
                .filter(|h| components(foot, h.normal).normalize_or_zero().y >= self.slope.cos())
                .map(|h| (foot, h)))
        };
        let mut frame = self.frame;
        if let Some((id, anchor)) = self.support
            && let Some(c) = scene.objects.get(id)
            && c.filter.blocks(self.layers)
            && scene.moving.ids.contains(&id)
        {
            // Pick the nearest lift of the old support point after platform motion.
            let p = c.frame * anchor;
            let (canonical, _) = domain.representative(frame.x_axis)?;
            let upper = distance(r, canonical, p) + c.extent;
            let mut best = None;
            for g in domain.nearby(frame.x_axis, upper + SKIN, r, scene.cell_budget)? {
                let offset = log(frame, g * p, r);
                if best.is_none_or(|v: DVec3| offset.length_squared() < v.length_squared()) {
                    best = Some(offset);
                }
            }
            if let Some(offset) = best
                && offset.length() > 1e-8
            {
                frame = cast(frame, offset, Some(id))?.0;
            }
        }
        let probe = SKIN * 4.;
        let grounded = ground(frame, probe)?.is_some();
        let can_step = grounded && delta.y <= 0.;
        let mut remaining = delta;
        for _ in 0..5 {
            if remaining.length() < 1e-8 {
                break;
            }
            let (stop, hit, rest) = cast(frame, remaining, None)?;
            frame = stop;
            let Some(hit) = hit else { break };
            let mut normal = components(frame, hit.normal).normalize_or_zero();
            if normal.y < self.slope.cos() && normal.y >= -1e-5 {
                let forward = rest.with_y(0.);
                if can_step
                    && normal.y.abs() < 0.1
                    && self.step_height > 0.
                    && forward.length() > SKIN
                {
                    let (raised, ceiling, _) = cast(frame, DVec3::Y * self.step_height, None)?;
                    if ceiling.is_none() {
                        let (across, blocked, _) = cast(raised, forward, None)?;
                        if blocked.is_none()
                            && let Some((landing, _)) = ground(across, self.step_height + probe)?
                            && log(frame, landing.x_axis, r).y > SKIN
                        {
                            frame = landing;
                            break;
                        }
                    }
                }
                normal = normal.with_y(0.).normalize_or_zero();
            }
            remaining = rest - normal * rest.dot(normal).min(0.);
        }
        let depth = if can_step {
            self.snap.max(probe)
        } else {
            probe
        };
        let mut support = None;
        if delta.y <= 0.
            && let Some((foot, hit)) = ground(frame, depth)?
        {
            frame = foot;
            support = Some((
                hit.object,
                inverse(hit.image * scene.objects[hit.object].frame) * foot.x_axis,
            ));
        }
        let (_, fold) = domain.representative(frame.x_axis)?;
        self.frame = fold * frame;
        self.support = support;
        Ok(())
    }
}
