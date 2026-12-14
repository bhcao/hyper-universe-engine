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

//! Finite-path reference integrator for baking and checking real-time lighting.
//! Radiance is invariant along a lossless geodesic. Only a delta emitter
//! needs inverse wavefront area. Diffuse sampling uses cosine-weighted PDFs.
use bevy::math::{DMat4, DVec3};
use hue_math::{
    exp, is_frame, log,
    motion::components,
    quotient::{Domain, distance, dot},
    transport,
};
use hue_physics::{Capsule, Scene};
use std::f64::consts::{PI, TAU};

#[derive(Clone, Copy)]
pub struct Lamp {
    pub frame: DMat4,
    /// Radiant intensity per steradian, in linear RGB.
    pub intensity: DVec3,
    pub range: f64,
    /// Inner and outer half-angles in radians about local -Z.
    pub cone: Option<(f64, f64)>,
}
#[derive(Clone, Copy)]
pub struct Finish {
    pub emission: DVec3,
    pub diffuse: DVec3,
    pub mirror: DVec3,
}
#[derive(Clone, Copy)]
pub struct Sampling {
    pub depth: u32,
    pub samples: u32,
    pub segment: f64,
    pub extinction: f64,
    pub seed: u64,
}
pub struct Transport<'a> {
    pub domain: &'a Domain,
    pub scene: &'a Scene,
    pub lights: &'a [Lamp],
    pub sampling: Sampling,
    /// Radiance along rays that reach the segment cutoff.
    pub background: DVec3,
}
pub fn spreading(r: f64, d: f64) -> f64 {
    (r * (d / r).sinh()).powi(2)
}
fn random(seed: &mut u64) -> f64 {
    *seed = seed
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    (*seed >> 11) as f64 / (1u64 << 53) as f64
}
fn cosine(n: DVec3, seed: &mut u64) -> DVec3 {
    let (x, y) = n.any_orthonormal_pair();
    let t = random(seed);
    let (s, c) = (TAU * random(seed)).sin_cos();
    n * (1. - t).sqrt() + (x * c + y * s) * t.sqrt()
}
impl Transport<'_> {
    fn validate(&self, frame: DMat4) -> Result<(), String> {
        let s = self.sampling;
        if !(is_frame(frame)
            && s.segment.is_finite()
            && s.segment > 0.
            && s.extinction.is_finite()
            && s.extinction >= 0.
            && s.samples > 0
            && self.background.is_finite()
            && self.background.min_element() >= 0.)
        {
            return Err("invalid transport settings".into());
        }
        Ok(())
    }
    /// Direct irradiance at an oriented receiver with exact static visibility.
    pub fn direct(&self, frame: DMat4, n: DVec3) -> Result<DVec3, String> {
        self.validate(frame)?;
        if !n.is_normalized() {
            return Err("invalid receiver normal".into());
        }
        let r = self.scene.radius();
        let mut total = DVec3::ZERO;
        for lamp in self.lights {
            if !is_frame(lamp.frame)
                || !lamp.intensity.is_finite()
                || lamp.intensity.min_element() < 0.
                || lamp
                    .cone
                    .is_some_and(|(i, o)| !(i >= 0. && o > i && o <= PI))
            {
                return Err("invalid lamp".into());
            }
            let (_, fold) = self.domain.representative(lamp.frame.x_axis)?;
            for g in self
                .domain
                .nearby(frame.x_axis, lamp.range, r, self.scene.cell_budget)?
            {
                let source = g * fold * lamp.frame;
                let delta = log(frame, source.x_axis, r);
                let d = delta.length();
                if d > lamp.range || d < 1e-7 {
                    continue;
                }
                let mut weight = n.dot(delta / d);
                if weight <= 0. {
                    continue;
                }
                if let Some((inner, outer)) = lamp.cone {
                    let cos = -log(source, frame.x_axis, r).normalize().z;
                    let t = ((cos - outer.cos()) / (inner.cos() - outer.cos())).clamp(0., 1.);
                    weight *= t * t * (3. - 2. * t);
                }
                if weight > 0.
                    && self
                        .scene
                        .cast(self.domain, frame, source, Capsule::RAY)?
                        .is_none()
                {
                    total += lamp.intensity
                        * (weight * (-self.sampling.extinction * d).exp() / spreading(r, d));
                }
            }
        }
        Ok(total)
    }
    /// Averages paths in one direction. The surface callback uses stable collider IDs.
    pub fn radiance(
        &self,
        frame: DMat4,
        ray: DVec3,
        finish: impl Fn(usize) -> Finish,
    ) -> Result<DVec3, String> {
        self.sample(frame, ray, false, finish)
    }
    /// Indirect irradiance for a static diffuse receiver. Direct lighting is
    /// evaluated separately, so delta sources are not counted twice.
    pub fn bake(
        &self,
        frame: DMat4,
        normal: DVec3,
        finish: impl Fn(usize) -> Finish,
    ) -> Result<DVec3, String> {
        self.sample(frame, normal, true, finish)
    }
    fn sample(
        &self,
        frame: DMat4,
        dir: DVec3,
        hemisphere: bool,
        finish: impl Fn(usize) -> Finish,
    ) -> Result<DVec3, String> {
        self.validate(frame)?;
        if !dir.is_normalized() {
            return Err("invalid ray".into());
        }
        let s = self.sampling;
        let r = self.scene.radius();
        let mut seed = s.seed;
        let mut sum = DVec3::ZERO;
        for _ in 0..s.samples {
            let mut ray = if hemisphere {
                cosine(dir, &mut seed)
            } else {
                dir
            };
            let mut origin = frame;
            let mut throughput = DVec3::ONE;
            for depth in 0..=s.depth {
                let end = transport(origin, exp(origin, ray * s.segment, r));
                let Some(hit) = self.scene.cast(self.domain, origin, end, Capsule::RAY)? else {
                    sum += throughput * self.background * (-s.extinction * s.segment).exp();
                    break;
                };
                let q = origin.x_axis.lerp(end.x_axis, hit.fraction);
                let point = q / (-dot(q, q)).sqrt();
                throughput *= (-s.extinction * distance(r, origin.x_axis, point)).exp();
                let surface = transport(origin, point);
                let mut n = components(surface, hit.normal).normalize();
                if ray.dot(n) > 0. {
                    n = -n;
                }
                let mat = finish(hit.object);
                if !mat.emission.is_finite()
                    || mat.emission.min_element() < 0.
                    || !mat.diffuse.is_finite()
                    || !mat.mirror.is_finite()
                    || mat.diffuse.min_element() < 0.
                    || mat.mirror.min_element() < 0.
                    || (mat.diffuse + mat.mirror).max_element() > 1.000001
                {
                    return Err("invalid surface energy".into());
                }
                let offset = transport(surface, exp(surface, n * 0.0001, r));
                let (_, fold) = self.domain.representative(offset.x_axis)?;
                origin = fold * offset;
                let direct = if mat.diffuse.max_element() > 0. {
                    self.direct(origin, n)?
                } else {
                    DVec3::ZERO
                };
                sum += throughput * (mat.emission + mat.diffuse * direct / PI);
                if depth == s.depth {
                    break;
                }
                let m = mat.mirror.max_element();
                let d = mat.diffuse.max_element();
                if m + d == 0. {
                    break;
                }
                let prob = m / (m + d);
                if random(&mut seed) < prob {
                    ray = ray.reflect(n).normalize();
                    throughput *= mat.mirror / prob;
                } else {
                    ray = cosine(n, &mut seed);
                    throughput *= mat.diffuse / (1. - prob);
                }
                if depth >= 2 {
                    let survival = throughput.max_element().clamp(0.05, 0.95);
                    if random(&mut seed) > survival {
                        break;
                    }
                    throughput /= survival;
                }
            }
        }
        Ok(sum * (if hemisphere { PI } else { 1. }) / s.samples as f64)
    }
}
