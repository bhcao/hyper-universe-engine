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

//! All returned vectors use the sampling frame's orthonormal axes.
use crate::Scene;
use glam::{DMat4, DVec3, DVec4};
use hue_math::quotient::Domain;

#[derive(Clone, Copy, Debug, Default)]
pub struct Sample {
    pub acceleration: DVec3,
    /// Potential per unit mass, if the field is conservative.
    pub potential: Option<f64>,
}

pub trait GravityField: Send + Sync {
    fn sample(
        &self,
        domain: &Domain,
        radius: f64,
        frame: DMat4,
        budget: usize,
    ) -> Result<Sample, String>;
    /// One field contribution per body, in input order.
    fn batch(
        &self,
        domain: &Domain,
        r: f64,
        frames: &[DMat4],
        budget: usize,
    ) -> Result<Vec<Sample>, String> {
        frames
            .iter()
            .map(|&frame| self.sample(domain, r, frame, budget))
            .collect()
    }
}

/// Supply a spatial frame at the sample point in the same lift.
/// Its up axis must agree across paired faces, independently of body rotation.
pub struct Directional<F> {
    pub frame_at: F,
    pub strength: f64,
}
impl<F: Fn(DVec4) -> DMat4 + Send + Sync> GravityField for Directional<F> {
    fn sample(&self, _: &Domain, _: f64, frame: DMat4, _: usize) -> Result<Sample, String> {
        let local = (self.frame_at)(frame.x_axis);
        if !hue_math::is_frame(local)
            || !local.x_axis.abs_diff_eq(frame.x_axis, 1e-6)
            || !self.strength.is_finite()
        {
            return Err("invalid gravity frame or strength".into());
        }
        Ok(Sample {
            acceleration: spatial(hue_math::quotient::inverse(frame) * local.z_axis)
                * -self.strength,
            potential: None,
        })
    }
}

fn spatial(q: DVec4) -> DVec3 {
    DVec3::new(q.y, q.z, q.w)
}

#[derive(Clone, Copy, Debug)]
pub enum Images {
    /// Continuous potential, discontinuous derivative at equal distances.
    Nearest,
    /// Sum images within the cutoff in metres.
    Local(f64),
}
pub struct Central {
    pub center: DVec4,
    pub gm: f64,
    pub softening: f64,
    pub images: Images,
}

impl GravityField for Central {
    fn sample(
        &self,
        domain: &Domain,
        r: f64,
        frame: DMat4,
        budget: usize,
    ) -> Result<Sample, String> {
        let (center, _) = domain.representative(self.center)?;
        let (eye, _) = domain.representative(frame.x_axis)?;
        let limit = match self.images {
            Images::Nearest => hue_math::quotient::distance(r, eye, center) + 1e-7,
            Images::Local(v) if v.is_finite() && v > 0. => v,
            _ => return Err("invalid gravity cutoff".into()),
        };
        let cells = domain.nearby(frame.x_axis, limit, r, budget)?;
        self.evaluate(frame, r, limit, cells.into_iter().map(|g| g * center))
    }
    fn batch(
        &self,
        d: &Domain,
        r: f64,
        frames: &[DMat4],
        budget: usize,
    ) -> Result<Vec<Sample>, String> {
        let scalar = || {
            frames
                .iter()
                .map(|&f| self.sample(d, r, f, budget))
                .collect()
        };
        if frames.len() < 4 {
            return scalar();
        }
        let center = d.representative(self.center)?.0;
        let mut queries = Vec::with_capacity(frames.len());
        let mut reach = 0f64;
        for &frame in frames {
            let (point, fold) = d.representative(frame.x_axis)?;
            let limit = match self.images {
                Images::Nearest => hue_math::quotient::distance(r, point, center) + 1e-7,
                Images::Local(v) if v.is_finite() && v > 0. => v,
                _ => return Err("invalid gravity cutoff".into()),
            };
            reach = reach.max(limit + hue_math::quotient::distance(r, DVec4::X, point));
            queries.push((fold * frame, limit));
        }
        // One shared lift search per field and substep. Fall back to individual
        // balls when their union would exceed the scene's cell budget.
        let Ok(cells) = d.nearby(DVec4::X, reach + 1e-7, r, budget) else {
            return scalar();
        };
        let mut index: Vec<_> = cells.into_iter().map(|g| g * center).collect();
        let key = |p: &DVec4| p.y / p.x;
        index.sort_by(|a, b| key(a).total_cmp(&key(b)));
        queries
            .into_iter()
            .map(|(frame, limit)| {
                // Klein coordinates contract metric distance. Narrow the sorted
                // interval before four-lane Lorentz distance rejection.
                let x = key(&frame.x_axis);
                let width = limit / r + 1e-8;
                let a = index.partition_point(|p| key(p) < x - width);
                let b = index.partition_point(|p| key(p) <= x + width);
                let eye = frame.x_axis;
                let threshold = (limit / r).cosh() + 1e-9;
                let candidates = index[a..b].chunks(4).flat_map(|chunk| {
                    use wide::f64x4;
                    let axis = |i: usize| {
                        f64x4::new(std::array::from_fn(|j| chunk.get(j).map_or(0., |p| p[i])))
                    };
                    let distances =
                        (axis(0) * eye.x - axis(1) * eye.y - axis(2) * eye.z - axis(3) * eye.w)
                            .to_array();
                    chunk
                        .iter()
                        .copied()
                        .zip(distances)
                        .filter_map(move |(p, d)| (d <= threshold).then_some(p))
                });
                self.evaluate(frame, r, limit, candidates)
            })
            .collect()
    }
}
impl Central {
    fn evaluate(
        &self,
        frame: DMat4,
        r: f64,
        limit: f64,
        points: impl Iterator<Item = DVec4>,
    ) -> Result<Sample, String> {
        let eps = 0.5 * (self.softening / r).powi(2);
        if !(self.softening > 0.
            && eps.is_finite()
            && eps > 0.
            && self.gm.is_finite()
            && self.gm >= 0.)
        {
            return Err("invalid central gravity".into());
        }
        let inv = hue_math::quotient::inverse(frame);
        let mut best = f64::INFINITY;
        let mut acceleration = DVec3::ZERO;
        let mut potential = 0.;
        let end = 2. * (0.5 * limit / r).sinh().powi(2);
        for point in points {
            let q = inv * point;
            // Avoid subtracting nearly equal numbers near the softened core.
            let x = spatial(q).length_squared() / (1. + q.x);
            let (weight, slope) = match self.images {
                Images::Nearest => {
                    if x >= best {
                        continue;
                    }
                    best = x;
                    acceleration = DVec3::ZERO;
                    potential = 0.;
                    (1., 0.)
                }
                Images::Local(_) => {
                    if x >= end {
                        continue;
                    }
                    // Quintic window in cosh(distance/R)-1. Differentiate the window too.
                    let t = x / end;
                    (
                        (1. - t).powi(3) * (1. + 3. * t + 6. * t * t),
                        -30. * t * t * (1. - t).powi(2) / end,
                    )
                }
            };
            let u = x + eps;
            let s = (u * (u + 2.)).sqrt();
            let phi = -self.gm / r / (s * (1. + u + s));
            potential += weight * phi;
            acceleration += spatial(q) * ((weight * self.gm / r / s.powi(3) + slope * phi) / r);
        }
        Ok(Sample {
            acceleration,
            potential: Some(potential),
        })
    }
}

impl Scene {
    pub fn gravity_batch(&self, domain: &Domain, frames: &[DMat4]) -> Result<Vec<DVec3>, String> {
        let mut result = vec![DVec3::ZERO; frames.len()];
        for field in &self.gravity {
            let samples = field.batch(domain, self.radius, frames, self.cell_budget)?;
            if samples.len() != frames.len() {
                return Err("gravity sample count mismatch".into());
            }
            for (a, s) in result.iter_mut().zip(samples) {
                *a += s.acceleration;
                if !a.is_finite() || s.potential.is_some_and(|v| !v.is_finite()) {
                    return Err("invalid gravity sample".into());
                }
            }
        }
        Ok(result)
    }

    pub fn gravity_at(&self, domain: &Domain, frame: DMat4) -> Result<Sample, String> {
        let mut sum = Sample {
            acceleration: DVec3::ZERO,
            potential: Some(0.),
        };
        for field in &self.gravity {
            let s = field.sample(domain, self.radius, frame, self.cell_budget)?;
            sum.acceleration += s.acceleration;
            sum.potential = sum.potential.zip(s.potential).map(|(a, b)| a + b);
        }
        if !sum.acceleration.is_finite() || sum.potential.is_some_and(|v| !v.is_finite()) {
            return Err("invalid gravity sample".into());
        }
        Ok(sum)
    }
}
