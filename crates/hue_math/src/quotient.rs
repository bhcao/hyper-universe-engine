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

use glam::{DMat3, DMat4, DVec3, DVec4};
use std::path::Path;

const EPSILON: f64 = 1e-9;
const ORIGIN: DVec4 = DVec4::X;
pub(crate) const METRIC: DMat4 = DMat4::from_diagonal(DVec4::new(-1.0, 1.0, 1.0, 1.0));

/// Inverse of an O(1,3) isometry, including orientation-reversing lifts.
pub fn inverse(g: DMat4) -> DMat4 {
    let sign = DVec4::new(-1., 1., 1., 1.);
    let t = g.transpose();
    DMat4::from_cols(
        -t.x_axis * sign,
        t.y_axis * sign,
        t.z_axis * sign,
        t.w_axis * sign,
    )
}

pub fn dot(a: DVec4, b: DVec4) -> f64 {
    a.dot(METRIC * b)
}

use crate::asset::Asset;
#[derive(Clone, Debug)]
pub struct Domain {
    pub id: String,
    pub orientable: bool,
    faces: Vec<(DVec4, DMat4)>,
}

pub struct SeamSpace {
    domain: Domain,
    radius: f64,
    chart: DMat4,
    pub face: usize,
    pub inverse_face: usize,
}

#[derive(Clone, Copy, Debug)]
pub struct FoldedPose {
    radius: f64,
    pub point: DVec4,
    pub forward: DVec4,
    pub up: DVec4,
    pub transform: DMat4,
    pub face: Option<usize>,
}

impl Domain {
    /// Finite vertices of each Dirichlet face in the unit Klein ball (unordered).
    pub fn polygons(&self) -> Vec<Vec<DVec3>> {
        // In the Klein chart each bisector has the equation n.xyz dot p = 1.
        let planes: Vec<_> = self
            .faces
            .iter()
            .map(|f| DVec3::new(f.0.y, f.0.z, f.0.w) / f.0.x)
            .collect();
        let mut polygons = vec![Vec::new(); planes.len()];

        for (i, &a) in planes.iter().enumerate() {
            for j in i + 1..planes.len() {
                for k in j + 1..planes.len() {
                    let matrix = DMat3::from_cols(a, planes[j], planes[k]).transpose();
                    if matrix.determinant().abs() < 1e-10 {
                        continue;
                    }
                    let v = matrix.inverse() * DVec3::ONE;
                    if v.length_squared() >= 1. || planes.iter().any(|n| n.dot(v) > 1. + 1e-7) {
                        continue;
                    }

                    for index in [i, j, k] {
                        if !polygons[index].iter().any(|p: &DVec3| p.distance(v) < 1e-6) {
                            polygons[index].push(v);
                        }
                    }
                }
            }
        }
        polygons
    }

    pub fn face_count(&self) -> usize {
        self.faces.len()
    }
    pub fn pairings(&self) -> impl ExactSizeIterator<Item = DMat4> + '_ {
        self.faces.iter().map(|(_, g)| *g)
    }
    pub fn generator(&self) -> DMat4 {
        self.faces[0].1
    }

    pub fn representative(&self, mut point: DVec4) -> Result<(DVec4, DMat4), String> {
        validate(point)?;
        let mut transform = DMat4::IDENTITY;
        for _ in 0..64 {
            let Some(&(_, pairing)) = self.faces.iter().find(|(n, _)| dot(*n, point) > EPSILON)
            else {
                return Ok((point, transform));
            };
            point = pairing * point;
            transform = pairing * transform;
        }
        Err("fold did not converge".into())
    }

    /// Load a generated domain by SnapPy name without parsing the whole catalog.
    pub fn census(name: &str) -> Result<Self, String> {
        use crate::asset::{bundled, census_asset, census_id};
        Self::from_asset(&census_asset(&bundled(), &census_id(name)?)?)
    }

    pub fn load(path: &Path) -> Result<Self, String> {
        Self::from_asset(&Asset::load(path)?).map_err(|e| format!("{}: {e}", path.display()))
    }
    pub fn contains(&self, point: DVec4) -> bool {
        validate(point).is_ok() && self.faces.iter().all(|&(n, _)| dot(point, n) <= EPSILON)
    }
    pub fn from_asset(asset: &Asset) -> Result<Self, String> {
        let context = |msg: &str| format!("{}: {msg}", asset.meta.id);
        if asset.magic != "HUE_MFLD" || asset.version != 1 || asset.faces.len() < 4 {
            return Err(context("unexpected manifold header or face count"));
        }
        if asset.generators.iter().any(|g| {
            let matrix = DMat4::from_cols_array_2d(g);
            !crate::is_frame(matrix) || (asset.meta.orientable && matrix.determinant() < 0.)
        }) {
            return Err(context("invalid generator"));
        }
        let faces: Vec<_> = asset
            .faces
            .iter()
            .map(|face| {
                let n = face.normal;
                let normal = DVec4::new(n.x, n.y, n.z, n.w);
                (
                    normal / dot(normal, normal).sqrt(),
                    DMat4::from_cols_array_2d(&face.pairing),
                )
            })
            .collect();
        let close = |a: DMat4, b: DMat4| a.abs_diff_eq(b, 1e-7);
        if faces.iter().any(|(n, g)| {
            !n.is_finite()
                || n.x <= 0.0
                || !crate::is_frame(*g)
                || (asset.meta.orientable && g.determinant() <= 0.0)
        }) {
            return Err(context("invalid face normal or pairing isometry"));
        }

        for &(normal, pairing) in &faces {
            if !faces.iter().any(|&(other, inverse)| {
                close(inverse * pairing, DMat4::IDENTITY)
                    && (pairing * normal).abs_diff_eq(-other, 1e-7)
            }) {
                return Err(context("missing inverse face"));
            }
        }
        Ok(Self {
            id: asset.meta.id.clone(),
            orientable: asset.meta.orientable,
            faces,
        })
    }
    pub fn seam(
        self,
        radius: f64,
        min: DVec3,
        max: DVec3,
        clearance: f64,
    ) -> Result<SeamSpace, String> {
        if !(radius.is_finite()
            && radius > 0.
            && min.cmple(max).all()
            && min.x <= 0.
            && max.x >= 0.
            && min.abs().max(max.abs()).length() < radius
            && clearance >= 0.)
        {
            return Err("invalid seam bounds".into());
        }
        let faces = &self.faces;
        let close = |a: DMat4, b: DMat4| a.abs_diff_eq(b, 1e-7);
        for (face, &(outward, pairing)) in faces.iter().enumerate() {
            let Some(inverse_face) = faces.iter().position(|&(normal, inverse)| {
                close(inverse * pairing, DMat4::IDENTITY)
                    && (pairing * outward).abs_diff_eq(-normal, 1e-7)
            }) else {
                continue;
            };
            let center = ORIGIN - dot(ORIGIN, outward) * outward;
            let center = center / (-dot(center, center)).sqrt();
            let projected = |axis| axis + dot(axis, center) * center - dot(axis, outward) * outward;
            let y = [DVec4::Y, DVec4::Z, DVec4::W]
                .into_iter()
                .map(projected)
                .max_by(|a, b| dot(*a, *a).total_cmp(&dot(*b, *b)))
                .unwrap();
            let y = y / dot(y, y).sqrt();
            let z = [DVec4::Y, DVec4::Z, DVec4::W]
                .into_iter()
                .map(|axis| {
                    let v = projected(axis);
                    v - dot(v, y) * y
                })
                .max_by(|a, b| dot(*a, *a).total_cmp(&dot(*b, *b)))
                .unwrap();
            let z = z / dot(z, z).sqrt();
            let mut chart = DMat4::from_cols(center, outward, y, z);
            if chart.determinant() < 0.0 {
                chart.w_axis = -z;
            }
            // Face predicates are linear in this projective chart. Checking the
            // corners certifies the entire box on either side of the shared face.
            let clear = [
                (min.x, 0.0, DMat4::IDENTITY, face),
                (0.0, max.x, pairing, inverse_face),
            ]
            .into_iter()
            .all(|(lo, hi, transform, shared)| {
                [lo, hi].into_iter().all(|x| {
                    [min.y, max.y].into_iter().all(|y| {
                        [min.z, max.z].into_iter().all(|z| {
                            let p = transform
                                * chart
                                * DVec4::new(1.0, x / radius, y / radius, z / radius);
                            faces
                                .iter()
                                .enumerate()
                                .all(|(i, &(normal, _))| i == shared || dot(normal, p) < -clearance)
                        })
                    })
                })
            });
            if clear {
                return Ok(SeamSpace {
                    domain: self,
                    radius,
                    chart,
                    face,
                    inverse_face,
                });
            }
        }
        Err("no seam meets clearance".into())
    }
}

impl SeamSpace {
    pub fn frame(&self, local: DVec3) -> DMat4 {
        crate::transport(self.chart, self.lift(local))
    }

    pub fn lift(&self, local: DVec3) -> DVec4 {
        let v = local / self.radius;
        self.chart * DVec4::new(1.0, v.x, v.y, v.z) / (1.0 - v.length_squared()).sqrt()
    }

    pub fn local(&self, point: DVec4) -> DVec3 {
        let p = METRIC * self.chart.transpose() * METRIC * point;
        DVec3::new(p.y, p.z, p.w) * (self.radius / p.x)
    }

    fn direction(&self, point: DVec4, axis: DVec3) -> DVec4 {
        let v = self.chart * DVec4::new(0.0, axis.x, axis.y, axis.z);
        let tangent = v + dot(v, point) * point;
        tangent / dot(tangent, tangent).sqrt()
    }

    pub fn reference(&self, local: DVec3, forward: DVec3) -> FoldedPose {
        let point = self.lift(local);
        let forward = self.direction(point, forward);
        let up = self.direction(point, DVec3::Y);
        let up = up - dot(up, forward) * forward;
        FoldedPose {
            radius: self.radius,
            point,
            forward,
            up: up / dot(up, up).sqrt(),
            transform: DMat4::IDENTITY,
            face: None,
        }
    }

    pub fn fold(&self, local: DVec3, forward: DVec3) -> Result<FoldedPose, String> {
        let mut pose = self.reference(local, forward);
        validate(pose.point)?;
        if !pose.forward.is_finite() || !pose.up.is_finite() {
            return Err("degenerate orientation".into());
        }
        let trace = self.domain.trace(self.chart.x_axis, pose.point)?;
        pose.point = trace.end;
        pose.forward = trace.transform * pose.forward;
        pose.up = trace.transform * pose.up;
        pose.transform = trace.transform;
        pose.face = trace.faces.last().copied();
        Ok(pose)
    }
}

impl FoldedPose {
    pub fn cover_point(self) -> DVec4 {
        crate::quotient::inverse(self.transform) * self.point
    }

    pub fn error_against(self, reference: Self) -> (f64, f64) {
        let inverse = crate::quotient::inverse(self.transform);
        let angular_error = |actual, expected| {
            let delta = inverse * actual - expected;
            2.0 * (dot(delta, delta).max(0.0).sqrt() / 2.0)
                .min(1.0)
                .asin()
                .to_degrees()
        };
        (
            distance(self.radius, self.cover_point(), reference.point),
            angular_error(self.forward, reference.forward)
                .max(angular_error(self.up, reference.up)),
        )
    }
}

pub fn distance(radius: f64, a: DVec4, b: DVec4) -> f64 {
    // Chord form stays well-conditioned for centimetre-scale differences.
    let delta = b - a;
    2.0 * radius * (dot(delta, delta).max(0.0).sqrt() / 2.0).asinh()
}

pub fn along(radius: f64, a: DVec4, b: DVec4, s: f64, length: f64) -> DVec4 {
    if length.abs() < 1e-14 {
        return a;
    }
    let scale = (length / radius).sinh();
    a * (((length - s) / radius).sinh() / scale) + b * ((s / radius).sinh() / scale)
}

fn validate(point: DVec4) -> Result<(), String> {
    if point.is_finite() && point.x >= 1. - EPSILON && (dot(point, point) + 1.).abs() < 1e-6 {
        Ok(())
    } else {
        Err("not a unit future hyperboloid point".into())
    }
}

#[derive(Debug)]
pub struct Trace {
    pub end: DVec4,
    pub transform: DMat4,
    pub faces: Vec<usize>,
}

impl Domain {
    /// Walk a geodesic in order. In projective coordinates a plane crossing
    /// is a linear interpolation. All remaining points get the same deck action.
    pub fn trace(&self, start: DVec4, end: DVec4) -> Result<Trace, String> {
        validate(end)?;
        let (mut a, mut transform) = self.representative(start)?;
        let mut b = transform * end;
        let mut faces = Vec::new();
        for _ in 0..128 {
            let hit = self
                .faces
                .iter()
                .enumerate()
                .filter_map(|(i, &(n, g))| {
                    let u = dot(a, n).min(0.);
                    let v = dot(b, n);
                    (v > EPSILON).then(|| (u / (u - v), i, g))
                })
                .min_by(|a, b| a.0.total_cmp(&b.0));
            let Some((t, i, g)) = hit else {
                return Ok(Trace {
                    end: b,
                    transform,
                    faces,
                });
            };
            a = g * a.lerp(b, t);
            b = g * b;
            transform = g * transform;
            faces.push(i);
        }
        Err("trace crossing limit exceeded".into())
    }
    /// Conservative flood of cells intersecting a metric ball. Each cell is
    /// tested against its own bounding half spaces. No word length heuristic.
    /// Output transforms take canonical objects into the caller's cover.
    pub fn nearby(
        &self,
        eye: DVec4,
        metres: f64,
        radius: f64,
        budget: usize,
    ) -> Result<Vec<DMat4>, String> {
        self.flood(eye, metres, radius, budget, |_, _, _| {})
    }
    /// Record adjacency while traversing, including alternate paths to visited cells.
    pub fn flood(
        &self,
        eye: DVec4,
        metres: f64,
        radius: f64,
        budget: usize,
        mut edge: impl FnMut(usize, usize, usize),
    ) -> Result<Vec<DMat4>, String> {
        if !(metres >= 0. && metres.is_finite() && radius > 0. && radius.is_finite() && budget > 0)
        {
            return Err("invalid neighbourhood".into());
        }
        let (_, fold) = self.representative(eye)?;
        let limit = (metres / radius).sinh() + EPSILON;
        let mut cells = vec![crate::quotient::inverse(fold)];
        // A deck transform is determined by the image of the origin for a
        // free action. Keep the matrix tolerance check across bucket edges.
        let bucket = |g: DMat4| g.x_axis.y * 128.;
        let mut bins = std::collections::HashMap::<i64, Vec<usize>>::new();
        bins.insert(bucket(cells[0]).floor() as i64, vec![0]);
        let mut i = 0;
        while i < cells.len() {
            let cell = cells[i];
            i += 1;
            let local = inverse(cell) * eye;
            for (index, &(n, g)) in self.faces.iter().enumerate() {
                if dot(local, n) < -limit {
                    continue;
                }
                let next = g * local;
                if self.faces.iter().any(|&(m, _)| dot(next, m) > limit) {
                    continue;
                }
                let lift = cell * inverse(g);
                let key = bucket(lift);
                let lo = (key - 1.28e-5).floor() as i64;
                let hi = (key + 1.28e-5).floor() as i64;
                if let Some(id) = (lo..=hi).find_map(|k| {
                    bins.get(&k)?
                        .iter()
                        .copied()
                        .find(|&id| cells[id].abs_diff_eq(lift, 1e-7))
                }) {
                    edge(i - 1, index, id);
                    continue;
                }
                edge(i - 1, index, cells.len());
                if cells.len() >= budget {
                    return Err("neighbourhood budget exhausted".into());
                }
                bins.entry(key.floor() as i64)
                    .or_default()
                    .push(cells.len());
                cells.push(lift);
            }
        }
        Ok(cells)
    }
}
