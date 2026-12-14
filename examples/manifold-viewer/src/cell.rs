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

//! Reconstruct the convex Dirichlet cell in the unit Klein ball.
use bevy::math::{DMat3, DMat4, DVec3, DVec4};
use hue_math::{
    asset::Asset,
    quotient::{Domain, distance},
    transport,
};

pub struct Cell {
    pub domain: Domain,
    pub name: String,
    pub volume: f64,
    pub faces: Vec<Face>,
    pub extent: f64,
}

pub struct Face {
    pub vertices: Vec<DVec3>,
    pub mate: usize,
    pub fold: DMat4,
}

fn spatial(v: DVec4) -> DVec3 {
    DVec3::new(v.y, v.z, v.w)
}

pub fn lift(v: DVec3) -> DVec4 {
    DVec4::new(1., v.x, v.y, v.z) / (1. - v.length_squared()).sqrt()
}

impl Cell {
    pub fn new(asset: &Asset) -> Result<Self, String> {
        let domain = Domain::from_asset(asset)?;
        // In the Klein chart each bisector has the equation n.xyz dot p = 1.
        let planes: Vec<_> = asset
            .faces
            .iter()
            .map(|f| spatial(f.normal) / f.normal.x)
            .collect();
        let mut polygons = vec![Vec::new(); planes.len()];
        let mut extent: f64 = 0.;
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
                    extent = extent.max(v.length());
                    for index in [i, j, k] {
                        if !polygons[index].iter().any(|p: &DVec3| p.distance(v) < 1e-6) {
                            polygons[index].push(v);
                        }
                    }
                }
            }
        }
        let mut faces = Vec::new();
        for (i, mut vertices) in polygons.into_iter().enumerate() {
            if vertices.len() < 3 {
                return Err(format!("{}: face {i} is not a bounded polygon", domain.id));
            }
            let center = vertices.iter().sum::<DVec3>() / vertices.len() as f64;
            let (x, y) = planes[i].normalize().any_orthonormal_pair();
            let angle = |p: DVec3| y.dot(p - center).atan2(x.dot(p - center));
            vertices.sort_by(|a, b| angle(*a).total_cmp(&angle(*b)));
            let fold = DMat4::from_cols_array_2d(&asset.faces[i].pairing);
            let mate = domain
                .pairings()
                .position(|p| (p * fold).abs_diff_eq(DMat4::IDENTITY, 1e-7))
                .ok_or("unpaired face")?;
            faces.push(Face {
                vertices,
                mate,
                fold,
            });
        }
        Ok(Self {
            name: asset.meta.extra["snappy_name"]
                .as_str()
                .unwrap_or(&domain.id)
                .to_owned(),
            volume: asset.meta.extra["volume"]
                .as_f64()
                .ok_or("missing volume")?,
            domain,
            faces,
            extent,
        })
    }

    pub fn first_face(&self) -> usize {
        self.faces
            .iter()
            .position(|f| f.fold.determinant() < 0.)
            .unwrap_or(0)
    }
}

impl Face {
    pub fn center(&self) -> DVec3 {
        self.vertices.iter().sum::<DVec3>() / self.vertices.len() as f64
    }

    /// Travel from one cell centre through the interior of the chosen face
    /// to the neighbouring image of the same centre. Keep the frame parallel.
    pub fn passage(&self, t: f64) -> DMat4 {
        let seam = lift(self.center());
        let adjacent = self.fold.inverse().x_axis;
        let (frame, to, u) = if t <= 0.5 {
            (DMat4::IDENTITY, seam, t * 2.)
        } else {
            (transport(DMat4::IDENTITY, seam), adjacent, t * 2. - 1.)
        };
        let p = hue_math::quotient::along(
            1.,
            frame.x_axis,
            to,
            u * distance(1., frame.x_axis, to),
            distance(1., frame.x_axis, to),
        );
        let pose = transport(frame, p);
        if t > 0.5 { self.fold * pose } else { pose }
    }

    pub fn mapped(&self, v: DVec3) -> DVec3 {
        let p = self.fold * lift(v);
        spatial(p) / p.x
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use hue_math::{
        asset::{bundled, catalog},
        is_frame,
    };
    #[test]
    fn every_face_returns_to_the_same_point() {
        for asset in catalog(bundled()).unwrap() {
            let cell = Cell::new(&asset).unwrap();
            assert_eq!(
                cell.domain.orientable,
                cell.faces.iter().all(|f| f.fold.determinant() > 0.)
            );
            for (i, f) in cell.faces.iter().enumerate() {
                let mate = &cell.faces[f.mate];
                assert_eq!(mate.mate, i);
                for &v in &f.vertices {
                    assert!(mate.vertices.iter().any(|p| p.distance(f.mapped(v)) < 1e-5));
                }
                for t in [0., 0.25, 0.49, 0.51, 0.75, 1.] {
                    let pose = f.passage(t);
                    assert!(
                        is_frame(pose) && cell.domain.contains(pose.x_axis),
                        "{} face {i}: {t}",
                        cell.name
                    );
                }
                assert!(f.passage(1.).x_axis.abs_diff_eq(DVec4::X, 1e-7));
                assert!((f.fold * f.passage(0.5)).abs_diff_eq(f.passage(0.500000001), 1e-6));
            }
        }
    }
}
