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

//! Conservative Klein-chart sweeps against Parry's BVH.
use glam::{DMat4, DVec3, DVec4};
use parry3d_f64::{
    bounding_volume::{Aabb, BoundingVolume},
    na::{Point3, Vector3},
    partitioning::Bvh,
    query::{Ray, RayCast},
};

fn point(v: DVec3) -> Point3<f64> {
    v.to_array().into()
}
pub(crate) type Bounds = Aabb;
pub(crate) fn bounds(points: &[DVec3]) -> Bounds {
    Aabb::from_points(points.iter().copied().map(point))
}
// Klein projection contracts metric distances.
pub(crate) fn ball(p: DVec4, r: f64, radius: f64) -> Bounds {
    let center = DVec3::new(p.y, p.z, p.w) * (r / p.x);
    Aabb::from_half_extents(point(center), Vector3::repeat(radius + 1e-7))
}
pub(crate) struct Tree {
    frame: DMat4,
    tree: Bvh,
    ids: Vec<usize>,
}
impl Tree {
    pub fn new(frame: DMat4, first: usize, bounds: Vec<Bounds>) -> Self {
        Self {
            frame,
            tree: Bvh::from_leaves(Default::default(), &bounds),
            ids: (first..first + bounds.len()).collect(),
        }
    }
    pub fn indexed(frame: DMat4, items: Vec<(usize, Bounds)>) -> Self {
        // Dense leaf indices avoid allocating up to the largest scene ID.
        let (ids, boxes): (Vec<_>, Vec<_>) = items.into_iter().unzip();
        Self {
            frame,
            tree: Bvh::from_leaves(Default::default(), &boxes),
            ids,
        }
    }
    pub fn query(
        &self,
        image: DMat4,
        ends: [DVec4; 4],
        radius: f64,
        padding: f64,
        out: &mut Vec<usize>,
    ) {
        let local = hue_math::quotient::inverse(image * self.frame);
        let points = ends.map(|p| {
            let q = local * p;
            DVec3::new(q.y, q.z, q.w) * (radius / q.x)
        });
        // Positive homogeneous weights keep the entire sweep inside this hull.
        let swept = bounds(&points).loosened(padding + 1e-7);
        let margin = DVec3::splat(padding + 1e-7);
        // Clip the chord against the node expanded by the maximum
        // endpoint spine offsets. This also prunes long diagonal rays.
        let extra = (points[1] - points[0])
            .abs()
            .max((points[3] - points[2]).abs())
            + margin;
        let extra = Vector3::from(extra.to_array());
        let ray = Ray::new(point(points[0]), point(points[2]) - point(points[0]));
        out.extend(
            self.tree
                .leaves(|node| {
                    let a = node.aabb();
                    a.intersects(&swept)
                        && Aabb::new(a.mins - extra, a.maxs + extra).intersects_local_ray(&ray, 1.)
                })
                .map(|i| self.ids[i as usize]),
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn stationary_queries_preserve_sparse_scene_ids() {
        let center = ball(DVec4::X, 128., 0.5);
        let far = bounds(&[DVec3::splat(5.), DVec3::splat(6.)]);
        for items in [
            vec![(42, center)],
            vec![(3, far), (42, center)],
            vec![(42, center), (3, far), (900, far)],
        ] {
            let tree = Tree::indexed(DMat4::IDENTITY, items);
            let mut hits = Vec::new();
            tree.query(DMat4::IDENTITY, [DVec4::X; 4], 128., 0., &mut hits);
            assert_eq!(hits, [42]);
        }
    }
}
