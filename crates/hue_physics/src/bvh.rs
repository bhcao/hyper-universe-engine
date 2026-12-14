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

//! Stackless median-split BVH in a Klein chart. Leaves keep caller IDs.
use glam::{DMat4, DVec3, DVec4};

#[derive(Clone, Copy)]
pub(crate) struct Bounds {
    lo: DVec3,
    hi: DVec3,
}

impl Bounds {
    pub fn of(points: &[DVec3]) -> Self {
        Self {
            lo: points
                .iter()
                .copied()
                .fold(DVec3::splat(f64::INFINITY), DVec3::min),
            hi: points
                .iter()
                .copied()
                .fold(DVec3::splat(f64::NEG_INFINITY), DVec3::max),
        }
    }
    // Klein projection contracts distances. A metric ball fits in this
    // axis-aligned box, including close to a fundamental cell boundary.
    pub fn ball(p: DVec4, r: f64, radius: f64) -> Self {
        let center = DVec3::new(p.y, p.z, p.w) * (r / p.x);
        let pad = DVec3::splat(radius + 1e-7);
        Self {
            lo: center - pad,
            hi: center + pad,
        }
    }

    fn overlaps(self, b: Self) -> bool {
        self.lo.cmple(b.hi).all() && self.hi.cmpge(b.lo).all()
    }
}
struct Node {
    bounds: Bounds,
    skip: usize,
    leaves: std::ops::Range<usize>,
}
pub(crate) struct Tree {
    frame: DMat4,
    nodes: Vec<Node>,
    ids: Vec<usize>,
}
impl Tree {
    pub fn new(frame: DMat4, first: usize, bounds: Vec<Bounds>) -> Self {
        let items: Vec<_> = bounds
            .into_iter()
            .enumerate()
            .map(|(i, b)| (first + i, b))
            .collect();
        Self::indexed(frame, items)
    }
    pub fn indexed(frame: DMat4, mut items: Vec<(usize, Bounds)>) -> Self {
        let mut tree = Self {
            frame,
            nodes: vec![],
            ids: vec![],
        };
        if !items.is_empty() {
            tree.build(&mut items);
        }
        tree
    }
    fn build(&mut self, items: &mut [(usize, Bounds)]) {
        let bounds = items.iter().fold(items[0].1, |a, (_, b)| Bounds {
            lo: a.lo.min(b.lo),
            hi: a.hi.max(b.hi),
        });
        let root = self.nodes.len();
        self.nodes.push(Node {
            bounds,
            skip: 0,
            leaves: 0..0,
        });
        if items.len() <= 6 {
            let start = self.ids.len();
            self.ids.extend(items.iter().map(|item| item.0));
            self.nodes[root].leaves = start..self.ids.len();
        } else {
            let axis = (bounds.hi - bounds.lo).max_position();
            let mid = items.len() / 2;
            let key = |b: Bounds| b.lo[axis] + b.hi[axis];
            items.select_nth_unstable_by(mid, |a, b| key(a.1).total_cmp(&key(b.1)));
            let (left, right) = items.split_at_mut(mid);
            self.build(left);
            self.build(right);
        }
        self.nodes[root].skip = self.nodes.len();
    }
    pub fn query(
        &self,
        image: DMat4,
        ends: [DVec4; 4],
        radius: f64,
        padding: f64,
        out: &mut Vec<usize>,
    ) {
        let local = (image * self.frame).inverse();
        let points = ends.map(|p| {
            let q = local * p;
            DVec3::new(q.y, q.z, q.w) * (radius / q.x)
        });
        // Positive homogeneous weights keep the entire sweep inside this hull.
        let mut swept = Bounds::of(&points);
        let margin = DVec3::splat(padding + 1e-7);
        swept.lo -= margin;
        swept.hi += margin;
        // Clip the chord against the node expanded by the maximum
        // endpoint spine offsets. This also prunes long diagonal rays.
        let extra = (points[1] - points[0])
            .abs()
            .max((points[3] - points[2]).abs())
            + margin;
        let mut i = 0;
        while i < self.nodes.len() {
            let n = &self.nodes[i];
            let bounds = super::Solid {
                min: n.bounds.lo - extra,
                max: n.bounds.hi + extra,
            };
            if !swept.overlaps(n.bounds)
                || (!bounds.contains(points[0])
                    && bounds.hit(points[0], points[2] - points[0]).is_none())
            {
                i = n.skip;
                continue;
            }
            out.extend_from_slice(&self.ids[n.leaves.clone()]);
            i += 1;
        }
    }
}
