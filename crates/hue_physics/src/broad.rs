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

//! Conservative broad phase in the canonical Klein chart.
use crate::{
    bvh::Tree,
    rigid::{Convex, RigidBody},
};
use glam::{DMat4, DVec4};
use hue_math::quotient::Domain;

#[derive(Default, Clone, Copy, Debug)]
pub struct BroadPhaseStats {
    /// BVH leaf entries visited, before sphere rejection.
    pub candidates: usize,
    /// Shape pairs sent to the manifold generator across all lifts.
    pub narrow_pairs: usize,
    pub lifts: usize,
    pub ccd_splits: usize,
}

pub(crate) struct Proxy {
    pub frame: DMat4,
    pub radius: f64,
}

pub(crate) struct Index {
    pub proxies: Vec<Option<Proxy>>,
    pub reach: f64,
    pub tree: Tree,
}

impl Index {
    pub fn build(
        domain: &Domain,
        r: f64,
        bodies: &[RigidBody],
        shapes: &[Option<Convex>],
    ) -> Result<Self, String> {
        let mut proxies = Vec::with_capacity(bodies.len());
        let mut bounds = Vec::with_capacity(bodies.len());
        let mut reach: f64 = 0.;
        for (i, (body, shape)) in bodies.iter().zip(shapes).enumerate() {
            let Some(shape) = shape else {
                proxies.push(None);
                continue;
            };
            let radius = shape.radius(r)?;
            let (point, fold) = domain.representative(body.pose.frame.x_axis)?;
            bounds.push((i, crate::bvh::ball(point, r, radius)));
            proxies.push(Some(Proxy {
                frame: fold * body.pose.frame,
                radius,
            }));
            reach = reach.max(radius);
        }
        Ok(Self {
            proxies,
            reach,
            tree: Tree::indexed(DMat4::IDENTITY, bounds),
        })
    }
}

pub(crate) fn static_candidates(
    scene: &crate::Scene,
    image: DMat4,
    ends: [DVec4; 4],
    padding: f64,
    out: &mut Vec<usize>,
) {
    scene
        .box_tree
        .get_or_init(|| scene.object_tree(&scene.boxes))
        .query(image, ends, scene.radius, padding, out);
    // A second level skips whole distant meshes before entering local trees.
    if scene.trees.len() <= 6 {
        for (tree, _) in &scene.trees {
            tree.query(image, ends, scene.radius, padding, out);
        }
        return;
    }
    let roots = scene.mesh_tree.get_or_init(|| {
        Tree::new(
            DMat4::IDENTITY,
            0,
            scene.trees.iter().map(|(_, b)| *b).collect(),
        )
    });
    let mut hits = Vec::new();
    roots.query(image, ends, scene.radius, padding, &mut hits);
    for i in hits {
        scene.trees[i]
            .0
            .query(image, ends, scene.radius, padding, out);
    }
}
