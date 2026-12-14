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

//! Simple distance-based mesh LOD.
//!
//! Bevy does not ship a single general-purpose LOD component for arbitrary
//! meshes; this swaps [`Mesh3d`] by distance to a camera.

use bevy::prelude::*;

/// Distance LOD levels: `(max_distance, mesh)`. Sorted ascending by distance.
#[derive(Component, Clone, Debug)]
pub struct MeshLod {
    pub levels: Vec<(f32, Handle<Mesh>)>,
}

impl MeshLod {
    pub fn new(mut levels: Vec<(f32, Handle<Mesh>)>) -> Self {
        levels.sort_by(|a, b| a.0.total_cmp(&b.0));
        Self { levels }
    }

    pub fn pick(&self, distance: f32) -> Option<&Handle<Mesh>> {
        self.levels
            .iter()
            .find(|(d, _)| distance <= *d)
            .map(|(_, h)| h)
            .or_else(|| self.levels.last().map(|(_, h)| h))
    }
}

/// Prefer this camera for LOD distance; otherwise any `Camera3d` is used.
#[derive(Component, Debug, Default)]
pub struct LodCamera;

pub struct HueLodPlugin;

impl Plugin for HueLodPlugin {
    fn build(&self, app: &mut App) {
        app.add_systems(Update, apply_mesh_lod);
    }
}

fn apply_mesh_lod(
    preferred: Query<&GlobalTransform, With<LodCamera>>,
    any_cam: Query<&GlobalTransform, With<Camera3d>>,
    mut q: Query<(&MeshLod, &GlobalTransform, &mut Mesh3d)>,
) {
    let cam_pos = preferred
        .iter()
        .next()
        .or_else(|| any_cam.iter().next())
        .map(|t| t.translation());
    let Some(cam_pos) = cam_pos else {
        return;
    };

    for (lod, tf, mut mesh3d) in &mut q {
        let dist = tf.translation().distance(cam_pos);
        if let Some(handle) = lod.pick(dist) {
            if mesh3d.0 != *handle {
                mesh3d.0 = handle.clone();
            }
        }
    }
}
