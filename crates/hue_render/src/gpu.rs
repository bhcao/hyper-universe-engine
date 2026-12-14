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

//! Immutable hyperboloid vertex buffers and per-image Lorentz transforms.
use bevy::{
    asset::embedded_asset,
    math::DMat4,
    mesh::MeshTag,
    pbr::{ExtendedMaterial, MaterialExtension},
    prelude::*,
    render::{render_resource::AsBindGroup, storage::ShaderBuffer},
    shader::ShaderRef,
};
use std::collections::HashMap;

#[derive(Asset, TypePath, AsBindGroup, Debug, Clone)]
pub struct Klein {
    #[storage(100, read_only)]
    data: Handle<ShaderBuffer>,
}
impl MaterialExtension for Klein {
    fn vertex_shader() -> ShaderRef {
        "embedded://hue_render/klein.wesl".into()
    }
    fn prepass_vertex_shader() -> ShaderRef {
        Self::vertex_shader()
    }
    fn fragment_shader() -> ShaderRef {
        "embedded://hue_render/light.wesl".into()
    }
}
type Surface = ExtendedMaterial<StandardMaterial, Klein>;
#[derive(Component)]
pub(crate) struct ImageData {
    pub source: Entity,
    pub matrix: DMat4,
    pub center: Vec3,
    pub fade: f32,
    pub material: Handle<StandardMaterial>,
}
#[derive(Resource)]
pub(crate) struct Gpu;
#[derive(Resource, Default)]
pub struct ProjectionStats {
    pub images: usize,
    pub light_images: usize,
}
#[derive(Component)]
pub struct BakedIrradiance(pub Vec3);
#[derive(Component)]
pub(crate) struct Radiant(pub [Vec4; 4]);
pub(crate) fn install(app: &mut App) {
    embedded_asset!(app, "klein.wesl");
    embedded_asset!(app, "light.wesl");
    app.init_resource::<ProjectionStats>()
        .insert_resource(Gpu)
        .add_plugins(MaterialPlugin::<Surface>::default());
}
#[derive(Default)]
pub(crate) struct Cache {
    previous: Vec<Vec4>,
    buffer: Option<Handle<ShaderBuffer>>,
    materials: HashMap<AssetId<StandardMaterial>, Handle<Surface>>,
}
type Draws<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static ImageData,
        Option<&'static MeshTag>,
        Option<&'static MeshMaterial3d<Surface>>,
    ),
>;
#[derive(bevy::ecs::system::SystemParam)]
pub(crate) struct Upload<'w, 's> {
    baked: Query<'w, 's, &'static BakedIrradiance>,
    lamps: Query<'w, 's, &'static Radiant>,
    stats: ResMut<'w, ProjectionStats>,
    changes: MessageReader<'w, 's, AssetEvent<StandardMaterial>>,
    cache: Local<'s, Cache>,
}
pub(crate) fn upload(
    mut commands: Commands,
    draws: Draws,
    view: Res<crate::projection::HyperView>,
    base: Res<Assets<StandardMaterial>>,
    mut materials: ResMut<Assets<Surface>>,
    mut buffers: ResMut<Assets<ShaderBuffer>>,
    u: Upload,
) {
    let Upload {
        mut cache,
        mut changes,
        baked,
        lamps,
        mut stats,
    } = u;
    // A removed storage asset invalidates all derived material bindings.
    if cache.buffer.as_ref().is_some_and(|h| !buffers.contains(h)) {
        *cache = Cache::default();
    }
    let buffer = cache
        .buffer
        .get_or_insert_with(|| buffers.add(ShaderBuffer::from(vec![Vec4::ZERO; 8])))
        .clone();
    for event in changes.read() {
        match *event {
            AssetEvent::Modified { id } => {
                if let Some(h) = cache.materials.get(&id)
                    && let Some(mut mat) = materials.get_mut(h)
                    && let Some(source) = base.get(id)
                {
                    mat.base = source.clone();
                }
            }
            AssetEvent::Removed { id } => {
                cache.materials.remove(&id);
            }
            _ => {}
        }
    }
    stats.images = 0;
    stats.light_images = lamps.iter().count();
    let mut rows = vec![Vec4::new(
        view.radius() as f32,
        stats.light_images as f32,
        view.extinction.max(0.),
        view.min_irradiance.max(0.),
    )];
    for lamp in &lamps {
        rows.extend(lamp.0);
    }
    for (e, image, tag, bound) in &draws {
        let Some(source) = base.get(&image.material) else {
            // This draw no longer owns six rows. Never let a stale tag index
            // the compacted table, even for a single frame.
            if bound.is_some() || tag.is_some() {
                commands
                    .entity(e)
                    .remove::<(MeshMaterial3d<Surface>, MeshTag)>();
            }
            cache.materials.remove(&image.material.id());
            continue;
        };
        stats.images += 1;
        let material = cache
            .materials
            .entry(image.material.id())
            .or_insert_with(|| {
                materials.add(ExtendedMaterial {
                    base: source.clone(),
                    extension: Klein {
                        data: buffer.clone(),
                    },
                })
            });
        let index = rows.len() as u32;
        if tag.is_none_or(|tag| tag.value != index) {
            commands.entity(e).insert(MeshTag::new(index));
        }
        if bound.is_none_or(|h| h.0 != *material) {
            commands.entity(e).insert(MeshMaterial3d(material.clone()));
        }
        rows.extend(
            image
                .matrix
                .as_mat4()
                .to_cols_array_2d()
                .map(Vec4::from_array),
        );
        rows.push(image.center.extend(image.fade));
        rows.push(
            baked
                .get(image.source)
                .map_or(Vec4::ZERO, |b| b.0.extend(0.)),
        );
    }
    if rows == cache.previous {
        return;
    }
    let mut data = buffers.get_mut(&buffer).unwrap();
    data.clear();
    data.extend_from_slice(&rows);
    cache.previous = rows;
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::HyperView;
    use hue_math::quotient::Domain;

    #[test]
    fn removed_assets_cannot_leave_stale_draw_bindings() {
        let domain = Domain::census("m003(-3,1)").unwrap();
        let mut app = App::new();
        app.insert_resource(HyperView::new(domain, 32., 10., |_| DMat4::IDENTITY))
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Assets<Surface>>()
            .init_resource::<Assets<ShaderBuffer>>()
            .init_resource::<ProjectionStats>()
            .add_message::<AssetEvent<StandardMaterial>>()
            .add_systems(Update, upload);
        let material = app
            .world_mut()
            .resource_mut::<Assets<StandardMaterial>>()
            .add(StandardMaterial::default());
        let image = app
            .world_mut()
            .spawn(ImageData {
                source: Entity::PLACEHOLDER,
                matrix: DMat4::IDENTITY,
                center: Vec3::ZERO,
                fade: 1.,
                material: material.clone(),
            })
            .id();
        app.update();
        let world = app.world_mut();
        let first = world
            .get::<MeshMaterial3d<Surface>>(image)
            .unwrap()
            .0
            .clone();
        let buffer = world
            .resource::<Assets<Surface>>()
            .get(&first)
            .unwrap()
            .extension
            .data
            .id();
        world.resource_mut::<Assets<ShaderBuffer>>().remove(buffer);
        app.update();
        let world = app.world_mut();
        assert_ne!(
            world.get::<MeshMaterial3d<Surface>>(image).unwrap().0,
            first
        );
        world
            .resource_mut::<Assets<StandardMaterial>>()
            .remove(material.id());
        app.update();
        let world = app.world();
        assert!(world.get::<MeshTag>(image).is_none());
        assert!(world.get::<MeshMaterial3d<Surface>>(image).is_none());
        assert_eq!(world.resource::<ProjectionStats>().images, 0);
    }
}
