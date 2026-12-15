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
use bevy::render::{
    Render, RenderApp, RenderSystems,
    extract_resource::{ExtractResource, ExtractResourcePlugin},
    render_asset::RenderAssets,
    renderer::RenderQueue,
    storage::GpuShaderBuffer,
};
use bevy::{
    asset::embedded_asset,
    math::DMat4,
    mesh::MeshTag,
    pbr::{ExtendedMaterial, MaterialExtension},
    prelude::*,
    render::{render_resource::AsBindGroup, storage::ShaderBuffer},
    shader::ShaderRef,
};
use std::{collections::HashMap, ops::Range, sync::Arc};

#[derive(Resource, Default, Clone, ExtractResource)]
#[extract_app(RenderApp)]
struct Table {
    id: Option<AssetId<ShaderBuffer>>,
    rows: Arc<Vec<Vec4>>,
}

fn spans(old: &[Vec4], new: &[Vec4]) -> Vec<Range<usize>> {
    let mut result: Vec<Range<usize>> = Vec::new();
    for (i, row) in new.iter().enumerate() {
        if old.get(i) == Some(row) {
            continue;
        }
        // Coalesce nearby dirty runs to amortize queue submission overhead.
        if let Some(last) = result.last_mut()
            && i <= last.end + 4
        {
            last.end = i + 1;
        } else {
            result.push(i..i + 1);
        }
    }
    if result.len() > 32 {
        let end = result.last().unwrap().end;
        result.truncate(1);
        result[0].end = end;
    }
    result
}

fn flush(
    table: Res<Table>,
    assets: Res<RenderAssets<GpuShaderBuffer>>,
    queue: Res<RenderQueue>,
    mut previous: Local<Table>,
) {
    let Some(id) = table.id else { return };
    let Some(gpu) = assets.get(id) else { return };
    if gpu.buffer.size() < (table.rows.len() * 16) as u64 {
        return;
    }
    if previous.id == table.id && Arc::ptr_eq(&previous.rows, &table.rows) {
        return;
    }
    let old = if previous.id == table.id {
        previous.rows.as_slice()
    } else {
        &[]
    };
    for range in spans(old, &table.rows) {
        queue.write_buffer(
            &gpu.buffer,
            range.start as u64 * 16,
            bytemuck::cast_slice(&table.rows[range]),
        );
    }
    *previous = table.clone();
}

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
    pub mean_lights: f32,
}

#[derive(Component)]
pub struct BakedIrradiance(pub Vec3);
#[derive(Component)]
pub(crate) struct Radiant(pub [Vec4; 4]);

pub(crate) fn install(app: &mut App) {
    embedded_asset!(app, "klein.wesl");
    embedded_asset!(app, "light.wesl");
    app.init_resource::<Table>()
        .add_plugins(ExtractResourcePlugin::<Table>::default());
    app.sub_app_mut(RenderApp).add_systems(
        Render,
        flush
            .after(RenderSystems::PrepareAssets)
            .before(RenderSystems::Render),
    );
    app.init_resource::<ProjectionStats>()
        .insert_resource(Gpu)
        .add_plugins(MaterialPlugin::<Surface>::default());
}

#[derive(Default)]
pub(crate) struct Cache {
    previous: Arc<Vec<Vec4>>,
    cluster_end: usize,
    clustered: bool,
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
    table: ResMut<'w, Table>,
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
        mut table,
        mut changes,
        baked,
        lamps,
        mut stats,
    } = u;
    // A removed storage asset invalidates all derived material bindings.
    if cache.buffer.as_ref().is_some_and(|h| !buffers.contains(h)) {
        *cache = Cache::default();
    }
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
    // A camera turn changes visibility but leaves the light grid unchanged.
    if cache.clustered == view.clustered
        && cache.cluster_end > rows.len()
        && cache.previous.starts_with(&rows)
    {
        rows.extend_from_slice(&cache.previous[rows.len()..cache.cluster_end]);
    } else {
        stats.mean_lights = cluster(&mut rows, stats.light_images, view.clustered);
        cache.clustered = view.clustered;
        cache.cluster_end = rows.len();
    }
    let capacity = ((rows.len() + draws.iter().count() * 6) * 16).next_power_of_two() as u64;
    if cache
        .buffer
        .as_ref()
        .and_then(|h| buffers.get(h))
        .is_none_or(|b| b.buffer_size() < capacity)
    {
        cache.buffer = Some(buffers.add(ShaderBuffer::with_size(capacity, default())));
        cache.materials.clear();
    }
    let buffer = cache.buffer.clone().unwrap();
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
    if rows == *cache.previous && table.id == Some(buffer.id()) {
        return;
    }
    cache.previous = Arc::new(rows);
    *table = Table {
        id: Some(buffer.id()),
        rows: cache.previous.clone(),
    };
}

// The metric ball projects to an ellipsoid in Klein coordinates. Its
// transverse semiaxis bounds every coordinate. Index a regular 3D grid
// directly by fragment position, without any dependence on camera FOV.
fn cluster(rows: &mut Vec<Vec4>, count: usize, enabled: bool) -> f32 {
    const N: usize = 10;
    let radius = rows[0].x;
    let header = rows.len();
    rows.push(Vec4::ZERO);
    if !enabled || count < 8 {
        return count as f32;
    }
    let mut bins = vec![Vec::<u32>::new(); N * N * N];
    let mut entries = 0usize;
    for i in 0..count {
        let source = rows[1 + 4 * i];
        let range = rows[2 + 4 * i].w;
        let mut lo = UVec3::ZERO;
        let mut hi = UVec3::splat(N as u32 - 1);
        if range >= 0. && range / radius < 10. {
            let xyz = source.yzw();
            let sinh = (range / radius).sinh();
            let denom = source.x * source.x + sinh * sinh;
            let center = xyz * (source.x / denom);
            let extent = sinh / denom.sqrt() + 1e-4;
            let cell = |v: Vec3| {
                ((v + Vec3::ONE) * (0.5 * N as f32))
                    .as_uvec3()
                    .min(UVec3::splat(N as u32 - 1))
            };
            lo = cell(center - extent);
            hi = cell(center + extent);
        }
        entries += (hi - lo + UVec3::ONE).element_product() as usize;
        if entries > 8_000_000 || entries * 4 >= count * bins.len() * 3 {
            return count as f32;
        }
        for z in lo.z..=hi.z {
            for y in lo.y..=hi.y {
                for x in lo.x..=hi.x {
                    bins[x as usize + N * (y as usize + N * z as usize)].push(i as u32);
                }
            }
        }
    }
    let mean = entries as f32 / bins.len() as f32;
    rows[header].x = N as f32;
    rows.resize(header + 1 + bins.len(), Vec4::ZERO);
    let mut index = 0;
    for (i, bin) in bins.into_iter().enumerate() {
        rows[header + 1 + i] = Vec4::new(index as f32, bin.len() as f32, 0., 0.);
        for light in bin {
            if index % 4 == 0 {
                rows.push(Vec4::ZERO)
            }
            rows.last_mut().unwrap()[index % 4] = light as f32;
            index += 1;
        }
    }
    mean
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::projection::HyperView;
    use hue_math::quotient::Domain;

    #[test]
    fn partial_updates_cover_sparse_edits_growth_and_truncation() {
        let old = vec![Vec4::ONE; 512];
        let mut data = old.clone();
        data[7] = Vec4::ZERO;
        data[100] = Vec4::ZERO;
        assert_eq!(spans(&old, &data), [7..8, 100..101]);
        assert!(spans(&old, &old[..42]).is_empty());
        for i in (0..512).step_by(8) {
            data[i] = Vec4::ZERO;
        }
        data.push(Vec4::X);
        let mut rebuilt = old.clone();
        rebuilt.resize(data.len(), Vec4::ZERO);
        for range in spans(&old, &data) {
            rebuilt[range.clone()].copy_from_slice(&data[range]);
        }
        assert_eq!(rebuilt, data);
    }
    #[test]
    fn every_cluster_contains_its_reachable_lights() {
        let mut rows = vec![Vec4::new(1., 16., 0., 0.)];
        for i in 0..16 {
            let x = (i as f32 - 8.) * 0.25;
            rows.extend([
                Vec4::new(x.cosh(), x.sinh(), 0., 0.),
                Vec4::new(1., 1., 1., if i == 0 { -1. } else { 0.25 }),
                Vec4::ZERO,
                Vec4::ZERO,
            ]);
        }
        let header = rows.len();
        assert!(cluster(&mut rows, 16, true) < 8.);
        for j in -100..=100 {
            let x = j as f32 / 40.;
            let bin = rows[header + 1 + 550 + ((x.tanh() + 1.) * 5.) as usize];
            for i in 0..16 {
                if i == 0 || (x - (i as f32 - 8.) * 0.25).abs() <= 0.25 {
                    assert!(
                        (bin.x as usize..(bin.x + bin.y) as usize)
                            .any(|s| rows[header + 1001 + s / 4][s % 4] == i as f32)
                    );
                }
            }
        }
    }

    #[test]
    fn removed_assets_cannot_leave_stale_draw_bindings() {
        let domain = Domain::census("m003(-3,1)").unwrap();
        let mut app = App::new();
        app.insert_resource(HyperView::new(domain, 32., 10., |_| DMat4::IDENTITY))
            .init_resource::<Assets<StandardMaterial>>()
            .init_resource::<Assets<Surface>>()
            .init_resource::<Assets<ShaderBuffer>>()
            .init_resource::<Table>()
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
