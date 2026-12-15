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

//! One asymmetric landmark, its collision geometry and switchable lights.
use super::{Mode, R, Viewer};
use bevy::{math::DVec3, prelude::*};
use hue_math::motion::boost;
use hue_physics::{Scene, Solid};
use hue_render::{
    emitters::Emitter,
    projection::{HyperMesh, HyperView},
};

#[derive(Component)]
pub struct Source(pub u8);

#[derive(Resource)]
pub struct Exhibit {
    pub scene: Scene,
    pub map: usize,
}

// Changing maps invalidates the collision lifts and baked irradiance.
pub fn rebuild(
    mut commands: Commands,
    viewer: Res<Viewer>,
    mut world: ResMut<Exhibit>,
    mut view: ResMut<HyperView>,
    old: Query<Entity, With<Source>>,
    mut meshes: ResMut<Assets<Mesh>>,
    mut mats: ResMut<Assets<StandardMaterial>>,
) {
    if world.map == viewer.map {
        return;
    }
    for entity in &old {
        commands.entity(entity).despawn();
    }
    world.map = viewer.map;
    *view = viewer.view();
    let mut scene = Scene::new(R).unwrap();
    let cube = meshes.add(Cuboid::default());
    let colors = [0x263c50, 0xc5dae1, 0xeb7542, 0x16aeaa, 0xffcc73];
    let palette = colors.map(|n| {
        mats.add(StandardMaterial {
            base_color: Color::srgb_u8((n >> 16) as u8, (n >> 8) as u8, n as u8),
            perceptual_roughness: 0.52,
            unlit: n == 0xffcc73,
            ..default()
        })
    });
    let mut probes = Vec::new();
    let mut block = |pos: Vec3, size: Vec3, index: usize| {
        let half = size.as_dvec3() * 0.5;
        scene
            .insert(
                view.domain(),
                boost(pos.as_dvec3(), R).unwrap(),
                Solid {
                    min: -half,
                    max: half,
                },
            )
            .unwrap();
        let id = commands
            .spawn((
                Source(0),
                HyperMesh(cube.clone(), palette[index].clone()),
                hue_render::projection::ScreenLod {
                    radius: half.length(),
                    min: if viewer.fast { 8. } else { 0. },
                    max: f64::INFINITY,
                },
                Transform::from_translation(pos).with_scale(size),
            ))
            .id();
        if matches!(index, 2 | 3) {
            let anchor = boost(pos.as_dvec3(), R).unwrap();
            probes.push((id, anchor * boost(DVec3::Z * (half.z + 0.01), R).unwrap()));
        }
    };
    // Short plinth, two uprights, and a gold tip on only one side.
    // Every visible copy comes from these same sources.
    block(Vec3::new(0., -1.65, -3.8), Vec3::new(5.4, 0.28, 2.6), 0);
    block(Vec3::new(0., -1.43, -3.8), Vec3::new(4.8, 0.16, 2.1), 1);
    for side in [-1., 1.] {
        block(
            Vec3::new(side * 1.45, 0., -3.8),
            Vec3::new(0.46, 2.7, 0.65),
            if side < 0. { 2 } else { 3 },
        );
    }
    block(Vec3::new(0., 1.5, -3.8), Vec3::new(3.65, 0.38, 0.9), 1);
    block(Vec3::new(-1.45, 2.05, -3.8), Vec3::new(0.35, 0.76, 0.35), 4);
    block(Vec3::new(-1.05, 2.29, -3.8), Vec3::new(0.75, 0.22, 0.22), 4);
    block(Vec3::new(0., 0., -3.8), Vec3::splat(0.54), 4);
    if std::env::args().any(|v| v == "--bake") {
        use hue_render::{
            gpu::BakedIrradiance,
            transport::{Finish, Lamp, Sampling, Transport},
        };
        let warm = Color::srgb(1., 0.42, 0.12).to_linear();
        let lights = [Lamp {
            frame: boost(DVec3::new(-2., 1., -2.), R).unwrap(),
            intensity: DVec3::new(warm.red as f64, warm.green as f64, warm.blue as f64)
                * (115000. / (4. * std::f64::consts::PI)),
            range: 7.,
            cone: None,
        }];
        let tracer = Transport {
            domain: view.domain(),
            scene: &scene,
            lights: &lights,
            background: DVec3::ZERO,
            sampling: Sampling {
                samples: 256,
                depth: 2,
                seed: 31,
                segment: 8.,
                extinction: 0.,
            },
        };
        for (id, frame) in probes {
            let indirect = tracer
                .bake(frame, DVec3::Z, |_| Finish {
                    diffuse: DVec3::splat(0.65),
                    mirror: DVec3::ZERO,
                    emission: DVec3::ZERO,
                })
                .unwrap();
            info!("Static bounce irradiance {indirect:?}");
            commands
                .entity(id)
                .insert(BakedIrradiance(indirect.as_vec3()));
        }
    }
    commands.spawn((
        Source(1),
        Emitter::Sky(DirectionalLight {
            illuminance: 1800.,
            shadow_maps_enabled: viewer.shadows,
            ..default()
        }),
        Transform::IDENTITY.looking_to(Vec3::new(0.4, -1., -0.3), Vec3::Y),
    ));
    commands.spawn((
        Source(2),
        Emitter::Point(PointLight {
            intensity: 115000.,
            color: Color::srgb(1., 0.42, 0.12),
            range: 7.,
            shadow_maps_enabled: viewer.shadows,
            ..default()
        }),
        Transform::from_xyz(-2., 1., -2.),
    ));
    commands.spawn((
        Source(4),
        Emitter::Spot(SpotLight {
            intensity: 155000.,
            range: 9.,
            color: Color::srgb(0.22, 0.65, 1.),
            shadow_maps_enabled: viewer.shadows,
            ..default()
        }),
        Transform::from_xyz(2., 2., -0.5).looking_at(Vec3::new(1., -1., -4.), Vec3::Y),
    ));
    world.scene = scene;
}

pub fn visibility(viewer: Res<Viewer>, mut sources: Query<(&Source, &mut Visibility)>) {
    for (source, mut visible) in &mut sources {
        let on = viewer.mode != Mode::Cell && (source.0 == 0 || source.0 & viewer.lights != 0);
        visible.set_if_neq(if on {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
    }
}
