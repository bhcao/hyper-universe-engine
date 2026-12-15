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

use bevy::{
    math::{DMat4, DVec3},
    prelude::*,
};
use hue_math::{motion::boost, quotient::Domain};
use hue_render::{
    camera::Observer,
    emitters::{Emitter, LightImage},
    projection::*,
};
fn app() -> App {
    let d = Domain::census("m003(-3,1)").unwrap();
    let mut app = App::new();
    app.init_resource::<Assets<Mesh>>()
        .insert_resource(HyperView::new(d, 32., 36., |p| boost(p, 32.).unwrap()))
        .add_plugins(ProjectionPlugin);
    app
}
#[test]
fn light_images_share_mesh_coverage_and_cleanup() {
    let mut app = app();
    let mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::default());
    let source = app
        .world_mut()
        .spawn((
            HyperMesh(mesh, default()),
            Emitter::Point(PointLight {
                intensity: 200.,
                range: 1.,
                ..default()
            }),
        ))
        .id();
    app.update();
    let world = app.world_mut();
    let lights = world
        .query::<(&LightImage, &PointLight)>()
        .iter(world)
        .count();
    assert!(lights > 1);
    assert_eq!(lights, world.query::<&Mesh3d>().iter(world).count());
    world.entity_mut(source).insert(Emitter::Spot(SpotLight {
        range: 1.,
        ..default()
    }));
    app.update();
    let world = app.world_mut();
    assert_eq!(world.query::<&PointLight>().iter(world).count(), 0);
    assert_eq!(world.query::<&SpotLight>().iter(world).count(), lights);
    world.entity_mut(source).insert(Visibility::Hidden);
    app.update();
    let world = app.world_mut();
    assert_eq!(world.query::<&LightImage>().iter(world).count(), 0);
    assert_eq!(world.query::<&Mesh3d>().iter(world).count(), 0);
    world.entity_mut(source).insert(Visibility::Inherited);
    app.update();
    app.world_mut().despawn(source);
    app.update();
    let world = app.world_mut();
    assert_eq!(world.query::<&LightImage>().iter(world).count(), 0);
    assert_eq!(world.query::<&Mesh3d>().iter(world).count(), 0);
}
#[test]
fn observer_offsets_are_geodesic() {
    let mut rig = Observer {
        offset: DVec3::Z * 5.,
        track_anchor: true,
        ..default()
    };
    rig.zoom(2.);
    rig.dolly(1.);
    let (frame, tr) = rig.resolve(32.).unwrap();
    assert!(rig.fov_y < 0.6);
    assert!(
        (hue_math::quotient::distance(32., frame.x_axis, DMat4::IDENTITY.x_axis) - 4.).abs() < 1e-8
    );
    assert!(tr.forward().as_vec3().abs_diff_eq(Vec3::NEG_Z, 1e-6));
    let mut app = app();
    app.world_mut().spawn((Camera3d::default(), rig));
    app.update();
    assert!(
        app.world()
            .resource::<HyperView>()
            .eye
            .abs_diff_eq(frame, 1e-8)
    );
}

#[test]
fn mirrored_view_reverses_winding_and_reloads_cleanly() {
    let mut app = app();
    app.world_mut().resource_mut::<HyperView>().range = 4.;
    let mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::default());
    app.world_mut().spawn(HyperMesh(mesh, default()));
    fn indices(app: &mut App) -> Vec<usize> {
        app.update();
        let w = app.world_mut();
        let handle = w.query::<&Mesh3d>().single(w).unwrap().0.clone();
        w.resource::<Assets<Mesh>>()
            .get(&handle)
            .unwrap()
            .indices()
            .unwrap()
            .iter()
            .collect()
    }
    let base = indices(&mut app);
    app.world_mut().resource_mut::<HyperView>().eye.y_axis *= -1.;
    let reflected = indices(&mut app);
    assert_ne!(base, reflected);
    let domain = Domain::census("m153(1,0)").unwrap();
    assert!(!domain.orientable);
    app.insert_resource(HyperView::new(domain, 32., 4., |p| boost(p, 32.).unwrap()));
    assert_eq!(indices(&mut app), base);
}

#[test]
fn removed_source_mesh_cannot_leave_visible_images() {
    let mut app = app();
    let mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::default());
    app.world_mut().spawn(HyperMesh(mesh.clone(), default()));
    app.update();
    let world = app.world_mut();
    assert!(world.query::<&Mesh3d>().iter(world).count() > 0);
    world.resource_mut::<Assets<Mesh>>().remove(mesh.id());
    app.update();
    let world = app.world_mut();
    assert_eq!(world.query::<&Mesh3d>().iter(world).count(), 0);
}

#[test]
fn failed_coverage_query_clears_meshes_and_lights_and_recovers() {
    let mut app = app();
    let mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::default());
    app.world_mut().spawn((
        HyperMesh(mesh, default()),
        Emitter::Point(PointLight::default()),
    ));
    app.update();
    app.world_mut().resource_mut::<HyperView>().budget = 0;
    app.update();
    let world = app.world_mut();
    assert_eq!(world.query::<&Mesh3d>().iter(world).count(), 0);
    assert_eq!(world.query::<&LightImage>().iter(world).count(), 0);
    world.resource_mut::<HyperView>().budget = 2048;
    app.update();
    let world = app.world_mut();
    assert!(world.query::<&Mesh3d>().iter(world).count() > 0);
    assert!(world.query::<&LightImage>().iter(world).count() > 0);
}

#[test]
fn hot_reload_rebuilds_projected_topology() {
    let mut app = app();
    let mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::default());
    app.world_mut().spawn(HyperMesh(mesh.clone(), default()));
    app.update();
    let world = app.world_mut();
    *world.resource_mut::<Assets<Mesh>>().get_mut(&mesh).unwrap() =
        Mesh::from(Rectangle::default());
    world.write_message(AssetEvent::<Mesh>::Modified { id: mesh.id() });
    app.update();
    let world = app.world_mut();
    let projected = world.query::<&Mesh3d>().iter(world).next().unwrap();
    assert_eq!(
        world
            .resource::<Assets<Mesh>>()
            .get(&projected.0)
            .unwrap()
            .count_vertices(),
        4
    );
}

#[test]
fn moving_source_refits_without_rebuilding_static_geometry() {
    let mut app = app();
    let mesh = app
        .world_mut()
        .resource_mut::<Assets<Mesh>>()
        .add(Cuboid::default());
    let moving = app
        .world_mut()
        .spawn(HyperMesh(mesh.clone(), default()))
        .id();
    app.world_mut().spawn(HyperMesh(mesh, default()));
    app.update();
    for x in 1..=8 {
        app.world_mut()
            .get_mut::<Transform>(moving)
            .unwrap()
            .translation
            .x = x as f32;
        app.world_mut()
            .resource_mut::<HyperView>()
            .look_from(DVec3::X * (x as f64 * 0.1));
        app.update();
    }
    let stats = app.world().resource::<VisibilityStats>();
    assert_eq!(stats.rebuilds, 2);
    assert_eq!(stats.refits, 7);
    assert_eq!(stats.cache_hits, 8);
    assert!(stats.visible >= 2);
}
