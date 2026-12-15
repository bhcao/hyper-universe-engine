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

use glam::{DMat4, DVec3};
use hue_math::{
    motion::{Pose, boost},
    quotient::Domain,
};
use hue_physics::*;

fn fixture() -> (Domain, Scene) {
    let d = Domain::census("m003(-3,1)").unwrap();
    let mut s = Scene::new(32.).unwrap();
    let v = [
        DVec3::new(-4., 0., -4.),
        DVec3::new(4., 0., -4.),
        DVec3::new(0., 0., 4.),
    ];
    assert!(
        s.insert_mesh(&d, DMat4::IDENTITY, &v, &[[0, 1, 2], [1, 1, 1]])
            .is_err()
    );
    assert_eq!(
        s.insert_mesh(&d, DMat4::IDENTITY, &v, &[[0, 1, 2]])
            .unwrap(),
        0..1
    );
    (d, s)
}

fn body() -> Body {
    Body {
        pose: Pose {
            frame: boost(DVec3::Y * 2., 32.).unwrap(),
            velocity: DVec3::NEG_Y * 40.,
        },
        shape: Capsule {
            radius: 0.25,
            height: 1.8,
        },
        restitution: 0.,
        friction: 0.4,
    }
}

#[test]
fn triangle_ccd_gravity_and_rebound() {
    let (d, s) = fixture();
    let mut b = body();
    let step = s.integrate(&d, &mut b, DVec3::NEG_Y * 9.81, 0.1).unwrap();
    assert!(step.grounded && step.contacts.len() == 1);
    assert!(b.pose.velocity.length() < 1e-8);
    assert!(b.pose.frame.x_axis.z.abs() < 0.001);
    for _ in 0..120 {
        s.integrate(&d, &mut b, DVec3::NEG_Y * 9.81, 1. / 60.)
            .unwrap();
    }
    assert!(b.pose.frame.x_axis.z.abs() < 0.001);
    let mut b = body();
    b.restitution = 0.5;
    s.integrate(&d, &mut b, DVec3::ZERO, 0.1).unwrap();
    assert!((b.pose.velocity.y - 20.).abs() < 1e-6);
    assert!(b.pose.frame.x_axis.z > 0.02);
}

#[test]
fn triangle_ray_and_rollback() {
    let (d, mut s) = fixture();
    let at = |x, y| boost(DVec3::new(x, y, 0.), 32.).unwrap();
    assert!(
        s.cast(&d, at(0., 2.), at(0., -2.), Capsule::RAY)
            .unwrap()
            .is_some()
    );
    assert!(
        s.cast(&d, at(3., 2.), at(3., -2.), Capsule::RAY)
            .unwrap()
            .is_none()
    );
    let mut b = body();
    let old = b.pose;
    s.cell_budget = 0;
    assert!(s.integrate(&d, &mut b, DVec3::Y, 0.1).is_err());
    assert_eq!(b.pose.frame, old.frame);
    assert_eq!(b.pose.velocity, old.velocity);
}

#[test]
fn sphere_impact_across_a_pairing() {
    let (space, s) = fixture();
    let seam = space
        .clone()
        .seam(32., DVec3::splat(-2.), DVec3::splat(2.), 0.001)
        .unwrap();
    let sphere = |x: f64| {
        let f = seam.frame(DVec3::X * x);
        let (_, fold) = space.representative(f.x_axis).unwrap();
        Sphere {
            pose: Pose {
                frame: fold * f,
                velocity: DVec3::X * -x.signum(),
            },
            radius: 0.4,
            inverse_mass: 1.,
        }
    };
    let mut a = sphere(-0.35);
    let mut b = sphere(0.35);
    let hit = s.resolve_pair(&space, &mut a, &mut b, 1.).unwrap().unwrap();
    assert!(!hit.image.abs_diff_eq(DMat4::IDENTITY, 1e-8));
    assert!((hit.impulse - 2.).abs() < 1e-8);
    assert!(a.pose.velocity.x < 0. && b.pose.velocity.x > 0.);
    let d = hue_math::quotient::distance(32., a.pose.frame.x_axis, hit.image * b.pose.frame.x_axis);
    assert!((d - 0.8).abs() < 1e-8);
}

#[test]
fn dense_mesh_prunes_and_preserves_indices() {
    let (space, _) = fixture();
    let mut scene = Scene::new(32.).unwrap();
    let mut vertices = Vec::new();
    let mut faces = Vec::new();
    for i in 0..64 {
        for j in 0..64 {
            let p = DVec3::new(i as f64 / 8. - 4., 0., j as f64 / 8. - 4.);
            let k = vertices.len();
            vertices.extend([p, p + DVec3::X / 8., p + DVec3::Z / 8.]);
            faces.push([k, k + 1, k + 2]);
        }
    }
    scene
        .insert_mesh(&space, DMat4::IDENTITY, &vertices, &faces)
        .unwrap();
    for i in [3, 27, 41, 56] {
        let x = i as f64 / 8. - 4. + 0.025;
        let f = |y| boost(DVec3::new(x, y, 0.025), 32.).unwrap();
        let mut count = 0;
        let hit = scene
            .cast_where(&space, f(1.), f(-1.), Capsule::RAY, |_, _| {
                count += 1;
                true
            })
            .unwrap()
            .unwrap();
        assert_eq!(hit.object, i * 64 + 32);
        assert!(count <= 16, "{count}");
    }
}

#[test]
fn slide_stops_at_the_plane_in_chart_coordinates() {
    let (domain, scene) = fixture();
    for (start, end) in [(5., -1.), (1., -5.)] {
        let pos = scene
            .slide(
                &domain,
                |p| boost(p, 32.).unwrap(),
                DVec3::Y * start,
                DVec3::Y * (end - start),
                Capsule::RAY,
            )
            .unwrap();
        assert!((pos.y - 0.0001).abs() < 1e-6, "{pos:?}");
    }
}

#[test]
fn separation_updates_the_returned_sphere_lift() {
    let (domain, scene) = fixture();
    let seam = domain
        .clone()
        .seam(32., DVec3::splat(-2.), DVec3::splat(2.), 0.001)
        .unwrap();
    let sphere = |x| Sphere {
        pose: Pose {
            frame: seam.frame(DVec3::X * x),
            velocity: DVec3::ZERO,
        },
        radius: 0.4,
        inverse_mass: 1.,
    };
    let mut a = sphere(-0.3);
    let mut b = sphere(-0.1);
    let impact = scene
        .resolve_pair(&domain, &mut a, &mut b, 0.)
        .unwrap()
        .unwrap();
    let d =
        hue_math::quotient::distance(32., a.pose.frame.x_axis, impact.image * b.pose.frame.x_axis);
    assert!((d - 0.8).abs() < 1e-8, "{d}");
}

#[test]
fn slide_along_a_box_face_preserves_tangential_motion() {
    let solid = Solid {
        min: -DVec3::ONE,
        max: DVec3::ONE,
    };
    let pos = solid.slide(DVec3::Y, DVec3::X * 0.5, |_, _, _| {
        panic!("unexpected collision")
    });
    assert_eq!(pos, DVec3::new(0.5, 1., 0.));
    let pos = solid.slide(DVec3::Y, DVec3::NEG_Y * 0.5, |_, _, _| {});
    assert_eq!(pos, DVec3::Y);
}
