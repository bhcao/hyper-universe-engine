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
use hue_math::{log, motion::boost, quotient::Domain};
use hue_physics::{
    Phase, Scene, Solid,
    rigid::{Convex, RigidBody},
};
const R: f64 = 128.;
fn at(x: f64) -> DMat4 {
    boost(DVec3::X * x, R).unwrap()
}
fn domain() -> Domain {
    Domain::census("m003(-3,1)").unwrap()
}
fn wall() -> Solid {
    Solid {
        min: DVec3::new(-0.01, -2., -2.),
        max: DVec3::new(0.01, 2., 2.),
    }
}
fn fast(x: f64, speed: f64) -> RigidBody {
    let mut b = RigidBody::dynamic(at(x), 1., DVec3::splat(0.01)).unwrap();
    b.ccd = true;
    b.pose.velocity = DVec3::X * speed;
    b
}
#[test]
fn ccd_thin_static_solids_and_mesh() {
    let d = domain();
    for mesh in [false, true] {
        for shape in [
            Convex::sphere(0.1).unwrap(),
            Convex::cuboid(Solid {
                min: DVec3::splat(-0.1),
                max: DVec3::splat(0.1),
            })
            .unwrap(),
        ] {
            let mut s = Scene::new(R).unwrap();
            if mesh {
                s.insert_mesh(
                    &d,
                    at(0.),
                    &[
                        DVec3::new(0., -3., -3.),
                        DVec3::new(0., 3., -3.),
                        DVec3::new(0., 0., 3.),
                    ],
                    &[[0, 1, 2]],
                )
                .unwrap();
            } else {
                s.insert(&d, at(0.), wall()).unwrap();
            }
            s.insert_body(&d, fast(-4., 800.), shape).unwrap();
            let stats = s.step(&d, 0.01, 1, 20).unwrap();
            assert!(stats.ccd_splits > 0);
            let pos = log(at(0.), s.bodies()[0].pose.frame.x_axis, R);
            assert!(pos.x < -0.09 && pos.x > -0.2, "{pos:?}");
            assert!(s.events().iter().any(|e| e.phase == Phase::Started));
        }
    }
}
#[test]
fn relative_motion_and_restitution_use_remaining_time() {
    let d = domain();
    let mut s = Scene::new(R).unwrap();
    let mut ball = Convex::sphere(0.2).unwrap();
    ball.restitution = 1.;
    s.insert_body(&d, fast(-3., 600.), ball.clone()).unwrap();
    let mut b = fast(3., -600.);
    b.ccd = false;
    s.insert_body(&d, b, ball).unwrap();
    s.step(&d, 0.01, 1, 8).unwrap();
    assert!(s.bodies()[0].pose.velocity.x < -599.);
    assert!(log(at(0.), s.bodies()[0].pose.frame.x_axis, R).x < -3.);
}
#[test]
fn shape_queries_share_order_filters_and_lifts() {
    let d = domain();
    let mut s = Scene::new(R).unwrap();
    let far = s.insert(&d, at(3.), wall()).unwrap();
    let near = s.insert(&d, at(1.), wall()).unwrap();
    let box_shape = Convex::cuboid(Solid {
        min: DVec3::splat(-0.2),
        max: DVec3::splat(0.2),
    })
    .unwrap();
    for g in [DMat4::IDENTITY, d.generator()] {
        let hits = s.ray_all(&d, g, g * at(5.), |_, _| true).unwrap();
        assert_eq!(
            hits.iter().map(|v| v.object).collect::<Vec<_>>(),
            [near, far]
        );
        let first = s
            .sweep(&d, g, &box_shape, DVec3::X * 5., |_, _| true)
            .unwrap()
            .unwrap();
        assert_eq!(first.object, near);
        assert!((first.fraction - 0.158).abs() < 0.0001);
        let closest = s
            .nearest_point(&d, g, 4., |id, _| id != near)
            .unwrap()
            .unwrap();
        assert_eq!(closest.object, far);
        assert!((closest.distance - 2.99).abs() < 1e-5);
        let overlaps = s.overlaps(&d, g * at(1.), &box_shape, |_, _| true).unwrap();
        assert_eq!(overlaps.len(), 1);
        assert_eq!(overlaps[0].object, near);
    }
}

fn walker() -> hue_physics::Character {
    hue_physics::Character::new(
        boost(DVec3::Y * 0.002, R).unwrap(),
        hue_physics::Capsule {
            radius: 0.25,
            height: 1.8,
        },
    )
}
fn floor() -> Solid {
    Solid {
        min: DVec3::new(-5., -0.5, -3.),
        max: DVec3::new(5., 0., 3.),
    }
}
#[test]
fn stairs_snap_height_limit_and_headroom() {
    let d = domain();
    for (height, ceiling) in [(0.2, false), (0.6, false), (0.2, true)] {
        let mut s = Scene::new(R).unwrap();
        let ground = s.insert(&d, at(0.), floor()).unwrap();
        let step = s
            .insert(
                &d,
                at(0.),
                Solid {
                    min: DVec3::new(0.7, 0., -2.),
                    max: DVec3::new(3., height, 2.),
                },
            )
            .unwrap();
        if ceiling {
            s.insert(
                &d,
                at(0.),
                Solid {
                    min: DVec3::new(-2., 1.95, -2.),
                    max: DVec3::new(2., 2., 2.),
                },
            )
            .unwrap();
        }
        let mut c = walker();
        c.walk(&s, &d, DVec3::X * 1.5).unwrap();
        let pos = log(at(0.), c.frame.x_axis, R);
        if height > 0.3 || ceiling {
            assert!(pos.x < 0.5, "{pos:?}");
            continue;
        }
        assert_eq!(c.ground(), Some(step));
        assert!((pos.y - height).abs() < 0.005, "{pos:?}");
        c.walk(&s, &d, -DVec3::X * 1.5).unwrap();
        assert_eq!(c.ground(), Some(ground));
        assert!(log(at(0.), c.frame.x_axis, R).y < 0.005);
        c.walk(&s, &d, DVec3::Y * 0.1).unwrap();
        assert_eq!(c.ground(), None);
    }
}
#[test]
fn follow_platform() {
    let d = domain();
    let mut s = Scene::new(R).unwrap();
    let id = s
        .insert_body(
            &d,
            RigidBody::kinematic(at(0.)),
            Convex::cuboid(floor()).unwrap(),
        )
        .unwrap();
    let mut c = walker();
    c.walk(&s, &d, DVec3::ZERO).unwrap();
    assert_eq!(c.ground(), s.body_object(id));
    s.drive(id, DVec3::X, DVec3::ZERO).unwrap();
    s.step(&d, 0.2, 1, 2).unwrap();
    c.walk(&s, &d, DVec3::ZERO).unwrap();
    assert!((log(at(0.), c.frame.x_axis, R).x - 0.2).abs() < 1e-4);
}
#[test]
fn walkable_and_steep_slopes() {
    let d = domain();
    for degrees in [25f64, 65.] {
        let mut s = Scene::new(R).unwrap();
        let ramp =
            hue_math::motion::rotate(at(1.), glam::DQuat::from_rotation_z(degrees.to_radians()));
        s.insert(&d, ramp, floor()).unwrap();
        let mut c = walker();
        c.step_height = 0.;
        c.walk(&s, &d, DVec3::X * 2.).unwrap();
        let y = log(at(0.), c.frame.x_axis, R).y;
        if degrees < 45. {
            assert!(y > 0.2, "{y}");
        } else {
            assert!(y < 0.01, "{y}");
        }
    }
}

#[test]
fn ccd_hits_wall_across_paired_face() {
    let d = domain();
    let chart = d
        .clone()
        .seam(R, DVec3::splat(-2.), DVec3::splat(2.), 0.001)
        .unwrap();
    let frame = |x| chart.frame(DVec3::X * x);
    let mut s = Scene::new(R).unwrap();
    s.insert(&d, frame(0.6), wall()).unwrap();
    let mut b = fast(0., 200.);
    b.pose.frame = frame(-1.);
    b.pose.velocity = log(b.pose.frame, frame(1.).x_axis, R) / 0.01;
    s.insert_body(&d, b, Convex::sphere(0.1).unwrap()).unwrap();
    let step = s.step(&d, 0.01, 1, 12).unwrap();
    assert!(step.ccd_splits > 0);
    assert!(s.bodies()[0].pose.velocity.length() < 0.1);
}

#[test]
fn rotational_sweep_detects_midstep_collision() {
    let d = domain();
    let mut s = Scene::new(R).unwrap();
    let mut spinner = fast(0., 0.);
    spinner.spin = DVec3::Z * std::f64::consts::PI;
    let bar = Convex::cuboid(Solid {
        min: DVec3::new(-2., -0.05, -0.05),
        max: DVec3::new(2., 0.05, 0.05),
    })
    .unwrap();
    s.insert_body(&d, spinner, bar).unwrap();
    s.insert_body(
        &d,
        RigidBody::fixed(boost(DVec3::Y * 1.5, R).unwrap()),
        Convex::sphere(0.15).unwrap(),
    )
    .unwrap();
    let stats = s.step(&d, 1., 1, 16).unwrap();
    assert!(stats.ccd_splits > 0);
    assert!(s.bodies()[0].spin.z.abs() < 1.);
}

#[test]
fn fast_parallel_motion_above_a_floor_does_not_stall() {
    let mut s = Scene::new(R).unwrap();
    let d = domain();
    s.insert(&d, at(0.), floor()).unwrap();
    let shape = Convex::sphere(0.1).unwrap();
    let start = boost(DVec3::Y * 0.101, R).unwrap() * at(-4.);
    assert!(
        s.sweep(&d, start, &shape, DVec3::X * 8., |_, _| true)
            .unwrap()
            .is_none()
    );
}
