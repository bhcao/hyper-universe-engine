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
    Capsule, Scene, Solid,
    rigid::{Convex, RigidBody},
};
const R: f64 = 128.;
fn world() -> Domain {
    Domain::census("m003(-3,1)").unwrap()
}
fn at(p: DVec3) -> DMat4 {
    boost(p, R).unwrap()
}
fn body(p: DVec3) -> RigidBody {
    RigidBody::dynamic(at(p), 1., DVec3::splat(1. / 6.)).unwrap()
}
fn cube() -> Convex {
    Convex::cuboid(Solid {
        min: DVec3::splat(-0.5),
        max: DVec3::splat(0.5),
    })
    .unwrap()
}

#[test]
fn mixed_stack_on_triangle_floor() {
    let d = world();
    let mut s = Scene::new(R).unwrap();
    let floor = s
        .insert_mesh(
            &d,
            DMat4::IDENTITY,
            &[
                DVec3::new(-4., 0., -4.),
                DVec3::new(4., 0., -4.),
                DVec3::new(-4., 0., 4.),
                DVec3::new(4., 0., 4.),
            ],
            &[[0, 1, 2], [1, 2, 3]],
        )
        .unwrap();
    let base = s.insert_body(&d, body(DVec3::Y * 0.52), cube()).unwrap();
    let top = s
        .insert_body(&d, body(DVec3::Y * 1.55), Convex::sphere(0.5).unwrap())
        .unwrap();
    for _ in 0..240 {
        for i in [base, top] {
            s.load_body(i, DVec3::NEG_Y * 9.81, DVec3::ZERO).unwrap();
        }
        s.step(&d, 1. / 60., 2, 16).unwrap();
    }
    for (i, y) in [(base, 0.5), (top, 1.5)] {
        let b = s.bodies()[i];
        let pos = log(DMat4::IDENTITY, b.pose.frame.x_axis, R);
        assert!((pos.y - y).abs() < 0.01, "{pos:?}");
        assert!(b.pose.velocity.y.abs() < 0.02);
    }
    let support: f64 = s
        .contacts()
        .filter(|(pair, _, _)| floor.contains(&pair[1]))
        .map(|(_, _, j)| j)
        .sum();
    assert!((support - 2. * 9.81 / 120.).abs() < 0.01, "{support}");
}

#[test]
fn casts_and_failed_steps_see_consistent_poses() {
    let d = world();
    let mut s = Scene::new(R).unwrap();
    let id = s
        .insert_body(&d, body(DVec3::ZERO), Convex::sphere(0.5).unwrap())
        .unwrap();
    let wall = s
        .insert(
            &d,
            at(DVec3::X * 3.),
            Solid {
                min: DVec3::splat(-0.5),
                max: DVec3::splat(0.5),
            },
        )
        .unwrap();
    let ray = |s: &Scene| {
        s.cast(&d, at(-2. * DVec3::X), at(4. * DVec3::X), Capsule::RAY)
            .unwrap()
            .unwrap()
            .object
    };
    assert_eq!(ray(&s), s.body_object(id).unwrap());
    s.load_body(id, DVec3::Y, DVec3::ZERO).unwrap();
    s.cell_budget = 0;
    assert!(s.step(&d, 0.01, 1, 4).is_err());
    s.cell_budget = 1024;
    assert_eq!(s.bodies()[id].force, DVec3::Y);
    assert_eq!(ray(&s), s.body_object(id).unwrap());
    s.step(&d, 2., 1, 4).unwrap();
    assert_eq!(ray(&s), wall);
    s.set_body(&d, id, body(2.05 * DVec3::X)).unwrap();
    s.step(&d, 0.01, 1, 4).unwrap();
    assert!(s.bodies()[id].pose.velocity.x < 0.);
    assert!(s.contacts().any(|(pair, _, _)| pair[1] == wall));
}

#[test]
fn sparse_pairs_match_exhaustive_lifts() {
    use std::collections::BTreeSet;
    let d = world();
    let mut s = Scene::new(R).unwrap();
    let seam = d
        .clone()
        .seam(R, DVec3::splat(-9.), DVec3::splat(9.), 0.001)
        .unwrap();
    let shape = Convex::sphere(0.21).unwrap();
    for y in -5..=5 {
        for z in -5..=5 {
            for x in [-0.2, 0.2] {
                let f = seam.frame(DVec3::new(x, y as f64, z as f64));
                let (_, fold) = d.representative(f.x_axis).unwrap();
                let b = RigidBody::dynamic(fold * f, 1., DVec3::ONE).unwrap();
                s.insert_body(&d, b, shape.clone()).unwrap();
            }
        }
    }
    let mut expected = BTreeSet::new();
    for (i, a) in s.bodies().iter().enumerate() {
        for lift in d.nearby(a.pose.frame.x_axis, 0.423, R, 128).unwrap() {
            for (j, b) in s.bodies().iter().enumerate().skip(i + 1) {
                if !shape
                    .contacts(&shape, [a.pose.frame, lift * b.pose.frame], R, 0.003)
                    .unwrap()
                    .is_empty()
                {
                    expected.insert([i, j]);
                }
            }
        }
    }
    let stats = s.step(&d, 0.001, 1, 6).unwrap();
    let got: BTreeSet<_> = s.contacts().map(|(pair, _, _)| pair).collect();
    assert_eq!(expected.len(), 121);
    assert_eq!(got, expected);
    assert_eq!(stats.narrow_pairs, expected.len());
    eprintln!("{stats:?}");
    assert!(stats.candidates < s.bodies().len().pow(2) / 6);
}

#[test]
fn mesh_roots_and_character_casts_share_the_world() {
    let domain = world();
    let mut scene = Scene::new(R).unwrap();
    let face = [
        DVec3::new(-0.9, 0., -0.9),
        DVec3::new(0.9, 0., -0.9),
        DVec3::new(0., 0., 0.9),
    ];
    for i in 0..64 {
        let frame = at(DVec3::new((i % 8) as f64 * 3., 0., (i / 8) as f64 * 3.));
        scene
            .insert_mesh(&domain, frame, &face, &[[0, 1, 2]])
            .unwrap();
    }
    let mut visited = 0;
    let hit = scene
        .cast_where(
            &domain,
            at(DVec3::Y),
            at(-DVec3::Y),
            Capsule::RAY,
            |_, _| {
                visited += 1;
                true
            },
        )
        .unwrap()
        .unwrap();
    assert_eq!(hit.object, 0);
    assert!(visited <= 6, "{visited}");
    let shape = Capsule {
        radius: 0.25,
        height: 1.5,
    };
    let id = scene
        .insert_body(
            &domain,
            body(0.74 * DVec3::Y),
            Convex::capsule(shape, R, 12).unwrap(),
        )
        .unwrap();
    let object = scene.body_object(id).unwrap();
    let hit = scene
        .cast(
            &domain,
            at(-DVec3::X * 2. + DVec3::Y * 0.1),
            at(DVec3::X * 2. + DVec3::Y * 0.1),
            shape,
        )
        .unwrap()
        .unwrap();
    assert_eq!(hit.object, object);
    let stats = scene.step(&domain, 0.01, 1, 12).unwrap();
    assert!(stats.candidates < 10);
    assert!(
        scene
            .contacts()
            .any(|(pair, _, impulse)| pair == [object, 0] && impulse > 0.)
    );
    assert!(scene.bodies()[id].pose.velocity.y > 0.);
}

#[test]
fn stable_object_ids_when_static_and_dynamic_insertions_alternate() {
    let d = world();
    let mut scene = Scene::new(R).unwrap();
    let ball = Convex::sphere(0.5).unwrap();
    let a = scene
        .insert_body(&d, body(DVec3::ZERO), ball.clone())
        .unwrap();
    for i in 0..100 {
        let x = if i == 0 { -0.99 } else { i as f64 * 0.3 + 4. };
        scene
            .insert(
                &d,
                at(DVec3::X * x),
                Solid {
                    min: -DVec3::splat(0.5),
                    max: DVec3::splat(0.5),
                },
            )
            .unwrap();
    }
    let b = scene.insert_body(&d, body(DVec3::X * 0.99), ball).unwrap();
    assert_eq!((a, b), (0, 1));
    let stats = scene.step(&d, 0.01, 1, 12).unwrap();
    assert!(stats.candidates < 40, "{stats:?}");
    assert!(scene.contacts().any(|(ids, _, _)| ids == [0, 1]));
    assert!(scene.contacts().any(|(ids, _, _)| ids == [0, 101]));
}

#[test]
fn gravity_matches_potential_across_lifts() {
    use hue_physics::gravity::{Central, GravityField, Images};
    let d = world();
    for images in [Images::Nearest, Images::Local(8.), Images::Local(160.)] {
        let field = Central {
            center: DMat4::IDENTITY.x_axis,
            gm: 30.,
            softening: 0.2,
            images,
        };
        let sample = |frame| field.sample(&d, R, frame, 2048).unwrap();
        for x in [0., 2., 7.999, 8., 8.001, 12.] {
            let frame = at(DVec3::X * x);
            let a = sample(frame);
            let b = sample(d.generator() * frame);
            assert!(a.acceleration.abs_diff_eq(b.acceleration, 1e-7));
            assert!((a.potential.unwrap() - b.potential.unwrap()).abs() < 1e-7);
            let potential = |dx| sample(at(DVec3::X * (x + dx))).potential.unwrap();
            let derivative = (potential(0.0001) - potential(-0.0001)) / 0.0002;
            assert!(
                (derivative + a.acceleration.x).abs() < 2e-5,
                "{x} {derivative} {a:?}"
            );
            if matches!(images, Images::Local(8.)) && x >= 8. {
                assert!(a.acceleration.length() < 1e-10);
            }
        }
    }
}

#[test]
fn gravity_drives_capsules_and_rigid_substeps() {
    use hue_physics::{Body, gravity::Directional};
    let d = world();
    let mut s = Scene::new(R).unwrap();
    s.gravity.push(Box::new(Directional {
        strength: 10.,
        frame_at: |point| hue_math::transport(DMat4::IDENTITY, point),
    }));
    let mut capsule = Body {
        pose: Default::default(),
        shape: Capsule::RAY,
        friction: 0.,
        restitution: 0.,
    };
    s.integrate(&d, &mut capsule, DVec3::ZERO, 0.01).unwrap();
    s.insert_body(&d, body(DVec3::ZERO), cube()).unwrap();
    s.step(&d, 0.01, 4, 2).unwrap();
    for velocity in [capsule.pose.velocity, s.bodies()[0].pose.velocity] {
        assert!(velocity.abs_diff_eq(-DVec3::Y * 0.1, 1e-8));
    }
    let mut rotated = hue_math::motion::Pose::default();
    rotated
        .turn(glam::DQuat::from_rotation_z(std::f64::consts::PI))
        .unwrap();
    assert!(s.gravity_at(&d, rotated.frame).unwrap().acceleration.y > 9.99);
}

#[test]
fn shared_gravity_index_matches_scalar_for_bodies_in_different_lifts() {
    use hue_physics::gravity::{Central, Images};
    let d = world();
    for images in [Images::Nearest, Images::Local(100.)] {
        let mut scene = Scene::new(R).unwrap();
        scene.gravity.push(Box::new(Central {
            center: at(DVec3::Z * 4.).x_axis,
            gm: 250.,
            softening: 0.25,
            images,
        }));
        let frames: Vec<_> = (0..33)
            .map(|i| {
                let g = if i % 2 == 0 {
                    d.generator()
                } else {
                    DMat4::IDENTITY
                };
                g * at(DVec3::new(i as f64 * 3. - 45., 1., 2.))
            })
            .collect();
        let result = scene.gravity_batch(&d, &frames).unwrap();
        for (frame, batch) in frames.into_iter().zip(result) {
            let reference = scene.gravity_at(&d, frame).unwrap().acceleration;
            assert!(
                reference.abs_diff_eq(batch, 1e-8),
                "{reference:?} {batch:?}"
            );
        }
    }
}

#[test]
fn sensor_events_survive_lift_changes_and_failed_steps() {
    use hue_physics::{CollisionFilter, Layers, Phase};
    let d = world();
    let mut s = Scene::new(R).unwrap();
    let sensor = s
        .insert(
            &d,
            at(DVec3::ZERO),
            Solid {
                min: DVec3::splat(-1.),
                max: DVec3::ONE,
            },
        )
        .unwrap();
    let mut trigger = CollisionFilter {
        sensor: true,
        layers: Layers {
            membership: 1,
            mask: 2,
        },
    };
    s.set_filter(sensor, trigger).unwrap();
    let ray = |x| at(DVec3::X * x);
    assert!(
        s.cast(&d, ray(-3.), ray(3.), Capsule::RAY)
            .unwrap()
            .is_none()
    );
    assert_eq!(
        s.cast_where(&d, ray(-3.), ray(3.), Capsule::RAY, |_, f| f.sensor)
            .unwrap()
            .unwrap()
            .object,
        sensor
    );
    let b = s.insert_body(&d, body(DVec3::X * 0.8), cube()).unwrap();
    let id = s.body_object(b).unwrap();
    s.set_filter(
        id,
        CollisionFilter {
            sensor: false,
            layers: Layers {
                membership: 2,
                mask: 1,
            },
        },
    )
    .unwrap();
    s.step(&d, 0.01, 3, 4).unwrap();
    assert_eq!(s.events().len(), 1);
    let first = s.events()[0];
    assert_eq!(first.phase, Phase::Started);
    assert!(first.sensor);
    assert_eq!(first.objects, [sensor, id]);
    assert_eq!(s.contacts().count(), 0);
    assert_eq!(s.bodies()[b].pose.velocity, DVec3::ZERO);
    assert!(s.step(&d, -1., 1, 1).is_err());
    assert_eq!(s.events(), [first]);
    let mut moved = s.bodies()[b];
    moved.pose.frame = d.generator() * moved.pose.frame;
    s.set_body(&d, b, moved).unwrap();
    s.step(&d, 0.01, 3, 4).unwrap();
    assert_eq!(s.events().len(), 1);
    assert_eq!(s.events()[0].phase, Phase::Stayed);
    trigger.layers.mask = 4;
    s.set_filter(sensor, trigger).unwrap();
    s.step(&d, 0.01, 1, 4).unwrap();
    assert_eq!(s.events()[0].phase, Phase::Ended);
    s.step(&d, 0.01, 1, 4).unwrap();
    assert!(s.events().is_empty());
}

#[test]
fn platform_wakes_stack_and_transfers_velocity() {
    use hue_physics::Phase;
    let d = world();
    let mut s = Scene::new(R).unwrap();
    let platform = s
        .insert_body(&d, RigidBody::kinematic(at(-DVec3::Y)), cube())
        .unwrap();
    let lower = s.insert_body(&d, body(DVec3::ZERO), cube()).unwrap();
    let upper = s.insert_body(&d, body(DVec3::Y), cube()).unwrap();
    let tick = |s: &mut Scene| {
        for id in [lower, upper] {
            s.load_body(id, -DVec3::Y * 9.81, DVec3::ZERO).unwrap();
        }
        s.step(&d, 1. / 60., 2, 16).unwrap()
    };
    for _ in 0..120 {
        tick(&mut s);
    }
    assert!(s.bodies()[lower].sleeping() && s.bodies()[upper].sleeping());
    assert_eq!(tick(&mut s).narrow_pairs, 0);
    assert!(
        s.events()
            .iter()
            .any(|e| e.phase == Phase::Stayed && !e.sensor)
    );
    s.drive(platform, DVec3::Y, DVec3::ZERO).unwrap();
    tick(&mut s);
    for id in [lower, upper] {
        assert!(!s.bodies()[id].sleeping());
        assert!(s.bodies()[id].pose.velocity.y > 0.8);
    }
    assert_eq!(s.bodies()[platform].pose.velocity, DVec3::Y);
    assert!(log(DMat4::IDENTITY, s.bodies()[platform].pose.frame.x_axis, R).y > -0.99);
    assert!(s.drive(lower, DVec3::X, DVec3::ZERO).is_err());
}

#[test]
fn automatic_inertia_and_offset_hull_keep_the_authored_position() {
    let shape = Convex::cuboid(Solid {
        min: DVec3::new(1., -2., -3.),
        max: DVec3::new(3., 2., 3.),
    })
    .unwrap();
    let props = shape.mass_properties(2.).unwrap();
    assert!((props.volume - 48.).abs() < 1e-8);
    assert!((props.mass - 96.).abs() < 1e-8);
    assert!(props.center.abs_diff_eq(DVec3::X * 2., 1e-9));
    assert!(props.inertia.abs_diff_eq(
        glam::DMat3::from_diagonal(DVec3::new(416., 320., 160.)),
        1e-6
    ));
    let mut s = Scene::new(R).unwrap();
    let d = world();
    let b = s.insert_dynamic(&d, DMat4::IDENTITY, &shape, 2.).unwrap();
    assert!((s.bodies()[b].inverse_mass - 1. / 96.).abs() < 1e-9);
    let hit = s
        .cast(&d, DMat4::IDENTITY, at(DVec3::X * 4.), Capsule::RAY)
        .unwrap()
        .unwrap();
    assert_eq!(hit.object, s.body_object(b).unwrap());
    assert!((hit.fraction - 0.25).abs() < 0.001);
    assert!(shape.mass_properties(0.).is_err());
    let ball = Convex::sphere(1.).unwrap().mass_properties(1.).unwrap();
    assert!((ball.volume - 4. * std::f64::consts::PI / 3.).abs() < 1e-9);
}

#[test]
fn kinematic_trigger_reports_transient_overlap_once() {
    use hue_physics::{CollisionFilter, Phase};
    let d = world();
    let mut s = Scene::new(R).unwrap();
    let id = s
        .insert_body(&d, RigidBody::kinematic(at(-DVec3::X * 2.)), cube())
        .unwrap();
    let sensor = s.body_object(id).unwrap();
    s.set_filter(
        sensor,
        CollisionFilter {
            sensor: true,
            ..Default::default()
        },
    )
    .unwrap();
    s.insert_body(&d, RigidBody::fixed(DMat4::IDENTITY), cube())
        .unwrap();
    s.drive(id, DVec3::X * 4., DVec3::ZERO).unwrap();
    s.step(&d, 1., 16, 2).unwrap();
    let events = s.events();
    assert_eq!(events.len(), 2);
    assert_eq!(events[0].phase, Phase::Started);
    assert_eq!(events[1].phase, Phase::Ended);
    assert!(events[0].substep < events[1].substep);
    assert_eq!(s.contacts().count(), 0);
}

#[test]
fn solid_masks_apply_to_solver_and_character_queries() {
    use hue_physics::{CollisionFilter, Layers, Phase};
    let d = world();
    let mut s = Scene::new(R).unwrap();
    let wall = s
        .insert(
            &d,
            DMat4::IDENTITY,
            Solid {
                min: -DVec3::ONE,
                max: DVec3::ONE,
            },
        )
        .unwrap();
    let set = |membership, mask| CollisionFilter {
        layers: Layers { membership, mask },
        sensor: false,
    };
    s.set_filter(wall, set(1, 2)).unwrap();
    let start = -DVec3::X * 2.;
    let end = s
        .slide_filtered(&d, at, start, DVec3::X * 4., Capsule::RAY, set(4, 1).layers)
        .unwrap();
    assert!(end.x > 1.9);
    let b = s.insert_body(&d, body(DVec3::X * 1.25), cube()).unwrap();
    let id = s.body_object(b).unwrap();
    s.set_filter(id, set(2, 4)).unwrap();
    assert_eq!(s.step(&d, 0.01, 1, 4).unwrap().narrow_pairs, 0);
    assert!(s.events().is_empty());
    s.set_filter(id, set(2, 1)).unwrap();
    s.step(&d, 0.01, 1, 4).unwrap();
    assert_eq!(s.events()[0].phase, Phase::Started);
    assert!(s.bodies()[b].pose.velocity.x > 0.);
    s.set_filter(wall, set(1, 0)).unwrap();
    s.step(&d, 0.01, 1, 4).unwrap();
    assert_eq!(s.events()[0].phase, Phase::Ended);
}

#[test]
fn slow_free_flight_preserves_momentum() {
    let d = world();
    let mut s = Scene::new(R).unwrap();
    let mut b = body(DVec3::ZERO);
    b.pose.velocity = DVec3::X * 0.01;
    let id = s.insert_body(&d, b, cube()).unwrap();
    for _ in 0..60 {
        s.step(&d, 1. / 60., 1, 4).unwrap();
    }
    let b = &s.bodies()[id];
    assert!(!b.sleeping());
    assert!((b.pose.velocity.length() - 0.01).abs() < 1e-9);
}

#[test]
fn invalid_stationary_inputs_are_rejected() {
    let d = world();
    let mut s = Scene::new(R).unwrap();
    let mut fixed = RigidBody::fixed(DMat4::IDENTITY);
    fixed.spin = DVec3::Y;
    assert!(s.insert_body(&d, fixed, cube()).is_err());
    let invalid = Capsule {
        radius: 1.,
        height: 1.,
    };
    assert!(s.slide(&d, at, DVec3::ZERO, DVec3::ZERO, invalid).is_err());
}
