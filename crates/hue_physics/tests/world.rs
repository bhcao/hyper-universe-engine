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
        .cast_counted(
            &domain,
            at(DVec3::Y),
            at(-DVec3::Y),
            Capsule::RAY,
            &mut visited,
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
