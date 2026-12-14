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

use glam::{DMat4, DQuat, DVec3};
use hue_math::{
    log,
    motion::{boost, components},
    quotient::{Domain, dot},
    transport,
};
use hue_physics::rigid::*;

fn world() -> Domain {
    Domain::census("m003(-3,1)").unwrap()
}

fn cuboid(half: DVec3) -> Convex {
    Convex::cuboid(hue_physics::Solid {
        min: -half,
        max: half,
    })
    .unwrap()
}

#[test]
fn rotating_hulls_and_invalid_inputs() {
    let r = 32.;
    assert!(Convex::hull(&[DVec3::ZERO, DVec3::X, DVec3::Y, DVec3::X + DVec3::Y]).is_err());
    assert!(Convex::hull(&[DVec3::ZERO; 4]).is_err());
    let wedge = Convex::hull(&[
        DVec3::new(-1., -0.5, -1.),
        DVec3::new(1., -0.5, -1.),
        DVec3::new(0., -0.5, 1.),
        DVec3::Y,
        DVec3::ZERO,
        DVec3::ZERO,
    ])
    .unwrap();
    let base = cuboid(DVec3::splat(0.5));
    let mut b = RigidBody::fixed(boost(DVec3::Y * 0.95, r).unwrap());
    b.pose.turn(DQuat::from_rotation_y(0.4)).unwrap();
    let points = base
        .contacts(&wedge, [DMat4::IDENTITY, b.pose.frame], r, 0.)
        .unwrap();
    assert!(points.len() >= 3);
    for p in points {
        assert!((p.separation + 0.05).abs() < 0.002);
        assert!(dot(p.point, p.normal).abs() < 1e-9);
        assert!((dot(p.normal, p.normal) - 1.).abs() < 1e-9);
        assert!(p.normal.z > 0.99);
    }
    let far = boost(DVec3::Y * 1.1, r).unwrap();
    assert!(
        !base
            .contacts(&wedge, [far, DMat4::IDENTITY], r, 0.)
            .unwrap()
            .is_empty()
    );
    assert!(
        base.contacts(&wedge, [DMat4::IDENTITY, far], r, 0.)
            .unwrap()
            .is_empty()
    );
}

#[test]
fn stack_settles_under_gravity() {
    let domain = world();
    let r = 256.;
    let mut scene = Mechanism::default();
    scene
        .bodies
        .push(RigidBody::fixed(boost(-0.5 * DVec3::Y, r).unwrap()));
    let mut shapes = vec![Some(cuboid(DVec3::new(4., 0.5, 4.)))];
    for i in 0..5 {
        let frame = boost((0.53 + i as f64 * 1.03) * DVec3::Y, r).unwrap();
        scene
            .bodies
            .push(RigidBody::dynamic(frame, 1., DVec3::splat(1. / 6.)).unwrap());
        shapes.push(Some(cuboid(DVec3::splat(0.5))));
    }
    let mut solver = ContactSolver::new(shapes);
    for _ in 0..600 {
        for b in &mut scene.bodies[1..] {
            let frame = b.pose.frame;
            b.force = components(frame, transport(DMat4::IDENTITY, frame.x_axis).z_axis) * -9.81;
        }
        scene
            .step_with_contacts(&domain, r, 1. / 60., 2, 12, &mut solver)
            .unwrap();
    }
    for (i, b) in scene.bodies[1..].iter().enumerate() {
        let pos = log(DMat4::IDENTITY, b.pose.frame.x_axis, r);
        assert!(pos.distance(DVec3::Y * (0.5 + i as f64)) < 0.015);
        assert!(b.pose.velocity.length() < 0.01 && b.spin.length() < 0.01);
    }
    let support: f64 = solver
        .contacts()
        .filter(|(ids, _, _)| ids[0] == 0)
        .map(|(_, _, j)| j)
        .sum();
    assert!((support - 5. * 9.81 / 120.).abs() < 0.02);
}

#[test]
fn folded_impact_and_transactional_failure() {
    let d = world();
    let seam = d
        .clone()
        .seam(32., DVec3::splat(-2.), DVec3::splat(2.), 0.001)
        .unwrap();
    let mut scene = Mechanism::default();
    for x in [-0.5, 0.5] {
        let f = seam.frame(DVec3::X * x);
        let (_, fold) = d.representative(f.x_axis).unwrap();
        let mut body = RigidBody::dynamic(fold * f, 1., DVec3::splat(1. / 6.)).unwrap();
        body.pose.velocity = -x * 4. * DVec3::X;
        scene.bodies.push(body);
    }
    let mut shape = cuboid(DVec3::splat(0.5));
    shape.restitution = 0.8;
    let mut solver = ContactSolver::new(vec![Some(shape); 2]);
    scene
        .step_with_contacts(&d, 32., 0.005, 1, 20, &mut solver)
        .unwrap();
    assert!(scene.bodies[0].pose.velocity.x < -1.4);
    assert!(scene.bodies[1].pose.velocity.x > 1.4);
    let count = solver.contacts().count();
    assert!(count > 0);
    solver.image_budget = 1;
    scene.bodies[0].force = DVec3::X;
    let before = scene.bodies[0];
    assert!(
        scene
            .step_with_contacts(&d, 32., 0.005, 1, 20, &mut solver)
            .is_err()
    );
    assert_eq!(scene.bodies[0].pose.frame, before.pose.frame);
    assert_eq!(scene.bodies[0].force, before.force);
    assert_eq!(solver.contacts().count(), count);
}

#[test]
fn friction_limits_sliding_impulse() {
    let d = world();
    let r = 64.;
    let floor = RigidBody::fixed(DMat4::IDENTITY);
    let mut block =
        RigidBody::dynamic(boost(DVec3::Y, r).unwrap(), 1., DVec3::splat(1. / 6.)).unwrap();
    block.pose.velocity = DVec3::new(2., -1., 0.);
    let mut scene = Mechanism {
        bodies: vec![floor, block],
        joints: vec![],
    };
    let mut solver = ContactSolver::new(vec![Some(cuboid(DVec3::splat(0.5))); 2]);
    scene
        .step_with_contacts(&d, r, 0.01, 1, 24, &mut solver)
        .unwrap();
    let velocity = scene.bodies[1].pose.velocity;
    assert!(
        (velocity.x - 1.4).abs() < 0.01 && velocity.y.abs() < 0.01,
        "{velocity:?}"
    );
    scene.bodies[1].pose.frame = boost(DVec3::Y * 2., r).unwrap();
    scene
        .step_with_contacts(&d, r, 0.01, 1, 8, &mut solver)
        .unwrap();
    assert_eq!(solver.contacts().count(), 0);
}

#[test]
fn two_irregular_hulls_in_a_reflected_lift() {
    let tetra = Convex::hull(&[DVec3::X, DVec3::Y, DVec3::Z, -DVec3::ONE]).unwrap();
    let octa = Convex::hull(&[
        DVec3::X,
        -DVec3::X,
        DVec3::Y,
        -DVec3::Y,
        DVec3::Z,
        -DVec3::Z,
    ])
    .unwrap();
    let mut b = RigidBody::fixed(boost(1.6 * DVec3::X, 8.).unwrap());
    b.pose.turn(DQuat::from_rotation_z(0.24)).unwrap();
    b.pose.frame.w_axis *= -1.;
    let forward = tetra
        .contacts(&octa, [DMat4::IDENTITY, b.pose.frame], 8., 0.)
        .unwrap();
    let reverse = octa
        .contacts(&tetra, [b.pose.frame, DMat4::IDENTITY], 8., 0.)
        .unwrap();
    assert!(forward.iter().any(|p| p.separation < 0. && p.normal.y > 0.));
    assert!(reverse.iter().any(|p| p.separation < 0. && p.normal.y < 0.));
}
