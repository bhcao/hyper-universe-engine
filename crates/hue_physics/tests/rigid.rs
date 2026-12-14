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
    motion::boost,
    quotient::{Domain, distance},
};
use hue_physics::rigid::*;

fn world() -> Domain {
    Domain::census("m003(-3,1)").unwrap()
}

#[test]
fn torque_and_hinge() {
    let mut b = RigidBody::dynamic(DMat4::IDENTITY, 2., DVec3::splat(2.)).unwrap();
    b.impulse(DVec3::X, DVec3::Y * 2.);
    assert_eq!(b.spin, DVec3::Z);
    b.spin += DVec3::X;
    let mut m = Mechanism {
        bodies: vec![RigidBody::fixed(DMat4::IDENTITY), b],
        joints: vec![],
    };
    m.joints.push(
        Joint::new(
            &m.bodies,
            [0, 1],
            [DVec3::ZERO; 2],
            Constraint::Hinge {
                axis_a: DVec3::Z,
                axis_b: DVec3::Z,
            },
            DMat4::IDENTITY,
        )
        .unwrap(),
    );
    m.step(&world(), 32., 0.4, 12, 5).unwrap();
    let b = m.bodies[1];
    assert!(b.spin.abs_diff_eq(DVec3::Z, 1e-8));
    assert!(b.pose.frame.x_axis.abs_diff_eq(glam::DVec4::X, 1e-9));
    assert!((b.pose.frame.y_axis.z - 0.4_f64.sin()).abs() < 1e-7);
}

#[test]
fn distance_across_seam() {
    let d = world();
    let seam = d
        .clone()
        .seam(32., DVec3::splat(-2.), DVec3::splat(2.), 0.001)
        .unwrap();
    let mut m = Mechanism::default();
    for x in [-0.8, -0.2] {
        let mut b = RigidBody::dynamic(seam.frame(DVec3::X * x), 1., DVec3::ONE).unwrap();
        b.pose.velocity = DVec3::X * 2.;
        m.bodies.push(b);
    }
    m.joints.push(
        Joint::new(
            &m.bodies,
            [0, 1],
            [DVec3::ZERO; 2],
            Constraint::Distance(0.6),
            DMat4::IDENTITY,
        )
        .unwrap(),
    );
    m.step(&d, 32., 0.25, 24, 4).unwrap();
    let g = m.joints[0].image();
    assert!(!g.abs_diff_eq(DMat4::IDENTITY, 1e-6));
    assert!(
        (distance(
            32.,
            m.bodies[0].pose.frame.x_axis,
            g * m.bodies[1].pose.frame.x_axis
        ) - 0.6)
            .abs()
            < 1e-5
    );
}

#[test]
fn fixed_and_ball() {
    for kind in [Constraint::Fixed, Constraint::Ball] {
        let mut b = RigidBody::dynamic(boost(DVec3::X, 32.).unwrap(), 1., DVec3::ONE).unwrap();
        b.force_at(DVec3::X, DVec3::Y * 4.);
        let mut m = Mechanism {
            bodies: vec![RigidBody::fixed(DMat4::IDENTITY), b],
            joints: vec![],
        };
        m.joints.push(
            Joint::new(
                &m.bodies,
                [0, 1],
                [DVec3::X, DVec3::ZERO],
                kind,
                DMat4::IDENTITY,
            )
            .unwrap(),
        );
        m.step(&world(), 32., 0.1, 8, 8).unwrap();
        let b = m.bodies[1];
        assert_eq!(b.force, DVec3::ZERO);
        assert!(
            (b.spin.z
                - if matches!(kind, Constraint::Fixed) {
                    0.
                } else {
                    0.4
                })
            .abs()
                < 1e-6
        );
    }
}

#[test]
fn pendulum_anchor_and_atomic_rejection() {
    let d = world();
    let arm = DVec3::Y * 2.;
    let mut bob = RigidBody::dynamic(boost(-arm, 32.).unwrap(), 1., DVec3::ONE).unwrap();
    bob.pose.velocity = DVec3::X;
    let mut system = Mechanism {
        bodies: vec![RigidBody::fixed(DMat4::IDENTITY), bob],
        joints: vec![],
    };
    system.joints.push(
        Joint::new(
            &system.bodies,
            [0, 1],
            [DVec3::ZERO, arm],
            Constraint::Ball,
            DMat4::IDENTITY,
        )
        .unwrap(),
    );
    system.step(&d, 32., 1., 240, 5).unwrap();
    let frame = system.bodies[1].pose.frame;
    let anchor = hue_math::exp(frame, arm, 32.);
    assert!(distance(32., anchor, glam::DVec4::X) < 0.001);
    assert!(system.bodies[1].spin.z > 0.1);
    system.bodies[1].force = DVec3::X;
    assert!(system.step(&d, 32., 1., 0, 5).is_err());
    assert_eq!(system.bodies[1].pose.frame, frame);
    assert_eq!(system.bodies[1].force, DVec3::X);
}
