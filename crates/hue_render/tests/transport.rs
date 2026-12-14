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

use bevy::math::{DMat4, DVec3};
use hue_math::{motion::boost, quotient::Domain};
use hue_physics::{Scene, Solid};
use hue_render::transport::*;
#[test]
fn geodesic_flux_and_occlusion() {
    let d = Domain::census("m003(-3,1)").unwrap();
    let mut scene = Scene::new(32.).unwrap();
    let frame = boost(DVec3::Z * 4., 32.).unwrap();
    let lights = [Lamp {
        frame,
        intensity: DVec3::splat(10.),
        range: 6.,
        cone: Some((0.25, 0.5)),
    }];
    let sampling = Sampling {
        depth: 2,
        samples: 4,
        segment: 6.,
        extinction: 0.1,
        seed: 1,
    };
    let test = |scene: &Scene, eye: DMat4| {
        Transport {
            domain: &d,
            scene,
            lights: &lights,
            sampling,
            background: DVec3::ZERO,
        }
        .direct(eye, DVec3::Z)
        .unwrap()
        .x
    };
    let expected = 10. * (-0.4_f64).exp() / spreading(32., 4.);
    assert!((test(&scene, DMat4::IDENTITY) - expected).abs() < 1e-9);
    assert!((test(&scene, d.generator()) - expected).abs() < 1e-8);
    scene
        .insert(
            &d,
            boost(DVec3::Z * 2., 32.).unwrap(),
            Solid {
                min: DVec3::splat(-0.5),
                max: DVec3::splat(0.5),
            },
        )
        .unwrap();
    assert_eq!(test(&scene, DMat4::IDENTITY), 0.);
}
#[test]
fn mirror_bounce_and_probe() {
    let d = Domain::census("m003(-3,1)").unwrap();
    let mut scene = Scene::new(32.).unwrap();
    for sign in [-1., 1.] {
        scene
            .insert(
                &d,
                boost(DVec3::Z * sign * 2., 32.).unwrap(),
                Solid {
                    min: DVec3::splat(-0.5),
                    max: DVec3::splat(0.5),
                },
            )
            .unwrap();
    }
    let mut trace = Transport {
        domain: &d,
        scene: &scene,
        lights: &[],
        sampling: Sampling {
            depth: 1,
            samples: 16,
            segment: 6.,
            extinction: 0.,
            seed: 0,
        },
        background: DVec3::ZERO,
    };
    let materials = |id| Finish {
        emission: if id == 1 {
            DVec3::splat(2.)
        } else {
            DVec3::ZERO
        },
        mirror: DVec3::splat(0.5),
        diffuse: DVec3::ZERO,
    };
    assert!(
        trace
            .radiance(DMat4::IDENTITY, DVec3::NEG_Z, materials)
            .unwrap()
            .abs_diff_eq(DVec3::ONE, 1e-8)
    );
    trace.sampling.depth = 0;
    assert_eq!(
        trace
            .radiance(DMat4::IDENTITY, DVec3::NEG_Z, materials)
            .unwrap(),
        DVec3::ZERO
    );
    assert!(
        trace
            .radiance(DMat4::IDENTITY, DVec3::NEG_Z, |id| Finish {
                emission: -DVec3::ONE,
                ..materials(id)
            })
            .is_err()
    );
    trace.background = -DVec3::ONE;
    assert!(trace.bake(DMat4::IDENTITY, DVec3::X, materials).is_err());
    trace.background = DVec3::ONE;
    assert!(trace.bake(DMat4::IDENTITY, DVec3::X, materials).unwrap().x > 0.);
}
