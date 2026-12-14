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

use glam::{DMat4, DVec3, DVec4};
use hue_math::{quotient::*, tube::Tube, *};

fn domain() -> Domain {
    Domain::census("m003(-3,1)").unwrap()
}

#[test]
fn metric_and_transport() {
    let origin = DMat4::IDENTITY;
    for r in [1., 32., 250.] {
        let v = DVec3::new(0.2, 0.7, -1.3);
        let p = exp(origin, v, r);
        assert!(log(origin, p, r).abs_diff_eq(v, 1e-10));
        let f = transport(origin, p);
        assert!(is_frame(f));
        assert!(transport(f, DVec4::X).abs_diff_eq(origin, 1e-10));
        assert!((distance(r, DVec4::X, p) - v.length()).abs() < 1e-10);
    }
}

#[test]
fn crossing_sequence_and_inverse() {
    let space = domain();
    let tube = Tube::new(space.generator(), 300., 120.).unwrap();
    let a = tube.lift(0.);
    let b = tube.lift(600.);
    let trip = space.trace(a, b).unwrap();
    assert!(trip.faces.len() >= 2);
    assert!(trip.end.abs_diff_eq(a, 1e-8));
    let back = space.trace(trip.end, trip.transform * a).unwrap();
    assert!((back.transform * trip.transform).abs_diff_eq(DMat4::IDENTITY, 1e-8));
    for x in [-0.1, 0., 100., 300., 300.1] {
        let v = DVec3::new(x, 2., -3.);
        assert!(tube.coordinates(tube.embed(v)).abs_diff_eq(v, 1e-8));
        assert!(is_frame(tube.frame(v)));
        assert!(
            (space.generator() * tube.frame(v)).abs_diff_eq(tube.frame(v + DVec3::X * 300.), 1e-8)
        );
    }
}

#[test]
fn neighbourhood_is_equivariant_and_fails_closed() {
    let space = domain();
    let g = space.generator();
    assert!(space.representative(DVec4::NAN).is_err());
    assert!(space.nearby(DVec4::X, 2., 1., 1).is_err());
    let a = space.nearby(DVec4::X, 1., 1., 1024).unwrap();
    let b = space.nearby(g * DVec4::X, 1., 1., 1024).unwrap();
    assert!(a.len() > 1 && a.len() == b.len());
    for lift in a {
        assert!(b.iter().any(|h| h.abs_diff_eq(g * lift, 1e-7)));
    }
}

#[test]
fn catalog_round_trip() {
    use hue_math::asset::*;
    let assets = catalog(bundled()).unwrap();
    let index: serde_json::Value =
        serde_json::from_slice(&std::fs::read(bundled().join("index.json")).unwrap()).unwrap();
    let oriented = index["orientable"].as_array().unwrap();
    let reversed = index["nonorientable"].as_array().unwrap();
    assert_eq!(assets.len(), oriented.len() + reversed.len());
    for (i, (asset, name)) in assets
        .iter()
        .zip(oriented.iter().chain(reversed))
        .enumerate()
    {
        assert_eq!(asset.meta.extra["snappy_name"], *name);
        assert_eq!(asset.meta.orientable, i < oriented.len());
    }
    for a in assets {
        let space = Domain::from_asset(&a).unwrap();
        let rebuilt =
            Asset::from_pairings(a.meta.clone(), &space.pairings().collect::<Vec<_>>()).unwrap();
        assert_eq!(space.face_count(), rebuilt.faces.len());
        assert!(space.contains(DVec4::X));
        let temp =
            std::env::temp_dir().join(format!("hue-{}-{}.json", std::process::id(), space.id));
        a.save(&temp).unwrap();
        let loaded = Asset::load(&temp).unwrap();
        std::fs::remove_file(&temp).unwrap();
        assert_eq!(loaded.meta.id, a.meta.id);
        assert_eq!(loaded.meta.extra, a.meta.extra);
        assert_eq!(loaded.generators.len(), a.generators.len());
        Domain::from_asset(&loaded).unwrap();
    }
}

#[test]
fn free_flight_and_turn() {
    use hue_math::motion::*;
    let space = domain();
    let mut pose = Pose {
        velocity: DVec3::X * 3.,
        ..Default::default()
    };
    pose.turn(glam::DQuat::from_rotation_y(0.8)).unwrap();
    assert!(tangent(pose.frame, pose.velocity).abs_diff_eq(DVec4::Y * 3., 1e-10));
    let home = pose.frame;
    let mut crossed = 0;
    for _ in 0..240 {
        crossed += pose.advance(&space, 8., 1. / 60.).unwrap().faces.len();
    }
    assert!(crossed > 0);
    pose.velocity *= -1.;
    for _ in 0..240 {
        pose.advance(&space, 8., 1. / 60.).unwrap();
    }
    assert!(pose.frame.abs_diff_eq(home, 1e-8));
}

#[test]
fn census_names_are_not_paths() {
    use hue_math::asset::census_id;
    assert_eq!(census_id("m003(-3,1)").unwrap(), "m003_-3_1");
    for name in ["", "../outside", r"C:\map", "m003(-3, 1)", "/tmp"] {
        assert!(census_id(name).is_err());
    }
}
