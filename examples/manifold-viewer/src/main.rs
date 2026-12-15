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

//! Inspect one fundamental cell, cross a paired face, then fly freely.
mod cell;
mod guide;
mod metrics;
mod scene;

use bevy::{
    math::{DQuat, DVec3},
    prelude::*,
};
use bevy_fairy::{DebugCommandInfo, DebugCommandsAppExt};
use cell::Cell;
use hue_math::{
    asset::{bundled, catalog},
    motion::{Pose, boost},
};
use hue_physics::{Body, Capsule, Scene};
use hue_render::{
    camera::Observer as CameraRig,
    projection::{CpuProjection, HyperView, ProjectionPlugin},
};
use scene::Exhibit;
use serde_json::{Value, json};

const R: f64 = 18.;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Mode {
    Cell,
    Cross,
    Fly,
}
impl Mode {
    fn parse(s: &str) -> Result<Self, String> {
        match s {
            "cell" => Ok(Self::Cell),
            "cross" => Ok(Self::Cross),
            "fly" => Ok(Self::Fly),
            _ => Err("expected cell, cross or fly".into()),
        }
    }
}

#[derive(Resource)]
struct Viewer {
    maps: Vec<Cell>,
    map: usize,
    face: usize,
    mode: Mode,
    orbit: Vec2,
    progress: f64,
    playing: bool,
    body: Body,
    crossings: usize,
    lights: u8,
    shadows: bool,
    curved: bool,
    fast: bool,
    culling: bool,
    clustered: bool,
    wire: bool,
    chase: bool,
    hud: bool,
    debug: bool,
    zoom: f32,
}

impl Viewer {
    fn cell(&self) -> &Cell {
        &self.maps[self.map]
    }
    fn view(&self) -> HyperView {
        let range = if self.fast { 16. } else { 25. };
        let mut view = HyperView::new(self.cell().domain.clone(), R, range, |p| {
            boost(p, R).unwrap()
        });
        view.fade_start = Some(range - 3.);
        view.curved_lighting = self.curved;
        if self.fast {
            view.min_irradiance = 1.;
        }
        view
    }

    fn reset(&mut self, mode: Mode) {
        self.mode = mode;
        self.progress = 0.;
        self.playing = mode == Mode::Cross;
        self.body.pose = Pose::default();
        if mode == Mode::Fly {
            self.body.pose.frame = boost(DVec3::Z * 3.4, R).unwrap();
            self.body.pose.turn(DQuat::from_rotation_y(0.20)).unwrap();
        }
        self.orbit = Vec2::ZERO;
        self.zoom = 1.;
        self.crossings = 0;
    }

    fn select(&mut self, map: usize) {
        self.map = map;
        self.face = self.cell().first_face();
        self.reset(self.mode);
    }
}

fn main() -> Result<(), String> {
    let maps = catalog(bundled())?
        .iter()
        .map(Cell::new)
        .collect::<Result<Vec<_>, _>>()?;
    if maps.is_empty() {
        return Err("empty manifold catalog".into());
    }
    let mut viewer = Viewer {
        maps,
        map: 0,
        face: 0,
        mode: Mode::Cell,
        orbit: Vec2::ZERO,
        progress: 0.,
        playing: false,
        body: Body {
            pose: Pose::default(),
            shape: Capsule {
                radius: 0.2,
                height: 0.4,
            },
            restitution: 0.,
            friction: 0.,
        },
        crossings: 0,
        lights: 7,
        shadows: false,
        curved: true,
        fast: false,
        culling: true,
        clustered: true,
        wire: true,
        chase: false,
        hud: true,
        debug: false,
        zoom: 1.,
    };
    let args: Vec<_> = std::env::args().skip(1).collect();
    let flag = |key: &str| args.iter().any(|s| s == key);
    let value = |key: &str| args.windows(2).find(|p| p[0] == key).map(|p| p[1].as_str());
    let name = value("--map").unwrap_or(&viewer.maps[0].name);
    let index = viewer
        .maps
        .iter()
        .position(|m| m.name == name)
        .ok_or_else(|| format!("Unknown map {name}"))?;
    viewer.mode = Mode::parse(value("--mode").unwrap_or("cell"))?;
    viewer.select(index);
    viewer.fast = flag("--fast");
    viewer.curved = !flag("--projected") && !flag("--cpu");
    viewer.shadows = flag("--shadows");
    let mut app = App::new();
    if flag("--cpu") {
        app.insert_resource(CpuProjection);
    }
    app.add_plugins((
        DefaultPlugins.set(WindowPlugin {
            primary_window: Some(Window {
                title: "HUE  /  Manifold viewer".into(),
                resolution: bevy::window::WindowResolution::new(1240, 760)
                    .with_scale_factor_override(1.),
                ..default()
            }),
            ..default()
        }),
        ProjectionPlugin,
    ));
    metrics::install(&mut app);
    if flag("--fairy") {
        let command =
            DebugCommandInfo::new("viewer/view", "Inspect or select a manifold and viewpoint.")
                .params(concat!(
                    "Optional map name, mode (cell/cross/fly), face (1-based), ",
                    "progress (0..1), lights (0..15), curved, clustered, culling, debug and hud."
                ));
        app.add_plugins((
            bevy_fairy::DebuggerPlugin::default(),
            bevy::remote::http::RemoteHttpPlugin::default(),
        ))
        .add_debug_command(command, preview);
    }
    app.insert_resource(viewer.view())
        .insert_resource(viewer)
        .insert_resource(Exhibit {
            scene: Scene::new(R)?,
            map: usize::MAX,
        })
        .insert_resource(ClearColor(Color::srgb_u8(8, 17, 30)))
        .add_systems(Startup, guide::setup)
        .add_systems(
            Update,
            (
                guide::scale,
                controls,
                scene::rebuild,
                scene::visibility,
                navigate,
                guide::draw,
            )
                .chain(),
        )
        .run();
    Ok(())
}

fn controls(keys: Res<ButtonInput<KeyCode>>, time: Res<Time>, mut viewer: ResMut<Viewer>) {
    use KeyCode::*;
    let v = &mut *viewer;
    let dt = time.delta_secs().min(0.05);
    let axis = |a, b| (keys.pressed(a) as i32 - keys.pressed(b) as i32) as f32;
    let cycle = |prev, next, i: usize, n: usize| {
        if keys.just_pressed(next) {
            (i + 1) % n
        } else if keys.just_pressed(prev) {
            (i + n - 1) % n
        } else {
            i
        }
    };
    let map = cycle(BracketLeft, BracketRight, v.map, v.maps.len());
    if map != v.map {
        v.select(map);
    }
    let face = cycle(Comma, Period, v.face, v.cell().faces.len());
    if face != v.face {
        v.face = face;
        v.orbit = Vec2::ZERO;
        v.progress = 0.;
    }
    for (key, mode) in [
        (Digit1, Mode::Cell),
        (Digit2, Mode::Cross),
        (Digit3, Mode::Fly),
        (KeyR, v.mode),
    ] {
        if keys.just_pressed(key) {
            v.reset(mode);
        }
    }
    for (i, key) in [Digit4, Digit5, Digit6, Digit7].into_iter().enumerate() {
        if keys.just_pressed(key) {
            v.lights ^= 1 << i;
        }
    }
    if keys.just_pressed(KeyH) {
        v.hud = !v.hud;
    }
    if keys.just_pressed(F3) {
        v.debug = !v.debug;
    }
    if keys.just_pressed(F5) {
        v.clustered = !v.clustered;
    }
    if keys.just_pressed(F4) {
        v.culling = !v.culling;
    }
    if keys.just_pressed(KeyG) {
        v.wire = !v.wire;
    }
    if keys.just_pressed(KeyC) {
        v.chase = !v.chase;
    }
    if keys.just_pressed(KeyL) {
        v.curved = !v.curved;
    }
    v.zoom = (v.zoom * (dt * axis(KeyZ, KeyX)).exp()).clamp(0.55, 2.);
    let yaw = axis(ArrowLeft, ArrowRight);
    let pitch = axis(ArrowUp, ArrowDown);
    match v.mode {
        Mode::Cell => {
            v.orbit += Vec2::new(yaw, pitch) * dt * 1.4;
            if keys.just_pressed(Space) {
                v.playing = !v.playing;
            }
            if v.playing {
                v.progress = (v.progress + f64::from(dt) * 0.2) % 1.;
            }
        }
        Mode::Cross => {
            if keys.just_pressed(Space) {
                if v.progress >= 1. {
                    v.progress = 0.;
                }
                v.playing = !v.playing;
            }
            if yaw != 0. {
                v.playing = false;
            }
            let speed = if v.playing { 0.10 } else { -yaw * 0.35 };
            v.progress = (v.progress + f64::from(speed * dt)).clamp(0., 1.);
            if v.progress >= 1. {
                v.playing = false;
            }
        }
        Mode::Fly => {
            let pose = &mut v.body.pose;
            pose.turn(
                DQuat::from_rotation_y(f64::from(yaw * dt * 1.6))
                    * DQuat::from_rotation_x(f64::from(pitch * dt * 1.6)),
            )
            .unwrap();
            pose.velocity = Vec3::new(axis(KeyD, KeyA), axis(KeyE, KeyQ), axis(KeyS, KeyW))
                .as_dvec3()
                .normalize_or_zero()
                * 4.;
        }
    }
}

fn navigate(
    mut viewer: ResMut<Viewer>,
    time: Res<Time>,
    world: Res<Exhibit>,
    mut view: ResMut<HyperView>,
    mut rig: Single<&mut CameraRig>,
) {
    let v = &mut *viewer;
    view.curved_lighting = v.curved;
    view.culling = v.culling;
    view.clustered = v.clustered;
    let mut camera = CameraRig::default();
    match v.mode {
        Mode::Cell => {}
        Mode::Cross => {
            let face = &v.cell().faces[v.face];
            camera.anchor = face.passage(v.progress);
            camera.rotation = Transform::IDENTITY
                .looking_to(face.center().as_vec3(), Vec3::Y)
                .rotation;
        }
        Mode::Fly => {
            let dt = time.delta_secs_f64().min(0.05);
            if dt > 0. && v.body.pose.velocity != DVec3::ZERO {
                match world
                    .scene
                    .integrate(view.domain(), &mut v.body, DVec3::ZERO, dt)
                {
                    Ok(step) => v.crossings += step.crossings.len(),
                    Err(e) => warn!("{e}"),
                }
            }
            camera.anchor = v.body.pose.frame;
            if v.chase {
                camera.track_anchor = true;
                camera.offset = DVec3::new(0., 1., 3.);
            }
        }
    }
    camera.zoom(v.zoom);
    **rig = camera;
}

fn preview(
    In(config): In<Value>,
    mut viewer: ResMut<Viewer>,
    stats: Option<Res<hue_render::gpu::ProjectionStats>>,
    metrics: Res<metrics::Metrics>,
    visibility: Res<hue_render::projection::VisibilityStats>,
) -> Result<Value, String> {
    let v = &mut *viewer;
    let map = match config["map"].as_str() {
        Some(name) => v
            .maps
            .iter()
            .position(|c| c.name == name)
            .ok_or("unknown map")?,
        None => v.map,
    };
    let mode = config["mode"]
        .as_str()
        .map(Mode::parse)
        .transpose()?
        .unwrap_or(v.mode);
    let face = config["face"].as_u64().unwrap_or(if map == v.map {
        v.face + 1
    } else {
        v.maps[map].first_face() + 1
    } as u64);
    let lights = config["lights"].as_u64().unwrap_or(v.lights as u64);
    let t = config["progress"].as_f64();
    if face == 0
        || face > v.maps[map].faces.len() as u64
        || lights > 15
        || t.is_some_and(|x| !(0.0..=1.).contains(&x))
    {
        return Err("invalid face, lights or progress".into());
    }
    if map != v.map {
        v.select(map);
    }
    if mode != v.mode {
        v.reset(mode);
    }
    if face as usize != v.face + 1 {
        v.face = face as usize - 1;
        v.progress = 0.;
        v.orbit = Vec2::ZERO;
    }
    if let Some(t) = t {
        v.progress = t;
        v.playing = false;
    }
    v.lights = lights as u8;
    v.curved = config["curved"].as_bool().unwrap_or(v.curved);
    v.clustered = config["clustered"].as_bool().unwrap_or(v.clustered);
    v.debug = config["debug"].as_bool().unwrap_or(v.debug);
    v.culling = config["culling"].as_bool().unwrap_or(v.culling);
    v.hud = config["hud"].as_bool().unwrap_or(v.hud);
    let pair = &v.cell().faces[v.face];
    Ok(json!({
        "map": v.cell().name,
        "orientable": v.cell().domain.orientable,
        "mode": format!("{:?}", v.mode).to_lowercase(),
        "face": face,
        "mate": pair.mate + 1,
        "progress": v.progress,
        "crossings": v.crossings,
        "lights": v.lights,
        "hud": v.hud,
        "culling":v.culling,
        "clustered":v.clustered,
        "mean_lights":stats.as_ref().map(|s|s.mean_lights),
        "lights_loaded":stats.as_ref().map(|s|s.light_images),
        "multidraw_sets":metrics.sets(),
        "opaque_ms":metrics.opaque,
        "compute_ms":metrics.compute,
        "mesh_buffers":visibility.shared_meshes,
        "cache_hits":visibility.cache_hits,
        "cpu_us":visibility.projection_us as u64,
        "previous_gpu_images": stats.map(|s| s.images)
    }))
}
