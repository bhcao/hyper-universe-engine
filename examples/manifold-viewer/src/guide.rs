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

//! The overview uses a scaled Klein model. Interior views draw the same
//! edges in the observer chart, where geodesics are straight lines.
use super::{CameraRig, Mode, R, Viewer, cell::lift};
use bevy::{math::DVec3, prelude::*};
use hue_render::{gpu::ProjectionStats, projection::klein};

const CYAN: Color = Color::srgb_u8(74, 229, 221);
const GOLD: Color = Color::srgb_u8(255, 181, 89);
const TEXT: Color = Color::srgb_u8(227, 236, 244);
const MUTED: Color = Color::srgb_u8(151, 177, 203);

#[derive(Component)]
pub enum Label {
    Header,
    Title,
    Data,
    Step,
    Hint,
    Keys,
    Stats,
}

pub fn setup(mut commands: Commands, mut config: ResMut<GizmoConfigStore>) {
    config.config_mut::<DefaultGizmoConfigGroup>().0.line.width = 1.6;
    let mut camera = commands.spawn((Camera3d::default(), CameraRig::default()));
    if !std::env::args().any(|arg| arg == "--no-hiz") {
        camera.insert((
            bevy::core_pipeline::prepass::DepthPrepass,
            bevy::render::occlusion_culling::OcclusionCulling,
        ));
    }
    camera.with_children(|c| {
        c.spawn((
            Headlamp,
            SpotLight {
                intensity: 75000.,
                range: 12.,
                ..default()
            },
            Visibility::Hidden,
        ));
    });
    for (label, y, size, color) in [
        (Label::Header, 32., 15., CYAN),
        (Label::Title, 64., 36., TEXT),
        (Label::Data, 121., 17., MUTED),
        (Label::Step, 242., 21., TEXT),
        (Label::Hint, 285., 16., MUTED),
        (Label::Stats, 440., 15., GOLD),
        (Label::Keys, -25., 16., TEXT),
    ] {
        commands.spawn((
            label,
            Text::default(),
            TextColor(color),
            TextFont::from_font_size(size),
            Node {
                position_type: PositionType::Absolute,
                left: px(32),
                top: if y >= 0. { px(y) } else { Val::Auto },
                bottom: if y < 0. { px(-y) } else { Val::Auto },
                padding: UiRect::all(px(8)),
                ..default()
            },
            BackgroundColor(Color::srgba(0.031, 0.067, 0.118, 0.85)),
        ));
    }
}

// Keep the guide legible at different window and display scales.
pub fn scale(
    window: Single<&Window>,
    mut ui: ResMut<UiScale>,
    mut config: ResMut<GizmoConfigStore>,
) {
    let factor = (window.height() / 760.)
        .min(window.width() / 1240.)
        .clamp(0.55, 3.);
    if (ui.0 - factor).abs() > 0.001 {
        ui.0 = factor;
        config.config_mut::<DefaultGizmoConfigGroup>().0.line.width = 1.6 * factor;
    }
}

#[derive(Component)]
pub struct Headlamp;

pub fn draw(
    mut gizmos: Gizmos,
    (viewer, metrics): (Res<Viewer>, Res<crate::metrics::Metrics>),
    rig: Single<&CameraRig>,
    mut labels: Query<(&Label, &mut Text, &mut Visibility), Without<Headlamp>>,
    mut lamp: Single<&mut Visibility, With<Headlamp>>,
    (stats, visibility_stats): (
        Option<Res<ProjectionStats>>,
        Res<hue_render::projection::VisibilityStats>,
    ),
    cpu: Option<Res<hue_render::projection::CpuProjection>>,
) {
    let v = &*viewer;
    let cell = v.cell();
    let selected = &cell.faces[v.face];
    let atlas = v.mode == Mode::Cell;
    lamp.set_if_neq(if !atlas && v.lights & 8 != 0 {
        Visibility::Inherited
    } else {
        Visibility::Hidden
    });
    let eye = rig.resolve(R).unwrap().0.inverse();
    let exit = selected.center();
    let entry = selected.mapped(exit);
    // Aim between the two faces so both outlines are visible on selection.
    let forward = (exit.normalize() + entry.normalize())
        .as_vec3()
        .try_normalize()
        .unwrap_or(Vec3::Z);
    let rotation = Quat::from_rotation_x(v.orbit.y + 0.12)
        * Quat::from_rotation_y(v.orbit.x + 0.08)
        * Quat::from_rotation_arc(forward, Vec3::Z);
    let interior = v.mode == Mode::Cross && v.hud;
    if atlas || v.wire {
        let project = |p: DVec3| {
            if atlas {
                Vec3::new(1.24, 0.1, -6.) + rotation * p.as_vec3() * (2.18 / cell.extent as f32)
            } else {
                klein(eye * lift(p), R)
            }
        };
        diagram(&mut gizmos, v, project, atlas, false);
    }
    if interior {
        // Camera-relative miniature, just beyond the near plane.
        let project = |p: DVec3| {
            let xy =
                Vec3::new(1.02, 0.59, 0.) + rotation * p.as_vec3() * (0.26 / cell.extent as f32);
            rig.rotation * (Vec3::NEG_Z + xy * (rig.fov_y * 0.5).tan()) * 0.09
        };
        diagram(&mut gizmos, v, project, true, true);
    }
    let flipped = selected.fold.determinant() < 0.;
    let (step, hint, keys) = match v.mode {
        Mode::Cell => (
            "01    Paired faces",
            "Leave through cyan and return\nthrough gold. The short marks\nshow which corners match.\n\nPress 2 to follow this path.",
            "Arrows   Rotate      Space   Trace path      , .   Pair",
        ),
        Mode::Cross => (
            "02    Through the seam",
            "Watch the dot on the inset.\nAt 50% it leaves cyan and\nreturns through gold.\n\nAt 100% you are back at the\nstart with a different frame.",
            "Space   Play / pause      Left / Right   Scrub      G   Edges",
        ),
        Mode::Fly => (
            "03    Repeated images",
            "There is just one gate. Look for\nits gold tip in other directions.\nEach image is the same object.\n\n4-7   Lights     L   Lighting     C   Chase",
            "WASD   Fly      Q E   Down / up      Arrows   Look      G   Edges",
        ),
    };
    for (label, mut text, mut visibility) in &mut labels {
        visibility.set_if_neq(if v.hud {
            Visibility::Inherited
        } else {
            Visibility::Hidden
        });
        if !v.hud {
            continue;
        }
        let value = match label {
            Label::Header => format!(
                "HUE    /    MANIFOLDS      {:02}   /   {:02}",
                v.map + 1,
                v.maps.len()
            ),
            Label::Title => cell.name.clone(),
            Label::Data => format!(
                "{}     /     {} faces\nVolume   {:.5}   (R = 1)\n\nFace {:02}   ->   {:02}      {}",
                if cell.domain.orientable {
                    "Orientable"
                } else {
                    "Nonorientable"
                },
                cell.faces.len(),
                cell.volume,
                v.face + 1,
                selected.mate + 1,
                if flipped { "Reversing" } else { "Preserving" }
            ),
            Label::Step => step.into(),
            Label::Hint => hint.into(),
            Label::Keys => format!(
                "1  Cell     2  Cross     3  Fly       [ ]  Map       R  Reset     Z X  Zoom     F3  Stats     H  Hide\n{keys}"
            ),
            Label::Stats => {
                let mut line = match v.mode {
                    Mode::Cell => {
                        let end = selected.passage(1.);
                        let change = if flipped {
                            "Handedness reversed".to_owned()
                        } else {
                            let trace = end.y_axis.y + end.z_axis.z + end.w_axis.w;
                            format!(
                                "Frame rotation   {:.1} deg",
                                ((trace - 1.) * 0.5).clamp(-1., 1.).acos().to_degrees()
                            )
                        };
                        let length = 2. * R * selected.center().length().atanh();
                        format!("Loop length      {length:.2} m\n{change}")
                    }
                    Mode::Cross => format!(
                        "{:3.0}%    /    {}    /    {}",
                        v.progress * 100.,
                        if v.playing { "Playing" } else { "Paused" },
                        if rig.anchor.determinant() < 0. {
                            "Reflected"
                        } else {
                            "Right-handed"
                        }
                    ),
                    Mode::Fly => format!(
                        "{} crossings    /    {}",
                        v.crossings,
                        if rig.anchor.determinant() < 0. {
                            "Reflected"
                        } else {
                            "Right-handed"
                        }
                    ),
                };
                if v.debug {
                    line += &format!(
                        "\n{} shared meshes / {} MDI sets\n{} us CPU / {} cover hits\n{}\n{:.1} lights per cluster",
                        visibility_stats.shared_meshes,
                        metrics.sets(),
                        visibility_stats.projection_us,
                        visibility_stats.cache_hits,
                        metrics.timing(),
                        stats.as_ref().map_or(0., |s| s.mean_lights)
                    );
                    line += &format!(
                        "\n{} cells / {} portals skipped\n{} nodes / {} LOD skips",
                        visibility_stats.cells,
                        visibility_stats.portals_rejected,
                        visibility_stats.nodes,
                        visibility_stats.lod_rejected
                    );
                    line += &format!(
                        "\n{}   /   {}   /   mask {:04b}\n{} mesh images   /   {} light images",
                        if cpu.is_some() { "CPU" } else { "GPU" },
                        if v.curved && cpu.is_none() {
                            "Curved"
                        } else {
                            "Projected"
                        },
                        v.lights,
                        stats.as_ref().map_or(0, |s| s.images),
                        stats.as_ref().map_or(0, |s| s.light_images)
                    );
                }
                line
            }
        };
        if text.0 != value {
            text.0 = value;
        }
    }
}

fn diagram(
    gizmos: &mut Gizmos,
    v: &Viewer,
    project: impl Fn(DVec3) -> Vec3,
    model: bool,
    mini: bool,
) {
    let cell = v.cell();
    let selected = &cell.faces[v.face];
    let center = project(DVec3::ZERO);
    for (i, face) in cell.faces.iter().enumerate() {
        let color = if i == v.face {
            CYAN
        } else if i == selected.mate {
            GOLD
        } else {
            Color::srgb_u8(55, 91, 124)
        };
        let highlighted = i == v.face || i == selected.mate;
        let mut a = project(*face.vertices.last().unwrap());
        let origin = project(face.center());
        for &vertex in &face.vertices {
            let b = project(vertex);
            gizmos.line(a, b, color);
            if highlighted && model && !mini {
                for j in 1..30 {
                    let t = j as f32 / 30.;
                    gizmos.line(origin.lerp(a, t), origin.lerp(b, t), color.with_alpha(0.19));
                }
            }
            a = b;
        }
    }
    // Matching off-centre notches show the twist of the face identification.
    let p = selected.center();
    let notch = p.lerp(selected.vertices[0], 0.74);
    for (point, mark, color) in [
        (p, notch, CYAN),
        (selected.mapped(p), selected.mapped(notch), GOLD),
    ] {
        let tip = project(point);
        gizmos.line(tip, project(mark), color);
        if model {
            for j in 0..14 {
                let t = j as f32 / 14.;
                gizmos.line(center.lerp(tip, t), center.lerp(tip, t + 0.035), color);
            }
        }
    }
    if model {
        // A traveller leaving through the cyan face reappears at the gold one.
        let point = selected.passage(v.progress).x_axis;
        let pos = DVec3::new(point.y, point.z, point.w) / point.x;
        let color = if v.progress <= 0.5 { CYAN } else { GOLD };
        gizmos.sphere(project(pos), if mini { 0.0016 } else { 0.065 }, color);
        if !mini {
            gizmos.sphere(center, 0.04, TEXT);
        }
    }
}
