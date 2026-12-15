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

//! Spatial emitters share the same lift set as mesh projection.
use crate::projection::{HyperView, SpatialFrame, klein};
use bevy::{
    math::{DMat4, DVec3},
    prelude::*,
};
use hue_math::{motion::tangent, quotient::dot};
use std::collections::HashMap;

#[derive(Component, Clone)]
#[require(Transform, Visibility)]
pub enum Emitter {
    Point(PointLight),
    Spot(SpotLight),
    /// Ideal boundary source in the observer chart. Incident illumination
    /// is normalized at the observer. This is a local sky convention.
    Sky(DirectionalLight),
}

impl Emitter {
    pub(crate) fn reach(&self) -> f64 {
        f64::from(match self {
            Self::Point(l) => l.range,
            Self::Spot(l) => l.range,
            Self::Sky(_) => 0.,
        })
    }
}

#[derive(Component)]
pub struct LightImage(pub Entity);

/// Differential of the projective divide, applied to a tangent direction.
pub fn project_direction(frame: DMat4, v: DVec3) -> Vec3 {
    let p = frame.x_axis;
    let u = tangent(frame, v);
    let q = u - p * (u.x / p.x);
    DVec3::new(q.y, q.z, q.w).normalize_or_zero().as_vec3()
}

pub(crate) type Lamps<'w, 's> = Query<
    'w,
    's,
    (
        Entity,
        &'static Emitter,
        &'static Transform,
        &'static Visibility,
        Option<&'static SpatialFrame>,
    ),
>;

#[derive(Default)]
pub(crate) struct LightPool(HashMap<Entity, Vec<Entity>>);
impl LightPool {
    pub fn clear(&mut self, commands: &mut Commands) {
        for (_, images) in self.0.drain() {
            for image in images {
                commands.entity(image).despawn();
            }
        }
    }

    pub fn sync(
        &mut self,
        commands: &mut Commands,
        view: &HyperView,
        cells: &[DMat4],
        lamps: &Lamps,
        curved: bool,
    ) {
        self.0.retain(|e, images| {
            if lamps.contains(*e) {
                return true;
            }
            for id in images.drain(..) {
                commands.entity(id).despawn();
            }
            false
        });
        let inverse = hue_math::quotient::inverse(view.eye);
        for (e, light, tr, visibility, basis) in lamps {
            let pool = self.0.entry(e).or_default();
            if let Emitter::Sky(sun) = light {
                if *visibility == Visibility::Hidden {
                    for id in pool.drain(..) {
                        commands.entity(id).despawn();
                    }
                    continue;
                }
                if pool.is_empty() {
                    pool.push(commands.spawn(LightImage(e)).id());
                }
                for id in pool.drain(1..) {
                    commands.entity(id).despawn();
                }
                let mut entity = commands.entity(pool[0]);
                entity.remove::<SpotLight>();
                if curved {
                    let direction = tr.rotation * Vec3::Z;
                    let c = sun.color.to_linear();
                    let power = Vec3::new(c.red, c.green, c.blue) * sun.illuminance;
                    let radius = view.radius as f32;
                    entity.remove::<DirectionalLight>().insert((
                        Transform::from_translation(direction * radius),
                        crate::gpu::Radiant([
                            Vec4::new(1., direction.x, direction.y, direction.z),
                            power.extend(-1.),
                            Vec4::ZERO,
                            Vec4::new(-1., -1., 0., if sun.shadow_maps_enabled { 1. } else { 0. }),
                        ]),
                    ));
                    if sun.shadow_maps_enabled {
                        entity.insert(PointLight {
                            intensity: 0.,
                            range: radius * 2.01,
                            shadow_maps_enabled: true,
                            ..default()
                        });
                    } else {
                        entity.remove::<PointLight>();
                    }
                } else {
                    entity
                        .remove::<PointLight>()
                        .remove::<crate::gpu::Radiant>()
                        .insert((*tr, *sun));
                }
                continue;
            }
            let frame = view.frame_at(basis, tr.translation.as_dvec3());
            let mut count = 0;
            if *visibility != Visibility::Hidden
                && let Ok((center, fold)) = view.domain.representative(frame.x_axis)
            {
                for &cell in cells {
                    let cosh = -dot(view.eye.x_axis, cell * center);
                    let reach = light.reach();
                    if cosh >= ((view.range + reach) / view.radius).cosh() {
                        continue;
                    }
                    let relative = inverse * cell * fold * frame;
                    let mut image =
                        Transform::from_translation(klein(relative.x_axis, view.radius));
                    if matches!(light, Emitter::Spot(_)) {
                        let forward =
                            project_direction(relative, (tr.rotation * Vec3::NEG_Z).as_dvec3());
                        let up = project_direction(relative, (tr.rotation * Vec3::Y).as_dvec3());
                        image = image.looking_to(forward, up);
                    }
                    if pool.len() == count {
                        pool.push(commands.spawn(LightImage(e)).id())
                    }
                    let mut entity = commands.entity(pool[count]);
                    entity.remove::<DirectionalLight>().insert(image);
                    let fade = if view.fade_start.is_some() {
                        view.fade((view.radius * cosh.max(1.).acosh() - reach).max(0.))
                    } else {
                        1.
                    };
                    if curved {
                        let (color, flux, radius, outer, inner, shadows) = match light {
                            Emitter::Sky(_) => unreachable!(),
                            Emitter::Point(l) => (
                                l.color,
                                l.intensity,
                                l.radius,
                                -1.,
                                -1.,
                                l.shadow_maps_enabled,
                            ),
                            Emitter::Spot(l) => (
                                l.color,
                                l.intensity,
                                l.radius,
                                l.outer_angle.cos(),
                                l.inner_angle.cos(),
                                l.shadow_maps_enabled,
                            ),
                        };
                        let axis = tangent(relative, (tr.rotation * Vec3::NEG_Z).as_dvec3());
                        let c = color.to_linear();
                        let intensity = flux * fade
                            / (2. * std::f32::consts::PI * (1. - 0.5 * (inner + outer)).max(1e-6));
                        entity.insert(crate::gpu::Radiant([
                            relative.x_axis.as_vec4(),
                            (Vec3::new(c.red, c.green, c.blue) * intensity).extend(reach as f32),
                            axis.as_vec4(),
                            Vec4::new(
                                outer,
                                inner,
                                radius.max(0.01).powi(2),
                                if shadows { 1. } else { 0. },
                            ),
                        ]));
                        entity.remove::<SpotLight>();
                        if shadows {
                            entity.insert(PointLight {
                                intensity: 0.0,
                                range: reach as f32,
                                shadow_maps_enabled: true,
                                ..default()
                            });
                        } else {
                            entity.remove::<PointLight>();
                        }
                        count += 1;
                        continue;
                    }
                    entity.remove::<crate::gpu::Radiant>();
                    match light {
                        Emitter::Sky(_) => unreachable!(),
                        Emitter::Point(l) => {
                            let mut l = *l;
                            l.intensity *= fade;
                            entity.remove::<SpotLight>().insert(l);
                        }
                        Emitter::Spot(l) => {
                            let mut l = *l;
                            l.intensity *= fade;
                            entity.remove::<PointLight>().insert(l);
                        }
                    }
                    count += 1;
                }
            }
            for id in pool.drain(count..) {
                commands.entity(id).despawn();
            }
        }
    }
}
