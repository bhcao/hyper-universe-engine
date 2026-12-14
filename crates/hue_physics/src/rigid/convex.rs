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

//! Convex contact generation in a common Klein chart.
use glam::{DMat4, DVec3, DVec4};
use hue_math::{
    is_frame, log,
    motion::components,
    quotient::{distance, dot},
};
use parry3d_f64::{
    na::{Isometry3, Point3},
    query::{ContactManifold, DefaultQueryDispatcher, PersistentQueryDispatcher},
    shape::{Ball, ConvexPolyhedron, Shape, Triangle},
    transformation::try_convex_hull,
};
use std::sync::Arc;

#[derive(Clone)]
pub struct Convex {
    geometry: Geometry,
    extent: f64,
    pub friction: f64,
    pub restitution: f64,
}

#[derive(Clone)]
enum Geometry {
    Poly(Arc<(ConvexPolyhedron, Vec<[u32; 3]>)>),
    Ball(f64),
    Face([DVec3; 3]),
}

impl Convex {
    fn new(geometry: Geometry, extent: f64) -> Self {
        Self {
            geometry,
            extent,
            friction: 0.6,
            restitution: 0.,
        }
    }

    /// Geodesic radius in metres. The sphere is exact in its own Klein chart.
    pub fn sphere(radius: f64) -> Result<Self, String> {
        if !(radius > 0. && radius.is_finite()) {
            return Err("invalid sphere radius".into());
        }
        Ok(Self::new(Geometry::Ball(radius), 0.))
    }

    /// Approximate a centred Y-axis capsule by sampling geodesic caps.
    /// This uses the world's curvature radius and metres, not a foot pose.
    pub fn capsule(size: crate::Capsule, r: f64, segments: u32) -> Result<Self, String> {
        if !size.valid()
            || size.radius <= 0.
            || !r.is_finite()
            || r <= 0.
            || !(4..=256).contains(&segments)
        {
            return Err("invalid capsule or tessellation".into());
        }
        let offset = size.height * 0.5 - size.radius;
        if offset == 0. {
            return Self::sphere(size.radius);
        }
        let mut points = Vec::new();
        let rings = segments.div_ceil(4);
        for sign in [-1., 1.] {
            let cap = hue_math::motion::boost(DVec3::Y * (offset * sign), r)?;
            for ring in 0..=rings {
                let angle = std::f64::consts::FRAC_PI_2 * f64::from(ring) / f64::from(rings);
                let (y, xz) = angle.sin_cos();
                for i in 0..if ring == rings { 1 } else { segments } {
                    let (x, z) =
                        (std::f64::consts::TAU * f64::from(i) / f64::from(segments)).sin_cos();
                    let q =
                        hue_math::exp(cap, DVec3::new(x * xz, y * sign, z * xz) * size.radius, r);
                    points.push(DVec3::new(q.y, q.z, q.w) * (r / q.x));
                }
            }
        }
        let shape = Self::hull(&points)?;
        shape.radius(r)?;
        Ok(shape)
    }

    pub(crate) fn triangle(points: [DVec3; 3], extent: f64) -> Self {
        Self::new(Geometry::Face(points), extent)
    }

    pub(crate) fn cast_hull(&self, r: f64) -> crate::hull::Hull {
        use crate::hull::Hull;
        match &self.geometry {
            Geometry::Poly(poly) => Hull::Planes(
                poly.0
                    .faces()
                    .iter()
                    .map(|face| {
                        let shape = &poly.0;
                        let i = shape.vertices_adj_to_face()[face.first_vertex_or_edge as usize];
                        let normal = DVec3::from_slice(face.normal.as_slice());
                        let point = shape.points()[i as usize];
                        (
                            normal,
                            normal.dot(DVec3::from_slice(point.coords.as_slice())),
                        )
                    })
                    .collect(),
            ),
            Geometry::Ball(radius) => Hull::Sphere(r * (radius / r).tanh()),
            Geometry::Face(_) => unreachable!("mesh triangles use their own edge planes"),
        }
    }

    pub fn cuboid(bounds: crate::Solid) -> Result<Self, String> {
        if !bounds.min.cmplt(bounds.max).all() {
            return Err("invalid box".into());
        }
        let points: [_; 8] = std::array::from_fn(|i| {
            DVec3::from_array(std::array::from_fn(|k| {
                if i & (1 << k) == 0 {
                    bounds.min[k]
                } else {
                    bounds.max[k]
                }
            }))
        });
        Self::hull(&points)
    }

    /// Vertices are body-local Klein coordinates in metres. Interior points are allowed.
    pub fn hull(vertices: &[DVec3]) -> Result<Self, String> {
        if vertices.len() < 4 || vertices.iter().any(|v| !v.is_finite()) {
            return Err("expected finite 3D hull vertices".into());
        }
        let points: Vec<_> = vertices
            .iter()
            .map(|v| Point3::from(v.to_array()))
            .collect();
        let (points, triangles) = try_convex_hull(&points).map_err(|_| "invalid convex hull")?;
        let extent = points.iter().map(|v| v.coords.norm()).fold(0., f64::max);
        let volume6: f64 = triangles
            .iter()
            .map(|tri| {
                let [a, b, c] = tri.map(|i| points[i as usize] - points[0]);
                a.dot(&b.cross(&c))
            })
            .sum();
        if !volume6.is_finite() || volume6.abs() <= f64::EPSILON * extent.powi(3) {
            return Err("hull must enclose a volume".into());
        }
        let shape = ConvexPolyhedron::from_convex_mesh(points, &triangles)
            .ok_or("invalid hull topology")?;
        Ok(Self::new(
            Geometry::Poly(Arc::new((shape, triangles))),
            extent,
        ))
    }

    pub(crate) fn radius(&self, r: f64) -> Result<f64, String> {
        if !(r.is_finite()
            && r > self.extent
            && self.friction.is_finite()
            && self.friction >= 0.
            && (0.0..=1.0).contains(&self.restitution))
        {
            return Err("invalid material or hull outside Klein chart".into());
        }
        if let Geometry::Ball(radius) = self.geometry {
            if (radius / r).tanh() >= 1. {
                return Err("sphere exceeds chart precision".into());
            }
            return Ok(radius);
        }
        Ok(r * (self.extent / r).atanh())
    }

    /// Both frames must already be in the same lift. Positive separation denotes a gap.
    pub fn contacts(
        &self,
        other: &Self,
        frames: [DMat4; 2],
        r: f64,
        margin: f64,
    ) -> Result<Vec<Contact>, String> {
        let [a, b] = frames;
        let range = self.radius(r)? + other.radius(r)? + margin;
        if !(margin >= 0. && margin.is_finite() && is_frame(a) && is_frame(b)) {
            return Err("invalid contact query".into());
        }
        if distance(r, a.x_axis, b.x_axis) > range {
            return Ok(Vec::new());
        }
        self.manifold(other, frames, r, margin)
    }

    // Internal broad phase already validated the shapes and bounding spheres.
    pub(super) fn manifold(
        &self,
        other: &Self,
        frames: [DMat4; 2],
        r: f64,
        margin: f64,
    ) -> Result<Vec<Contact>, String> {
        let [a, b] = frames;
        // A sphere is a Euclidean ball only in its own chart. Swap the
        // order when necessary, restoring the public A-to-B convention.
        if let Geometry::Ball(rb) = other.geometry {
            if let Geometry::Ball(ra) = self.geometry {
                let delta = log(a, b.x_axis, r);
                let direction = delta.try_normalize().unwrap_or(DVec3::X);
                let separation = delta.length() - ra - rb;
                let point = hue_math::exp(a, direction * (ra + 0.5 * separation), r);
                let normal = hue_math::motion::tangent(hue_math::transport(a, point), direction);
                return Ok(vec![Contact {
                    point,
                    normal,
                    separation,
                    arms: frames.map(|f| log(f, point, r)),
                }]);
            }
            let mut points = other.manifold(self, [b, a], r, margin)?;
            for hit in &mut points {
                hit.arms.swap(0, 1);
                hit.normal = -hit.normal;
            }
            return Ok(points);
        }
        let ball;
        let first: &dyn Shape = match &self.geometry {
            Geometry::Poly(poly) => &poly.0,
            Geometry::Ball(radius) => {
                ball = Ball::new(r * (radius / r).tanh());
                &ball
            }
            Geometry::Face(_) => return Err("a static face cannot initiate contact".into()),
        };
        let project = |v: DVec3| {
            let q = b * DVec4::new(r, v.x, v.y, v.z);
            Point3::from((components(a, q) * (-r / dot(a.x_axis, q))).to_array())
        };
        let poly;
        let face;
        let projected: &dyn Shape = match &other.geometry {
            Geometry::Face(points) => {
                let [x, y, z] = points.map(project);
                face = Triangle::new(x, y, z);
                &face
            }
            Geometry::Poly(data) => {
                let (shape, indices) = data.as_ref();
                // Projective changes preserve incidences. Reflections reverse winding.
                let points = shape
                    .points()
                    .iter()
                    .map(|v| project(DVec3::from_slice(v.coords.as_slice())))
                    .collect();
                let flipped;
                let triangles = if a.determinant() * b.determinant() < 0. {
                    flipped = indices
                        .iter()
                        .map(|&[i, j, k]| [i, k, j])
                        .collect::<Vec<_>>();
                    &flipped[..]
                } else {
                    indices
                };
                poly = ConvexPolyhedron::from_convex_mesh(points, triangles)
                    .ok_or("degenerate projected hull")?;
                &poly
            }
            Geometry::Ball(_) => unreachable!(),
        };
        let mut patches: Vec<ContactManifold<(), ()>> = Vec::new();
        DefaultQueryDispatcher
            .contact_manifolds(
                &Isometry3::identity(),
                first,
                projected,
                margin,
                &mut patches,
                &mut None,
            )
            .map_err(|_| "unsupported convex manifold")?;
        let mut result = Vec::new();
        for patch in patches {
            let n = DVec3::from_slice(patch.local_n1.as_slice());
            for hit in patch.points {
                let lift = |v: Point3<f64>| {
                    let q = DVec4::new(r, v.x, v.y, v.z);
                    a * (q / (-dot(q, q)).sqrt())
                };
                let x = lift(hit.local_p1);
                let y = lift(hit.local_p2);
                let separation = hit.dist.signum() * distance(r, x, y);
                if separation > margin {
                    continue;
                }
                let mid = x + y;
                let point = mid / (-dot(mid, mid)).sqrt();
                // Lift the covector of the separating plane through the midpoint.
                let normal = a * DVec4::new(
                    n.dot(components(a, point)) / -dot(a.x_axis, point),
                    n.x,
                    n.y,
                    n.z,
                );
                let normal = normal / dot(normal, normal).sqrt();
                let arms = frames.map(|f| log(f, point, r));
                if !normal.is_finite()
                    || !separation.is_finite()
                    || !arms.iter().all(|v| v.is_finite())
                {
                    return Err("unstable convex contact".into());
                }
                result.push(Contact {
                    point,
                    normal,
                    arms,
                    separation,
                });
            }
        }
        Ok(result)
    }
}

/// Point and A-to-B unit tangent normal in the caller's cover, local log-map arms in metres.
#[derive(Clone, Copy, Debug)]
pub struct Contact {
    pub point: DVec4,
    pub normal: DVec4,
    pub arms: [DVec3; 2],
    pub separation: f64,
}
