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

//! Conservative visibility queries in the canonical lift.
use super::{HyperView, Source};
use bevy::{
    math::{DMat4, DVec4},
    prelude::*,
};
use hue_math::quotient::dot;
use std::collections::HashMap;

/// Attach to coincident HyperMesh entities with a shared radius in metres.
/// Each lift selects its own half-open projected diameter band in physical pixels.
#[derive(Component, Clone, Copy, PartialEq)]
pub struct ScreenLod {
    pub radius: f64,
    pub min: f64,
    pub max: f64,
}

#[derive(Resource, Default)]
pub struct VisibilityStats {
    pub cells: usize,
    pub cached_cells: usize,
    pub cache_hits: u64,
    pub refits: u64,
    pub rebuilds: u64,
    pub shared_meshes: usize,
    pub projection_us: u128,
    pub portals_rejected: usize,
    pub nodes: usize,
    pub tested: usize,
    pub visible: usize,
    pub lod_rejected: usize,
}

#[derive(Clone, Copy, PartialEq, Default)]
pub(super) struct Cone {
    planes: [DVec4; 4],
    focal: f64,
}

impl Cone {
    // Extrude the view toward each sun, retaining every possible caster.
    pub fn include_casters(&mut self, toward_light: Vec3) {
        for n in &mut self.planes {
            if n.yz().dot(toward_light.xy().as_dvec2()) + n.w * f64::from(toward_light.z) < 0. {
                *n = DVec4::ZERO;
            }
        }
    }
    pub fn camera(tr: &Transform, projection: &Projection, camera: &Camera) -> Self {
        let Projection::Perspective(p) = projection else {
            return Self::default();
        };
        if tr.translation != Vec3::ZERO || tr.scale != Vec3::ONE {
            return Self::default();
        }
        let Some(size) = camera.physical_viewport_size() else {
            return Self::default();
        };
        let m = projection.get_clip_from_view();
        let plane = |v: Vec4| {
            let n = tr.rotation * v.truncate().normalize();
            DVec4::new(0., n.x as f64, n.y as f64, n.z as f64)
        };
        Self {
            planes: [
                plane(m.row(3) + m.row(0)),
                plane(m.row(3) - m.row(0)),
                plane(m.row(3) + m.row(1)),
                plane(m.row(3) - m.row(1)),
            ],
            focal: size.y as f64 * 0.5 / (0.5 * p.fov as f64).tan(),
        }
    }
    // A hyperbolic ball meets a half-space iff its signed sinh distance
    // is at least -sinh(radius/R). Use the same support test for portals.
    pub fn open(&self, relative: DMat4, portal: &[DVec4], padding: f64) -> bool {
        if portal.len() < 3 || self.focal == 0. {
            return true;
        }
        self.planes.iter().all(|&n| {
            let covector = relative.transpose() * n;
            portal.iter().any(|&v| covector.dot(v) >= -padding - 1e-6)
        })
    }
}

#[derive(Clone, Copy)]
struct Ball {
    center: DVec4,
    reach: f64,
    limit: f64,
}
impl Ball {
    fn new(center: DVec4, extent: f64, view: &HyperView) -> Self {
        Self {
            center,
            reach: (extent / view.radius).sinh(),
            limit: ((view.range + extent) / view.radius).cosh(),
        }
    }
}

struct Node {
    bound: Ball,
    end: usize,
    leaf: Option<Entity>,
}

#[derive(Default)]
pub(super) struct Tree {
    nodes: Vec<Node>,
}
impl Tree {
    pub fn rebuild(&mut self, cache: &HashMap<Entity, Source>, view: &HyperView, dynamic: bool) {
        self.nodes.clear();
        let mut items: Vec<_> = cache
            .iter()
            .filter(|(_, s)| s.active && s.dynamic == dynamic)
            .map(|(&id, s)| (id, s.center, s.extent))
            .collect();
        if !items.is_empty() {
            self.build(&mut items, view, 0)
        }
    }
    fn build(&mut self, items: &mut [(Entity, DVec4, f64)], view: &HyperView, depth: usize) {
        let index = self.nodes.len();
        let mut center = items[0].1;
        let mut extent = items[0].2;
        if items.len() > 1 {
            let sum = items.iter().map(|x| x.1).sum::<DVec4>();
            center = sum / (-dot(sum, sum)).sqrt();
            extent = items
                .iter()
                .map(|x| hue_math::quotient::distance(view.radius, center, x.1) + x.2)
                .fold(0., f64::max);
        }
        self.nodes.push(Node {
            bound: Ball::new(center, extent, view),
            end: index + 1,
            leaf: (items.len() == 1).then_some(items[0].0),
        });
        if items.len() > 1 {
            let axis = 1 + depth % 3;
            let mid = items.len() / 2;
            items.select_nth_unstable_by(mid, |a, b| a.1[axis].total_cmp(&b.1[axis]));
            let (a, b) = items.split_at_mut(mid);
            self.build(a, view, depth + 1);
            self.build(b, view, depth + 1);
            self.nodes[index].end = self.nodes.len();
        }
    }

    // Keep the median partition and update bounds bottom-up.
    pub fn refit(&mut self, cache: &HashMap<Entity, Source>, view: &HyperView) {
        for i in (0..self.nodes.len()).rev() {
            if let Some(id) = self.nodes[i].leaf {
                let s = &cache[&id];
                self.nodes[i].bound = Ball::new(s.center, s.extent, view);
            } else {
                let a = self.nodes[i + 1].bound;
                let b = self.nodes[self.nodes[i + 1].end].bound;
                let mid = a.center + b.center;
                let center = mid / (-dot(mid, mid)).sqrt();
                let half = hue_math::quotient::distance(view.radius, a.center, b.center) * 0.5;
                self.nodes[i].bound = Ball::new(
                    center,
                    half + view.radius * a.reach.max(b.reach).asinh(),
                    view,
                );
            }
        }
    }
    fn scan(
        &self,
        relative: DMat4,
        cone: Cone,
        stats: &mut VisibilityStats,
        mut emit: impl FnMut(Entity, f64, &mut VisibilityStats),
    ) {
        let planes = cone.planes.map(|n| relative.transpose() * n);
        let eye = relative.row(0);
        let mut i = 0;
        while i < self.nodes.len() {
            let node = &self.nodes[i];
            stats.nodes += 1;
            let b = node.bound;
            let d = eye.dot(b.center);
            if d > b.limit + 1e-9 || planes.iter().any(|p| p.dot(b.center) < -b.reach - 1e-6) {
                i = node.end;
                continue;
            }
            i += 1;
            let Some(id) = node.leaf else { continue };
            stats.tested += 1;
            emit(id, d, stats);
        }
    }
}
fn visibility(
    s: &Source,
    d: f64,
    cone: Cone,
    view: &HyperView,
    stats: &mut VisibilityStats,
) -> Option<f32> {
    if let Some(l) = s.lod {
        let radius = (l.radius / view.radius).sinh();
        let depth2 = d * d - 1. - radius * radius;
        let pixels = if cone.focal == 0. || depth2 <= 0. {
            f64::INFINITY
        } else {
            2. * cone.focal * radius / depth2.sqrt()
        };
        if pixels < l.min || (l.max.is_finite() && pixels >= l.max) {
            stats.lod_rejected += 1;
            return None;
        }
    }
    stats.visible += 1;
    let fade = if view.fade_start.is_some() {
        view.fade((view.radius * d.max(1.).acosh() - s.extent).max(0.))
    } else {
        1.
    };
    Some(fade)
}

/// Keep source ownership on the main thread. Independent workers only read
/// the two trees. Bevy returns top-level scoped jobs in submission order.
pub(super) fn query_cells(
    trees: [&Tree; 2],
    cells: &[DMat4],
    cone: Cone,
    view: &HyperView,
    cache: &mut HashMap<Entity, Source>,
    stats: &mut VisibilityStats,
) {
    let inverse = hue_math::quotient::inverse(view.eye);
    let Some(pool) = bevy::tasks::ComputeTaskPool::try_get()
        .filter(|p| p.thread_num() > 1 && cells.len() >= 8 && cells.len() * cache.len() >= 100_000)
    else {
        for &cell in cells {
            let relative = inverse * cell;
            for tree in trees {
                tree.scan(relative, cone, stats, |id, d, counts| {
                    let source = cache.get_mut(&id).unwrap();
                    if let Some(fade) = visibility(source, d, cone, view, counts) {
                        source.draws.push((relative, fade));
                    }
                });
            }
        }
        return;
    };
    let work = |group: &[DMat4]| {
        let mut hits = Vec::new();
        let mut counters = VisibilityStats::default();
        for (index, &cell) in group.iter().enumerate() {
            let relative = inverse * cell;
            for tree in trees {
                tree.scan(relative, cone, &mut counters, |id, d, counts| {
                    if let Some(fade) = visibility(&cache[&id], d, cone, view, counts) {
                        hits.push((id, index, fade));
                    }
                });
            }
        }
        (hits, counters, group.len())
    };
    let batches = pool.scope(|scope| {
        for group in cells.chunks(cells.len().div_ceil(pool.thread_num().min(8))) {
            let run = &work;
            scope.spawn(async move { run(group) });
        }
    });
    let mut offset = 0;
    for (hits, counters, len) in batches {
        stats.nodes += counters.nodes;
        stats.tested += counters.tested;
        stats.lod_rejected += counters.lod_rejected;
        stats.visible += counters.visible;
        let mut last = usize::MAX;
        let mut relative = DMat4::IDENTITY;
        for (id, index, fade) in hits {
            if index != last {
                relative = inverse * cells[offset + index];
                last = index;
            }
            cache.get_mut(&id).unwrap().draws.push((relative, fade));
        }
        offset += len;
    }
}

// Bounds in two projective coordinates. Each opposing pair of inward
// planes gives u = left / (left + right). On a segment directed away
// from the observer these ratios are constant, including across seams.
#[derive(Clone, Copy, PartialEq)]
struct Window([f64; 4]);
impl Window {
    const FULL: Self = Self([0., 1., 0., 1.]);
    fn clip(mut self, cone: Cone, relative: DMat4, face: &[DVec4], padding: f64) -> Option<Self> {
        if !cone.open(relative, face, padding) {
            return None;
        }
        if face.len() < 3 {
            return Some(self);
        }
        for i in [0, 2] {
            let a = relative.transpose() * cone.planes[i];
            let b = relative.transpose() * cone.planes[i + 1];
            if a == DVec4::ZERO || b == DVec4::ZERO {
                continue;
            }
            let mut lo = 1f64;
            let mut hi = 0f64;
            for &v in face {
                let x = a.dot(v);
                let depth = x + b.dot(v);
                if depth <= 1e-7 {
                    lo = 0.;
                    hi = 1.;
                    break;
                }
                lo = lo.min((x - padding - 1e-6) / depth);
                hi = hi.max((x + padding + 1e-6) / depth);
            }
            self.0[i] = self.0[i].max(lo);
            self.0[i + 1] = self.0[i + 1].min(hi);
            if self.0[i] > self.0[i + 1] {
                return None;
            }
        }
        Some(self)
    }
    fn union(self, other: Self) -> Self {
        let [a, b, c, d] = self.0;
        let [e, f, g, h] = other.0;
        Self([a.min(e), b.max(f), c.min(g), d.max(h)])
    }
}

#[derive(Default)]
pub(super) struct Cover {
    pub cells: Vec<DMat4>,
    edges: Vec<Vec<(usize, usize)>>,
    origin: DVec4,
    range: f64,
    budget: usize,
}
impl Cover {
    pub fn update(&mut self, view: &HyperView, extent: f64) -> Result<bool, String> {
        let needed = view.range + extent;
        let eye = view.eye.x_axis;
        if self.budget == view.budget
            && self.range >= needed
            && !self.cells.is_empty()
            && -dot(self.origin, eye) <= ((self.range - needed) / view.radius).cosh() + 1e-12
        {
            return Ok(true);
        }
        let margin = (view.range * 0.15).min(0.18 * view.radius);
        for extra in [margin, 0.] {
            let mut edges = Vec::new();
            let cells = view.domain.flood(
                eye,
                needed + extra,
                view.radius,
                view.budget,
                |from, face, to| {
                    if edges.len() <= from {
                        edges.resize_with(from + 1, Vec::new)
                    }
                    edges[from].push((face, to));
                },
            );
            if cells.is_err() && extra > 0. {
                continue;
            }
            let cells = cells?;
            edges.resize_with(cells.len(), Vec::new);
            *self = Self {
                cells,
                edges,
                origin: eye,
                range: needed + extra,
                budget: view.budget,
            };
            return Ok(false);
        }
        unreachable!()
    }
    pub fn visible(
        &self,
        view: &HyperView,
        cone: Cone,
        extent: f64,
        portals: &[Vec<DVec4>],
        out: &mut Vec<DMat4>,
        stats: &mut VisibilityStats,
    ) {
        out.clear();
        let inv = hue_math::quotient::inverse(view.eye);
        let Some(start) = self.cells.iter().position(|g| {
            view.domain
                .contains(hue_math::quotient::inverse(*g) * view.eye.x_axis)
        }) else {
            out.extend_from_slice(&self.cells);
            return;
        };
        if cone.focal == 0. {
            out.extend_from_slice(&self.cells);
            return;
        }
        let padding = (extent / view.radius).sinh();
        let mut windows = vec![None; self.cells.len()];
        windows[start] = Some(Window::FULL);
        let mut queue = std::collections::VecDeque::from([start]);
        out.push(self.cells[start]);
        while let Some(i) = queue.pop_front() {
            let relative = inv * self.cells[i];
            let current = windows[i].unwrap();
            for &(face, to) in &self.edges[i] {
                if windows[to] == Some(Window::FULL) {
                    continue;
                }
                let Some(next) = current.clip(cone, relative, &portals[face], padding) else {
                    stats.portals_rejected += 1;
                    continue;
                };
                let merged = windows[to].map_or(next, |old| old.union(next));
                if windows[to] == Some(merged) {
                    continue;
                }
                if windows[to].is_none() {
                    out.push(self.cells[to]);
                }
                windows[to] = Some(merged);
                queue.push_back(to);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use bevy::math::DVec3;
    use hue_math::{
        asset::{bundled, catalog},
        motion::boost,
        quotient::Domain,
    };
    fn cone() -> Cone {
        Cone {
            planes: [DVec4::Y, -DVec4::Y, DVec4::Z, -DVec4::Z].map(|v| (v - DVec4::W).normalize()),
            focal: 500.,
        }
    }
    #[test]
    fn portals_preserve_visible_images_on_both_sides_of_seams() {
        let mut rejected = 0;
        for asset in catalog(bundled()).unwrap() {
            let domain = Domain::from_asset(&asset).unwrap();
            let portals: Vec<Vec<_>> = domain
                .polygons()
                .iter()
                .map(|p| {
                    p.iter()
                        .map(|v| DVec4::new(1., v.x, v.y, v.z) / (1. - v.length_squared()).sqrt())
                        .collect()
                })
                .collect();
            let mut samples = vec![DVec4::X];
            samples.extend(portals.iter().flatten().copied());
            let eye = boost(DVec3::new(0.12, 0.06, 0.22), 1.).unwrap();
            for frame in [eye, domain.generator() * eye] {
                let inv = hue_math::quotient::inverse(frame);
                let all = domain.nearby(frame.x_axis, 1.6, 1., 2048).unwrap();
                let padding = 0.08f64.sinh();
                let c = cone();
                let mut view = HyperView::new(domain.clone(), 1., 1.52, |_| DMat4::IDENTITY);
                view.eye = frame;
                let mut cover = Cover::default();
                assert!(!cover.update(&view, 0.08).unwrap());
                assert!(cover.update(&view, 0.08).unwrap());
                let mut visible = Vec::new();
                cover.visible(
                    &view,
                    c,
                    0.08,
                    &portals,
                    &mut visible,
                    &mut VisibilityStats::default(),
                );
                rejected += cover.cells.len() - visible.len();
                for cell in all {
                    if visible.iter().any(|g| g.abs_diff_eq(cell, 1e-7)) {
                        continue;
                    }
                    for p in &samples {
                        let q = inv * cell * *p;
                        assert!(
                            q.x > 1.6f64.cosh() || c.planes.iter().any(|n| n.dot(q) < -padding),
                            "{} missing {q:?}",
                            domain.id
                        );
                    }
                }
            }
        }
        assert!(rejected > 0);
    }

    #[test]
    #[ignore = "release microbenchmark, run with --ignored --nocapture"]
    fn benchmark_visibility() {
        let mut view = HyperView::new(Domain::census("m003(-3,1)").unwrap(), 18., 25., |p| {
            boost(p, 18.).unwrap()
        });
        let mut world = World::new();
        let mut cache = HashMap::new();
        for i in 0..1000 {
            let p = DVec3::new((i % 10) as f64, (i / 10 % 10) as f64, (i / 100) as f64)
                - DVec3::splat(4.5);
            cache.insert(
                world.spawn_empty().id(),
                Source {
                    active: true,
                    center: boost(p, 18.).unwrap().x_axis,
                    extent: 0.2,
                    ..default()
                },
            );
        }
        let mut tree = Tree::default();
        tree.rebuild(&cache, &view, false);
        let mut cover = Cover::default();
        let portals: Vec<_> = view
            .domain
            .polygons()
            .iter()
            .map(|face| {
                face.iter()
                    .map(|p| DVec4::new(1., p.x, p.y, p.z) / (1. - p.length_squared()).sqrt())
                    .collect()
            })
            .collect();
        let mut stats = VisibilityStats::default();
        let mut cells = Vec::new();
        let start = std::time::Instant::now();
        for i in 0..200 {
            view.eye = boost(DVec3::X * (0.02 * i as f64), 18.).unwrap();
            stats.cache_hits += u64::from(cover.update(&view, 0.2).unwrap());
            cover.visible(&view, cone(), 0.2, &portals, &mut cells, &mut stats);
            for s in cache.values_mut() {
                s.draws.clear()
            }
            query_cells(
                [&tree, &Tree::default()],
                &cells,
                cone(),
                &view,
                &mut cache,
                &mut stats,
            );
        }
        println!(
            "Visibility CPU {:.1} us/frame, {} cache hits, {} images/frame",
            start.elapsed().as_secs_f64() * 5000.,
            stats.cache_hits,
            stats.visible / 200
        );
        assert!(stats.cache_hits > 190 && stats.visible > 0);
    }
    #[test]
    fn parallel_queries_preserve_submission_order() {
        bevy::tasks::ComputeTaskPool::get_or_init(|| {
            bevy::tasks::TaskPoolBuilder::new().num_threads(2).build()
        });
        let view = HyperView::new(Domain::census("m003(-3,1)").unwrap(), 10., 22., |p| {
            boost(p, 10.).unwrap()
        });
        let mut world = World::new();
        let mut cache = HashMap::new();
        for _ in 0..128 {
            cache.insert(
                world.spawn_empty().id(),
                Source {
                    active: true,
                    center: DVec4::X,
                    extent: 0.1,
                    ..default()
                },
            );
        }
        let mut tree = Tree::default();
        tree.rebuild(&cache, &view, false);
        let cells: Vec<_> = (1..=800)
            .map(|i| boost(DVec3::NEG_Z * (i as f64 / 100.), 10.).unwrap())
            .collect();
        query_cells(
            [&tree, &Tree::default()],
            &cells,
            cone(),
            &view,
            &mut cache,
            &mut VisibilityStats::default(),
        );
        for source in cache.values() {
            assert!(source.draws.iter().map(|d| d.0).eq(cells.iter().copied()));
        }
    }

    #[test]
    fn bvh_matches_brute_force_and_selects_lod_per_image() {
        let view = HyperView::new(Domain::census("m003(-3,1)").unwrap(), 10., 22., |p| {
            boost(p, 10.).unwrap()
        });
        let mut world = World::new();
        let mut cache = HashMap::new();
        for i in -10..=10 {
            let center = boost(DVec3::new(i as f64, 0., -4.), 10.).unwrap().x_axis;
            for (min, max) in [(0., 70.), (70., f64::INFINITY)] {
                cache.insert(
                    world.spawn_empty().id(),
                    Source {
                        active: true,
                        center,
                        extent: 0.5,
                        lod: Some(ScreenLod {
                            radius: 0.5,
                            min,
                            max,
                        }),
                        ..default()
                    },
                );
            }
        }
        let mut tree = Tree::default();
        tree.rebuild(&cache, &view, false);
        let mut stats = VisibilityStats::default();
        let c = cone();
        let cells = view.domain.nearby(DVec4::X, 22.5, 10., 2048).unwrap();
        for &cell in &cells {
            query_cells(
                [&tree, &Tree::default()],
                &[cell],
                c,
                &view,
                &mut cache,
                &mut stats,
            );
        }
        for s in cache.values() {
            let l = s.lod.unwrap();
            for &cell in &cells {
                let q = cell * s.center;
                let angle = 0.05f64.sinh();
                let px = 1000. * angle / (q.x * q.x - 1. - angle * angle).sqrt();
                let expected = q.x <= 2.25f64.cosh()
                    && c.planes.iter().all(|n| n.dot(q) >= -angle)
                    && (l.min..l.max).contains(&px);
                assert_eq!(s.draws.iter().any(|d| d.0 == cell), expected);
            }
        }
        assert!(stats.lod_rejected > 0 && stats.visible > 0);
    }
}
