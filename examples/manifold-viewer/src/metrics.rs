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

//! Read the render world's opaque phase without a GPU readback.
use bevy::{
    core_pipeline::core_3d::Opaque3d,
    diagnostic::DiagnosticsStore,
    prelude::*,
    render::{
        Render, RenderApp, RenderSystems, diagnostic::RenderDiagnosticsPlugin,
        render_phase::ViewBinnedRenderPhases,
    },
};
use std::sync::{
    Arc,
    atomic::{AtomicUsize, Ordering},
};

#[derive(Resource, Default, Clone)]
pub struct Metrics {
    sets: Arc<AtomicUsize>,
    pub opaque: Option<f64>,
    pub compute: Option<f64>,
}

impl Metrics {
    pub fn sets(&self) -> usize {
        self.sets.load(Ordering::Relaxed)
    }
    pub fn timing(&self) -> String {
        match (self.compute, self.opaque) {
            (Some(c), Some(o)) => format!("GPU   prep {c:.3} / opaque {o:.3} ms"),
            _ => "GPU timings unavailable".into(),
        }
    }
}

pub fn install(app: &mut App) {
    let metrics = Metrics::default();
    app.add_plugins(RenderDiagnosticsPlugin)
        .insert_resource(metrics.clone())
        .add_systems(Update, timings);
    app.sub_app_mut(RenderApp)
        .insert_resource(metrics)
        .add_systems(Render, measure.after(RenderSystems::Prepare));
}

fn measure(metrics: Res<Metrics>, phases: Res<ViewBinnedRenderPhases<Opaque3d>>) {
    metrics.sets.store(
        phases
            .0
            .values()
            .map(|p| p.multidrawable_meshes.len())
            .sum(),
        Ordering::Relaxed,
    );
}

fn timings(store: Res<DiagnosticsStore>, mut metrics: ResMut<Metrics>) {
    for d in store.iter() {
        let path = d.path().as_str();
        if path.ends_with("main_opaque_pass_3d/elapsed_gpu") {
            metrics.opaque = d.average();
        }
        if path.ends_with("early_mesh_preprocessing/elapsed_gpu") {
            metrics.compute = d.average();
        }
    }
}
