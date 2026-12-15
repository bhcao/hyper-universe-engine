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

//! Version-one manifold records. Matrices are stored by columns.
use crate::quotient::Domain;
use glam::{DMat4, DVec4};
use serde::{Deserialize, Serialize};
use std::{
    fs,
    path::{Path, PathBuf},
};

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Metadata {
    pub id: String,
    pub orientable: bool,
    #[serde(flatten)]
    pub extra: serde_json::Map<String, serde_json::Value>,
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Face {
    #[serde(with = "normal")]
    pub normal: DVec4,
    pub pairing: [[f64; 4]; 4],
}

mod normal {
    use super::*;
    #[derive(Serialize, Deserialize)]
    struct Components {
        x: f64,
        y: f64,
        z: f64,
        w: f64,
    }
    pub fn serialize<S: serde::Serializer>(n: &DVec4, s: S) -> Result<S::Ok, S::Error> {
        Components {
            x: n.x,
            y: n.y,
            z: n.z,
            w: n.w,
        }
        .serialize(s)
    }
    pub fn deserialize<'de, D: serde::Deserializer<'de>>(d: D) -> Result<DVec4, D::Error> {
        let Components { x, y, z, w } = Components::deserialize(d)?;
        Ok(DVec4::new(x, y, z, w))
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Asset {
    pub magic: String,
    pub version: u32,
    pub meta: Metadata,
    #[serde(default)]
    pub generators: Vec<[[f64; 4]; 4]>,
    pub faces: Vec<Face>,
}

fn read_json<T: serde::de::DeserializeOwned>(path: &Path) -> Result<T, String> {
    let data = fs::read(path).map_err(|e| format!("{}: {e}", path.display()))?;
    serde_json::from_slice(&data).map_err(|e| format!("{}: {e}", path.display()))
}

impl Asset {
    pub fn load(path: impl AsRef<Path>) -> Result<Self, String> {
        let asset: Self = read_json(path.as_ref())?;
        if asset.magic != "HUE_MFLD" || asset.version != 1 {
            return Err("unsupported manifold format".into());
        }
        Ok(asset)
    }
    pub fn save(&self, path: impl AsRef<Path>) -> Result<(), String> {
        Domain::from_asset(self)?;
        fs::write(
            path,
            serde_json::to_vec_pretty(self).map_err(|e| e.to_string())?,
        )
        .map_err(|e| e.to_string())
    }
    /// Construct candidate bisectors about the origin. The caller supplies a
    /// complete side pairing set. Metric checks do not prove compactness.
    pub fn from_pairings(meta: Metadata, pairings: &[DMat4]) -> Result<Self, String> {
        let mut generators = Vec::new();
        let mut faces = Vec::new();
        for &g in pairings {
            if !crate::is_frame(g) {
                return Err("invalid generator".into());
            }
            for h in [g, crate::quotient::inverse(g)] {
                if faces
                    .iter()
                    .any(|f: &Face| DMat4::from_cols_array_2d(&f.pairing).abs_diff_eq(h, 1e-8))
                {
                    continue;
                }
                let normal = crate::quotient::inverse(h).x_axis - DVec4::X;
                generators.push(h.to_cols_array_2d());
                faces.push(Face {
                    normal,
                    pairing: h.to_cols_array_2d(),
                });
            }
        }
        let asset = Self {
            magic: "HUE_MFLD".into(),
            version: 1,
            meta,
            generators,
            faces,
        };
        Domain::from_asset(&asset)?;
        Ok(asset)
    }
}

pub fn bundled() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../../assets/manifolds")
}

/// The index stores SnapPy names, never paths or generated file names.
pub fn census_id(name: &str) -> Result<String, String> {
    if !name
        .as_bytes()
        .first()
        .is_some_and(u8::is_ascii_alphanumeric)
        || !name
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || b"_.+(),-".contains(&c))
    {
        return Err(format!("invalid census name: {name:?}"));
    }
    Ok(name.replace(['(', ','], "_").replace(')', ""))
}

pub(crate) fn census_asset(dir: &Path, id: &str) -> Result<Asset, String> {
    let path = dir.join(format!("{id}.hue_mfld.json"));
    let asset = Asset::load(&path).map_err(|err| {
        format!("{err}. Run python tools/export_snappy_census.py from the engine root.")
    })?;
    if asset.meta.id != id {
        return Err(format!("unexpected manifold ID in {}", path.display()));
    }
    Ok(asset)
}

/// Load orientable domains first, retaining the declared order within each group.
pub fn catalog(dir: impl AsRef<Path>) -> Result<Vec<Asset>, String> {
    #[derive(Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Index {
        orientable: Vec<String>,
        nonorientable: Vec<String>,
    }
    let dir = dir.as_ref();
    let index: Index = read_json(&dir.join("index.json"))?;
    let mut seen = std::collections::HashSet::new();
    let mut assets = Vec::new();
    for (orientable, names) in [(true, index.orientable), (false, index.nonorientable)] {
        for name in names {
            let id = census_id(&name)?;
            if !seen.insert(id.to_ascii_lowercase()) {
                return Err(format!("duplicate manifold output: {name}"));
            }
            let asset = census_asset(dir, &id)?;
            if asset.meta.orientable != orientable
                || asset.meta.extra.get("snappy_name").and_then(|v| v.as_str()) != Some(&name)
            {
                return Err(format!(
                    "catalog and generated metadata disagree for {name}"
                ));
            }
            assets.push(asset);
        }
    }
    Ok(assets)
}
