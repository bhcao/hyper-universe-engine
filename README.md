# Hyper Universe Engine

Hyper Universe Engine is a Rust toolkit for games set in compact hyperbolic 3D worlds. A map is a finite region whose faces connect in pairs. Walk through one face and you continue through its partner. You can see the same tower in several directions, or follow a straight path that brings you back to your starting point.

Your game places the tower once. The engine uses the same map for movement, collision and rendering, so a tower visible across a seam can also block a ray or stop a moving body. You control the game rules, input, assets and simulation clock.

[Quick start](#quick-start) · [Connect gameplay](#connect-gameplay) · [Manifold viewer](examples/manifold-viewer/README.md)

## What's included

### `hue_math` — Geometry and movement

The [geometry functions](crates/hue_math/src/lib.rs) convert between local offsets and points in the world, and carry an orientation between points. All use double precision.

| Module | What it does |
|---|---|
| [Asset](crates/hue_math/src/asset.rs) | Reads and writes manifold files and loads the catalog of orientable and nonorientable maps. |
| [Quotient](crates/hue_math/src/quotient.rs) | Loads a `Domain`, traces seam crossings, finds nearby copies of a region and provides a local coordinate system spanning a seam. |
| [Motion](crates/hue_math/src/motion.rs) | Moves and turns a `Pose`, carrying its local axes and velocity across seams. |
| [Tube](crates/hue_math/src/tube.rs) | Places objects along a closed geodesic using distance along the loop and offsets from it. Useful for tracks and corridors. |

### `hue_physics` — Collision and simulation

One `Scene` holds static geometry and moving bodies. Both math and physics run without Bevy, including on a headless server.

| Capability | What it does |
|---|---|
| [Scene queries](crates/hue_physics/src/lib.rs) | Casts rays and sweeps capsules against boxes, triangle meshes and rigid bodies across seams. Use `ray_all` for ordered hits and [convex queries](crates/hue_physics/src/query.rs) for `sweep`, `overlaps` and `nearest_point`. |
| [Gravity](crates/hue_physics/src/gravity.rs) | Add boxed fields to `Scene::gravity`. Both `integrate` and `step` sample them in the body frame. Rigid substeps share a spatial index of attractor images through `gravity_batch`. Use `Directional` with a local terrain frame or `Central` with a softened attractor. |
| [Character motion](crates/hue_physics/src/dynamics.rs) | Moves a foot-anchored capsule under acceleration and reports contacts, grounded state and seam crossings. For controlled walking, call [Character::walk](crates/hue_physics/src/character.rs) after the physics step with a local displacement including gravity. It handles stairs, slope limits, ground snap and moving supports. |
| [Rigid bodies](crates/hue_physics/src/world.rs) | Simulates spheres, boxes, convex hulls and tessellated capsules with rotation, friction, bounce and stacking. |
| [Filters and events](crates/hue_physics/src/world.rs) | Set `CollisionFilter` by object ID. Both layer masks must match. Sensors report overlaps without applying impulses. Read `Scene::events()` after each successful step. |
| [Mass properties](crates/hue_physics/src/rigid/convex.rs) | `Convex::mass_properties` returns volume, centroid, mass and inertia in the local metre approximation. `Scene::insert_dynamic` fits a body and matching collider to the principal axes at the centroid. |
| [Joints](crates/hue_physics/src/rigid.rs) | Connects bodies with ball, distance, hinge or fixed constraints, including across seams. |

### `hue_render` — Bevy integration

Use indexed triangle meshes and `StandardMaterial` with Bevy’s forward renderer and one observer per projected scene. The engine handles which copies of each object and light appear around the camera.

| Module | What it does |
|---|---|
| [Projection](crates/hue_render/src/projection.rs) and [gpu](crates/hue_render/src/gpu.rs) | Project `HyperMesh` sources relative to the observer. GPU lifts share a baked mesh per source and winding. Bevy handles GPU culling, compaction and indirect batches on supported devices. Set the view range and fade distance, or select CPU projection. |
| [Camera](crates/hue_render/src/camera.rs) | Supports first-person and chase views, target tracking, zoom and clipping planes. |
| [Emitters](crates/hue_render/src/emitters.rs) | Adds point, spot and sky lights with curved-space illumination and optional shadows. Curved lights use a 3D Klein grid with a direct scan for small or dense lists. |
| [Transport](crates/hue_render/src/transport.rs) | Uses the physics scene for visibility, samples diffuse and mirror reflections and bakes indirect light for static receivers. |
| [Visibility](crates/hue_render/src/projection_visibility.rs) | Caches the cell graph, narrows visibility through successive face pairs and queries separate static and moving object BVHs. Use `ScreenLod` to choose meshes by projected size and `VisibilityStats` to inspect the result. |

## Quick start

### 1. Add dependencies

For a game next to the engine checkout, add these to the game's `Cargo.toml`. Omit any crates you don't use.

```toml
[dependencies]
bevy = "0.20.1"
hue_math = { path = "../hyper-universe-engine/crates/hue_math" }
hue_render = { path = "../hyper-universe-engine/crates/hue_render" }
hue_physics = { path = "../hyper-universe-engine/crates/hue_physics" }
```

### 2. Generate a map

From the engine root, run the [exporter](tools/export_snappy_census.py) with SnapPy installed.

```sh
python -m pip install snappy==3.3.2
python tools/export_snappy_census.py
```

Copy `assets/manifolds/m003_-3_1.hue_mfld.json` into your game's `assets/manifolds/` directory. Ship this file with the game. Players don't need Python.

To add a map, append its SnapPy name to the `orientable` or `nonorientable` array in [index.json](assets/manifolds/index.json) and rerun the exporter.

### 3. Render a cube

Put this in `src/main.rs` and run `cargo run --release` from the game root. The camera looks along local -Z. The cube sits four metres ahead.

```rust
use bevy::prelude::*;
use hue_math::{motion::boost, quotient::Domain};
use hue_render::{
    camera::Observer as HyperObserver,
    projection::{HyperMesh, HyperView, ProjectionPlugin},
};
use std::path::Path;

const RADIUS: f64 = 32.0;

fn main() {
    let path = Path::new("assets/manifolds/m003_-3_1.hue_mfld.json");
    let domain = Domain::load(path).expect("load game map");
    let view = HyperView::new(domain, RADIUS, 16.0, |p| boost(p, RADIUS).unwrap());

    App::new()
        .add_plugins((DefaultPlugins, ProjectionPlugin))
        .insert_resource(view)
        .add_systems(Startup, setup)
        .run();
}

fn setup(
    mut commands: Commands,
    mut meshes: ResMut<Assets<Mesh>>,
    mut materials: ResMut<Assets<StandardMaterial>>,
) {
    commands.spawn((Camera3d::default(), HyperObserver::default()));
    let material = materials.add(StandardMaterial {
        base_color: Color::srgb(0.2, 0.7, 1.0),
        unlit: true,
        ..default()
    });
    commands.spawn((
        HyperMesh(meshes.add(Cuboid::default()), material),
        Transform::from_xyz(0.0, 0.0, -4.0),
    ));
}
```

## Connect gameplay

Use metres and seconds throughout. Share one domain and curvature radius between rendering and physics. The third argument to `HyperView::new` is the visible range in metres.

| Goal | How |
|---|---|
| Move the camera | Set `Pose::velocity` in local axes, call `pose.advance(view.domain(), RADIUS, dt)?`, then copy `pose.frame` to `Observer::anchor`. The renderer supports one observer. |
| Move an object | Spawn one `HyperMesh`. Update its `SpatialFrame` from the object's pose. Keep `Transform` local to that frame. The renderer creates visible copies across seams. |
| Add lighting | Remove `unlit: true` and spawn an [Emitter](crates/hue_render/src/emitters.rs) for point, spot or sky lighting. |
| Check movement | Create `Scene::new(RADIUS)?`. Register terrain with `insert` or `insert_mesh`. Use `Scene::cast` with `Capsule::RAY` for sight lines or a foot-anchored capsule for character sweeps. |
| Simulate props | Register a `RigidBody` and `Convex` with `insert_body`. Apply forces each fixed tick, call `scene.step(view.domain(), dt, 2, 12)?`, then read `scene.bodies()`. Use smaller substeps for fast bodies. |

After generating the maps, run `cargo run --release -p manifold-viewer` from the engine root. The [viewer guide](examples/manifold-viewer/README.md) shows how to inspect paired faces, follow a crossing and explore the same space with lighting and collision.
