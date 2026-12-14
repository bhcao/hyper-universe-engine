# Manifold viewer

Explore a closed hyperbolic manifold from outside its fundamental cell and from inside the space. The scene contains one asymmetric gate. Its repeated images show how different paths lead back to the same object.

From the engine root, [generate the maps](../../README.md#2-generate-a-map) once, then run either command.

```sh
cargo run --release -p manifold-viewer
cargo run --release -p manifold-viewer -- --map "m153(1,0)" --mode cross
```

## A short tour

1. **Cell (1)**. Start with `m003(-3,1)`. Rotate with the arrows. The cyan exit and gold entrance represent the same face in the manifold. Press Space to trace the loop, then use comma and period to inspect other face pairs. Compare the volume (curvature radius 1) and the loop length (scene radius 18 m).
2. **Cross (2)**. Follow the camera from the center through the selected face and back to the center. Pause with Space and scrub with left/right around 50%. Watch the dot change faces in the inset while the interior view stays continuous. The guide follows two geodesic segments through a face center. The resulting loop need not be the shortest one.
3. **Fly (3)**. Turn with the arrows, move with WASD and descend or ascend with Q/E. Fly around the posts to test collision. Follow the gold tip to recognize the gate from another direction. C toggles the chase camera.

Use `[` and `]` to switch maps. Compare face 1 on `m003(-3,1)` and `m153(1,0)`. The first loop rotates the returning frame while preserving handedness. The second reverses handedness. Try other faces on the second map to see why the guide reports both manifold orientability and the effect of the selected loop.

## Inspection controls

| Keys | Action |
| --- | --- |
| R, Z/X | Restart the current view, zoom in/out |
| H, G | Toggle the guide or the interior cell outline |
| F3 | Show projection, lighting, light mask and GPU image counts |
| 4, 5, 6, 7 | Toggle sky, point, spot and headlamp respectively |
| L | Switch between curved and projected lighting on the GPU |

Pass flags after `--`. Use `--fast` for a shorter view range, `--projected` to start with projected lighting or `--cpu` to compare CPU projection. Use `--bake` for indirect lighting and `--shadows` to request shadows.

For a repeatable view, launch with `--fairy` and send this payload to the Bevy Fairy command `viewer/view`. All fields are optional. An empty object reads the current state. Face numbers start at 1. Setting progress pauses the guide. The four light bits follow keys 4 through 7, starting with the lowest bit.

```json
{"map":"m153(1,0)","mode":"cross","face":1,"progress":0.74,"lights":7,"curved":true,"hud":true}
```
