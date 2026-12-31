You are given a silent neuromorphic event-camera video at `/workspace/input.mp4` (`640×520`, `211` frames indexed `0` through `210` at `60 fps`, `0` audio streams) together with exact per-frame capture timestamps in `/workspace/frame_timestamps.csv` (`frame_index,timestamp_sec`).

The video shows a `3.504 s` curved 3D orbital flyby of a calibrated **Prophesee neuromorphic event camera** orbiting around a rigid, stationary scale model of the **Hubble Space Telescope** under harsh orbital side illumination:
- The upper `640×480` region contains undistorted **calibrated ideal square-pixel pinhole** event frames (`fx = fy = 560.0 px`, principal point `(cx, cy) = (320.0, 240.0)`, zero distortion). Each frame integrates asynchronous brightness-change events over a centered `25 ms` window (`red` = positive ON polarity events, `blue` = negative OFF polarity events, `neutral gray` = no event).
- The lower `40 px` strip displays only the zero-based `FRAME` index and relative capture timestamp `t` (matching `/workspace/frame_timestamps.csv`).
- **No 3D CAD mesh of the spacecraft, no IMU/gyroscope stream, no depth map, and no stereo pair** are provided.
- **Physical scale anchor:** The straight-line 3D Euclidean chord distance between the camera optical center at `frame 0` and its optical center at `frame 210` is exactly **`0.6323 m`**.
- All requested quantities are strictly `SE(3)` world-frame invariant (independent of global origin, world orientation, or gravity direction).

Recover the following three 3D orbital kinematic quantities of the calibrated event camera from the neuromorphic video:

1. **Relative 3D geodesic camera rotation (`relative_rotation_deg`)**: For each of the 7 anchor frames **`30, 60, 90, 120, 150, 180, 210`**, estimate the 3D `SO(3)` geodesic rotation angle in degrees between the camera orientation at that frame and its orientation at `frame 0`:
   $$\Delta\theta(F_i) = \arccos\!\left(\mathrm{clip}\!\left(\frac{\mathrm{tr}\!\left(R(F_i)\,R(0)^\top\right) - 1}{2},\,-1,\,1\right)\right) \cdot \frac{180}{\pi}.$$
2. **Metric 3D chord displacement from start (`chord_displacement_m`)**: For each of the 6 intermediate anchor frames **`30, 60, 90, 120, 150, 180`**, estimate the straight-line 3D Euclidean distance $\|\mathbf{C}(F_i) - \mathbf{C}(0)\|$ in meters between the camera optical center at frame $F_i$ and its position at `frame 0`.
3. **Total 3D orbital arc length (`orbital_arc_length_m`)**: Estimate the total integrated 3D path length in meters traveled by the camera optical center along its curved orbital trajectory from `frame 0` to `frame 210`.

Write your final answer to `/workspace/answer.json` using the exact JSON schema below (synthetic placeholders shown):

```json
{
  "relative_rotation_deg": {
    "30": 5.00,
    "60": 10.00,
    "90": 15.00,
    "120": 20.00,
    "150": 25.00,
    "180": 30.00,
    "210": 35.00
  },
  "chord_displacement_m": {
    "30": 0.10,
    "60": 0.20,
    "90": 0.30,
    "120": 0.40,
    "150": 0.50,
    "180": 0.60
  },
  "orbital_arc_length_m": 0.70
}
```

Requirements and Pass Rule:
- Binary pass/fail (`1` or `0`): reward is `1` if and only if ALL of the following hold simultaneously:
  1. Mean Absolute Error (`MAE`) across all 7 `relative_rotation_deg` anchors `<= 2.5 deg` AND all `7/7` individual anchors `<= 4.0 deg`,
  2. Mean Absolute Error (`MAE`) across all 6 `chord_displacement_m` anchors `<= 0.045 m` AND all `6/6` individual anchors `<= 0.075 m`, AND
  3. `|orbital_arc_length_m - gt_orbital_arc_length_m| <= 0.08 m`.
- Extra, missing, duplicate, whitespace-colliding, or non-finite (`NaN`/`Infinity`) JSON keys or values receive reward `0`.
- Detailed diagnostics are written to `/logs/verifier/report.json`.
