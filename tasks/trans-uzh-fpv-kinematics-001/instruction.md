You are given a silent monochrome onboard video at `/workspace/input.mp4` (`640×440`, `420` frames indexed `0` through `419`, `0` audio streams) together with exact per-frame capture timestamps in `/workspace/frame_timestamps.csv` (`frame_index,timestamp_sec`).

The video shows a `15.49 s` outdoor aggressive flight of a racing quadrotor flying over a sloped meadow surrounded by trees:
- The upper `640×400` region contains undistorted **ideal square-pixel pinhole** frames (`fx = fy`, principal point at image center `(320, 200)`).
- The lower `40 px` strip displays only the zero-based `FRAME` index and relative capture timestamp `t` (matching `/workspace/frame_timestamps.csv`).
- **No camera focal length, no IMU/gyroscope data, no stereo pair, no GPS, and no depth maps** are provided.
- **Physical scale anchor:** The straight-line 3D Euclidean distance between the drone's camera position at `frame 30` and its position at `frame 130` is exactly **`14.3792 m`**.
- World vertical altitude `z` is defined positive upward along the true gravity-vertical axis (`+Z` upward, perpendicular to the level horizon / vertical tree trunks).

Recover the following three 3D kinematic quantities from the monocular flight video:

1. **Instantaneous 3D Euclidean speeds (`speeds_m_s`)**: For each of the 8 dynamic maneuver anchor frames **`30, 80, 130, 180, 230, 280, 330, 380`**, estimate the drone's 3D speed in `m/s` (centered finite-difference speed over `±0.10 s` around that frame's capture timestamp in `/workspace/frame_timestamps.csv`).
2. **Signed vertical altitude changes (`altitude_changes_m`)**: For each of the 7 anchor frames **`80, 130, 180, 230, 280, 330, 380`**, estimate the signed vertical altitude change $\Delta z_i = z(F_i) - z(30)$ in meters (positive upward, negative downward) relative to the drone's altitude at anchor frame `30`.
3. **Closest-approach loop revisit (`closest_approach`)**: Relative to the drone's 3D position at reference frame **`135`**, find the later frame `revisit_frame` (integer in `[255, 419]`) where the drone passes closest in 3D Euclidean space to its `frame 135` position, and estimate that minimum 3D Euclidean separation `distance_m` in meters.

Write your final answer to `/workspace/answer.json` using the exact JSON schema below (synthetic placeholders shown):

```json
{
  "speeds_m_s": {
    "30": 2.50,
    "80": 2.50,
    "130": 2.50,
    "180": 2.50,
    "230": 2.50,
    "280": 2.50,
    "330": 2.50,
    "380": 2.50
  },
  "altitude_changes_m": {
    "80": 0.00,
    "130": 0.00,
    "180": 0.00,
    "230": 0.00,
    "280": 0.00,
    "330": 0.00,
    "380": 0.00
  },
  "closest_approach": {
    "revisit_frame": 300,
    "distance_m": 1.00
  }
}
```

Requirements and Pass Rule:
- Binary pass/fail (`1` or `0`): reward is `1` if and only if ALL of the following hold simultaneously:
  1. Mean Relative Error (`MRE`) across all 8 anchor speeds `<= 10%` (`0.10`),
  2. All `8/8` anchor speeds satisfy `relative_error <= 15%` (`0.15`) OR `abs_error <= 0.50 m/s`,
  3. All `7/7` signed vertical altitude changes satisfy `abs_error <= 0.45 m`,
  4. `|revisit_frame - gt_revisit_frame| <= 4` frames (integer frame index in `[255, 419]`), AND
  5. `|distance_m - gt_distance_m| <= 0.50 m`.
- Extra, missing, duplicate, or non-finite (`NaN`/`Infinity`) JSON keys or values receive reward `0`.
- Detailed diagnostics are written to `/logs/verifier/report.json`.
