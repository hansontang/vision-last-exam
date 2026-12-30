# Provenance & Solvability: `trans-uzh-fpv-kinematics-001`

## Dataset Provenance
- **Dataset:** UZH-FPV Drone Racing Benchmark Dataset (Delmerico et al., ICRA 2019, Robotics and Perception Group, University of Zurich)
- **Sequence:** `outdoor_forward_1_snapdragon_with_gt` (left global-shutter Snapdragon camera, frames `929..1348`, 420 frames spanning `15.49 s`)
- **Mirror:** `https://huggingface.co/datasets/huseyincavus/uzh-fpv-drone-racing-benchmark`
- **License:** `CC-BY-NC-SA-4.0`
- **Independent Objective Ground Truth:** 500 Hz Leica Nova MS60 Total Station laser-tracked 3D trajectory (`groundtruth.txt`).
- **Privacy & Sanitization:** Visually audited across the full flight segment (`audit_frame_135.png`, `audit_frame_398.png`); strictly zero human faces, zero people, zero watermarks, zero audio streams, stripped container metadata.

## Solvability Reason
1. **Information source:** The `640x400` ideal square-pixel pinhole image region in `/workspace/input.mp4` provides dense rigid-scene parallax across the sloped Swiss meadow and surrounding trees, paired with exact frame capture timestamps in `/workspace/frame_timestamps.csv` and the single straight-line 3D metric scale anchor (`14.3792 m` between `frame 30` and `frame 130`).
2. **Extraction & derivation:** Multi-view Structure-from-Motion / monocular visual odometry with self-calibrated focal length (`fx = fy`, principal point `(320, 200)`) and bundle adjustment recovers the continuous 6-DoF camera trajectory up to a single global scale factor and gravity alignment; locking the Euclidean distance `||p(130) - p(30)|| = 14.3792 m` fixes metric scale, while aligning vertical tree trunks and the distant horizon fixes the `+Z` world vertical axis.
3. **Uniqueness & tolerance:** Metric 3D positions yield unique centered finite-difference speeds over `+-0.10 s`, signed vertical altitude changes `z(F_i) - z(30)`, and a sharp global closest-approach loop-revisit minimum at `frame 398` (`0.131 m` separation vs. `>4.0 m` just 15 frames away); pass tolerances (`<=10%` speed MRE, `+-0.45 m` altitude, `+-4` frames and `+-0.50 m` revisit distance) comfortably exceed discretization and monocular bundle-adjustment uncertainty while remaining far beyond human visual estimation limits.
