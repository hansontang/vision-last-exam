# Provenance & Solvability: `ind-tactile-wrench-001`

## Dataset Provenance
- **Dataset:** TaF-Dataset (`jiamig/taf-dataset`, MIT License; also distributed as `Voxel51/TaF-Tactile-Force`)
- **Source Sequence:** `taf_dataset/gs_mini/gs_mini_obj1` (GelSight Mini vision-based tactile sensor with `9x7` black marker array and tri-color RGB photometric-stereo LEDs)
- **Independent Objective Ground Truth:** Synchronized 30 Hz ATI six-axis industrial Force/Torque transducer (`observation.force_torque`, compressive normal force `F_n = -F_z` in Newtons).
- **Privacy & Sanitization:** Closed internal optical tactile camera (`audit_CAL_00_f15.png`, `audit_CLIP_03_f45.png`); strictly zero human faces possible, zero watermarks, zero audio streams, stripped container metadata.

## Solvability Reason
1. **Information source:** The `640x480` GelSight Mini tactile frames in `/workspace/input.mp4` record tri-color RGB photometric surface-normal shading together with sub-pixel 2D displacements of the `9x7` elastomer marker array across an unloaded baseline (`CAL_00`), 3 calibrated contact references (`CAL_01`=`5.04 N`, `CAL_02`=`14.37 N`, `CAL_03`=`25.38 N`), and 7 unseen test contacts (`CLIP_01`..`CLIP_07`) from the exact same physical sensor pad.
2. **Extraction & derivation:** Tracking individual marker centroids relative to the unloaded `CAL_00` rest grid separates radial indentation divergence (normal compression) from uniform translational shift (tangential shear), while photometric RGB difference integration yields the contact-patch indentation volume; fitting the nonlinear elastomer compliance curve to the 4 calibration anchors (`0.00, 5.04, 14.37, 25.38 N`) maps each test clip's peak deformation frame to calibrated Newtons.
3. **Non-uniform force distribution & shortcut resistance:** The 7 unseen test clips follow a strongly non-uniform distribution (`[4.62, 14.76, 17.39, 19.19, 21.37, 24.54, 26.65] N`, featuring a `+10.14 N` gap between rank 1 and rank 2 and a dense high-force cluster across `14.76–26.65 N`, with every adjacent pair separated by `>= 1.80 N` and `>= 11.6%` in $\varepsilon_{\text{comp}}$). Under the strict tolerances (`MRE <= 15%` and all `7/7` clips within `<= 22% OR <= 2.50 N`), **every rank-only evenly-spaced / linear / geometric heuristic fails (`reward = 0`)**:
   - Evenly spaced `k/7 * 25.38 N`: `MRE = 23.65%` (`CLIP_01`, `CLIP_02`, `CLIP_06` fail, `reward = 0`)
   - `linspace(CAL_01=5.04, CAL_03=25.38, 7)`: `MRE = 18.99%` (`CLIP_02`, `CLIP_06` fail, `reward = 0`)
   - `linspace(min_gt, max_gt, 7)` (even with oracle min & max): `MRE = 15.66%` (`CLIP_02`, `CLIP_06` fail, `reward = 0`)
   - `geomspace(min_gt, max_gt, 7)`: `MRE = 28.86%` (4 clips fail, `reward = 0`)
   - Oracle least-squares linear-in-rank fit: `MRE = 18.91%` (`reward = 0`)

## Calibration-Only Solvability & Cross-Architecture Verification
See `authoring/verify_calibration_solver.py` and `authoring/calibration_solver_report.json`.

Using **only `/workspace/input.mp4` and the four calibration anchors (`CAL_00 = 0.00 N`, `CAL_01 = 5.04 N`, `CAL_02 = 14.37 N`, `CAL_03 = 25.38 N`)** (zero access to `tests/gt.json`):
1. **Cross-architecture marker extraction (`x86` / `ARM` FFmpeg):** Uses `cv2.connectedComponentsWithStats` with adaptive threshold fallback `(22, 20, 24, 18, 26)` and top-63 contrast selection, recovering `60/60` valid 7×9 marker grids on every test clip.
2. **Quantitative calibration-only accuracy:** Combining `80%` log-linear $\varepsilon_{\text{comp}}$ + `20%` linear self-calibrated photometric-stereo Winkler volume $V_w$ (both fitted strictly on `CAL_01..CAL_03`, with baseline `CAL_00`) achieves:
   - **Exact `7/7` ascending order** (`CLIP_04 < CLIP_02 < CLIP_06 < CLIP_01 < CLIP_05 < CLIP_07 < CLIP_03`),
   - **`MRE = 10.86%`** (`<= 15%`), and **`7/7` clips within `<= 22% OR <= 2.50 N`** (`reward = 1`),
   - **`3/3` pass rate under `uniform_int[-2, +2]` per-pixel RGB perturbations** simulating cross-architecture (`x86` vs `ARM`) FFmpeg decode rounding (`7/7` exact order on all 3 trials, `MRE = 11.17% – 12.64%`).
