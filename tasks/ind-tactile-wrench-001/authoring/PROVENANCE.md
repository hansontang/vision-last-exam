# Provenance & Solvability: `ind-tactile-wrench-001`

## Dataset Provenance
- **Dataset:** TaF-Dataset (`jiamig/taf-dataset`, MIT License; also distributed as `Voxel51/TaF-Tactile-Force`)
- **Source Sequence:** `taf_dataset/gs_mini/gs_mini_obj1` (GelSight Mini vision-based tactile sensor with `9x7` black marker array and tri-color RGB photometric-stereo LEDs)
- **Independent Objective Ground Truth:** Synchronized 30 Hz ATI six-axis industrial Force/Torque transducer (`observation.force_torque`, compressive normal force `F_n = -F_z` in Newtons).
- **Privacy & Sanitization:** Closed internal optical tactile camera (`audit_CAL_00_f15.png`, `audit_CLIP_03_f45.png`); strictly zero human faces possible, zero watermarks, zero audio streams, stripped container metadata.

## Solvability Reason
1. **Information source:** The `640x480` GelSight Mini tactile frames in `/workspace/input.mp4` record tri-color RGB photometric surface-normal shading together with sub-pixel 2D displacements of the `9x7` elastomer marker array across an unloaded baseline (`CAL_00`), 3 calibrated contact references (`CAL_01`=`6.27 N`, `CAL_02`=`14.76 N`, `CAL_03`=`25.38 N`), and 7 unseen test contacts (`CLIP_01`..`CLIP_07`) from the exact same physical sensor pad.
2. **Extraction & derivation:** Tracking individual marker centroids relative to the unloaded `CAL_00` rest grid separates shear-invariant incompressible radial elastomer compression ($\varepsilon_{\text{comp}}$) from tangential shear tilt, while photometric RGB difference integration yields the contact-patch indentation volume; fitting the nonlinear elastomer compliance curve strictly to the calibration anchors (`0.00, 6.27, 14.76, 25.38 N`) maps each test clip's peak deformation frame to calibrated Newtons.
3. **Non-uniform force distribution, photometric-inversion traps & shortcut resistance:** The 7 unseen test clips follow a strongly non-uniform, shear-confounded distribution (`[4.62, 14.37, 17.39, 18.71, 21.37, 24.54, 26.65] N`), featuring a `+9.75 N` gap after rank 1, no same-regime anchor twin for `CLIP_04`, and multiple photometric-volume inversions (`CLIP_01` at `18.71 N` has higher photometric volume `599.9` than `CLIP_05` at `21.37 N` with `533.5`, and `CLIP_07` at `24.54 N` has `846.0` vs `790.7` for `CLIP_03` at `26.65 N`). Under the strict tolerances (`MRE <= 15%` and all `7/7` clips within `<= 28% OR <= 2.50 N`), **every rank-only evenly-spaced / linear / geometric heuristic fails (`reward = 0`)**:
   - Evenly spaced `k/7 * 25.38 N`: `MRE = 23.18%` (`CLIP_02`, `CLIP_06` fail, `reward = 0`)
   - `linspace(CAL_01=6.27, CAL_03=25.38, 7)`: `MRE = 19.72%` (`CLIP_02`, `CLIP_06` fail, `reward = 0`)
   - Evenly spaced `k/7 * 26.65 N` (true max): `MRE = 19.33%` (`CLIP_02`, `CLIP_06` fail, `reward = 0`)
   - `linspace(min_gt, max_gt, 7)` (oracle endpoints): `MRE = 15.14%` (`CLIP_02`, `CLIP_06` fail, `reward = 0`)
   - `geomspace(min_gt, max_gt, 7)` (oracle endpoints): `MRE = 28.48%` (4 clips fail, `reward = 0`)
   - Oracle least-squares linear-in-rank fit: `MRE = 17.87%` (`CLIP_04` fails, `reward = 0`)

## Calibration-Only Solvability, Cross-Architecture & Frontier Verification
See `authoring/verify_calibration_solver.py` and `authoring/calibration_solver_report.json`.

Using **only `/workspace/input.mp4` and the four calibration anchors (`CAL_00 = 0.00 N`, `CAL_01 = 6.27 N`, `CAL_02 = 14.76 N`, `CAL_03 = 25.38 N`)** (zero access to `tests/gt.json`):
1. **Cross-architecture marker extraction (`linux/amd64` & `linux/arm64` FFmpeg):** Uses `cv2.connectedComponentsWithStats` with adaptive threshold fallback `(22, 20, 24, 18, 26)` and top-63 contrast selection, recovering `60/60` valid 7×9 marker grids on every test clip.
2. **Quantitative calibration-only accuracy:** Combining `80%` log-linear $\varepsilon_{\text{comp}}$ + `20%` linear self-calibrated photometric-stereo Winkler volume $V_w$ (fitted strictly on `CAL_01..CAL_03`, with baseline `CAL_00`) achieves:
   - **Exact `7/7` ascending order** (`CLIP_04 < CLIP_02 < CLIP_06 < CLIP_01 < CLIP_05 < CLIP_07 < CLIP_03`),
   - **`MRE = 11.68%`** (`<= 15%`), and **all `7/7` clips within relative error alone (`<= 23.82% <= 28%`)**, with `CLIP_04 = 4.01 N` vs `4.62 N` (`abs = 0.61 N`, `13.25%` rel, `1.89 N` headroom below `2.50 N`), **`reward = 1`**,
   - **Verified on real `linux/arm64` (`aarch64`) Docker container:** passes both with `-sws_flags bitexact+accurate_rnd` (exact `x86_64`/`aarch64` parity: `reward = 1`, `7/7` order, `MRE = 11.68%`, `CLIP_04 = 4.01 N` / `0.61 N` abs) AND even with default ARM FFmpeg swscale (`reward = 1`, `7/7` exact order, `MRE = 13.42% <= 15%`, `CLIP_04 = 3.56 N` / `1.06 N` abs, max clip rel `25.41% <= 28%`).
3. **Fresh airgapped frontier evaluation on the revised clips:** `Gemini Neon (High)` (`31 min`, code execution enabled, `web_search = 0`, isolated workspace containing only `input.mp4` and `instruction.md`) achieved `7/7` ranking but **failed magnitude calibration (`MRE = 15.84% > 15.00%`, `CLIP_04 = 6.65 N` vs `4.62 N` / `43.97%` err, `CLIP_02 = 11.25 N` vs `14.37 N` / `21.73%` err, `CLIP_05 = 17.75 N` vs `21.37 N` / `16.95%` err) → `reward = 0`**.
