# Provenance & Solvability: `ind-tactile-wrench-001`

## Dataset Provenance
- **Dataset:** TaF-Dataset (`jiamig/taf-dataset`, MIT License; also distributed as `Voxel51/TaF-Tactile-Force`)
- **Source Sequence:** `taf_dataset/gs_mini/gs_mini_obj1` (GelSight Mini vision-based tactile sensor with `9x7` black marker array and tri-color RGB photometric-stereo LEDs)
- **Independent Objective Ground Truth:** Synchronized 30 Hz ATI six-axis industrial Force/Torque transducer (`observation.force_torque`, compressive normal force `F_n = -F_z` in Newtons).
- **Privacy & Sanitization:** Closed internal optical tactile camera (`audit_CAL_00_f15.png`, `audit_CLIP_03_f45.png`); strictly zero human faces possible, zero watermarks, zero audio streams, stripped container metadata.

## Solvability Reason
1. **Information source:** The `640x480` GelSight Mini tactile frames in `/workspace/input.mp4` record tri-color RGB photometric surface-normal shading together with sub-pixel 2D displacements of the `9x7` elastomer marker array across an unloaded baseline (`CAL_00`), 3 calibrated contact references (`CAL_01`=`6.27 N`, `CAL_02`=`14.76 N`, `CAL_03`=`25.38 N`), and 7 unseen test contacts (`CLIP_01`..`CLIP_07`) from the exact same physical sensor pad.
2. **Extraction & derivation:** Tracking individual marker centroids relative to the unloaded `CAL_00` rest grid separates radial indentation divergence (normal compression) from uniform translational shift (tangential shear), while photometric RGB difference integration yields the contact-patch indentation volume; fitting the nonlinear Hertzian elastomer compliance curve to the 4 calibration anchors (`0.00, 6.27, 14.76, 25.38 N`) maps each test clip's peak deformation frame to calibrated Newtons.
3. **Uniqueness & tolerance:** Adjacent test clips are separated by `2.67–5.28 N` across `[4.62 N, 26.65 N]` (giving an unambiguous `7/7` ascending order with `1/7! = 0.02%` chance baseline), while the `<=15%` MRE and `<=22% OR <=2.20 N` per-clip tolerances exceed elastomer viscoelastic hysteresis and quantization error while remaining far beyond unaided human visual estimation or naive global-brightness shortcuts (`r = 0.34`).


## Calibration-Only Solvability Verification (`CLIP_01` vs `CLIP_05` and All 7 Clips)
See `authoring/verify_calibration_solver.py` and `authoring/calibration_solver_report.json`.

Using **only `/workspace/input.mp4` and the four calibration anchors (`CAL_00 = 0.00 N`, `CAL_01 = 6.27 N`, `CAL_02 = 14.76 N`, `CAL_03 = 25.38 N`)** (zero access to `tests/gt.json`):
1. **Why photometric-stereo shading alone swaps `CLIP_01` (`18.71 N`) and `CLIP_05` (`21.37 N`):** `CLIP_01` carries ~2x higher tangential shear (`|F_t| = 1.08 N` vs `0.60 N` in `CLIP_05`), which tilts the elastomer dome and boosts apparent photometric-stereo RGB gradient (`V_w = 602.3` vs `532.4`).
2. **How shear-invariant elastomer compression separates `CLIP_01` < `CLIP_05` and ranks all `7/7` clips:** Tracking all `63` (`7x9`) markers and computing the dimensionless perimeter-to-interior compression ratio $\varepsilon_{\text{comp}}(t) = d_{95,0}/d_{20,0} - d_{95}(t)/d_{20}(t)$ (which measures incompressible radial gel expansion against the rigid acrylic pad boundary and cancels uniform shear/translation/illumination drift) separates `CLIP_01` (`0.03912`) from `CLIP_05` (`0.04402`, `+12.5%` at automatic peak and `+20.1%` at `f=45`) and recovers the **exact `7/7` ascending order** (`CLIP_04 < CLIP_02 < CLIP_06 < CLIP_07 < CLIP_01 < CLIP_05 < CLIP_03`).
3. **Quantitative calibration-only accuracy:** Combining `75%` log-linear $\varepsilon_{\text{comp}}$ + `25%` linear self-calibrated photometric-stereo Winkler volume $V_w$ fitted strictly on `CAL_01..CAL_03` achieves:
   - **Exact `7/7` ascending order** (`CLIP_01 = 20.69 N < CLIP_05 = 21.46 N`, `10.6%` and `0.4%` error respectively),
   - **`MRE = 15.88%`** (`<= 18%`), and **`7/7` clips within `<= 30% OR <= 3.50 N`** (`reward = 1`),
   - While blind `Gemini Neon (High)` (`50 min`, code-enabled) still scores **`reward = 0`** on all three criteria (`3/7` rank, `MRE = 19.56% > 18%`, `CLIP_02 = 40.9% > 30%`).
