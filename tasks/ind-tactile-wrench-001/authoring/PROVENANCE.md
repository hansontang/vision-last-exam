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
