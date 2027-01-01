# Provenance & Solvability: `ind-tactile-wrench-001`

## Dataset Provenance
- **Dataset:** TaF-Dataset (`jiamig/taf-dataset`, MIT License; also distributed as `Voxel51/TaF-Tactile-Force`)
- **Source Sequence:** `taf_dataset/gs_mini/gs_mini_obj1` (GelSight Mini vision-based tactile sensor with `9x7` black marker array and tri-color RGB photometric-stereo LEDs)
- **Independent Objective Ground Truth:** Synchronized 30 Hz ATI six-axis industrial Force/Torque transducer (`observation.force_torque`, compressive normal force `F_n = -F_z` in Newtons).
- **Privacy & Sanitization:** Closed internal optical tactile camera (`audit_CAL_00_f15.png`, `audit_CLIP_03_f45.png`); strictly zero human faces possible, zero watermarks, zero audio streams, stripped container metadata.

## A Priori Physical Error-Budget Tolerance Derivation (Solver-Independent)
The verifier thresholds (`MRE <= 15%`, and every clip within `relative_error <= 20% OR abs_error <= 2.00 N`) are derived a priori from the physical measurement uncertainty of a GelSight Mini elastomer pad calibrated from 3 nonzero anchors, **independent of any reference solver**:
1. **Silicone elastomer viscoelastic hysteresis & contact-geometry shear coupling (`sigma_hyst ≈ 9%`):** Shore 00-30 silicone pads exhibit ~6–10% loading/unloading hysteresis and cross-grasp contact-patch variance (consistent with published GelSight Mini force-estimation benchmarks reporting ~1.0–1.5 N MAE / ~8–12% MRE even for supervised models on unseen grasps).
2. **30 Hz temporal peak-sampling quantization (`sigma_samp ≈ 3%`):** At `Δt = 33.3 ms`, discrete sampling can miss the continuous impulse apex by up to `±16.7 ms` (~2–4% peak attenuation).
3. **3-point nonlinear compliance interpolation uncertainty (`sigma_cal ≈ 4.5%`):** Mapping elastomer strain to Newtons across `[0, 27 N]` from only three nonzero anchors (`CAL_01..CAL_03`) adds ~4–5% model-form uncertainty between anchors.
4. **Root-sum-square (RSS) budget:** Combining `sqrt(9^2 + 3^2 + 4.5^2) ≈ 10.5%` (`1σ` relative) and a `~1.0 N` low-force floor (ATI zero-drift + sub-pixel marker centroid noise at `< 6 N` where relative error magnifies small Newton residuals) yields a **`2σ` per-clip bound of `20%` relative OR `2.00 N` absolute**, and an aggregate **`15%` MRE** ceiling (`~1.4σ` allowing modest calibration bias across 7 contacts).

## Solvability Reason & Shortcut Resistance
1. **Information source:** The `640x480` GelSight Mini tactile frames in `/workspace/input.mp4` record tri-color RGB photometric surface-normal shading together with sub-pixel 2D displacements of the `9x7` elastomer marker array across an unloaded baseline (`CAL_00 = 0.00 N`), 3 calibrated contact references (`CAL_01 = 6.27 N`, `CAL_02 = 14.76 N`, `CAL_03 = 25.38 N`), and 7 unseen test contacts (`CLIP_01`..`CLIP_07`) from the exact same physical sensor pad.
2. **Extraction & derivation:** Tracking individual marker centroids relative to the unloaded `CAL_00` rest grid separates shear-invariant incompressible radial elastomer compression ($\varepsilon_{\text{comp}}$) from tangential shear tilt, while photometric RGB difference integration yields the contact-patch indentation volume; fitting the nonlinear elastomer compliance curve strictly to `CAL_01..CAL_03` maps each test clip's peak deformation frame to calibrated Newtons.
3. **Bimodal / interior-step distribution, optical-flow & photometric-volume inversions:** The 7 unseen test clips follow a strongly bimodal real contact distribution (`[5.02, 7.75, 18.65, 20.23, 21.37, 24.54, 26.65] N`, ascending order `['CLIP_03', 'CLIP_06', 'CLIP_02', 'CLIP_05', 'CLIP_07', 'CLIP_01', 'CLIP_04']`), featuring a `+10.90 N` interior step between ranks 2 and 3, **4 photometric-volume inversions** (`398.1 > 177.9`, `634.0 > 578.8 > 533.0`, `836.1 > 784.3`), and **severe within-clip optical-flow inversions**:
   - **Within-clip Farneback optical-flow ranking FAILS (`3/7` positions correct):** `['CLIP_03', 'CLIP_07', 'CLIP_06', 'CLIP_05', 'CLIP_02', 'CLIP_01', 'CLIP_04']` (inverts `CLIP_07` at `21.37 N` below `CLIP_06` at `7.75 N`, and strictly reverses `CLIP_02 (18.65 N) > CLIP_05 (20.23 N) > CLIP_07 (21.37 N)`).
   - **ALL 22 smooth rank-only curve families FAIL (`reward = 0`) even with oracle `7/7` ranking** under `MRE <= 15%` and `<= 20% OR <= 2.00 N`:
     - `sqrt_CAL01_to_CAL03` (`CAL_01 + (CAL_03 - CAL_01) * sqrt(k/6)`): **`MRE = 18.06%`** (`CLIP_06` off by `+81.5%` / `+6.32 N`, `reward = 0`)
     - `sqrt_0_to_CAL03`: **`MRE = 27.38%`** (`CLIP_03`, `CLIP_06` fail, `reward = 0`)
     - `linspace_CAL01_to_CAL03`: **`MRE = 18.05%`** (`CLIP_02`, `CLIP_05` fail, `reward = 0`)
     - `evenly_spaced_k_over_7_times_CAL03`: **`MRE = 19.35%`** (`CLIP_02`, `CLIP_05` fail, `reward = 0`)
     - `piecewise_linear_CAL01_CAL02_CAL03`: **`MRE = 19.37%`** (`CLIP_02`, `CLIP_05` fail, `reward = 0`)
     - `log_CAL01_to_CAL03`: **`MRE = 16.39%`** (`CLIP_06` fails, `reward = 0`)
     - `geomspace_CAL01_to_CAL03`: **`MRE = 22.78%`** (3 clips fail, `reward = 0`)
     - `quad_CAL01_to_CAL03`: **`MRE = 27.65%`** (4 clips fail, `reward = 0`)
     - `smoothstep_CAL01_to_CAL03` / `cosine_CAL01_to_CAL03`: **`CLIP_02`, `CLIP_05` fail** (`reward = 0`)
     - Adversarial 200-exponent power sweep `CAL_01 + (CAL_03 - CAL_01) * (k/6)^p` (`p in [0.05, 8.0]`): best `p = 0.65` still gives **`MRE = 17.12%`**, `CLIP_06` fails (`reward = 0`)
     - Adversarial 200-exponent power sweep `CAL_03 * ((k+1)/7)^p` (`p in [0.05, 8.0]`): best `p = 0.85` still fails `CLIP_02`, `CLIP_05` (`reward = 0`)
     - Oracle least-squares fits (`linear`, `sqrt`, `log`, `exp`, and 3-parameter `a + b * (k/6)^p` swept over `p in [0.1, 6.0]`): **all fail (`reward = 0`)**.

## Calibration-Only Solvability, Cross-Architecture & Frontier Verification
See `authoring/verify_calibration_solver.py` and `authoring/calibration_solver_report.json`.

Using **only `/workspace/input.mp4` and the four calibration anchors (`CAL_00 = 0.00 N`, `CAL_01 = 6.27 N`, `CAL_02 = 14.76 N`, `CAL_03 = 25.38 N`)** (zero access to `tests/gt.json`):
1. **Cross-architecture marker extraction (`linux/amd64` & `linux/arm64` FFmpeg):** Uses `-sws_flags bitexact+accurate_rnd`, `cv2.connectedComponentsWithStats` with adaptive threshold fallback `(22, 20, 24, 18, 26)`, top-63 contrast selection, and a 3-frame temporal median filter on $\varepsilon_{\text{comp}}(t)$ to suppress single-frame H.264 quantization jitter, recovering `60/60` valid 7×9 marker grids on every test clip.
2. **Quantitative calibration-only accuracy:** Combining `80%` log-linear $\varepsilon_{\text{comp}}$ + `20%` linear self-calibrated photometric-stereo Winkler volume $V_w$ (fitted strictly on `CAL_01..CAL_03`, with baseline `CAL_00`) achieves:
   - **Exact `7/7` ascending order** (`CLIP_03 < CLIP_06 < CLIP_02 < CLIP_05 < CLIP_07 < CLIP_01 < CLIP_04`),
   - **`MRE = 10.32%`** (`<= 15%`), and **all `7/7` clips within `<= 1.94 N` absolute error (`<= 2.00 N`), with `6/7` also `<= 15.84%` relative error (`<= 20%`)**, **`reward = 1`**,
   - **Verified on real `linux/arm64` (`aarch64`) Docker container:** bit-for-bit identical output (`reward = 1`, `7/7` exact order, `MRE = 10.32%`, all `7/7` clips within `<= 1.94 N`).
3. **Fresh airgapped frontier evaluation on the revised bimodal clips:** `Gemini Neon (High)` (`27 min`, code execution enabled, `web_search = 0`, isolated workspace containing only `input.mp4` and `instruction.md`) **failed BOTH ranking AND magnitude calibration (`order_exact_match = false`, `MRE = 31.14% > 15.00%`, `5/7` clips outside tolerance: `CLIP_05 = 9.99 vs 20.23 N / 50.61%`, `CLIP_07 = 12.86 vs 21.37 N / 39.83%`, `CLIP_06 = 5.01 vs 7.75 N / 35.32%`, `CLIP_01 = 29.85 vs 24.54 N / 21.62%`, `CLIP_02 = 14.79 vs 18.65 N / 20.68%`) → `reward = 0`**.
