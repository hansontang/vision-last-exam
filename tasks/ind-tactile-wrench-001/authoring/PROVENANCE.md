# Provenance & Solvability: `ind-tactile-wrench-001`

## Dataset Provenance
- **Dataset:** TaF-Dataset (`jiamig/taf-dataset`, MIT License; also distributed as `Voxel51/TaF-Tactile-Force`)
- **Source Sequence:** `taf_dataset/gs_mini/gs_mini_obj1` (GelSight Mini vision-based tactile sensor with `9x7` black marker array and tri-color RGB photometric-stereo LEDs)
- **Independent Objective Ground Truth:** Synchronized 30 Hz ATI six-axis industrial Force/Torque transducer (`observation.force_torque`, compressive normal force `F_n = -F_z` in Newtons, tangential shear `F_x, F_y`, and contact torques `T_x, T_y`).
- **Privacy & Sanitization:** Closed internal optical tactile camera (`audit_CAL_00_f15.png`, `audit_CLIP_03_f45.png`); strictly zero human faces possible, zero watermarks, zero audio streams, stripped container metadata.

## Solver-Independent Contact Selection Protocol (`authoring/build_task.py`)
All 7 contact clips (`CAL_01..CAL_02` and `CLIP_01..CLIP_05`) are selected **deterministically and exclusively from the 6-axis ATI ground-truth file `obj1_ft.npy`**, before decoding any video frames or running any visual/calibration solver:
1. **Local peak extraction:** Find all strict local maxima of $F_n = -F_z \ge 3.0\text{ N}$ over `[k - 45, k + 15)` across all 9 episodes, greedy deduplicated with `>= 120`-frame separation.
2. **Pad-interior center-of-pressure filter:** Require $r = \sqrt{T_x^2 + T_y^2} / F_n \le 8.0\text{ mm}$ so the contact sits inside the `18.6 × 14.3 mm` GelSight Mini active elastomer pad rather than levering against the rigid plastic bezel.
3. **Dynamic loading ramp & viscoelastic pre-history isolation:** Require $(F_n[k] - \min F_n[k-45:k]) / F_n[k] \ge 0.25$ (excluding flat sustained holds/creep) and $\max F_n[k-120:k-15] \le 0.85 \, F_n[k]$ (excluding contacts immediately following a larger grasp within the preceding `4.0 s` stress-relaxation window). This yields `54` clean isolated contacts purely from `obj1_ft.npy`.
4. **Endpoint-only calibration & bimodal unseen test targets:** Deterministically pick the nearest unused isolated peak (`>= 180`-frame separation) to round a priori endpoint calibration targets `[5.0, 25.5] N` (`CAL_01 = 5.12 N`, `CAL_02 = 25.38 N`, with zero interior calibration anchors that could bridge the bimodal step via joint-rank interpolation) and bimodal unseen test targets `[8.5, 20.0, 21.5, 24.5, 26.5] N` (`[8.43, 20.23, 21.37, 24.54, 26.65] N`, `min_gap = 1.15 N`, `+11.80 N` interior jump, `5! = 120` permutations -> `0.83% << 5%` random-guess probability), then permute `CLIP_01..CLIP_05` with fixed seed `np.random.default_rng(42)`.

## A Priori Physical Error-Budget Tolerance Derivation (Solver-Independent)
The verifier thresholds (`MRE <= 15%`, and every clip within `relative_error <= 20% OR abs_error <= 2.00 N`) are grounded in published GelSight Mini force-estimation physics and direct source-dataset measurements:
- **Published benchmarks:** FEATS (Helmut et al., `arXiv:2411.03315`) reports `~0.51–0.52 N` FEA-vs-F/T MAE and `< 0.8 N` normal-force MAE (`< 1.0 N` cross-sensor) for supervised U-Nets; dynamic/unknown-geometry GelSight force regression (Yuan et al., *Sensors* 2017) reports `0.62–1.2 N` RMSE.
- **Direct empirical measurements on `gs_mini_obj1`:** Within-clip loading-vs-unloading viscoelastic hysteresis at matched visual deformation reaches `1.25–2.20 N` at moderate load and `3.63 N` at `25.38 N`, and cross-episode low-force dispersion at matched marker compression has `IQR = 1.69 N`.
- Combining elastomer hysteresis (`~9%`), 30 Hz temporal peak-sampling quantization (`~3%`), and compliance-curve calibration (`~4.5%`) in quadrature gives `1σ ≈ 10.5%` → `2σ = 20%` per-clip relative bound, `2.00 N` low-force floor, and `15%` MRE ceiling.

## Solvability, Cross-Architecture Parity, Joint-Rank Shortcut Audit & Frontier Verification
See `authoring/verify_calibration_solver.py` and `authoring/calibration_solver_report.json`.

Using **only `/workspace/input.mp4` and the three calibration anchors (`CAL_00 = 0.00 N`, `CAL_01 = 5.12 N`, `CAL_02 = 25.38 N`)** (zero access to `tests/gt.json`):
1. **Zero-leakage pure 2-parameter Hertzian power-law solver (`F_n = K * eps_comp^alpha`, zero blend weights):** Extracting the 3-frame median-filtered shear-invariant perimeter-to-interior marker compression ratio $\varepsilon_{\text{comp}}$ (`60/60` valid 7×9 marker grids on every clip, `-sws_flags bitexact+accurate_rnd`) and uniquely solving `F_n = K * eps_comp^alpha` (`alpha = 0.84388, K = 365.0147`) from `CAL_01` and `CAL_02` (naturally anchored at `CAL_00 = (0, 0)`) achieves:
   - **Exact `5/5` ascending order** (`CLIP_05 < CLIP_04 < CLIP_02 < CLIP_03 < CLIP_01`),
   - **`MRE = 13.73%`** (`<= 15%`), with **all `5/5` clips passing `<= 20%` relative error alone (`11.34% – 18.84%`, zero reliance on the `2.00 N` floor)**, **`reward = 1`**,
   - **Verified on real `linux/arm64` (`aarch64`) Docker container:** 100% bit-for-bit identical output (`reward = 1`, `5/5` exact order, `MRE = 13.73%`, max clip rel `18.84%`).
2. **Joint-rank interpolation & standalone shortcut audit (ALL FAIL `reward = 0`, even assuming PERFECT oracle 8-clip joint ranking across `CAL_00..CAL_02 + CLIP_01..CLIP_05`):**
   - **Joint-rank piecewise-linear interpolation** (extrapolated): `MRE = 17.21%` (> 15%) and `CLIP_04` fails (`-34.7%` / `-7.01 N`) → `reward = 0`.
   - **Joint-rank piecewise-linear (clamped `np.interp`)**: `MRE = 16.08%` (> 15%) and `CLIP_04` fails → `reward = 0`.
   - **Every other joint-rank curve family also exceeds 15% MRE AND fails per-clip:** `joint_pw_sqrt` (`19.57%`), `joint_pw_quad` (`33.40%`), `joint_global_lin` (`16.67%`), `joint_pow_rank` (`16.80%`), `joint_ols_lin` (`16.88%`), `joint_ols_quad` (`15.47%`), `joint_ols_sqrt` (`19.40%`), `joint_pchip` (`15.34%`), and **all 200 exponents** of `joint_pw_pow(p)` (`p in [0.05, 8.0]`, best `MRE = 17.20%`) → **all `reward = 0`**.
   - **Actual Lucas-Kanade optical flow joint-rank linear interpolation:** fails in both modes — `from_cal00` (`order_exact = false`, `MRE = 191.88%`, `reward = 0`) and `within_clip` (`order_exact = false`, `MRE = 21.43%`, `reward = 0`).
   - **All 14 standalone rank-only curve families + 400 swept power-law exponents (`p in [0.05, 8.0]`):** all `reward = 0`.
3. **Fresh airgapped frontier evaluation on the final endpoint-calibrated task:** `Gemini Neon (High)` (`22 min`, Python/OpenCV/SciPy/FFmpeg code execution enabled, `web_search = 0`, isolated workspace containing only `input.mp4` and `instruction.md`) **recovered exact `5/5` ranking (`order_exact_match = true`) yet still FAILED magnitude estimation decisively (`MRE = 30.97% > 15.00%`; `3/5` clips failed: `CLIP_05 = 4.60 vs 8.43 N` [`-45.46%`], `CLIP_04 = 11.80 vs 20.23 N` [`-41.66%`], `CLIP_02 = 13.30 vs 21.37 N` [`-37.77%`]) → `reward = 0`**, directly confirming that accurate ranking alone is insufficient without genuine physical force-magnitude calibration.
