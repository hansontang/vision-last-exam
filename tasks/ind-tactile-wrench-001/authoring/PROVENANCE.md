# Provenance & Solvability: `ind-tactile-wrench-001`

## Dataset Provenance
- **Dataset:** TaF-Dataset (`jiamig/taf-dataset`, MIT License; also distributed as `Voxel51/TaF-Tactile-Force`)
- **Source Sequence:** `taf_dataset/gs_mini/gs_mini_obj1` (GelSight Mini vision-based tactile sensor with `9x7` black marker array and tri-color RGB photometric-stereo LEDs)
- **Independent Objective Ground Truth:** Synchronized 30 Hz ATI six-axis industrial Force/Torque transducer (`observation.force_torque`, compressive normal force `F_n = -F_z` in Newtons, tangential shear `F_x, F_y`, and contact torques `T_x, T_y`).
- **Privacy & Sanitization:** Closed internal optical tactile camera (`audit_CAL_00_f15.png`, `audit_CLIP_03_f45.png`); strictly zero human faces possible, zero watermarks, zero audio streams, stripped container metadata.

## Solver-Independent Contact Selection Protocol (`authoring/build_task.py`)
All 10 contact clips (`CAL_01..CAL_03` and `CLIP_01..CLIP_07`) are selected **deterministically and exclusively from the 6-axis ATI ground-truth file `obj1_ft.npy`**, before decoding any video frames or running any visual/calibration solver:
1. **Local peak extraction:** Find all strict local maxima of $F_n = -F_z \ge 3.0\text{ N}$ over `[k - 45, k + 15)` across all 9 episodes, greedy deduplicated with `>= 120`-frame separation.
2. **Pad-interior center-of-pressure filter:** Require $r = \sqrt{T_x^2 + T_y^2} / F_n \le 8.0\text{ mm}$ so the contact sits inside the `18.6 × 14.3 mm` GelSight Mini active elastomer pad rather than levering against the rigid plastic bezel.
3. **Dynamic loading ramp & viscoelastic pre-history isolation:** Require $(F_n[k] - \min F_n[k-45:k]) / F_n[k] \ge 0.25$ (excluding flat sustained holds/creep) and $\max F_n[k-120:k-15] \le 0.85 \, F_n[k]$ (excluding contacts immediately following a larger grasp within the preceding `4.0 s` stress-relaxation window). This yields `54` clean isolated contacts purely from `obj1_ft.npy`.
4. **A priori target grid & deterministic shuffle:** Deterministically pick the nearest unused isolated peak (`>= 180`-frame separation) to round a priori calibration targets `[12.0, 14.5, 25.5] N` (`CAL_01 = 11.85 N`, `CAL_02 = 14.46 N`, `CAL_03 = 25.38 N`) and bimodal unseen test targets `[5.0, 8.5, 18.5, 20.0, 21.5, 24.5, 26.5] N` (`[5.12, 8.43, 18.32, 20.23, 21.37, 24.54, 26.65] N`, `min_gap = 1.14 N`, `+9.89 N` interior step), then permute `CLIP_01..CLIP_07` with fixed seed `np.random.default_rng(42)`.

## A Priori Physical Error-Budget Tolerance Derivation (Solver-Independent)
The verifier thresholds (`MRE <= 15%`, and every clip within `relative_error <= 20% OR abs_error <= 2.00 N`) are grounded in published GelSight Mini force-estimation physics and direct source-dataset measurements:
- **Published benchmarks:** FEATS (Helmut et al., `arXiv:2411.03315`) reports `~0.51–0.52 N` FEA-vs-F/T MAE and `< 0.8 N` normal-force MAE (`< 1.0 N` cross-sensor) for supervised U-Nets; dynamic/unknown-geometry GelSight force regression (Yuan et al., *Sensors* 2017) reports `0.62–1.2 N` RMSE.
- **Direct empirical measurements on `gs_mini_obj1`:** Within-clip loading-vs-unloading viscoelastic hysteresis at matched visual deformation on calibration clips is `1.25–2.20 N` (`CAL_02`) to `3.63 N` (`CAL_03`), and cross-episode low-force dispersion at matched marker compression has `IQR = 1.69 N`.
- Combining elastomer hysteresis (`~9%`), 30 Hz temporal peak-sampling quantization (`~3%`), and 3-point compliance interpolation (`~4.5%`) in quadrature gives `1σ ≈ 10.5%` → `2σ = 20%` per-clip relative bound, `2.00 N` low-force floor, and `15%` MRE ceiling.

## Solvability, Cross-Architecture Parity, Shortcut Audit & Frontier Verification
See `authoring/verify_calibration_solver.py` and `authoring/calibration_solver_report.json`.

Using **only `/workspace/input.mp4` and the four calibration anchors (`CAL_00 = 0.00 N`, `CAL_01 = 11.85 N`, `CAL_02 = 14.46 N`, `CAL_03 = 25.38 N`)** (zero access to `tests/gt.json`):
1. **Zero-leakage pure 2-parameter Hertzian power-law solver (`F_n = K * eps_comp^alpha`, zero blend weights):** Extracting the 3-frame median-filtered shear-invariant perimeter-to-interior marker compression ratio $\varepsilon_{\text{comp}}$ (`60/60` valid 7×9 marker grids on every clip, `-sws_flags bitexact+accurate_rnd`) and fitting `F_n = K * eps_comp^alpha` strictly on `CAL_01..CAL_03` (naturally anchored at `CAL_00 = (0, 0)`) achieves:
   - **Exact `7/7` ascending order** (`CLIP_07 < CLIP_05 < CLIP_02 < CLIP_01 < CLIP_04 < CLIP_06 < CLIP_03`),
   - **`MRE = 11.10%`** (`<= 15%`), with **all `7/7` clips passing `<= 20%` relative error alone (`6.57% – 18.98%`, zero reliance on the `2.00 N` floor; `CLIP_07 = 5.61 vs 5.12 N`, `0.49 N` / `9.63%`)**, **`reward = 1`**,
   - **Verified on real `linux/arm64` (`aarch64`) Docker container:** 100% bit-for-bit identical output (`reward = 1`, `7/7` exact order, `MRE = 11.10%`, max clip rel `18.98%`).
2. **Shortcut audit (within-clip optical flow + all 22 rank-only curve families FAIL):**
   - **Within-clip Farneback optical-flow ranking FAILS:** predicts `['CLIP_07', 'CLIP_05', 'CLIP_02', 'CLIP_04', 'CLIP_01', 'CLIP_06', 'CLIP_03']` (inverts `CLIP_04` at `21.37 N` below `CLIP_01` at `20.23 N`).
   - **All 22 smooth rank-only curves FAIL (`reward = 0`) even given oracle `7/7` ranking:**
     - `sqrt_CAL01_to_CAL03`: `MRE = 37.70%` (`reward = 0`)
     - `sqrt_0_to_CAL03`: `MRE = 24.57%` (`reward = 0`)
     - `linspace_CAL01_to_CAL03`: `MRE = 32.88%` (`reward = 0`)
     - `piecewise_linear_CAL01_CAL02_CAL03`: `MRE = 38.29%` (`reward = 0`)
     - Adversarial 200-exponent power sweeps (`p in [0.05, 8.0]`) on both `[CAL_01, CAL_03]` (`32.43% MRE`) and `[0, CAL_03]` (`CLIP_01, CLIP_02` fail), S-curves (`smoothstep`/`cosine`), `log`/`cbrt`/`quad`/`geomspace`, and oracle least-squares (`linear`, `sqrt`, `log`, `exp`, 3-param `a + b*u^p`): **all `reward = 0`**.
3. **Fresh airgapped frontier evaluation on the final solver-independent set:** `Gemini Neon (High)` (`25 min`, Python/OpenCV/SciPy/FFmpeg code execution enabled, `web_search = 0`, isolated workspace containing only `input.mp4` and `instruction.md`) **failed BOTH ranking AND magnitude calibration (`order_exact_match = false` — swapped `CLIP_05` and `CLIP_07`; `MRE = 35.90% > 15.00%`; `CLIP_07 = 13.52 vs 5.12 N` [`+164.01%` / `+8.40 N`], `CLIP_05 = 13.02 vs 8.43 N` [`+54.38%` / `+4.59 N`]) → `reward = 0`**.
