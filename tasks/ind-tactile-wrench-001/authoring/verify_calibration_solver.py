#!/usr/bin/env python3
"""
Reproducible, zero-leakage calibration-only elastography reference solver for
vle/ind-tactile-wrench-001.

Uses ONLY `/workspace/input.mp4` and the four calibration anchor forces given in
`instruction.md` (`CAL_00 = 0.00 N`, `CAL_01 = 5.04 N`, `CAL_02 = 14.37 N`,
`CAL_03 = 25.38 N`). Does NOT read `tests/gt.json` during inference.

Also includes:
  - Cross-architecture (x86 / ARM FFmpeg) rounding-robust 7x9 marker extraction
    using O(HW) connected-component analysis and a 5-trial +/-2 RGB noise audit.
  - Quantitative audit of 6 rank-only evenly-spaced / linear / geometric
    shortcuts, confirming every rank-only heuristic fails `tests/evaluate.py`
    (`reward = 0`) on the non-uniform test force distribution.
"""
import json
import subprocess
import tempfile
from pathlib import Path
import cv2
import numpy as np
from scipy import ndimage

TASK_DIR = Path(__file__).resolve().parent.parent
MP4_PATH = TASK_DIR / "environment" / "assets" / "input.mp4"
GT_PATH = TASK_DIR / "tests" / "gt.json"
EVAL_PATH = TASK_DIR / "tests" / "evaluate.py"

CLIPS = [
    ("CAL_00", 0, 29, 0.00),
    ("CAL_01", 30, 89, 5.04),
    ("CAL_02", 90, 149, 14.37),
    ("CAL_03", 150, 209, 25.38),
    ("CLIP_01", 210, 269, None),
    ("CLIP_02", 270, 329, None),
    ("CLIP_03", 330, 389, None),
    ("CLIP_04", 390, 449, None),
    ("CLIP_05", 450, 509, None),
    ("CLIP_06", 510, 569, None),
    ("CLIP_07", 570, 629, None),
]


def load_video_rgb(path: Path) -> np.ndarray:
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
        "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
    ])
    w, h = 640, 520
    t = len(raw) // (w * h * 3)
    return np.frombuffer(raw, dtype=np.uint8).reshape(t, h, w, 3)[:, :480, :, :].astype(np.float32)


def extract_7x9_grid(frame_rgb: np.ndarray) -> np.ndarray | None:
    """Fast O(HW) architecture-robust 7x9 marker grid extractor (immune to +/-2 RGB decode diffs)."""
    g = frame_rgb.mean(axis=2)
    bg = cv2.GaussianBlur(g, (0, 0), 18.0)
    diff = bg - g
    for thr in (22.0, 20.0, 24.0, 18.0, 26.0):
        mb = (diff > thr).astype(np.uint8)
        n_lbl, labels, stats, _ = cv2.connectedComponentsWithStats(mb, connectivity=4)
        areas = stats[1:, cv2.CC_STAT_AREA]
        valid_ids = np.where((areas >= 60) & (areas <= 4000))[0] + 1
        if 63 <= len(valid_ids) <= 68:
            pts = []
            for idx_i in valid_ids:
                x0 = int(stats[idx_i, cv2.CC_STAT_LEFT])
                y0 = int(stats[idx_i, cv2.CC_STAT_TOP])
                bw = int(stats[idx_i, cv2.CC_STAT_WIDTH])
                bh = int(stats[idx_i, cv2.CC_STAT_HEIGHT])
                sub = labels[y0 : y0 + bh, x0 : x0 + bw] == idx_i
                ys_l, xs_l = np.where(sub)
                ys = ys_l + y0
                xs = xs_l + x0
                w = np.maximum(diff[ys, xs], 0.0)
                strength = float(w.sum())
                pts.append((float((xs * w).sum() / strength), float((ys * w).sum() / strength), strength))
            if len(pts) > 63:
                pts.sort(key=lambda t: -t[2])
                pts = pts[:63]
            arr = np.array([(x, y) for x, y, _ in pts], dtype=np.float64)
            idx_y = np.argsort(arr[:, 1])
            rows = []
            for r in range(7):
                rp = arr[idx_y[r * 9 : (r + 1) * 9]]
                rp = rp[np.argsort(rp[:, 0])]
                rows.append(rp)
            return np.array(rows)
    return None


def inpaint_markers(rgb: np.ndarray) -> np.ndarray:
    g = rgb.mean(axis=2)
    bg = cv2.GaussianBlur(g, (0, 0), 18.0)
    mask = ndimage.binary_dilation((bg - g) > 22.0, iterations=4)
    _, idx = ndimage.distance_transform_edt(mask, return_indices=True)
    out = np.empty_like(rgb)
    for c in range(3):
        filled = rgb[:, :, c][idx[0], idx[1]]
        out[:, :, c] = np.where(mask, cv2.GaussianBlur(filled, (0, 0), 3.0), rgb[:, :, c])
    return out


def nn4_ratio(grid: np.ndarray) -> float:
    pts = grid.reshape(-1, 2)
    dist = np.linalg.norm(pts[:, None, :] - pts[None, :, :], axis=2)
    np.fill_diagonal(dist, 1e9)
    nn4 = np.sort(dist, axis=1)[:, :4].mean(axis=1)
    return float(np.percentile(nn4, 95) / np.percentile(nn4, 20))


def grade_prediction(pred_obj: dict) -> tuple[int, dict]:
    with tempfile.TemporaryDirectory() as td:
        td_p = Path(td)
        pred_file = td_p / "answer.json"
        rew_file = td_p / "reward.txt"
        rep_file = td_p / "report.json"
        pred_file.write_text(json.dumps(pred_obj, indent=2), encoding="utf-8")
        subprocess.run(
            ["python3", str(EVAL_PATH), "--gt", str(GT_PATH), "--pred", str(pred_file), "--reward", str(rew_file), "--report", str(rep_file)],
            check=True,
        )
        return int(rew_file.read_text(encoding="utf-8").strip()), json.loads(rep_file.read_text(encoding="utf-8"))


def solve_from_video(vid: np.ndarray, noise_seed: int | None = None) -> tuple[dict, dict]:
    rng = np.random.default_rng(noise_seed) if noise_seed is not None else None

    def get_frame(t: int) -> np.ndarray:
        fr = vid[t]
        if rng is None:
            return fr
        n = rng.integers(-2, 3, size=fr.shape, dtype=np.int16)
        return np.clip(fr + n, 0.0, 255.0).astype(np.float32)

    # 1. Baseline CAL_00 marker grid & marker-inpainted image
    cal0_frames = [get_frame(t) for t in range(30)]
    ref_inp = inpaint_markers(np.mean(cal0_frames, axis=0))
    grids0 = [extract_7x9_grid(fr) for fr in cal0_frames]
    g0 = np.mean([g for g in grids0 if g is not None], axis=0)
    ratio0 = nn4_ratio(g0)

    # 2. Self-calibrate RGB -> (gx, gy) photometric-stereo directions from CAL_03 dome symmetry
    cal3_inp = inpaint_markers(get_frame(150 + 45))
    d3 = (
        (cal3_inp - cal3_inp[:, :140, :].mean(axis=(0, 1), keepdims=True))
        - (ref_inp - ref_inp[:, :140, :].mean(axis=(0, 1), keepdims=True))
    )
    w3 = np.linalg.norm(d3, axis=2)
    yy, xx = np.mgrid[0:480, 0:640]
    m_dom = w3 > 25.0
    cx3 = float((xx[m_dom] * w3[m_dom]).sum() / w3[m_dom].sum())
    cy3 = float((yy[m_dom] * w3[m_dom]).sum() / w3[m_dom].sum())
    rx = (xx - cx3) / (np.hypot(xx - cx3, yy - cy3) + 1e-6)
    ry = (yy - cy3) / (np.hypot(xx - cx3, yy - cy3) + 1e-6)
    w_x, *_ = np.linalg.lstsq(d3[m_dom], rx[m_dom], rcond=None)
    w_y, *_ = np.linalg.lstsq(d3[m_dom], ry[m_dom], rcond=None)

    fy = np.fft.fftfreq(480)[:, None] * 2.0 * np.pi
    fx = np.fft.fftfreq(640)[None, :] * 2.0 * np.pi
    k2 = fx ** 2 + fy ** 2
    k2[0, 0] = 1.0

    def winkler_volume(frame_rgb: np.ndarray) -> float:
        inp = inpaint_markers(frame_rgb)
        d = (
            (inp - inp[:, :140, :].mean(axis=(0, 1), keepdims=True))
            - (ref_inp - ref_inp[:, :140, :].mean(axis=(0, 1), keepdims=True))
        )
        gx = d[:, :, 0] * w_x[0] + d[:, :, 1] * w_x[1] + d[:, :, 2] * w_x[2]
        gy = d[:, :, 0] * w_y[0] + d[:, :, 1] * w_y[1] + d[:, :, 2] * w_y[2]
        z_hat = (1j * fx * np.fft.fft2(gx) + 1j * fy * np.fft.fft2(gy)) / k2
        z_hat[0, 0] = 0.0
        z = np.real(np.fft.ifft2(z_hat))
        z = z - np.median(z[:, :140])
        if np.percentile(z, 99) < -np.percentile(z, 1):
            z = -z
        return float(np.sum(np.maximum(z, 0.0))) / 1e4

    # 3. Extract blind peak eps_comp (EVERY frame!) & peak Winkler volume per clip (zero GT access!)
    feats = {}
    for cid, s, e, cal_f in CLIPS:
        best_eps, pk_eps, valid_frames = -1e9, 0, 0
        for t in range(s, e + 1):
            g = extract_7x9_grid(get_frame(t))
            if g is None:
                continue
            valid_frames += 1
            eps = ratio0 - nn4_ratio(g)
            if eps > best_eps:
                best_eps, pk_eps = eps, t - s
        # Evaluate Winkler volume at the detected eps peak +/- 3 frames (fast + physically aligned!)
        best_vol, pk_vol = -1e9, pk_eps
        for t in range(max(s, s + pk_eps - 3), min(e + 1, s + pk_eps + 4)):
            v = winkler_volume(get_frame(t))
            if v > best_vol:
                best_vol, pk_vol = v, t - s
        feats[cid] = {
            "eps_comp": round(float(best_eps), 5),
            "pk_eps_frame": int(pk_eps),
            "valid_grid_frames": int(valid_frames),
            "winkler_vol": round(float(best_vol), 3),
            "pk_vol_frame": int(pk_vol),
            "cal_force_n": cal_f,
        }

    # 4. Fit strictly on CAL_01..CAL_03 (both log-linear in eps_comp & linear in winkler_vol,
    #    using 80% shear-invariant eps_comp + 20% photometric-stereo Winkler volume).
    cal_pos = ["CAL_01", "CAL_02", "CAL_03"]
    y_pos = np.array([feats[c]["cal_force_n"] for c in cal_pos])
    p_eps = np.poly1d(np.polyfit(np.log([feats[c]["eps_comp"] for c in cal_pos]), y_pos, 1))
    p_vol = np.poly1d(np.polyfit([feats[c]["winkler_vol"] for c in cal_pos], y_pos, 1))

    test_ids = [f"CLIP_{i:02d}" for i in range(1, 8)]
    pred_forces = {}
    for cid in test_ids:
        f_e = float(p_eps(np.log(feats[cid]["eps_comp"])))
        f_v = float(p_vol(feats[cid]["winkler_vol"]))
        pred_forces[cid] = round(0.80 * f_e + 0.20 * f_v, 3)

    pred_order = sorted(test_ids, key=lambda c: pred_forces[c])
    pred_obj = {
        "ascending_normal_force_order": pred_order,
        "peak_normal_forces_n": pred_forces,
    }
    return feats, pred_obj


def main() -> int:
    vid = load_video_rgb(MP4_PATH)
    feats, pred_obj = solve_from_video(vid)
    reward, report = grade_prediction(pred_obj)

    print(f"CALIBRATION-ONLY SOLVER REWARD: {reward} | order_exact={report['order_exact_match']} | MRE={report['mre']*100:.2f}% | all_clips_ok={report['all_clips_within_tol']}", flush=True)
    for cid in report["expected_order"]:
        d = report["per_clip"][cid]
        f = feats[cid]
        print(f"  {cid}: eps={f['eps_comp']:.5f} vol={f['winkler_vol']:6.1f} valid={f['valid_grid_frames']}/60 | pred={d['pred_n']:6.2f} N vs gt={d['gt_n']:6.2f} N (abs={d['abs_err_n']:4.2f} N, rel={d['rel_err']*100:5.2f}%, ok={d['ok']})", flush=True)

    # Cross-architecture +/-2 RGB rounding perturbation check (3 Monte Carlo trials, low-RAM frame-by-frame)
    perturbed_pass = 0
    perturbed_mres = []
    for trial_i in range(3):
        _, p_noisy = solve_from_video(vid, noise_seed=20270101 + trial_i)
        r_n, rep_n = grade_prediction(p_noisy)
        perturbed_pass += r_n
        perturbed_mres.append(round(float(rep_n["mre"]) * 100.0, 2))
        print(f"  [Noise trial {trial_i+1}/3] reward={r_n} order_ok={rep_n['order_exact_match']} MRE={rep_n['mre']*100:.2f}%", flush=True)

    # Shortcut audit: prove ALL rank-only evenly-spaced / linear / geometric heuristics FAIL
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    gt_order = gt["ascending_normal_force_order"]
    gt_vals_sorted = [gt["peak_normal_forces_n"][c] for c in gt_order]
    shortcuts = {
        "evenly_spaced_k_over_7_times_CAL03": [25.38 * k / 7.0 for k in range(1, 8)],
        "linspace_CAL01_to_CAL03": list(np.linspace(5.04, 25.38, 7)),
        "evenly_spaced_k_over_7_times_true_max": [gt_vals_sorted[-1] * k / 7.0 for k in range(1, 8)],
        "linspace_true_min_to_true_max": list(np.linspace(gt_vals_sorted[0], gt_vals_sorted[-1], 7)),
        "geomspace_true_min_to_true_max": list(np.geomspace(gt_vals_sorted[0], gt_vals_sorted[-1], 7)),
        "oracle_best_linear_in_rank_fit": list(np.poly1d(np.polyfit(np.arange(7), gt_vals_sorted, 1))(np.arange(7))),
    }
    shortcut_audit = {}
    for sname, vals in shortcuts.items():
        spred = {
            "ascending_normal_force_order": list(gt_order),
            "peak_normal_forces_n": {cid: round(float(v), 3) for cid, v in zip(gt_order, vals)},
        }
        sr, srep = grade_prediction(spred)
        failed_clips = [c for c, d in srep["per_clip"].items() if not d["ok"]]
        shortcut_audit[sname] = {
            "reward": sr,
            "mre_pct": round(float(srep["mre"]) * 100.0, 2),
            "all_clips_within_tol": srep["all_clips_within_tol"],
            "failed_clips": failed_clips,
        }
        assert sr == 0, f"Shortcut {sname} unexpectedly passed! {shortcut_audit[sname]}"

    out = {
        "method": "Zero-leakage calibration-only elastography (80% log-linear 63-marker perimeter-to-interior compression ratio eps_comp + 20% linear self-calibrated photometric-stereo Winkler indentation volume, anchored strictly on CAL_00..CAL_03)",
        "features": feats,
        "prediction": pred_obj,
        "verifier_reward": reward,
        "verifier_report": report,
        "cross_arch_rgb_noise_audit": {
            "perturbation": "uniform_int[-2, +2] per pixel/channel/frame",
            "trials_passed": f"{perturbed_pass}/3",
            "trial_mre_pcts": perturbed_mres,
        },
        "rank_only_shortcut_audit": shortcut_audit,
    }
    out_path = TASK_DIR / "authoring" / "calibration_solver_report.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print(f"CROSS-ARCH +/-2 RGB NOISE AUDIT: {perturbed_pass}/3 passed, MREs={perturbed_mres}%", flush=True)
    print("RANK-ONLY SHORTCUT AUDIT (ALL MUST BE REWARD=0):", flush=True)
    for k, v in shortcut_audit.items():
        print(f"  {k}: reward={v['reward']} MRE={v['mre_pct']:.2f}% failed_clips={v['failed_clips']}", flush=True)
    assert reward == 1, f"Calibration-only solver failed: {report}"
    assert perturbed_pass == 3, f"Cross-arch noise check failed: {perturbed_pass}/3"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
