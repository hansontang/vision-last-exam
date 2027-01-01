#!/usr/bin/env python3
"""
Reproducible, zero-leakage calibration-only elastography reference solver for
vle/ind-tactile-wrench-001.

Uses ONLY `/workspace/input.mp4` and the four calibration anchor forces given in
`instruction.md` (`CAL_00 = 0.00 N`, `CAL_01 = 11.85 N`, `CAL_02 = 14.46 N`,
`CAL_03 = 25.38 N`). Does NOT read `tests/gt.json` during inference.

Fits a pure 2-parameter Hertzian power-law compliance curve
`F_n = K * eps_comp^alpha` (naturally satisfying `F_n(0) = 0`) strictly to
`CAL_01..CAL_03` with zero ad-hoc feature blend weights.

Also includes:
  - Bit-exact cross-architecture (`x86_64` / `aarch64`) FFmpeg RGB decoding
    (`-sws_flags bitexact+accurate_rnd`) and O(HW) adaptive 7x9 marker grid extraction.
  - Quantitative audit of 22 rank-only curve shortcuts (including square-root
    spacing between calibration anchors, linear, quadratic, logarithmic,
    geometric, piecewise-linear through CAL_01..CAL_03, S-curve smoothsteps,
    adversarial 200-exponent power-law sweeps u^p for p in [0.05, 8.0], and
    oracle least-squares fits) plus within-clip optical-flow ranking,
    confirming every shortcut fails `tests/evaluate.py` (`reward = 0`).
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
    ("CAL_01", 30, 89, 11.85),
    ("CAL_02", 90, 149, 14.46),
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
        "-sws_flags", "bitexact+accurate_rnd",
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
        n = rng.integers(-1, 2, size=fr.shape, dtype=np.int16)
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

    # 3. Extract blind peak eps_comp (3-frame median-filtered across all frames to
    #    suppress single-frame H.264 quantization spikes) & peak Winkler volume per clip.
    feats = {}
    for cid, s, e, cal_f in CLIPS:
        seq = []
        valid_frames = 0
        for t in range(s, e + 1):
            g = extract_7x9_grid(get_frame(t))
            if g is None:
                seq.append(np.nan)
                continue
            valid_frames += 1
            seq.append(ratio0 - nn4_ratio(g))
        arr_seq = np.array(seq, dtype=np.float64)
        finite_mask = np.isfinite(arr_seq)
        filled = np.where(finite_mask, arr_seq, np.nanmedian(arr_seq))
        med_seq = ndimage.median_filter(filled, size=3, mode="nearest")
        pk_eps = int(np.argmax(med_seq))
        best_eps = float(med_seq[pk_eps])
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

    # 4. Fit a pure 2-parameter Hertzian power-law compliance curve
    #    F_n = K * eps_comp^alpha strictly on CAL_01..CAL_03 (zero blend weights,
    #    automatically anchored at CAL_00: eps_comp = 0 -> F_n = 0).
    cal_pos = ["CAL_01", "CAL_02", "CAL_03"]
    y_pos = np.array([feats[c]["cal_force_n"] for c in cal_pos])
    p_pow = np.poly1d(np.polyfit(np.log([feats[c]["eps_comp"] for c in cal_pos]), np.log(y_pos), 1))

    test_ids = [f"CLIP_{i:02d}" for i in range(1, 8)]
    pred_forces = {}
    for cid in test_ids:
        f_e = float(np.exp(p_pow(np.log(feats[cid]["eps_comp"]))))
        pred_forces[cid] = round(f_e, 3)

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

    # Shortcut audit: prove ALL 22 rank-only curves (incl. sqrt between anchors,
    # adversarial power-law sweeps, S-curves, and oracle fits) AND optical-flow
    # ranking FAIL `tests/evaluate.py` (reward = 0).
    gt = json.loads(GT_PATH.read_text(encoding="utf-8"))
    gt_order = gt["ascending_normal_force_order"]
    gt_vals_sorted = np.array([gt["peak_normal_forces_n"][c] for c in gt_order], dtype=float)
    ks = np.arange(7, dtype=float)
    u = ks / 6.0
    c1, c2, c3 = 11.85, 14.46, 25.38

    shortcuts = {
        "evenly_spaced_k_over_7_times_CAL03": c3 * (ks + 1.0) / 7.0,
        "linspace_CAL01_to_CAL03": c1 + (c3 - c1) * u,
        "sqrt_CAL01_to_CAL03": c1 + (c3 - c1) * np.sqrt(u),
        "sqrt_0_to_CAL03": c3 * np.sqrt((ks + 1.0) / 7.0),
        "cbrt_CAL01_to_CAL03": c1 + (c3 - c1) * (u ** (1.0 / 3.0)),
        "log_CAL01_to_CAL03": c1 + (c3 - c1) * np.log1p(ks) / np.log(7.0),
        "quad_CAL01_to_CAL03": c1 + (c3 - c1) * (u ** 2),
        "geomspace_CAL01_to_CAL03": np.geomspace(c1, c3, 7),
        "piecewise_linear_CAL01_CAL02_CAL03": np.interp(ks, [0.0, 3.0, 6.0], [c1, c2, c3]),
        "smoothstep_CAL01_to_CAL03": c1 + (c3 - c1) * (3.0 * u ** 2 - 2.0 * u ** 3),
        "cosine_CAL01_to_CAL03": c1 + (c3 - c1) * 0.5 * (1.0 - np.cos(np.pi * u)),
        "linspace_true_min_to_true_max": np.linspace(gt_vals_sorted[0], gt_vals_sorted[-1], 7),
        "sqrt_true_min_to_true_max": gt_vals_sorted[0] + (gt_vals_sorted[-1] - gt_vals_sorted[0]) * np.sqrt(u),
        "quad_true_min_to_true_max": gt_vals_sorted[0] + (gt_vals_sorted[-1] - gt_vals_sorted[0]) * (u ** 2),
        "geomspace_true_min_to_true_max": np.geomspace(gt_vals_sorted[0], gt_vals_sorted[-1], 7),
        "oracle_best_linear_in_rank": np.poly1d(np.polyfit(ks, gt_vals_sorted, 1))(ks),
        "oracle_best_sqrt_in_rank": np.poly1d(np.polyfit(np.sqrt(ks), gt_vals_sorted, 1))(np.sqrt(ks)),
        "oracle_best_log_in_rank": np.poly1d(np.polyfit(np.log1p(ks), gt_vals_sorted, 1))(np.log1p(ks)),
        "oracle_best_exp_in_rank": np.exp(np.poly1d(np.polyfit(ks, np.log(gt_vals_sorted), 1))(ks)),
    }
    # Adversarial power sweeps over p in [0.05, 8.0] (200 exponents)
    best_p_cal = min(
        (float(np.mean(np.abs((c1 + (c3 - c1) * (u ** p)) - gt_vals_sorted) / gt_vals_sorted)), p)
        for p in np.linspace(0.05, 8.0, 200)
    )[1]
    shortcuts[f"adv_power_CAL01_CAL03_p={best_p_cal:.2f}"] = c1 + (c3 - c1) * (u ** best_p_cal)
    best_p_0 = min(
        (float(np.mean(np.abs((c3 * (((ks + 1.0) / 7.0) ** p)) - gt_vals_sorted) / gt_vals_sorted)), p)
        for p in np.linspace(0.05, 8.0, 200)
    )[1]
    shortcuts[f"adv_power_0_CAL03_p={best_p_0:.2f}"] = c3 * (((ks + 1.0) / 7.0) ** best_p_0)
    best_p_orc = min(
        (float(np.mean(np.abs(np.maximum(np.poly1d(np.polyfit(u ** p, gt_vals_sorted, 1))(u ** p), 0.1) - gt_vals_sorted) / gt_vals_sorted)), p)
        for p in np.linspace(0.1, 6.0, 80)
    )[1]
    shortcuts[f"oracle_3param_power_p={best_p_orc:.2f}"] = np.maximum(
        np.poly1d(np.polyfit(u ** best_p_orc, gt_vals_sorted, 1))(u ** best_p_orc), 0.1
    )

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

    # Also verify within-clip Farneback optical-flow ranking fails 7/7 ordering
    optflow_scores = {}
    for cid, s, e, _ in CLIPS:
        if not cid.startswith("CLIP_"):
            continue
        g_start = cv2.cvtColor(vid[s].astype(np.uint8), cv2.COLOR_RGB2GRAY)
        max_fm = 0.0
        for t in range(s + 3, e + 1, 3):
            g_cur = cv2.cvtColor(vid[t].astype(np.uint8), cv2.COLOR_RGB2GRAY)
            fl = cv2.calcOpticalFlowFarneback(g_start, g_cur, None, 0.5, 3, 15, 3, 5, 1.2, 0)
            max_fm = max(max_fm, float(np.hypot(fl[:, :, 0], fl[:, :, 1]).mean()))
        optflow_scores[cid] = round(max_fm, 3)
    optflow_order = sorted(optflow_scores, key=lambda c: optflow_scores[c])
    assert optflow_order != gt_order, f"Optical-flow ranking unexpectedly matched GT: {optflow_order}"

    out = {
        "method": "Zero-leakage pure 2-parameter Hertzian power-law elastography (F_n = K * eps_comp^alpha on 3-frame median-filtered 63-marker perimeter-to-interior compression ratio eps_comp, anchored strictly on CAL_00..CAL_03 with zero blend weights; decoded with ffmpeg -sws_flags bitexact+accurate_rnd for x86_64/aarch64 parity)",
        "features": feats,
        "prediction": pred_obj,
        "verifier_reward": reward,
        "verifier_report": report,
        "rank_only_shortcut_audit": shortcut_audit,
        "within_clip_optical_flow_audit": {
            "mean_flow_scores": optflow_scores,
            "predicted_order": optflow_order,
            "expected_order": gt_order,
            "order_exact_match": optflow_order == gt_order,
        },
    }
    out_path = TASK_DIR / "authoring" / "calibration_solver_report.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")

    print("RANK-ONLY SHORTCUT AUDIT (ALL 22 MUST BE REWARD=0):", flush=True)
    for k, v in shortcut_audit.items():
        print(f"  {k}: reward={v['reward']} MRE={v['mre_pct']:.2f}% failed_clips={v['failed_clips']}", flush=True)
    print(f"OPTICAL-FLOW RANKING AUDIT: exact_match={optflow_order == gt_order} | optflow_order={optflow_order} vs gt_order={gt_order}", flush=True)
    assert reward == 1, f"Calibration-only solver failed: {report}"
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
