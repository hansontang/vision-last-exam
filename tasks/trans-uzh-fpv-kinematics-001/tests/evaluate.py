#!/usr/bin/env python3
"""Strict deterministic binary verifier for trans-uzh-fpv-kinematics-001."""
import argparse
import json
import math
from pathlib import Path


def _reject_constant(val: str):
    raise ValueError(f"Non-standard JSON constant not allowed: {val}")


def _strict_pairs_hook(pairs):
    obj = {}
    norm_seen = set()
    for k, v in pairs:
        if k in obj:
            raise ValueError(f"Duplicate JSON object key: {k!r}")
        nk = k.strip()
        if nk in norm_seen:
            raise ValueError(f"Whitespace-colliding JSON key: {k!r}")
        norm_seen.add(nk)
        obj[k] = v
    return obj


def _parse_finite_float(val):
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    try:
        f = float(val)
    except (OverflowError, ValueError, TypeError):
        return None
    if not math.isfinite(f):
        return None
    return f


def _parse_exact_int(val):
    if isinstance(val, bool):
        return None
    if isinstance(val, int):
        if abs(val) > 10**9:
            return None
        return val
    return None


def _write_out(reward_path: Path, report_path: Path, reward: int, report: dict):
    reward_path.write_text(f"{int(reward)}\n", encoding="utf-8")
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=True) + "\n", encoding="utf-8")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gt", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--reward", required=True)
    ap.add_argument("--report", required=True)
    args = ap.parse_args()

    gt = json.loads(Path(args.gt).read_text(encoding="utf-8"))
    reward_p = Path(args.reward)
    report_p = Path(args.report)
    pred_p = Path(args.pred)

    if not pred_p.is_file():
        _write_out(reward_p, report_p, 0, {"error": "missing answer.json", "reward": 0})
        return

    try:
        raw_text = pred_p.read_text(encoding="utf-8")
        if not raw_text.strip():
            raise ValueError("empty answer.json")
        pred = json.loads(
            raw_text,
            object_pairs_hook=_strict_pairs_hook,
            parse_constant=_reject_constant,
        )
    except Exception as exc:
        _write_out(reward_p, report_p, 0, {"error": f"invalid json: {exc}", "reward": 0})
        return

    expected_top = {"speeds_m_s", "altitude_changes_m", "closest_approach"}
    if not isinstance(pred, dict) or set(pred.keys()) != expected_top:
        _write_out(
            reward_p,
            report_p,
            0,
            {"error": f"top-level keys must be exactly {sorted(expected_top)}", "reward": 0},
        )
        return

    p_speeds = pred.get("speeds_m_s")
    p_alts = pred.get("altitude_changes_m")
    p_ca = pred.get("closest_approach")
    if not isinstance(p_speeds, dict) or not isinstance(p_alts, dict) or not isinstance(p_ca, dict):
        _write_out(reward_p, report_p, 0, {"error": "section types must be JSON objects", "reward": 0})
        return

    gt_speeds = gt["speeds_m_s"]
    gt_alts = gt["altitude_changes_m"]
    gt_ca = gt["closest_approach"]
    tol = gt["tolerances"]

    if set(p_speeds.keys()) != set(gt_speeds.keys()):
        _write_out(reward_p, report_p, 0, {"error": "speeds_m_s keys mismatch", "reward": 0})
        return
    if set(p_alts.keys()) != set(gt_alts.keys()):
        _write_out(reward_p, report_p, 0, {"error": "altitude_changes_m keys mismatch", "reward": 0})
        return
    if set(p_ca.keys()) != {"revisit_frame", "distance_m"}:
        _write_out(reward_p, report_p, 0, {"error": "closest_approach keys mismatch", "reward": 0})
        return

    BOUNDARY_EPS = 1e-9

    speed_details = {}
    rel_errs = []
    speeds_ok = True
    for k, gval in gt_speeds.items():
        pval = _parse_finite_float(p_speeds[k])
        if pval is None or pval < 0.0:
            _write_out(reward_p, report_p, 0, {"error": f"invalid speed value at frame {k}", "reward": 0})
            return
        abs_e = abs(pval - gval)
        rel_e = abs_e / max(abs(gval), 1e-9)
        rel_errs.append(rel_e)
        ok = (rel_e <= tol["speed_rel_max"] + BOUNDARY_EPS) or (abs_e <= tol["speed_abs_max_m_s"] + BOUNDARY_EPS)
        if not ok:
            speeds_ok = False
        speed_details[k] = {"gt": gval, "pred": pval, "abs_err": abs_e, "rel_err": rel_e, "ok": ok}

    mre = sum(rel_errs) / len(rel_errs)
    mre_ok = mre <= tol["speed_mre_max"] + BOUNDARY_EPS

    alt_details = {}
    alts_ok = True
    for k, gval in gt_alts.items():
        pval = _parse_finite_float(p_alts[k])
        if pval is None:
            _write_out(reward_p, report_p, 0, {"error": f"invalid altitude value at frame {k}", "reward": 0})
            return
        abs_e = abs(pval - gval)
        ok = abs_e <= tol["altitude_abs_max_m"] + BOUNDARY_EPS
        if not ok:
            alts_ok = False
        alt_details[k] = {"gt": gval, "pred": pval, "abs_err": abs_e, "ok": ok}

    rev_f = _parse_exact_int(p_ca["revisit_frame"])
    rev_d = _parse_finite_float(p_ca["distance_m"])
    if rev_f is None or not (gt_ca["search_min_frame"] <= rev_f <= 419):
        _write_out(reward_p, report_p, 0, {"error": "invalid revisit_frame", "reward": 0})
        return
    if rev_d is None or rev_d < 0.0:
        _write_out(reward_p, report_p, 0, {"error": "invalid distance_m", "reward": 0})
        return

    ca_frame_err = abs(rev_f - gt_ca["revisit_frame"])
    ca_dist_err = abs(rev_d - gt_ca["distance_m"])
    ca_ok = (ca_frame_err <= tol["revisit_frame_tol"]) and (ca_dist_err <= tol["revisit_dist_abs_max_m"] + BOUNDARY_EPS)

    reward = 1 if (speeds_ok and mre_ok and alts_ok and ca_ok) else 0
    report = {
        "reward": reward,
        "speed_mre": mre,
        "speed_mre_ok": mre_ok,
        "speeds_all_ok": speeds_ok,
        "alts_all_ok": alts_ok,
        "closest_approach_ok": ca_ok,
        "closest_approach": {
            "gt_frame": gt_ca["revisit_frame"],
            "pred_frame": rev_f,
            "frame_err": ca_frame_err,
            "gt_distance_m": gt_ca["distance_m"],
            "pred_distance_m": rev_d,
            "dist_err_m": ca_dist_err,
            "ok": ca_ok,
        },
        "speeds": speed_details,
        "altitudes": alt_details,
    }
    _write_out(reward_p, report_p, reward, report)


if __name__ == "__main__":
    main()
