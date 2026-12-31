#!/usr/bin/env python3
"""Strict deterministic binary verifier for trans-neuromorphic-spacecraft-001."""
import argparse
import json
import math
from pathlib import Path

BOUNDARY_EPS = 1e-9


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

    expected_top = {"relative_rotation_deg", "chord_displacement_m", "orbital_arc_length_m"}
    if not isinstance(pred, dict) or set(pred.keys()) != expected_top:
        _write_out(
            reward_p,
            report_p,
            0,
            {"error": f"top-level keys must be exactly {sorted(expected_top)}", "reward": 0},
        )
        return

    p_rot = pred.get("relative_rotation_deg")
    p_chord = pred.get("chord_displacement_m")
    p_arc = _parse_finite_float(pred.get("orbital_arc_length_m"))
    if not isinstance(p_rot, dict) or not isinstance(p_chord, dict) or p_arc is None or p_arc < 0.0:
        _write_out(reward_p, report_p, 0, {"error": "invalid field types or negative arc length", "reward": 0})
        return

    gt_rot = gt["relative_rotation_deg"]
    gt_chord = gt["chord_displacement_m"]
    gt_arc = float(gt["orbital_arc_length_m"])
    tol = gt["tolerances"]

    if set(p_rot.keys()) != set(gt_rot.keys()):
        _write_out(reward_p, report_p, 0, {"error": "relative_rotation_deg keys mismatch", "reward": 0})
        return
    if set(p_chord.keys()) != set(gt_chord.keys()):
        _write_out(reward_p, report_p, 0, {"error": "chord_displacement_m keys mismatch", "reward": 0})
        return

    rot_details = {}
    rot_errs = []
    rot_all_ok = True
    for k, gval in gt_rot.items():
        pval = _parse_finite_float(p_rot[k])
        if pval is None or pval < 0.0 or pval > 180.0:
            _write_out(reward_p, report_p, 0, {"error": f"invalid rotation value at frame {k}", "reward": 0})
            return
        err = abs(pval - gval)
        rot_errs.append(err)
        ok = err <= tol["rot_single_max_deg"] + BOUNDARY_EPS
        if not ok:
            rot_all_ok = False
        rot_details[k] = {"gt": gval, "pred": pval, "abs_err_deg": err, "ok": ok}

    rot_mae = sum(rot_errs) / len(rot_errs)
    rot_mae_ok = rot_mae <= tol["rot_mae_max_deg"] + BOUNDARY_EPS

    chord_details = {}
    chord_errs = []
    chord_all_ok = True
    for k, gval in gt_chord.items():
        pval = _parse_finite_float(p_chord[k])
        if pval is None or pval < 0.0:
            _write_out(reward_p, report_p, 0, {"error": f"invalid chord value at frame {k}", "reward": 0})
            return
        err = abs(pval - gval)
        chord_errs.append(err)
        ok = err <= tol["chord_single_max_m"] + BOUNDARY_EPS
        if not ok:
            chord_all_ok = False
        chord_details[k] = {"gt": gval, "pred": pval, "abs_err_m": err, "ok": ok}

    chord_mae = sum(chord_errs) / len(chord_errs)
    chord_mae_ok = chord_mae <= tol["chord_mae_max_m"] + BOUNDARY_EPS

    arc_err = abs(p_arc - gt_arc)
    arc_ok = arc_err <= tol["arc_length_abs_max_m"] + BOUNDARY_EPS

    reward = 1 if (rot_all_ok and rot_mae_ok and chord_all_ok and chord_mae_ok and arc_ok) else 0
    report = {
        "reward": reward,
        "rot_mae_deg": rot_mae,
        "rot_mae_ok": rot_mae_ok,
        "rot_all_ok": rot_all_ok,
        "chord_mae_m": chord_mae,
        "chord_mae_ok": chord_mae_ok,
        "chord_all_ok": chord_all_ok,
        "orbital_arc_length": {"gt": gt_arc, "pred": p_arc, "abs_err_m": arc_err, "ok": arc_ok},
        "relative_rotation_deg": rot_details,
        "chord_displacement_m": chord_details,
    }
    _write_out(reward_p, report_p, reward, report)


if __name__ == "__main__":
    main()
