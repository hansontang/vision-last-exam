#!/usr/bin/env python3
"""Strict deterministic binary verifier for phys-av-impact-sync-001."""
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
    gmap = gt["matches"]
    tol = float(gt["start_sec_tolerance"])
    valid_videos = {v["video"] for v in gmap.values()}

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

    if not isinstance(pred, dict) or set(pred.keys()) != {"matches"}:
        _write_out(reward_p, report_p, 0, {"error": "top-level key must be exactly ['matches']", "reward": 0})
        return

    pmap = pred.get("matches")
    if not isinstance(pmap, dict) or set(pmap.keys()) != set(gmap.keys()):
        _write_out(reward_p, report_p, 0, {"error": "matches keys mismatch", "reward": 0})
        return

    used_videos = set()
    vid_ok_n = 0
    time_ok_n = 0
    details = {}

    for aid, exp in gmap.items():
        entry = pmap[aid]
        if not isinstance(entry, dict) or set(entry.keys()) != {"video", "start_sec"}:
            _write_out(reward_p, report_p, 0, {"error": f"invalid entry schema for {aid}", "reward": 0})
            return
        pv_raw = entry["video"]
        pt_val = _parse_finite_float(entry["start_sec"])
        if not isinstance(pv_raw, str) or pt_val is None:
            _write_out(reward_p, report_p, 0, {"error": f"invalid field types for {aid}", "reward": 0})
            return
        pv = pv_raw.strip()
        if pv.endswith(".mp4"):
            pv = pv[:-4]
        if pv not in valid_videos or not (0.0 <= pt_val <= 3.0):
            _write_out(reward_p, report_p, 0, {"error": f"out-of-domain prediction for {aid}", "reward": 0})
            return
        used_videos.add(pv)
        v_ok = (pv == exp["video"])
        dt_err = abs(pt_val - exp["start_sec"])
        t_ok = v_ok and (dt_err <= tol)
        if v_ok:
            vid_ok_n += 1
        if t_ok:
            time_ok_n += 1
        details[aid] = {
            "expected_video": exp["video"],
            "pred_video": pv,
            "video_ok": v_ok,
            "expected_start_sec": exp["start_sec"],
            "pred_start_sec": pt_val,
            "abs_err_sec": dt_err,
            "time_ok": t_ok,
        }

    is_bijection = len(used_videos) == len(gmap)
    reward = 1 if (is_bijection and vid_ok_n == len(gmap) and time_ok_n == len(gmap)) else 0
    report = {
        "reward": reward,
        "is_bijection": is_bijection,
        "video_matches": vid_ok_n,
        "time_matches": time_ok_n,
        "total": len(gmap),
        "tolerance_sec": tol,
        "details": details,
    }
    _write_out(reward_p, report_p, reward, report)


if __name__ == "__main__":
    main()
