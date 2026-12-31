import csv
import json
import os
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation, Slerp

RAW_DIR = "/dl/vle_seenic_dl"
SEQ = "hubble-orbit-fast-ringside"
TASK_DIR = "/out/trans-neuromorphic-spacecraft-001"
ASSET_DIR = os.path.join(TASK_DIR, "environment", "assets")
TEST_DIR = os.path.join(TASK_DIR, "tests")
AUTH_DIR = os.path.join(TASK_DIR, "authoring")
SOL_DIR = os.path.join(TASK_DIR, "solution")
for d in [ASSET_DIR, TEST_DIR, AUTH_DIR, SOL_DIR]:
    os.makedirs(d, exist_ok=True)

# Load official SEENIC calib.txt (fx fy cx cy k1 k2 p1 p2 k3)
calib = [float(x) for x in open(os.path.join(RAW_DIR, "calib.txt"), encoding="utf-8").read().split()]
fx, fy, cx, cy, k1, k2, p1, p2, k3 = calib

# Build exact undistortion LUT onto calibrated ideal pinhole (640x480, fx=fy=560.0, cx=320.0, cy=240.0)
W, H = 640, 480
f_new, cx_new, cy_new = 560.0, 320.0, 240.0
uu, vv = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
xd = (uu - cx) / fx
yd = (vv - cy) / fy
x, y = xd.copy(), yd.copy()
for _ in range(12):
    r2 = x * x + y * y
    rad = 1.0 + k1 * r2 + k2 * (r2 ** 2) + k3 * (r2 ** 3)
    dx = 2.0 * p1 * x * y + p2 * (r2 + 2.0 * x * x)
    dy = p1 * (r2 + 2.0 * y * y) + 2.0 * p2 * x * y
    x = (xd - dx) / rad
    y = (yd - dy) / rad
lut_u = np.round(x * f_new + cx_new).astype(np.int32)
lut_v = np.round(y * f_new + cy_new).astype(np.int32)

# Load exact ground-truth camera poses {timestamp_us, Rx, Ry, Rz, x, y, z} (OpenCV world->cam)
cp = np.loadtxt(os.path.join(RAW_DIR, SEQ, "cam-poses.csv"), delimiter=",")
ts_us = cp[:, 0]
ts_s = ts_us / 1e6
rvec = cp[:, 1:4]
tvec = cp[:, 4:7]
rot_obj = Rotation.from_rotvec(rvec)
Rs = rot_obj.as_matrix()
# Exact camera optical center in world frame: C_world = -R^T @ t
Cs = np.array([-R.T @ t for R, t in zip(Rs, tvec)], dtype=np.float64)

# Active orbit segment: pose 5 .. pose 40 (3.504 s, crisp Hubble event geometry throughout)
p_start, p_end = 5, 40
t0_us = ts_us[p_start]
t1_us = ts_us[p_end]
N_FRAMES = 211  # 0..210 (~60 fps, 16.69 ms step)
frame_ts_us = np.linspace(t0_us, t1_us, N_FRAMES)
frame_ts_s = frame_ts_us / 1e6
frame_t_rel = frame_ts_s - frame_ts_s[0]

# Write /workspace/frame_timestamps.csv
with open(os.path.join(ASSET_DIR, "frame_timestamps.csv"), "w", newline="\n", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["frame_index", "timestamp_sec"])
    for idx, tr in enumerate(frame_t_rel):
        w.writerow([idx, f"{tr:.6f}"])

# Load raw Prophesee neuromorphic event stream {timestamp_us, x, y, polarity}
ev = np.loadtxt(os.path.join(RAW_DIR, SEQ, "events.csv"), delimiter=",")
ev_t = ev[:, 0]
# Filter to relevant time window with 30ms margin
keep = (ev_t >= t0_us - 30000.0) & (ev_t <= t1_us + 30000.0)
ev_t = ev_t[keep]
ev_x = ev[keep, 1].astype(np.int32)
ev_y = ev[keep, 2].astype(np.int32)
ev_p = ev[keep, 3].astype(np.int8)

# Pre-map events through exact undistortion LUT
ev_u = lut_u[ev_y, ev_x]
ev_v = lut_v[ev_y, ev_x]
in_bounds = (ev_u >= 0) & (ev_u < W) & (ev_v >= 0) & (ev_v < H)
ev_t = ev_t[in_bounds]
ev_u = ev_u[in_bounds]
ev_v = ev_v[in_bounds]
ev_p = ev_p[in_bounds]

# Render 211 event frames (25 ms centered sliding integration window) + 40 px bottom strip -> 640x520
STRIP_H = 40
H_TOT = H + STRIP_H
HALF_WIN_US = 12500.0  # 25 ms total window
tmp_frames = "/tmp/seenic_frames"
os.makedirs(tmp_frames, exist_ok=True)
try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 20)
except Exception:
    font = ImageFont.load_default()

for i in range(N_FRAMES):
    tc = frame_ts_us[i]
    lo = int(np.searchsorted(ev_t, tc - HALF_WIN_US, side="left"))
    hi = int(np.searchsorted(ev_t, tc + HALF_WIN_US, side="right"))
    canvas = np.full((H_TOT, W, 3), 128, dtype=np.uint8)
    if hi > lo:
        us = ev_u[lo:hi]
        vs = ev_v[lo:hi]
        ps = ev_p[lo:hi]
        neg = ps <= 0
        pos = ps > 0
        canvas[vs[neg], us[neg]] = [30, 80, 225]   # OFF (-1) blue
        canvas[vs[pos], us[pos]] = [235, 55, 45]   # ON  (+1) red
    canvas[H:, :, :] = 18
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    draw.line([(0, H), (W, H)], fill=(80, 80, 80), width=1)
    draw.text((16, H + 9), f"FRAME {i:03d}   t = {frame_t_rel[i]:6.3f} s", fill=(235, 235, 235), font=font)
    pil.save(os.path.join(tmp_frames, f"f_{i:04d}.png"))

# Save 2 audit frames (frame 0 and frame 120)
for af in [0, 120, 210]:
    Image.open(os.path.join(tmp_frames, f"f_{af:04d}.png")).save(
        os.path.join(AUTH_DIR, f"audit_frame_{af:03d}.png")
    )

# Encode silent H.264 MP4 (60 fps container, CRF 18, 0 audio streams, stripped metadata)
out_mp4 = os.path.join(ASSET_DIR, "input.mp4")
subprocess.run([
    "ffmpeg", "-y", "-v", "error",
    "-framerate", "60",
    "-i", os.path.join(tmp_frames, "f_%04d.png"),
    "-an",
    "-c:v", "libx264", "-preset", "slow", "-crf", "18",
    "-pix_fmt", "yuv420p",
    "-movflags", "+faststart",
    "-map_metadata", "-1",
    out_mp4,
], check=True)

# Interpolate exact camera optical-center positions & SLERP rotations onto all 211 frame timestamps
slerp = Slerp(ts_s, rot_obj)
R_frames = slerp(frame_ts_s).as_matrix()
C_frames = np.column_stack([np.interp(frame_ts_s, ts_s, Cs[:, k]) for k in range(3)])

# 7 evenly spaced dynamic anchor frames: 30, 60, 90, 120, 150, 180, 210
rot_anchors = [30, 60, 90, 120, 150, 180, 210]
chord_anchors = [30, 60, 90, 120, 150, 180]  # 210 is the given scale anchor!

R0 = R_frames[0]
C0 = C_frames[0]
scale_chord = float(np.linalg.norm(C_frames[210] - C0))
# Integrate arc length along the raw 10 Hz GT pose samples from pose 5..40 (exact robot trajectory length)
arc_len = float(np.sum(np.linalg.norm(np.diff(Cs[p_start:p_end + 1], axis=0), axis=1)))

rel_rot_gt = {}
for f in rot_anchors:
    dR = R_frames[f] @ R0.T
    ang = float(np.degrees(np.arccos(np.clip((np.trace(dR) - 1.0) / 2.0, -1.0, 1.0))))
    rel_rot_gt[str(f)] = round(ang, 3)

chord_gt = {}
for f in chord_anchors:
    chord_gt[str(f)] = round(float(np.linalg.norm(C_frames[f] - C0)), 4)

gt_obj = {
    "dataset": "SEENIC (Zenodo 7370076)",
    "sequence": SEQ,
    "pose_index_range": [p_start, p_end],
    "camera_intrinsics_pinhole": {"fx": f_new, "fy": f_new, "cx": cx_new, "cy": cy_new, "width": W, "height": H},
    "scale_anchor": {"frame_a": 0, "frame_b": 210, "chord_distance_m": round(scale_chord, 4)},
    "relative_rotation_deg": rel_rot_gt,
    "chord_displacement_m": chord_gt,
    "orbital_arc_length_m": round(arc_len, 4),
    "tolerances": {
        "rot_mae_max_deg": 2.5,
        "rot_single_max_deg": 4.0,
        "chord_mae_max_m": 0.045,
        "chord_single_max_m": 0.075,
        "arc_length_abs_max_m": 0.08,
    },
}
with open(os.path.join(TEST_DIR, "gt.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(gt_obj, f, indent=2)
    f.write("\n")

print("Built trans-neuromorphic-spacecraft-001 successfully!")
print("Video size:", round(os.path.getsize(out_mp4) / 1e6, 2), "MB")
print(json.dumps(gt_obj, indent=2))
