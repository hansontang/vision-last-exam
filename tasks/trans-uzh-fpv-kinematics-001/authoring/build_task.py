import csv
import json
import os
import subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.spatial.transform import Rotation, Slerp

RAW_DIR = "/dl/uzh_outdoor1"
TASK_DIR = "/fork/tasks/trans-uzh-fpv-kinematics-001"
ASSET_DIR = os.path.join(TASK_DIR, "environment", "assets")
TEST_DIR = os.path.join(TASK_DIR, "tests")
AUTH_DIR = os.path.join(TASK_DIR, "authoring")
SOL_DIR = os.path.join(TASK_DIR, "solution")
for d in [ASSET_DIR, TEST_DIR, AUTH_DIR, SOL_DIR]:
    os.makedirs(d, exist_ok=True)

# Official UZH-FPV outdoor_forward_calib_snapdragon camchain-imucam extrinsics (cam0 -> imu)
# Lever arm norm ||p_cam_in_imu|| = 0.023168 m (2.32 cm)
T_cam_imu = np.array([
    [-0.03179778293757218, -0.9994933985910031, -0.001359107523862424, 0.021115239798621798],
    [0.012827844120885779, 0.0009515801497960164, -0.9999172670328424, -0.0008992998316121829],
    [0.9994120008362244, -0.03181258663210035, 0.012791087377928778, -0.009491094814035777],
    [0.0, 0.0, 0.0, 1.0],
], dtype=np.float64)
T_imu_cam = np.linalg.inv(T_cam_imu)
R_imu_cam = T_imu_cam[:3, :3]
p_cam_in_imu = T_imu_cam[:3, 3]

# Load 500 Hz IMU-fused Leica total-station pose stream & left camera frame timestamps
gt_rows = np.array([
    [float(x) for x in l.split()]
    for l in open(os.path.join(RAW_DIR, "groundtruth.txt"), encoding="utf-8")
    if l.strip() and not l.startswith("#")
], dtype=np.float64)
im_rows = [
    l.split()
    for l in open(os.path.join(RAW_DIR, "left_images.txt"), encoding="utf-8")
    if l.strip() and not l.startswith("#")
]
im_ts = np.array([float(r[1]) for r in im_rows[929:1349]], dtype=np.float64)
t_rel = im_ts - im_ts[0]

# Write /workspace/frame_timestamps.csv
ts_csv = os.path.join(ASSET_DIR, "frame_timestamps.csv")
with open(ts_csv, "w", newline="\n", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["frame_index", "timestamp_sec"])
    for idx, tr in enumerate(t_rel):
        w.writerow([idx, f"{tr:.6f}"])

# Render 420 authentic raw equidistant fisheye frames (640x480) + 40px bottom strip -> 640x520
W_out, H_out = 640, 480
STRIP_H = 40
H_tot = H_out + STRIP_H
tmp_frames = "/tmp/t1_raw_frames"
os.makedirs(tmp_frames, exist_ok=True)

try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 20)
except Exception:
    font = ImageFont.load_default()

for i in range(420):
    raw_im = np.array(
        Image.open(os.path.join(RAW_DIR, "frames", f"f_{i:04d}.png")).convert("L"),
        dtype=np.uint8,
    )
    assert raw_im.shape == (H_out, W_out), f"Unexpected raw shape {raw_im.shape}"
    canvas = np.zeros((H_tot, W_out, 3), dtype=np.uint8)
    canvas[:H_out, :, 0] = raw_im
    canvas[:H_out, :, 1] = raw_im
    canvas[:H_out, :, 2] = raw_im
    canvas[H_out:, :, :] = 18
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    draw.line([(0, H_out), (W_out, H_out)], fill=(80, 80, 80), width=1)
    draw.text((16, H_out + 9), f"FRAME {i:03d}   t = {t_rel[i]:6.3f} s", fill=(235, 235, 235), font=font)
    pil.save(os.path.join(tmp_frames, f"f_{i:04d}.png"))

# Save 2 audit frames (135 and 398) into authoring/
for af in [135, 398]:
    Image.open(os.path.join(tmp_frames, f"f_{af:04d}.png")).save(
        os.path.join(AUTH_DIR, f"audit_frame_{af:03d}.png")
    )

# Encode silent MP4 (0 audio streams, stripped metadata, 30 fps container)
out_mp4 = os.path.join(ASSET_DIR, "input.mp4")
subprocess.run([
    "ffmpeg", "-y", "-v", "error",
    "-framerate", "30",
    "-i", os.path.join(tmp_frames, "f_%04d.png"),
    "-an",
    "-c:v", "libx264", "-preset", "slow", "-crf", "19",
    "-pix_fmt", "yuv420p",
    "-movflags", "+faststart",
    "-map_metadata", "-1",
    out_mp4,
], check=True)

# Compute exact left-camera optical-center trajectory via T_W_C(t) = T_W_I(t) @ T_imu_cam
gt_ts = gt_rows[:, 0]
gt_pos_imu = gt_rows[:, 1:4]
R_W_I_all = Rotation.from_quat(gt_rows[:, 4:8]).as_matrix()  # xyzw
gt_pos_cam = gt_pos_imu + np.einsum("nij,j->ni", R_W_I_all, p_cam_in_imu)

pos = np.column_stack([np.interp(im_ts, gt_ts, gt_pos_cam[:, k]) for k in range(3)])

def inst_speed(t: float) -> float:
    p_p = np.array([np.interp(t + 0.10, gt_ts, gt_pos_cam[:, k]) for k in range(3)])
    p_m = np.array([np.interp(t - 0.10, gt_ts, gt_pos_cam[:, k]) for k in range(3)])
    return float(np.linalg.norm(p_p - p_m) / 0.20)

anchors = [30, 80, 130, 180, 230, 280, 330, 380]
speeds_gt = {str(f): round(inst_speed(im_ts[f]), 4) for f in anchors}
alt_gt = {str(f): round(float(pos[f, 2] - pos[anchors[0], 2]), 4) for f in anchors[1:]}
scale_dist = float(np.linalg.norm(pos[130] - pos[30]))

# Exact calibrated world-up (+Z) unit vector in left-camera optical frame at anchor frame 30 (SLERP)
idx_r = int(np.searchsorted(gt_ts, im_ts[30]))
slerp = Slerp([gt_ts[idx_r - 1], gt_ts[idx_r]], Rotation.from_quat(gt_rows[idx_r - 1:idx_r + 1, 4:8]))
R_W_C30 = slerp(im_ts[30]).as_matrix() @ R_imu_cam
z_up_cam30 = R_W_C30.T @ np.array([0.0, 0.0, 1.0])
z_up_cam30 = z_up_cam30 / np.linalg.norm(z_up_cam30)

f_ref = 135
dists = np.linalg.norm(pos[f_ref + 120:] - pos[f_ref], axis=1)
j = int(np.argmin(dists))
f_rev = f_ref + 120 + j
d_rev = float(dists[j])

gt_obj = {
    "sequence": "UZH-FPV/outdoor_forward_1_snapdragon_with_gt",
    "source_frame_range": [929, 1348],
    "lever_arm_corrected": True,
    "lever_arm_norm_m": round(float(np.linalg.norm(p_cam_in_imu)), 6),
    "scale_anchor": {
        "frame_a": 30,
        "frame_b": 130,
        "distance_m": round(scale_dist, 4),
    },
    "gravity_anchor": {
        "frame": 30,
        "world_up_in_cam_frame": [round(float(x), 6) for x in z_up_cam30],
    },
    "anchor_frames": anchors,
    "speeds_m_s": speeds_gt,
    "altitude_changes_m": alt_gt,
    "closest_approach": {
        "ref_frame": f_ref,
        "search_min_frame": f_ref + 120,
        "revisit_frame": f_rev,
        "distance_m": round(d_rev, 4),
    },
    "tolerances": {
        "speed_rel_max": 0.15,
        "speed_abs_max_m_s": 0.50,
        "speed_mre_max": 0.10,
        "altitude_abs_max_m": 0.45,
        "revisit_frame_tol": 4,
        "revisit_dist_abs_max_m": 0.50,
    },
}
with open(os.path.join(TEST_DIR, "gt.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(gt_obj, f, indent=2)
    f.write("\n")

print("Built updated Task 1 (raw equidistant fisheye + lever-arm GT + calibrated gravity)!")
print("Video size:", round(os.path.getsize(out_mp4) / 1e6, 2), "MB")
print(json.dumps(gt_obj, indent=2))
