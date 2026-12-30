import os, json, csv, subprocess
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import map_coordinates

RAW_DIR = "/dl/uzh_outdoor1"
TASK_DIR = "/work/tasks/trans-uzh-fpv-kinematics-001"
ASSET_DIR = os.path.join(TASK_DIR, "environment", "assets")
TEST_DIR = os.path.join(TASK_DIR, "tests")
AUTH_DIR = os.path.join(TASK_DIR, "authoring")
for d in [ASSET_DIR, TEST_DIR, AUTH_DIR, os.path.join(TASK_DIR, "solution")]:
    os.makedirs(d, exist_ok=True)

# Official UZH-FPV outdoor_forward_calib_snapdragon cam0 equidistant (Kannala-Brandt) intrinsics
fx, fy, cx, cy = 277.4786896484645, 277.42548548840034, 320.1052053576385, 242.10083077857894
k1, k2, k3, k4 = -0.005719912631104124, 0.004742449009601135, 0.0012060658036136048, -0.001580292679344826

# Undistort onto an ideal square-pixel pinhole image (640 x 400) with principal point at (320, 200)
# Using f_new = 300.0 px (chosen cleanly so top carbon canopy is cropped out while keeping wide crisp FOV!)
W_out, H_out = 640, 400
f_new = 300.0
cx_new, cy_new = 320.0, 200.0
# Shift vertical crop downward by +28 px in original sensor space to remove the top carbon canopy cleanly:
# Keep principal point EXACTLY at (320, 200) by simply pitching the virtual pinhole camera downward by a tiny known angle?
# Even cleaner: no pitch shift! Just check if f_new=320 with cy_new=200 already removes the top canopy!
# Let's check top-center pixel (u=320, v=0): y_n = -200/340 = -0.588 -> theta = atan(0.588) = 0.531 rad -> v_orig = 242 - 277*0.531 = 94.8 px (WELL below canopy which ends around y=65 px!)
f_new = 340.0
u_grid, v_grid = np.meshgrid(np.arange(W_out, dtype=np.float64), np.arange(H_out, dtype=np.float64))
x_n = (u_grid - cx_new) / f_new
y_n = (v_grid - cy_new) / f_new
r = np.hypot(x_n, y_n)
theta = np.arctan(r)
theta2 = theta * theta
theta_d = theta * (1.0 + k1*theta2 + k2*(theta2**2) + k3*(theta2**3) + k4*(theta2**4))
scale = np.where(r > 1e-8, theta_d / np.maximum(r, 1e-8), 1.0)
map_x = fx * (x_n * scale) + cx
map_y = fy * (y_n * scale) + cy

# Load GT & frame timestamps
gt_rows = np.array([[float(x) for x in l.split()] for l in open(os.path.join(RAW_DIR, "groundtruth.txt")) if l.strip() and not l.startswith("#")])
im_rows = [l.split() for l in open(os.path.join(RAW_DIR, "left_images.txt")) if l.strip() and not l.startswith("#")]
im_ts = np.array([float(r[1]) for r in im_rows[929:1349]])
t_rel = im_ts - im_ts[0]

# Write /workspace/frame_timestamps.csv
ts_csv = os.path.join(ASSET_DIR, "frame_timestamps.csv")
with open(ts_csv, "w", newline="\n", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["frame_index", "timestamp_sec"])
    for idx, tr in enumerate(t_rel):
        w.writerow([idx, f"{tr:.6f}"])

# Render 420 undistorted frames + 40px bottom strip -> 640x440
tmp_frames = "/tmp/t1_frames"
os.makedirs(tmp_frames, exist_ok=True)
STRIP_H = 40
H_tot = H_out + STRIP_H

try:
    font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSansMono-Bold.ttf", 20)
except Exception:
    font = ImageFont.load_default()

for i in range(420):
    raw_im = np.array(Image.open(os.path.join(RAW_DIR, "frames", f"f_{i:04d}.png")).convert("L"), dtype=np.float64)
    undist = map_coordinates(raw_im, [map_y, map_x], order=1, mode="nearest")
    undist = np.clip(undist, 0, 255).astype(np.uint8)
    canvas = np.zeros((H_tot, W_out, 3), dtype=np.uint8)
    canvas[:H_out, :, 0] = undist
    canvas[:H_out, :, 1] = undist
    canvas[:H_out, :, 2] = undist
    canvas[H_out:, :, :] = 18  # dark slate strip
    pil = Image.fromarray(canvas)
    draw = ImageDraw.Draw(pil)
    draw.line([(0, H_out), (W_out, H_out)], fill=(80, 80, 80), width=1)
    draw.text((16, H_out + 9), f"FRAME {i:03d}   t = {t_rel[i]:6.3f} s", fill=(235, 235, 235), font=font)
    pil.save(os.path.join(tmp_frames, f"f_{i:04d}.png"))

# Save 2 audit frames (135 and 398) into authoring/
for af in [135, 398]:
    Image.open(os.path.join(tmp_frames, f"f_{af:04d}.png")).save(os.path.join(AUTH_DIR, f"audit_frame_{af:03d}.png"))

# Encode silent MP4 (0 audio streams, stripped metadata, 30 fps container)
out_mp4 = os.path.join(ASSET_DIR, "input.mp4")
subprocess.run([
    "ffmpeg", "-y", "-v", "error",
    "-framerate", "30",
    "-i", os.path.join(tmp_frames, "f_%04d.png"),
    "-an",
    "-c:v", "libx264", "-preset", "slow", "-crf", "18",
    "-pix_fmt", "yuv420p",
    "-movflags", "+faststart",
    "-map_metadata", "-1",
    out_mp4
], check=True)

# Compute exact Leica Nova MS60 GT
gt_ts = gt_rows[:, 0]
gt_pos = gt_rows[:, 1:4]
pos = np.column_stack([np.interp(im_ts, gt_ts, gt_pos[:, k]) for k in range(3)])

def inst_speed(t):
    p_p = np.array([np.interp(t + 0.10, gt_ts, gt_pos[:, k]) for k in range(3)])
    p_m = np.array([np.interp(t - 0.10, gt_ts, gt_pos[:, k]) for k in range(3)])
    return float(np.linalg.norm(p_p - p_m) / 0.20)

anchors = [30, 80, 130, 180, 230, 280, 330, 380]
speeds_gt = {str(f): round(inst_speed(im_ts[f]), 4) for f in anchors}
alt_gt = {str(f): round(float(pos[f, 2] - pos[anchors[0], 2]), 4) for f in anchors[1:]}
scale_dist = float(np.linalg.norm(pos[130] - pos[30]))

f_ref = 135
dists = np.linalg.norm(pos[f_ref+120:] - pos[f_ref], axis=1)
j = int(np.argmin(dists))
f_rev = f_ref + 120 + j
d_rev = float(dists[j])

gt_obj = {
    "sequence": "UZH-FPV/outdoor_forward_1_snapdragon_with_gt",
    "source_frame_range": [929, 1348],
    "scale_anchor": {
        "frame_a": 30,
        "frame_b": 130,
        "distance_m": round(scale_dist, 4)
    },
    "anchor_frames": anchors,
    "speeds_m_s": speeds_gt,
    "altitude_changes_m": alt_gt,
    "closest_approach": {
        "ref_frame": f_ref,
        "search_min_frame": f_ref + 120,
        "revisit_frame": f_rev,
        "distance_m": round(d_rev, 4)
    },
    "tolerances": {
        "speed_rel_max": 0.15,
        "speed_abs_max_m_s": 0.50,
        "speed_mre_max": 0.10,
        "altitude_abs_max_m": 0.45,
        "revisit_frame_tol": 4,
        "revisit_dist_abs_max_m": 0.50
    }
}
with open(os.path.join(TEST_DIR, "gt.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(gt_obj, f, indent=2)
    f.write("\n")

print("Built Task 1 successfully!")
print("Video size:", round(os.path.getsize(out_mp4)/1e6, 2), "MB")
print(json.dumps(gt_obj, indent=2))
