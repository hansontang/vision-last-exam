import os, json, subprocess
import numpy as np
from scipy.io import wavfile

SRC = "/dl/greatesthits/2015-09-18-04-02-32-1100_denoised.mp4"
TASK_DIR = "/work/tasks/phys-av-impact-sync-001"
ASSET_DIR = os.path.join(TASK_DIR, "environment", "assets")
TEST_DIR = os.path.join(TASK_DIR, "tests")
AUTH_DIR = os.path.join(TASK_DIR, "authoring")
for d in [ASSET_DIR, TEST_DIR, AUTH_DIR, os.path.join(TASK_DIR, "solution")]:
    os.makedirs(d, exist_ok=True)

# 6 completely non-overlapping 8.000s windows from the SAME wooden cabinet + steel rail drumstick recording
# Windows in source seconds: [0..8], [10..18], [20..28], [30..38], [40..48], [50..58]
src_windows = [0.0, 10.0, 20.0, 30.0, 40.0, 50.0]

# Deterministic non-trivial shuffle (not identity, not cyclic, not alternating!)
# video_01..video_06 correspond to src_windows indices:
vid_perm = [3, 0, 5, 1, 4, 2]  # video_01=win3(30s), video_02=win0(0s), video_03=win5(50s), video_04=win1(10s), video_05=win4(40s), video_06=win2(20s)

# audio_A..audio_F correspond to video_01..video_06 via a second independent non-trivial permutation!
# Let audio_A..audio_F match videos:
# audio_A -> video_04 (win1)
# audio_B -> video_01 (win3)
# audio_C -> video_06 (win2)
# audio_D -> video_02 (win0)
# audio_E -> video_05 (win4)
# audio_F -> video_03 (win5)
audio_map = [
    ("audio_A", "video_04", 1.240),
    ("audio_B", "video_01", 2.085),
    ("audio_C", "video_06", 0.875),
    ("audio_D", "video_02", 1.730),
    ("audio_E", "video_05", 2.315),
    ("audio_F", "video_03", 1.060),
]

# First decode full source audio cleanly at 48000 Hz mono float/int16
full_wav = "/tmp/gh_full_48k.wav"
subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", SRC, "-vn", "-ac", "1", "-ar", "48000", "-c:a", "pcm_s16le", full_wav], check=True)
sr, y_full = wavfile.read(full_wav)
assert sr == 48000
y_full_f = y_full.astype(np.float64) / 32768.0

# Create the 6 silent 8.000s videos (960x540, exact 30.000 fps, 0 audio streams, stripped metadata)
vid_src_start = {}
for v_idx, w_idx in enumerate(vid_perm, start=1):
    vname = f"video_{v_idx:02d}"
    t0 = src_windows[w_idx]
    vid_src_start[vname] = t0
    out_mp4 = os.path.join(ASSET_DIR, f"{vname}.mp4")
    # Accurate seek: -i SRC -ss t0 -t 8.000 ensures frame-exact audio-visual alignment!
    subprocess.run([
        "ffmpeg", "-y", "-v", "error",
        "-i", SRC,
        "-ss", f"{t0:.6f}", "-t", "8.000000",
        "-an",
        "-vf", "scale=960:540,fps=30",
        "-c:v", "libx264", "-preset", "slow", "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        "-map_metadata", "-1",
        out_mp4
    ], check=True)

# Extract 2 audit frames (from video_01 and video_04) into authoring/
subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "2.5", "-i", os.path.join(ASSET_DIR, "video_01.mp4"), "-frames:v", "1", os.path.join(AUTH_DIR, "audit_video01_t2p5.png")], check=True)
subprocess.run(["ffmpeg", "-y", "-v", "error", "-ss", "4.0", "-i", os.path.join(ASSET_DIR, "video_04.mp4"), "-frames:v", "1", os.path.join(AUTH_DIR, "audit_video04_t4p0.png")], check=True)

# Create the 6 RMS-normalized 5.000s PCM16 48 kHz mono WAV files with identical byte size
gt_matches = {}
target_rms = 10 ** (-18.0 / 20.0)  # -18 dBFS
for aname, vname, rel_start in audio_map:
    abs_start = vid_src_start[vname] + rel_start
    s0 = int(round(abs_start * sr))
    n_samp = 5 * sr  # exact 240,000 samples = 5.000 s
    seg = y_full_f[s0:s0 + n_samp].copy()
    seg -= np.mean(seg)
    rms = np.sqrt(np.mean(seg**2)) + 1e-12
    seg = seg * (target_rms / rms)
    # Soft safety clip if peak > 0.98
    pk = np.max(np.abs(seg))
    if pk > 0.98:
        seg = seg * (0.98 / pk)
    # Apply 10ms fade-in/out to prevent boundary click artifacts
    fade = int(0.010 * sr)
    seg[:fade] *= np.linspace(0.0, 1.0, fade)
    seg[-fade:] *= np.linspace(1.0, 0.0, fade)
    pcm = np.clip(np.round(seg * 32767.0), -32768, 32767).astype(np.int16)
    out_wav = os.path.join(ASSET_DIR, f"{aname}.wav")
    wavfile.write(out_wav, sr, pcm)
    # Count crisp impact peaks inside this 5s excerpt
    hop = int(sr * 0.01)
    win = int(sr * 0.02)
    env = np.array([np.sqrt(np.mean(seg[i:i+win]**2)) for i in range(0, len(seg)-win, hop)])
    thr = max(np.median(env) * 5.0, 0.04)
    pks = []
    for i in range(1, len(env)-1):
        if env[i] > thr and env[i] >= env[i-1] and env[i] >= env[i+1]:
            if not pks or (i - pks[-1]) >= 25: pks.append(i)
            elif env[i] > env[pks[-1]]: pks[-1] = i
    print(f"  {aname}.wav -> {vname} @ +{rel_start:.3f}s (abs={abs_start:.3f}s): {len(pks)} impacts, bytes={os.path.getsize(out_wav)}")
    gt_matches[aname] = {"video": vname, "start_sec": round(rel_start, 4)}

gt_obj = {
    "source_recording": "MIT CSAIL Greatest Hits (Visually Indicated Sounds, CC-BY-4.0) 2015-09-18-04-02-32-1100_denoised.mp4",
    "video_duration_sec": 8.0,
    "audio_duration_sec": 5.0,
    "video_fps": 30,
    "audio_sample_rate_hz": 48000,
    "start_sec_tolerance": 0.05,
    "matches": gt_matches
}
with open(os.path.join(TEST_DIR, "gt.json"), "w", encoding="utf-8", newline="\n") as f:
    json.dump(gt_obj, f, indent=2)
    f.write("\n")

tot_mb = sum(os.path.getsize(os.path.join(ASSET_DIR, fn)) for fn in os.listdir(ASSET_DIR)) / (1024*1024)
print(f"Built Task 3 successfully! Total assets size: {tot_mb:.2f} MiB")
