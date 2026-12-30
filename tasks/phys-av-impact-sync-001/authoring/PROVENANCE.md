# Provenance & Solvability: `phys-av-impact-sync-001`

## Dataset Provenance
- **Dataset:** Visually Indicated Sounds ("Greatest Hits", Owens et al., CVPR 2016, MIT CSAIL)
- **Source Recording:** `https://andrewowens.com/vis/vis-data/2015-09-18-04-02-32-1100_denoised.mp4` (`66.0 s`, `1920x1080`, `96 kHz` native audio)
- **License:** `CC-BY-4.0`
- **Independent Objective Ground Truth:** Native camera-synchronized 48 kHz acoustic recordings cropped from exact known offsets inside 6 non-overlapping `8.000 s` video segments.
- **Privacy & Sanitization:** Visually audited across the full 60 s source (`audit_video01_t2p5.png`, `audit_video04_t4p0.png`); strictly hands-only drumstick impacts, zero human faces, zero text/watermarks, zero audio streams in all `.mp4` files, identical byte lengths (`480,044` bytes) and `-18 dBFS` RMS normalization across all `.wav` files, stripped metadata.

## Solvability Reason
1. **Information source:** Each `8.000 s` silent `30 fps` video (`video_01.mp4`..`video_06.mp4`) captures the crisp physical contact reversal of a wooden drumstick tip meeting its cast shadow on a wooden cabinet or brushed steel rail (`5–8` irregular impacts per excerpt), while each `5.000 s` `48 kHz` WAV file (`audio_A.wav`..`audio_F.wav`) preserves the exact sub-millisecond acoustic onset impulse train of those physical collisions.
2. **Extraction & derivation:** Tracking the drumstick tip kinematics and tip-to-shadow convergence across all 240 frames yields each video's discrete visual impact-time sequence, while computing the short-time spectral-flux / energy envelope of each WAV yields its exact acoustic onset train; sliding cross-correlation (matched filtering) across all 6x6 video-audio pairs over candidate lags `start_sec in [0.0, 3.0]` jointly identifies the unique 1-to-1 video pairing and exact sub-second start offset.
3. **Uniqueness & tolerance:** Because every excerpt contains 5–8 irregular non-periodic inter-impact intervals (and all clips share identical room/material timbre, preventing audio-only or static shortcuts), only the true native video and exact offset align all impact impulses simultaneously; at `30 fps` (`33.3 ms`/frame) with `~2 ms` acoustic rise time, joint impulse alignment achieves `~15–20 ms` precision, well inside the `+-50 ms` (`+-0.050 s`) pass tolerance.
