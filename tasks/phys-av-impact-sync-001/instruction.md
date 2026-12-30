You are given **6 silent real-camera videos** and **6 shuffled, time-cropped native audio excerpts** in `/workspace/`:
- Silent videos: `/workspace/video_01.mp4` through `/workspace/video_06.mp4` (each exactly `8.000 s`, `960×540`, `30.000 fps`, `240` frames, `0` audio streams).
- Audio excerpts: `/workspace/audio_A.wav` through `/workspace/audio_F.wav` (each exactly `5.000 s`, `48000 Hz` mono 16-bit PCM, RMS-normalized to identical loudness and identical byte size).

All 6 videos are non-overlapping segments from the **same physical scene, camera setup, wooden drumstick, and wooden-cabinet / steel-rail target surfaces** (so room acoustics, background noise floor, and material timbre are shared across clips). Each `5.000 s` audio excerpt `audio_X.wav` is the authentic native acoustic recording extracted from a unique `5.000 s` contiguous sub-window `[start_sec, start_sec + 5.000]` inside exactly one of the 6 silent `8.000 s` videos (forming an exact `1-to-1` bijection between `{audio_A..audio_F}` and `{video_01..video_06}`, with `start_sec` in `[0.0, 3.0]`).

For every audio excerpt (`audio_A` through `audio_F`), jointly determine:
1. `video`: the exact matching silent video stem (`"video_01"` through `"video_06"`), AND
2. `start_sec`: the exact start timestamp in seconds (floating-point number in `[0.0, 3.0]`) inside that matched `8.000 s` video where the `5.000 s` audio excerpt begins.

Write your final answer to `/workspace/answer.json` using the exact JSON schema below (synthetic placeholders shown):

```json
{
  "matches": {
    "audio_A": { "video": "<video_id>", "start_sec": 1.500 },
    "audio_B": { "video": "<video_id>", "start_sec": 1.500 },
    "audio_C": { "video": "<video_id>", "start_sec": 1.500 },
    "audio_D": { "video": "<video_id>", "start_sec": 1.500 },
    "audio_E": { "video": "<video_id>", "start_sec": 1.500 },
    "audio_F": { "video": "<video_id>", "start_sec": 1.500 }
  }
}
```

Requirements and Pass Rule:
- Binary pass/fail (`1` or `0`): reward is `1` if and only if:
  1. All `6/6` audio excerpts map 1-to-1 (exact bijection) to their true native silent video clip (`video_01`..`video_06`), AND
  2. All `6/6` predicted `start_sec` values satisfy `|pred_start_sec - gt_start_sec| <= 0.050` seconds (`±50 ms`, i.e., `±1.5` video frames at `30 fps`).
- Extra, missing, duplicate, or non-finite (`NaN`/`Infinity`) JSON keys or values receive reward `0`.
- Detailed per-excerpt diagnostics are written to `/logs/verifier/report.json`.
