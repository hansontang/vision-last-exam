#!/usr/bin/env bash
set -euo pipefail
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
cat <<'EOF' > "$workspace/answer.json"
{
  "matches": {
    "audio_A": {
      "video": "video_04",
      "start_sec": 1.24
    },
    "audio_B": {
      "video": "video_01",
      "start_sec": 2.085
    },
    "audio_C": {
      "video": "video_06",
      "start_sec": 0.875
    },
    "audio_D": {
      "video": "video_02",
      "start_sec": 1.73
    },
    "audio_E": {
      "video": "video_05",
      "start_sec": 2.315
    },
    "audio_F": {
      "video": "video_03",
      "start_sec": 1.06
    }
  }
}
EOF
