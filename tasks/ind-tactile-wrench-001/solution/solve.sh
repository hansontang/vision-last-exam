#!/usr/bin/env bash
set -euo pipefail
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
cat <<'EOF' > "$workspace/answer.json"
{
  "ascending_normal_force_order": [
    "CLIP_05",
    "CLIP_04",
    "CLIP_02",
    "CLIP_03",
    "CLIP_01"
  ],
  "peak_normal_forces_n": {
    "CLIP_01": 26.651,
    "CLIP_02": 21.373,
    "CLIP_03": 24.543,
    "CLIP_04": 20.225,
    "CLIP_05": 8.434
  }
}
EOF
