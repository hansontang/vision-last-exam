#!/usr/bin/env bash
set -euo pipefail
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
cat <<'EOF' > "$workspace/answer.json"
{
  "ascending_normal_force_order": [
    "CLIP_04",
    "CLIP_02",
    "CLIP_06",
    "CLIP_07",
    "CLIP_01",
    "CLIP_05",
    "CLIP_03"
  ],
  "peak_normal_forces_n": {
    "CLIP_01": 18.705,
    "CLIP_02": 7.832,
    "CLIP_03": 26.651,
    "CLIP_04": 4.619,
    "CLIP_05": 21.373,
    "CLIP_06": 11.461,
    "CLIP_07": 14.373
  }
}
EOF
