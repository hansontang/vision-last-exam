#!/usr/bin/env bash
set -euo pipefail
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
cat <<'EOF' > "$workspace/answer.json"
{
  "speeds_m_s": {
    "30": 1.3793,
    "80": 4.0611,
    "130": 6.5495,
    "180": 8.0434,
    "230": 7.8189,
    "280": 5.2685,
    "330": 6.7441,
    "380": 6.7335
  },
  "altitude_changes_m": {
    "80": -0.011,
    "130": 0.4821,
    "180": -0.5316,
    "230": -2.9767,
    "280": -3.9555,
    "330": -2.5786,
    "380": -0.0128
  },
  "closest_approach": {
    "revisit_frame": 398,
    "distance_m": 0.1314
  }
}
EOF
