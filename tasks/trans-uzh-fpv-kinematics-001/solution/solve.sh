#!/usr/bin/env bash
set -euo pipefail

cat <<'EOF' > /workspace/answer.json
{
  "speeds_m_s": {
    "30": 1.3729,
    "80": 4.0582,
    "130": 6.5371,
    "180": 8.0285,
    "230": 7.8076,
    "280": 5.2572,
    "330": 6.7393,
    "380": 6.73
  },
  "altitude_changes_m": {
    "80": -0.0124,
    "130": 0.4782,
    "180": -0.5377,
    "230": -2.9807,
    "280": -3.9607,
    "330": -2.5806,
    "380": -0.016
  },
  "closest_approach": {
    "revisit_frame": 398,
    "distance_m": 0.1345
  }
}
EOF
