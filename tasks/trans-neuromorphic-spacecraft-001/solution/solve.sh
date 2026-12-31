#!/usr/bin/env bash
set -euo pipefail

cat <<'EOF' > /workspace/answer.json
{
  "relative_rotation_deg": {
    "30": 4.909,
    "60": 12.494,
    "90": 21.135,
    "120": 25.823,
    "150": 32.152,
    "180": 38.974,
    "210": 44.887
  },
  "chord_displacement_m": {
    "30": 0.1154,
    "60": 0.2201,
    "90": 0.3455,
    "120": 0.3333,
    "150": 0.3984,
    "180": 0.5215
  },
  "orbital_arc_length_m": 0.8463
}
EOF
