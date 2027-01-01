#!/usr/bin/env bash
set -euo pipefail
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
cat <<'EOF' > "$workspace/answer.json"
{
    "ascending_normal_force_order":  [
                                         "CLIP_07",
                                         "CLIP_05",
                                         "CLIP_02",
                                         "CLIP_01",
                                         "CLIP_04",
                                         "CLIP_06",
                                         "CLIP_03"
                                     ],
    "peak_normal_forces_n":  {
                                 "CLIP_01":  20.225,
                                 "CLIP_02":  18.317,
                                 "CLIP_03":  26.651,
                                 "CLIP_04":  21.373,
                                 "CLIP_05":  8.434,
                                 "CLIP_06":  24.543,
                                 "CLIP_07":  5.121
                             }
}
EOF
