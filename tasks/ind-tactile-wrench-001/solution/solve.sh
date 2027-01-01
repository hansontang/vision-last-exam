#!/usr/bin/env bash
set -euo pipefail
workspace="${VLE_WORKSPACE_DIR:-/workspace}"
cat <<'EOF' > "$workspace/answer.json"
{
    "ascending_normal_force_order":  [
                                         "CLIP_03",
                                         "CLIP_06",
                                         "CLIP_02",
                                         "CLIP_05",
                                         "CLIP_07",
                                         "CLIP_01",
                                         "CLIP_04"
                                     ],
    "peak_normal_forces_n":  {
                                 "CLIP_01":  24.543,
                                 "CLIP_02":  18.647,
                                 "CLIP_03":  5.02,
                                 "CLIP_04":  26.651,
                                 "CLIP_05":  20.225,
                                 "CLIP_06":  7.746,
                                 "CLIP_07":  21.373
                             }
}
EOF
