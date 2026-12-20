#!/bin/bash
# Step 2: held-out joint add-back on W0 (protected-03), all 21 calibration turns except case034 in
# served replay, through gpu.sh (5090 lock, RAM floor, idle check). Arms and counts are validated
# by addback.py before the forward (--expect-kept, --expect); summaries follow with holdout.py.
set -euo pipefail
A=/tmp/claude-1000/s/926272966620/scratchpad/attr
P=$(cat "$A/PRIV")
O=$P/holdout
PY=/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-measure/out/tmp-measure/.venv/bin/python3.11
ATTR_NICE=-5 "$A/gpu.sh" "$A/addback.py" \
  --run /ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-max-c2/out/tmp-vw/runs/max-max-1214-protected-03 \
  --expect-kept 9363 --expect "A=38:10-19,u4=4,u4+A=42" \
  --manifest /home/battlefront/ai/deepseek-1214-calib/private/c3-tests-20261219-173141/panel/manifest-replay.json \
  --contexts "$(cat "$A/holdout-contexts.txt")" --arms "$(cat "$A/holdout-arms.txt")" --out "$O"
SUMS=(--sum "u4=u38_215,u38_319,u37_16,u19_130" --sum "u4+A=u4,A")
cd "$A"
"$PY" holdout.py "$O/addback.json" "${SUMS[@]}" > "$O/holdout-all.json"
"$PY" holdout.py "$O/addback.json" "${SUMS[@]}" \
  --sessions case047,case065,case132,case137,case148,case153,case165,case171 > "$O/holdout-c3half.json"
echo "holdout done"
