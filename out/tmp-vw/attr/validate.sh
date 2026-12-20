#!/bin/bash
# Attribution validation on case034 (3,415 tokens, 31 decision rows). Step 0 (no GPU, no lock):
# wait for both CPU finite-difference reports and require every check to pass. Each GPU step
# then takes the 5090 queue lock on its own through gpu.sh.
set -uo pipefail
A=/tmp/claude-1000/s/926272966620/scratchpad/attr
P=$(cat "$A/PRIV")
V=$P/val-case034
PY=/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-measure/out/tmp-measure/.venv/bin/python3.11
for _ in $(seq 1 1440); do [ -f "$P/fd-a.json" ] && [ -f "$P/fd-b.json" ] && break; sleep 10; done
if ! "$PY" "$A/fdverify.py" "$P"; then echo "VALIDATION NOT STARTED: finite-difference check failed or missing"; exit 2; fi
mkdir -p "$V" && chmod 700 "$V"
# Metric run (c) decides candidate 3's swap and must not be interrupted: enter the lock queue only
# after its completion marker exists (content ok or fail; either way (c) has released the GPU).
C=/home/battlefront/ai/deepseek-1214-calib/private/c3-tests-20261219-173141/c.done
echo "FD passed $(date +%T); waiting for $C"
until [ -f "$C" ]; do sleep 30; done
echo "(c) finished: $(cat "$C") $(date +%T)"
gpu() {  # retry when gpu.sh declines (RAM < 45 GB or 5090 busy: exit 3), lock released between tries
  for t in 1 2 3 4 5 6 7 8 9 10 11 12; do
    "$A/gpu.sh" "$@"; rc=$?
    [ $rc -ne 3 ] && return $rc
    echo "gpu.sh declined (try $t), retry in 10 min"; sleep 600
  done
  return 3
}
echo "== attr $(date +%T)"; gpu "$A/attr.py" --contexts case034 --out "$V" --check-native || { echo "attr failed"; exit 3; }
"$PY" "$A/pick.py" "$V/attr.json" > "$V/arms.txt"; echo "arms: $(cat "$V/arms.txt")"
echo "== addback $(date +%T)"; gpu "$A/addback.py" --contexts case034 --arms "$(cat "$V/arms.txt")" --out "$V" || { echo "addback failed"; exit 4; }
"$PY" "$A/report.py" "$V/attr.json" "$V/addback.json" "$V/report.json"
echo "== c3fwd cross-check $(date +%T)"
gpu /tmp/claude-1000/s/926272966620/scratchpad/c3tests/c3fwd.py \
  --manifest /home/battlefront/ai/deepseek-1214-calib/private/c3-tests-20261219-173141/panel/manifest.json \
  --groups case034 --arms full,packed,s:14:199,s:0:16 --out "$V/c3fwd" || echo "c3fwd cross-check failed (non-blocking)"
echo "== done $(date +%T)"
