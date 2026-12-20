#!/bin/bash
# GPU runner (after the review GO only). Takes the 5090 queue lock for this one command (the work
# runs on the 5090 only, so the R9700 lock is not taken), checks host RAM (>= 45 GB available)
# and ~5 s of continuous 5090 idleness, then runs at nice
# $ATTR_NICE (default 19).
# usage: gpu.sh script.py args...
set -euo pipefail
W=/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees
R=/ssdpool2nvme/local_llm/ninfer-dylan
GPU="GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810"
if [ -z "${ATTR_LOCKED:-}" ]; then
  export ATTR_LOCKED=1
  exec flock /tmp/ninfer-gpu-queue.lock "$0" "$@"
fi
avail=$(free -g | awk '/^Mem:/{print $7}')
[ "$avail" -ge 45 ] || { echo "host RAM available ${avail} GB < 45"; exit 3; }
ok=0
for _ in $(seq 1 60); do
  if [ -z "$(nvidia-smi --id="$GPU" --query-compute-apps=pid --format=csv,noheader)" ]; then ok=$((ok+1)); else ok=0; fi
  [ $ok -ge 5 ] && break
  sleep 1
done
[ $ok -ge 5 ] || { echo "5090 not idle"; exit 3; }
export PYTHONPATH=/tmp/claude-1000/s/926272966620/scratchpad/attr:$W/deepseek-1214-max-c2:$W/deepseek-1214-measure:$W/deepseek-1214-max-c2/tools/reference/deepseek_v4_1_flash:$R/out/tmp-1214/llama.cpp/gguf-py
export TORCHINDUCTOR_COMPILE_THREADS=1 CUDA_VISIBLE_DEVICES=$GPU HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' OMP_NUM_THREADS=8
TMPDIR=$(cat /tmp/claude-1000/s/926272966620/scratchpad/attr/PRIV)/tmp
export TMPDIR
mkdir -p "$TMPDIR" && chmod 700 "$TMPDIR"
cd "$W/deepseek-1214-max-c2/out/tmp-vw" || exit 1
exec nice -n "${ATTR_NICE:-19}" $W/deepseek-1214-measure/out/tmp-measure/.venv/bin/python3.11 -u "$@"
