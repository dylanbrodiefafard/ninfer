#!/usr/bin/env bash
set -euo pipefail
umask 077

here=$(cd -- "$(dirname -- "$(realpath -- "$0")")" && pwd)
worktree=$(cd "$here/../../.." && pwd)
root=$(cd "$worktree/../../.." && pwd)
base="$HOME/ai/deepseek-1214-calib/private/multictx-20261219T2350Z/analysis/pm6"
py="$root/out/worktrees/deepseek-1214-measure/out/tmp-measure/.venv/bin/python3.11"
gpu=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810
export PYTHONPATH="$worktree:$worktree/out/tmp-vw:$root/out/tmp-1214/llama.cpp/gguf-py"
export PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=8
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''

if [[ ${1:-} == --dry-run && $# == 1 ]]; then
  export CUDA_VISIBLE_DEVICES=''
  chrt --idle 0 "$py" "$here/pm6_panel.py" 6 --tiny
  chrt --idle 0 "$py" "$here/pm6.py" --inventory
  exec chrt --idle 0 "$py" "$here/test_pm6.py" "$base/dry/panel.json"
fi
if (( $# )); then
  echo 'usage: pm6-run.sh [--dry-run]' >&2
  exit 2
fi

export TZ=America/Chicago
start=$(date -d '2026-12-21 05:15:00' +%s)
finish=$(date -d '2026-12-21 08:55:00' +%s)
now=$(date +%s)
if (( now < start || now >= finish )); then
  echo 'Outside the Dec 21 05:15–08:55 CST PM6 window.' >&2
  exit 2
fi

# Same order as W0's gate. Keep both locks even though only the 5090 does math.
exec 8<>/tmp/ninfer-gpu-queue.lock
flock -w 120 -x 8
exec 9<>/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock
flock -w 120 -x 9
export CUDA_VISIBLE_DEVICES=$gpu
mkdir -p "$base/tmp" "$base/cache"
export TMPDIR="$base/tmp" XDG_CACHE_HOME="$base/cache" CUDA_CACHE_PATH="$base/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$base/cache/inductor" TRITON_CACHE_DIR="$base/cache/triton"
export PYTORCH_ALLOC_CONF=expandable_segments:True

for _ in 1 2 3 4 5; do
  active=$(nvidia-smi --id="$gpu" --query-compute-apps=pid --format=csv,noheader)
  [[ -z $active ]] || { echo 'RTX 5090 still in use.' >&2; exit 3; }
  sleep 1
done
avail=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
(( avail >= 45 * 1024 * 1024 )) || { echo 'Less than 45 GiB host RAM available.' >&2; exit 3; }

# os.setpriority must succeed: GNU nice alone can warn and still execute at the wrong priority.
launch() {
  "$py" -c 'import os, sys; os.setpriority(os.PRIO_PROCESS, 0, -5); os.execvp(sys.argv[1], sys.argv[1:])' "$@"
}

for item in 6:75 8:110 7:90; do
  context=${item%:*}
  minutes=${item#*:}
  dir="$base/c$context"
  if [[ -s $dir/result.json ]]; then
    echo "c$context already complete"
    continue
  fi
  [[ -s $dir/panel.json ]] || { echo "c$context has no prepared panel." >&2; exit 3; }
  now=$(date +%s)
  if (( now + minutes * 60 + 30 > finish )); then
    echo "c$context not started: ${minutes}m estimate exceeds remaining window"
    continue
  fi
  echo "Starting c$context (budget ${minutes}m)"
  launch timeout --kill-after=30s "$((finish - now - 30))s" \
    "$py" -u "$here/pm6.py" "$context" >> "$dir/run.log" 2>&1
  launch "$py" "$here/pm6_report.py" >> "$base/summary.log" 2>&1
done
