#!/usr/bin/env bash
set -euo pipefail
umask 077

here=$(cd -- "$(dirname -- "$(realpath -- "$0")")" && pwd)
worktree=$(cd "$here/../../.." && pwd)
root=$(cd "$worktree/../../.." && pwd)
base="$HOME/ai/deepseek-1214-calib/private/multictx-20261219T2350Z/analysis/pm6"
py="$root/out/worktrees/deepseek-1214-measure/out/tmp-measure/.venv/bin/python3.11"
export PYTHONPATH="$worktree:$worktree/out/tmp-vw:$root/out/tmp-1214/llama.cpp/gguf-py"
export PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=8
export HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export TZ=America/Chicago

if (( $# )) && [[ $# != 1 || $1 != --dry-run ]]; then
  echo 'usage: pm6-run.sh [--dry-run]' >&2
  exit 2
fi

mkdir -p "$base/tmp" "$base/cache"
export TMPDIR="$base/tmp" XDG_CACHE_HOME="$base/cache" CUDA_CACHE_PATH="$base/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$base/cache/inductor" TRITON_CACHE_DIR="$base/cache/triton"
export PYTORCH_ALLOC_CONF=expandable_segments:True

if (( $# )); then
  export CUDA_VISIBLE_DEVICES=''
  exec >> "$base/dry-run.log" 2>&1
  chrt --idle 0 "$py" "$here/pm6_panel.py" 6 --tiny
  chrt --idle 0 "$py" "$here/pm6.py" --inventory
  chrt --idle 0 "$py" "$here/test_pm6.py" "$base/dry/panel.json"
  exec chrt --idle 0 "$py" "$here/test_pm6_schedule.py"
fi

export CUDA_VISIBLE_DEVICES=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810
exec "$py" "$here/pm6_schedule.py"
