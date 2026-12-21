#!/usr/bin/env bash
# Candidate 4 ATTR queue. No build or model packing is performed.
set -euo pipefail
umask 077

here=$(cd -- "$(dirname -- "$(realpath -- "$0")")" && pwd)
worktrees=$(cd "$here/../../../.." && pwd)
root=$(cd "$worktrees/../.." && pwd)
attr="$worktrees/deepseek-1214-max-c2"
py="$worktrees/deepseek-1214-measure/out/tmp-measure/.venv/bin/python3.11"

usage() {
  echo 'usage: launch.sh [--until TIME] [--unit UNIT] [--check]'
  echo 'units (in order): codec, promote-18, promote-19, protect, pm11'
  echo 'TIME is a future GNU date string in America/Chicago unless a zone is given.'
}
units=(codec promote-18 promote-19 protect pm11)
check=0
end=0
export TZ=America/Chicago
while (( $# )); do
  case "$1" in
    --help) usage; exit 0 ;;
    --check) check=1; shift ;;
    --until)
      [[ $# -ge 2 && -n $2 ]] || { usage >&2; exit 2; }
      end=$(date --date="$2" +%s)
      (( end > $(date +%s) )) || { echo 'Deadline has passed.' >&2; exit 2; }
      shift 2 ;;
    --unit)
      case "${2:-}" in
        codec|promote-18|promote-19|protect|pm11) units=("$2"); shift 2 ;;
        *) usage >&2; exit 2 ;;
      esac ;;
    *) usage >&2; exit 2 ;;
  esac
done

: "${PI_WORKER_ROOT:?Set PI_WORKER_ROOT to the private worker directory.}"
PI_WORKER_ROOT=$(realpath -e -- "$PI_WORKER_ROOT")
[[ $PI_WORKER_ROOT == */private/* ]] || { echo 'PI_WORKER_ROOT must be under private/.' >&2; exit 2; }
export PI_WORKER_ROOT
out="$PI_WORKER_ROOT/c4exp"
mkdir -p "$out/tmp" "$out/cache"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache" CUDA_CACHE_PATH="$out/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$out/cache/inductor" TRITON_CACHE_DIR="$out/cache/triton"
export PYTHONPATH="$attr/out/tmp-vw/attr:$attr:$attr/out/tmp-vw:$root/out/tmp-1214/llama.cpp/gguf-py"
export PYTHONDONTWRITEBYTECODE=1 TORCHINDUCTOR_COMPILE_THREADS=1
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
cd "$attr/out/tmp-vw"

if (( check )); then
  OMP_NUM_THREADS=1 "$py" "$here/replay.py" --check "${units[@]}" > "$out/preflight.log" 2>&1 || {
    echo 'Candidate 4 preflight failed; see the private preflight log.' >&2; exit 1;
  }
  echo 'Candidate 4 CPU preflight passed.'
  exit 0
fi

# Take the locks in the PM6 order. Inherited descriptors keep custody through worker exit.
exec 8<>/tmp/ninfer-gpu-queue.lock
flock -n 8 || { echo 'NVIDIA queue lock is busy.' >&2; exit 3; }
exec 9<>/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock
flock -n 9 || { echo 'Shared GPU lock is busy.' >&2; exit 3; }
export CUDA_VISIBLE_DEVICES=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810

idle() {
  local pids i
  for (( i=0; i<5; ++i )); do
    pids=$(timeout 3s nvidia-smi --id="$CUDA_VISIBLE_DEVICES" \
      --query-compute-apps=pid --format=csv,noheader) || return 1
    [[ -z ${pids//[[:space:]]/} && -r /sys/class/kfd/kfd/proc ]] || return 1
    compgen -G '/sys/class/kfd/kfd/proc/[0-9]*' >/dev/null && return 1
    sleep 1
  done
}

worker=''
interrupt() {
  if [[ -n $worker ]]; then
    kill -TERM "$worker" 2>/dev/null || true
    wait "$worker" || true
  fi
  exit 130
}
trap interrupt INT TERM HUP
for unit in "${units[@]}"; do
  dir="$out/results/$unit"
  if [[ -s $dir/report.json ]]; then
    echo "$unit: complete, skipping"
    continue
  fi
  if (( end && end <= $(date +%s) + 15 )); then
    echo 'Deadline reached; relaunch to resume.'
    exit 0
  fi
  # Match the ATTR host admission floor. Recheck before each fresh replay.
  awk '/^MemAvailable:/ {ok = ($2 >= 45 * 1024 * 1024)} END {exit !ok}' /proc/meminfo || {
    echo "$unit: host MemAvailable is below 45 GiB." >&2; exit 3;
  }
  idle || { echo 'GPU idleness could not be confirmed.' >&2; exit 3; }
  mkdir -p "$dir"
  # The grace period is inside the deadline. No output is published from a partial forward.
  limit=0
  if (( end )); then
    limit=$((end - $(date +%s) - 10))
    if (( limit <= 0 )); then
      echo 'Deadline reached; relaunch to resume.'
      exit 0
    fi
  fi
  echo "$unit: starting"
  timeout --kill-after=10s "${limit}s" "$py" -u "$here/replay.py" "$unit" >> "$dir/run.log" 2>&1 &
  worker=$!
  status=0
  wait "$worker" || status=$?
  worker=''
  if (( status == 124 || status == 137 && end && end <= $(date +%s) )); then
    echo "$unit: deadline; relaunch to resume."
    exit 0
  fi
  if (( status )); then
    echo "$unit: failed ($status); see its private run log." >&2
    exit "$status"
  fi
  echo "$unit: complete"
done
