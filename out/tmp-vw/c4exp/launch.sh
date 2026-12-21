#!/usr/bin/env bash
# Candidate 4 ATTR queue. No build or model packing is performed.
set -euo pipefail
umask 077

read -r started _ < /proc/uptime
script=$(timeout --signal=KILL 2s realpath -- "$0")
here=${script%/*}
hostpy=/home/battlefront/.local/bin/python3.11

usage() {
  echo 'usage: launch.sh [--until TIME] [--unit UNIT] [--check] | --handoff -- PRODUCTION_COMMAND [ARG ...]'
  echo 'units (in order): codec, promote-18, promote-19, protect, downstream-ablation'
  echo 'TIME is a future GNU date string in America/Chicago unless a zone is given.'
  echo 'If the systemd user manager is unavailable and handoff stalls, run:'
  echo '  fuser /tmp/ninfer-gpu-queue.lock /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock'
  echo 'Kill only confirmed C4 PIDs (ninfer-c4exp- unit/cgroup or this launcher path), then retry handoff.'
}
units=(codec promote-18 promote-19 protect downstream-ablation)
check=0
end=0
export TZ=America/Chicago PYTHONDONTWRITEBYTECODE=1
if [[ ${1:-} == --help ]]; then usage; exit 0; fi

: "${PI_WORKER_ROOT:?Set PI_WORKER_ROOT to the private worker directory.}"
PI_WORKER_ROOT=$(timeout --signal=KILL 2s realpath -e -- "$PI_WORKER_ROOT")
[[ $PI_WORKER_ROOT == */private/* ]] || { echo 'PI_WORKER_ROOT must be under private/.' >&2; exit 2; }
export PI_WORKER_ROOT
out="$PI_WORKER_ROOT/c4exp"
if [[ ${1:-} == --handoff ]]; then
  [[ ${2:-} == -- && $# -ge 3 ]] || { usage >&2; exit 2; }
  shift 2
  exec "$hostpy" "$here/supervise.py" production "$out/launch.json" "$started" "$@"
fi

while (( $# )); do
  case "$1" in
    --check) check=1; shift ;;
    --until)
      [[ $# -ge 2 && -n $2 ]] || { usage >&2; exit 2; }
      end=$(date --date="$2" +%s)
      (( end > $(date +%s) )) || { echo 'Deadline has passed.' >&2; exit 2; }
      shift 2 ;;
    --unit)
      case "${2:-}" in
        codec|promote-18|promote-19|protect|downstream-ablation) units=("$2"); shift 2 ;;
        *) usage >&2; exit 2 ;;
      esac ;;
    *) usage >&2; exit 2 ;;
  esac
done

worktrees=$(cd "$here/../../../.." && pwd)
root=$(cd "$worktrees/../.." && pwd)
attr="$worktrees/deepseek-1214-max-c2"
py="$worktrees/deepseek-1214-measure/out/tmp-measure/.venv/bin/python3.11"
export TMPDIR="$out/tmp" XDG_CACHE_HOME="$out/cache" CUDA_CACHE_PATH="$out/cache/cuda"
export TORCHINDUCTOR_CACHE_DIR="$out/cache/inductor" TRITON_CACHE_DIR="$out/cache/triton"
export PYTHONPATH="$attr/out/tmp-vw/attr:$attr:$attr/out/tmp-vw:$root/out/tmp-1214/llama.cpp/gguf-py"
export TORCHINDUCTOR_COMPILE_THREADS=1
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1 PYTORCH_ALLOC_CONF=expandable_segments:True
cd "$attr/out/tmp-vw"

if (( check )); then
  export OMP_NUM_THREADS=1
  exec ionice -c3 "$hostpy" "$here/supervise.py" check "$py" "${units[@]}"
fi
exec "$hostpy" "$here/supervise.py" launch "$out/launch.json" "$end" "$py" "${units[@]}"
