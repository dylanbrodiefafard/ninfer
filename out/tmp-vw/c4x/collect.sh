#!/bin/bash
# Collect the original model's routes and importance on the RTX 5090 (collect.py), resumably.
#
# usage: collect.sh [--check] [--until TIME]
#   --check   CPU only: the plan, the finished sweeps and the host memory it needs
#   --until   hard cutoff (GNU date). No sweep starts that would pass it; a running one is stopped
# Run the same command again to continue: finished sweeps are kept, a stopped sweep is repeated.
# Exit status: 0 complete, 75 stopped at the cutoff, anything else is a failure.
# Holds only the RTX 5090 lock, so work on the two R9700s can run beside it.
set -euo pipefail
umask 077
D=$(dirname -- "$(realpath -- "$0")")
root=${C4X_ROOT:-/home/battlefront/ai/deepseek-1214-calib/private/c4x-20261221}
worktrees=/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees
measure=$worktrees/deepseek-1214-measure
python=$measure/out/tmp-measure/.venv/bin/python3.11
gpu=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810
stall_min=20 floor_gib=10 check=0 until=0 locked=0
while (($#)); do
    case $1 in
        --check) check=1 ;;
        --until) until=$(date --date="${2:?--until needs a time}" +%s); shift ;;
        --locked) locked=1; until=$2; shift ;;
        *) sed -n '4,11p' "$0"; exit 2 ;;
    esac
    shift
done
export PYTHONPATH=$measure:/ssdpool2nvme/local_llm/ninfer-dylan/out/tmp-1214/llama.cpp/gguf-py
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=1
export PYTORCH_ALLOC_CONF=expandable_segments:True HF_HUB_OFFLINE=1
worker=("$python" -u "$D/collect.py" --corpus "$root/panel/corpus" --out "$root/collection")
if ((check)); then
    CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 exec "${worker[@]}" --dry-run
fi
production() { docker ps -q --filter name='^/ninfer-serve-1214-prod$'; }
if ((!locked)); then
    if [[ -n $(production) ]]; then
        echo 'production is up; stop it first' >&2
        exit 3
    fi
    if ((until && until <= $(date +%s))); then
        echo 'the cutoff has passed' >&2
        exit 2
    fi
    exec flock --exclusive /tmp/ninfer-gpu-queue.lock "$0" --locked "$until"
fi

mkdir -p "$root/collection"
export C4X_HEARTBEAT=$root/collection/heartbeat
exec > >(tee -a "$root/collection/run.log") 2>&1
echo "lock taken $(date '+%F %T')"
idle=0
for ((i = 0; i < 120 && idle < 6; i++)); do
    clients=$(nvidia-smi --id="$gpu" --query-compute-apps=pid --format=csv,noheader)
    if [[ -z $clients ]]; then idle=$((idle + 1)); else idle=0; fi
    sleep 1
done
((idle == 6)) || { echo 'the RTX 5090 did not become idle'; exit 3; }

: > "$C4X_HEARTBEAT"
limit=()
((until)) && limit=(--until "$until")
CUDA_VISIBLE_DEVICES=$gpu HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' \
    nice -n -5 "${worker[@]}" ${limit[@]+"${limit[@]}"} &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null || true; wait "$pid" 2>/dev/null || true; exit 143' TERM INT
reason=''
while kill -0 "$pid" 2>/dev/null; do
    sleep 5
    now=$(date +%s)
    free=$(awk '/^MemAvailable:/ {print int($2 / 1048576)}' /proc/meminfo)
    if ((until && now >= until)); then
        reason=cutoff
    elif ((now - $(stat -c %Y "$C4X_HEARTBEAT") > stall_min * 60)); then
        reason="no finished layer for $stall_min min"
    elif ((free < floor_gib)); then
        reason="only $free GiB of host memory left"
    else
        continue
    fi
    echo "stopping: $reason"
    kill -TERM "$pid" 2>/dev/null || true
    for ((i = 0; i < 20; i++)); do kill -0 "$pid" 2>/dev/null || break; sleep 1; done
    kill -KILL "$pid" 2>/dev/null || true
    break
done
status=0
wait "$pid" || status=$?
[[ $reason == cutoff ]] && status=75
echo "exit $status $(date '+%F %T')"
exit "$status"
