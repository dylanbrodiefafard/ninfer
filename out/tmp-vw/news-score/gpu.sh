#!/bin/bash
# usage: gpu.sh [--r9700 03:00.0|16:00.0 | --pair] LOG RUN_NEWS_ARGS...
# Runs run_news.py on the RTX 5090 (default), one R9700, or both R9700s with whole context groups
# split between them; --pair writes OUT.shard-0.json and OUT.shard-1.json for news_report.py.
# It refuses panels with a session of a locked test set (holdout.py), and while production is up, and otherwise waits for the lock of the cards it uses.
set -euo pipefail
umask 077
D=$(dirname -- "$(realpath -- "$0")")
# shellcheck source=/dev/null
source "$D/c3env.sh"
mode=cuda
case ${1:-} in
    --r9700) mode=${2:?specify PCI 03:00.0 or 16:00.0}; shift 2
        [[ $mode == 03:00.0 || $mode == 16:00.0 ]] || exit 2 ;;
    --pair) mode=pair; shift ;;
esac
log=$(realpath -m -- "${1:?specify a log file}"); shift
guard=1
for argument in "$@"; do
    case $argument in
        --bos-check) guard=0 ;;
        --manifest | --manifest=* | --groups | --groups=*) ;;
        # The scoring program accepts shortened options, which holdout.py would not see.
        --m* | --g*) echo "write --manifest and --groups in full: $argument" >&2; exit 2 ;;
    esac
done
((guard)) && "$C3_CUDA_PY" "$D/holdout.py" "$@"
production=$(docker ps -q --filter name='^/ninfer-serve-1214-prod$')
if [[ -n $production ]]; then
    echo 'production is up; stop it first' >&2
    exit 3
fi
if [[ $mode == cuda ]]; then
    lock=/tmp/ninfer-gpu-queue.lock
else
    lock=$C3_ROOT/.ninfer-coordination/gpu.lock
fi
exec flock --exclusive "$lock" "$D/gpu-inner.sh" "$mode" "$log" "$@"
