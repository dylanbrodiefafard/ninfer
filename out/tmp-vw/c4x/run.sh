#!/bin/bash
# Candidate-4 evidence queue. Each unit is one forward pass with its own output; a finished unit is
# skipped when its inputs are unchanged, so an interrupted queue restarts at the unit it lost.
#
# usage: run.sh [--check] [--5090] [--until TIME] UNIT...
#   start    first turns of decompiling with thinking off: does the turn open with prose?
#   start2   four more of them, from the panel that localised the failure
#   offdec   thinking-off decompiling turns, and the known-wrong News story
#   coding   coding sessions with thinking
#   off      other tool use with thinking off: a guardrail, not part of the verdict
#   turns    decompiling with thinking, and turn-control decisions
#   news     held-out News stories, and the known-wrong story on its own (after collect_all.sh --build-news)
# Every unit scores all arms of ARMS (C4X_ROOT/ARMS.json, default: mix) on its rows.
# Runs on the R9700 pair unless --5090. gpu.sh takes the lock of the cards, refuses while
# production is up, and checks idleness and host memory.
set -euo pipefail
umask 077
D=$(dirname -- "$(realpath -- "$0")")
NEWS=$D/../news-score
# shellcheck source=/dev/null
source "$NEWS/c3env.sh"
root=${C4X_ROOT:-/home/battlefront/ai/deepseek-1214-calib/private/c4x-20261221}
arms_name=${ARMS:-mix} cards=pair check=0 until=0
while [[ ${1:-} == --* ]]; do
    case $1 in
        --check) check=1 ;;
        --5090) cards=cuda ;;
        --until) until=$(date --date="${2:?--until needs a time}" +%s); shift ;;
        *) echo "unknown option $1" >&2; exit 2 ;;
    esac
    shift
done
(($#)) || { sed -n '5,17p' "$0"; exit 2; }
export NEWS_DRIVER=$D/forward.py PYTHONDONTWRITEBYTECODE=1
runs=$root/runs
mkdir -p "$runs"

arms_file=$root/$arms_name.json
list=$("$C3_CUDA_PY" "$D/plan.py" arms "$arms_file")
for unit in "$@"; do
    manifest=$root/panel/test/manifest.json
    case $unit in
        start) groups=start- ;;
        offdec) groups=offdec-,newscase- ;;
        start2)
            manifest=$root/../fl-thinking-off-20261221/panel-served/manifest.json
            groups=served-b-fn_00453E3C,served-a-fn_00120B48,served-a-fn_001CD2A8,served-a-fn_002F0C7C
            ;;
        coding) groups=code- ;;
        off) groups=off- ;;
        turns) groups=dec-,turn- ;;
        news) groups=news-,newswater- manifest=$root/news/panel/test/manifest.json ;;
        *) echo "unknown unit $unit" >&2; exit 2 ;;
    esac
    name=$arms_name-$unit
    # The identity covers the panel's token files, the arms and every program of the run.
    read -r seal minutes gib < <("$C3_CUDA_PY" "$D/plan.py" unit --manifest "$manifest" \
        --groups "$groups" --arms "$list" --cards "$cards" --arms-file "$arms_file")
    out=$runs/$name-$seal
    if [[ -f $out/done ]]; then
        echo "$name: done ($out)"
        continue
    fi
    echo "$name: $list; about $minutes min on $cards, $gib GiB of free host memory; $out"
    ((check)) && continue
    if ((until && $(date +%s) + minutes * 60 > until)); then
        echo "$name: does not fit before the cutoff; stopping"
        exit 0
    fi
    # A stuck run ends through gpu.sh's stall check. The cap only backs that up, so it is far above any
    # estimate: a run that is merely slow must not lose its result.
    # A lost attempt is kept beside the new one.
    attempt=$out/attempt-$(date +%s)
    mkdir -p "$attempt"
    mode=()
    [[ $cards == pair ]] && mode=(--pair)
    NEWS_MIN_GIB=$gib NEWS_CAP_MIN=720 "$NEWS/gpu.sh" ${mode[@]+"${mode[@]}"} \
        "$attempt/run.log" --arms-file "$arms_file" --manifest "$manifest" --groups "$groups" \
        --arms "$list" --out "$attempt/scores.json"
    ln -sfn "$(basename "$attempt")" "$out/result"
    : > "$out/done"
    echo "$name: finished $(date +%T)"
done
