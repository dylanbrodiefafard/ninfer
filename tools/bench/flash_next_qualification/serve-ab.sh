#!/usr/bin/env bash
# A/B/B/A in one locked GPU session; second pair reverses both cell and genre order.
set -euo pipefail
mode=${1:?off or on}
work=${2:?result directory ending in -off or -on}
[[ $# == 2 && $work == *-"$mode" ]]
dir=$(dirname "$0")
mkdir -p "$work"
for arm in A1 B1 B2 A2; do
    case $arm in A*) build=qwen4m-base ;; B*) build=qwen4m ;; esac
    order=()
    [[ $arm != *2 ]] || order+=(--reverse)
    out/tmp-qwen4m/fn-serve-run.sh speed "/build/$build/apps/ninfer-serve" "$mode" "$work/$arm" \
        "${order[@]}"
done
python3 "$dir/compare.py" speed "$work" | tee "$work/abba.jsonl"
