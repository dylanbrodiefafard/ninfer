#!/usr/bin/env bash
# A/B/B/A in one locked GPU session; second pair reverses both cell and genre order.
set -euo pipefail
mode=${1:?off or on}
work=${2:?result directory ending in -off or -on}
python=${3:?container Python 3.11 executable}
base=${4:?FX1 server binary}
branch=${5:?branch server binary}
weights=${6:?model weights}
ngram=${7:?n-gram table}
extra=()
case $mode in
    on) [[ $# == 8 ]]; extra=(--helper-pci "${8:?helper PCI}") ;;
    off) [[ $# == 7 ]] ;;
    *) exit 64 ;;
esac
[[ $work == *-"$mode" && -x $python && -x $base && -x $branch && -r $weights && -r $ngram ]]
dir=$(dirname "$0")
mkdir -p "$work"
for arm in A1 B1 B2 A2; do
    case $arm in A*) server=$base ;; B*) server=$branch ;; esac
    order=()
    [[ $arm != *2 ]] || order+=(--reverse)
    "$python" "$dir/serve.py" speed "$server" "$work/$arm" --weights "$weights" \
        --ngram-table "$ngram" "${extra[@]}" "${order[@]}"
done
"$python" "$dir/compare.py" speed "$work" | tee "$work/abba.jsonl"
