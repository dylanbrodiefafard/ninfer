#!/usr/bin/env bash
# Same-binary confidence A/B/B/A; run under the authorized GPU wrapper.
set -euo pipefail
mode=${1:?off or on}
work=${2:?fresh result directory ending in -off or -on}
python=${3:?container Python 3.11 executable}
server=${4:?server binary}
weights=${5:?model weights}
ngram=${6:?n-gram table}
extra=()
cells=(1)
case $mode in
    on) [[ $# == 7 ]]; extra=(--helper-pci "${7:?helper PCI}"); cells+=(4) ;;
    off) [[ $# == 6 ]] ;;
    *) exit 64 ;;
esac
[[ $work == *-"$mode" && ! -e $work && -x $python && -x $server && -r $weights && -r $ngram ]]
dir=$(dirname "$0")
mkdir -p "$work"
for arm in A1 B1 B2 A2; do
    gate=off
    [[ $arm != B* ]] || gate=on
    order=()
    [[ $arm != *2 ]] || order+=(--reverse)
    "$python" "$dir/serve.py" speed "$server" "$work/$arm" --weights "$weights" \
        --ngram-table "$ngram" --concurrency "${cells[@]}" --confidence "$gate" \
        "${extra[@]}" "${order[@]}"
done
helper=()
[[ $mode != on ]] || helper=(--helper)
"$python" "$dir/compare_confidence.py" "$work" "${helper[@]}" | tee "$work/abba.jsonl"
