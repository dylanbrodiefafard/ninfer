#!/usr/bin/env bash
# Container-side real-artifact checks; invoke only through the host's GPU coordinator.
set -euo pipefail
placement=${1:?off or on}
results=${2:?fresh results directory}
bin=${3:?engine real test binary}
weights=${4:?model weights}
ngram=${5:?n-gram table}
check=${6:?state test binary (off) or helper PCI (on)}
[[ $# == 6 && -x $bin && -r $weights && -r $ngram ]]
export NINFER_QWEN3_8_FLASH_NEXT_WEIGHTS=$weights
export NINFER_QWEN3_8_FLASH_NEXT_NGRAM_TABLE=$ngram
mkdir -p "$results"
TMPDIR=$(mktemp -d /build/q4picker.XXXXXX)
export TMPDIR
trap 'rmdir "$TMPDIR" || true' EXIT
modes=(dflash-program dflash-engine dflash-masks dflash-mask-program dflash-retained dflash-ram-tiers dflash-disk-tiers dflash-live-tiers dflash-reuse-calibration)
args=()
case $placement in
    off) "$check" >"$results/state.log" 2>&1 ;;
    on) args=(--with-helper)
        export NINFER_QWEN3_8_FLASH_NEXT_HELPER_PCI=$check
        "$bin" --helper-smoke >"$results/helper-smoke.log" 2>&1 ;;
    *) exit 64 ;;
esac
for mode in "${modes[@]}"; do
    echo "== $placement $mode =="
    "$bin" "${args[@]}" "--$mode" >"$results/$mode.log" 2>&1 || {
        rc=$?; tail -50 "$results/$mode.log" >&2; exit "$rc";
    }
done
