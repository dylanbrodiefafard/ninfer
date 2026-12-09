#!/usr/bin/env bash
# Real confidence regressions; run under the authorized GPU wrapper.
set -euo pipefail
mode=${1:?off or on}
real=${2:?Flash-Next real test binary}
export NINFER_QWEN3_8_FLASH_NEXT_WEIGHTS=${3:?model weights}
export NINFER_QWEN3_8_FLASH_NEXT_NGRAM_TABLE=${4:?n-gram table}
extra=()
case $mode in
    on) [[ $# == 5 ]]; export NINFER_QWEN3_8_FLASH_NEXT_HELPER_PCI=${5:?helper PCI}; extra=(--with-helper) ;;
    off) [[ $# == 4 ]] ;;
    *) exit 64 ;;
esac
[[ -x $real && -r $NINFER_QWEN3_8_FLASH_NEXT_WEIGHTS && -r $NINFER_QWEN3_8_FLASH_NEXT_NGRAM_TABLE ]]
export TMPDIR
TMPDIR=$(mktemp -d /build/qwen4c/confidence-real.XXXXXX)
trap 'rmdir "$TMPDIR"' EXIT
"$real" "${extra[@]}" --dflash-confidence
"$real" "${extra[@]}" --dflash-confidence-widths
