#!/bin/bash
# Encode the planes that the final packs will probably need, before their lists are approved.
#
# usage: early.sh A.json B.json UNTIL [pack.py options]     with IMPORTANCE set as for run.sh
# It runs from the frozen checkout. A step that stops at UNTIL (HH:MM) ends the script with 75; the same
# command goes on later. Keep $EARLY as it is until both packs are verified: the final packs use its files
# in place. Order: 3-bit planes that both packs have, B's other 3-bit and its VQ4B6 planes, all of A, and
# last B's own 2-bit planes, which another format may still replace.
set -euo pipefail
a=${1:?A.json} b=${2:?B.json} until=${3:?UNTIL}
shift 3
D=$(dirname -- "$(realpath -- "$0")")
EARLY=${EARLY:-/home/battlefront/ai/deepseek-1214-packs-early}
encode() {
    local list=$1 work=$2
    shift 2
    echo "== $work $(date +%T)"
    LIST=$list "$D/run.sh" "$EARLY/$work" encode --pins none --threads 16 --max-mbps 150 \
        --until "$until" "$@"
}
mkdir -p "$EARLY"
python3.11 "$D/early_lists.py" "$a" "$b" "$EARLY/common.json"
share=(--share "$EARLY/common" --share "$EARLY/b-first")
encode "$EARLY/common.json" common --allow-weak-protected --codecs mxb3,mxfp4 "$@"
encode "$b" b-first --codecs mxb3,mxfp4,vq4b6 --share "$EARLY/common" "$@"
encode "$a" a "${share[@]}" "$@"
encode "$b" b "${share[@]}" --share "$EARLY/a" "$@"
echo "early planes are complete $(date +%T)"
