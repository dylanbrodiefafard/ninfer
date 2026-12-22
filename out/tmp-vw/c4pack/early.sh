#!/bin/bash
# Encode the planes that the final packs will probably need, before their lists are approved.
#
# usage: early.sh today|vq4b6 A.json B.json [B2.json]     with IMPORTANCE set as for run.sh
# `today` encodes the planes in today's codecs and MXB3, `vq4b6` after it the VQ4B6 planes. The second may
# run from another checkout with a changed VQ4B6 encoder: it still uses the planes of the first.
# `vq4b6` needs FACTORS, the private folder of the error feedback, and takes PLAIN, a JSON list of the
# "layer:expert" records without feedback. Both are part of the reuse key; the final packs need the same.
# B2 is B's list with VQ4B7, while that format is undecided. This checkout cannot encode VQ4B7 planes and
# leaves them out; the planes of B that would become VQ4B7 come last.
# It pauses while TIMED-RUN or ENCODE-PAUSE exists in the main checkout's out/tmp-prod, and follows the rates
# and memory floors of $EARLY/limits.json (class Host in pack.py). The same command goes on after a stop. A
# step that fails ends the script. A changed list needs a new EARLY folder, with SHARE naming the finished
# steps of the old one: its receipts are replaced otherwise.
# Do not move, clean or change EARLY until both packs are verified: they use its files in place.
set -euo pipefail
phase=${1:?today or vq4b6} a=${2:?A.json} b=${3:?B.json} b2=${4:-}
D=$(dirname -- "$(realpath -- "$0")")
EARLY=${EARLY:-/home/battlefront/ai/deepseek-1214-packs-early}
share=()
for work in ${SHARE:-}; do share+=(--share "$work"); done
encode() { # encode LIST STEP [options]
    local list=$1 work=$EARLY/$2
    shift 2
    echo "== $work $(date +%T)"
    LIST=$list "$D/run.sh" "$work" encode --pins none --threads "${THREADS:-16}" \
        --limits "$EARLY/limits.json" "${share[@]}" "$@"
    share+=(--share "$work")
}
mkdir -p "$EARLY"
sure=()
if [[ -n $b2 ]]; then sure=(--common-with "$b2"); fi
case $phase in
today)
    encode "$a" common --common-with "$b" "${sure[@]}"
    encode "$a" a
    encode "$b" b-today --without vq4b6 "${sure[@]}"
    ;;
vq4b6)
    share+=(--share "$EARLY/common" --share "$EARLY/a" --share "$EARLY/b-today")
    feedback=(--vq4b6-factors "${FACTORS:?folder of the VQ4B6 factors}")
    if [[ -n ${PLAIN:-} ]]; then feedback+=(--vq4b6-plain "$PLAIN"); fi
    if [[ -n $b2 ]]; then encode "$b" b-sure "${sure[@]}" "${feedback[@]}"; fi
    encode "$b" b "${feedback[@]}"
    ;;
*)
    echo "unknown phase $phase" >&2
    exit 2
    ;;
esac
echo "$phase: complete $(date +%T)"
