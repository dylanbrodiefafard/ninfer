#!/bin/bash
# Encode the planes that the final packs will probably need, before their lists are approved.
#
# usage: early.sh A.json B.json [B2.json]     with IMPORTANCE set as for run.sh
# B2 is B's list with VQ4B7, while that format is undecided. This checkout cannot encode VQ4B7 planes and
# leaves them out. Order: the planes with the same codec in all lists, those common to B and B2, the rest
# of A, the rest of B.
# It pauses while TIMED-RUN or ENCODE-PAUSE exists in the main checkout's out/tmp-prod, and follows the rates
# and memory floors of $EARLY/limits.json (class Host in pack.py). The same command goes on after a stop. A
# step that fails ends the script. A changed list needs a new EARLY folder, with SHARE naming the finished
# steps of the old one: its receipts are replaced otherwise.
# Do not move, clean or change EARLY until both packs are verified: they use its files in place.
set -euo pipefail
a=${1:?A.json} b=${2:?B.json} b2=${3:-}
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
if [[ -n $b2 ]]; then
    encode "$a" common --common-with "$b" --common-with "$b2"
    encode "$b" common-b --common-with "$b2"
else
    encode "$a" common --common-with "$b"
    encode "$b" b
fi
encode "$a" a
if [[ -n $b2 ]]; then encode "$b" b; fi
echo "early planes are complete $(date +%T)"
