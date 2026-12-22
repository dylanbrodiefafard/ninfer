#!/bin/bash
# Encode the planes that the final packs will probably need, before their lists are approved.
#
# usage: early.sh UNTIL A.json B.json [B2.json]     with IMPORTANCE set as for run.sh, MBPS=150 by default
# B2 is B's list with VQ4B7, while that format is undecided. This checkout cannot encode VQ4B7 planes and
# leaves them out. Order: the planes with the same codec in all lists, those common to B and B2, the rest
# of A, the rest of B.
# UNTIL is a date and time, "2026-12-22 04:50", so that no later step can read it as tomorrow's. A step
# that stops then ends the script with 75, and the next step does not start. The same command goes on later
# with a new UNTIL. A changed list needs a new EARLY folder, with SHARE naming the finished steps of the old
# one: its receipts are replaced otherwise.
# Do not move, clean or change EARLY until both packs are verified: they use its files in place.
set -euo pipefail
until=${1:?UNTIL} a=${2:?A.json} b=${3:?B.json} b2=${4:-}
[[ $until == ????-??-??\ ??:?? ]] || { echo "UNTIL needs a date and a time" >&2; exit 2; }
D=$(dirname -- "$(realpath -- "$0")")
EARLY=${EARLY:-/home/battlefront/ai/deepseek-1214-packs-early}
share=()
for work in ${SHARE:-}; do share+=(--share "$work"); done
encode() { # encode LIST STEP [options]
    local list=$1 work=$EARLY/$2
    shift 2
    echo "== $work $(date +%T)"
    LIST=$list "$D/run.sh" "$work" encode --pins none --threads "${THREADS:-16}" \
        --max-mbps "${MBPS:-150}" --until "$until" "${share[@]}" "$@"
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
