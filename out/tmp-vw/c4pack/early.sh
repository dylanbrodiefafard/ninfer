#!/bin/bash
# Encode the planes that the final packs will probably need, before their lists are approved.
#
# usage: early.sh today|vq4b6-first|vq4b6 A.json B.json     with IMPORTANCE set as for run.sh
# `today` encodes the planes in today's codecs and MXB3, `vq4b6` after it the VQ4B6 and VQ4B7 planes. The
# second may run from another checkout with a changed VQ4 encoder: it still uses the planes of the first.
# `vq4b6-first` encodes only the VQ4 planes that never have error feedback: down, and the PLAIN records.
# They fit either decision about the feedback. For `vq4b6` without feedback set FEEDBACK=no.
# Both need FACTORS, the private folder of the error feedback, and PLAIN, a JSON list of the "layer:expert"
# records without feedback. The final packs need the same decision and options.
# It pauses while TIMED-RUN or ENCODE-PAUSE exists in the main checkout's out/tmp-prod, and follows the rates
# and memory floors of $EARLY/limits.json (class Host in pack.py). The same command goes on after a stop. A
# step that fails ends the script. A changed list needs a new EARLY folder, with SHARE naming the finished
# steps of the old one: its receipts are replaced otherwise.
# Do not move, clean or change EARLY until both packs are verified: they use its files in place.
set -euo pipefail
phase=${1:?today, vq4b6-first or vq4b6} a=${2:?A.json} b=${3:?B.json}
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
case $phase in
today)
    encode "$a" common --common-with "$b"
    encode "$a" a
    encode "$b" b-today --without vq4b6 --without vq4b7
    ;;
vq4b6-first | vq4b6)
    share+=(--share "$EARLY/common" --share "$EARLY/a" --share "$EARLY/b-today")
    feedback=(--vq4b6-factors "${FACTORS:?folder of the VQ4 factors}" --vq4b6-plain "${PLAIN:?plain records}")
    if [[ $phase == vq4b6-first ]]; then
        # B's list with another gate|up codec for every record that may get feedback; only compared.
        python3.11 - "$b" "$PLAIN" "$EARLY/without-feedback.json" <<'PY'
import json
import sys
from pathlib import Path

b, plain = (json.loads(Path(path).read_text()) for path in sys.argv[1:3])
codecs = {
    record: ["undecided" if gate_up in ("vq4b6", "vq4b7") and record not in plain else gate_up, down]
    for record, (gate_up, down) in b["codecs"].items()
}
Path(sys.argv[3]).write_text(json.dumps({"mxfp4": b["mxfp4"], "codecs": codecs}))
PY
        encode "$b" b-first --common-with "$EARLY/without-feedback.json" "${feedback[@]}"
    else
        if [[ -d $EARLY/b-first ]]; then share+=(--share "$EARLY/b-first"); fi
        case ${FEEDBACK:-yes} in
        yes) ;;
        no) feedback=(--vq4b6-no-feedback) ;;
        *)
            echo "FEEDBACK must be yes or no" >&2
            exit 2
            ;;
        esac
        encode "$b" b "${feedback[@]}"
    fi
    ;;
*)
    echo "unknown phase $phase" >&2
    exit 2
    ;;
esac
echo "$phase: complete $(date +%T)"
