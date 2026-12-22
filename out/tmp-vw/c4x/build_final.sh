#!/bin/bash
# Pool the importance and build lists A, B, B with the highest weight on turn control that coding
# allows (bt), and the same with VQ4B7 (b7) from the finished collections (CPU only, idle priority).
#
# usage: build_final.sh OUT [FINAL_ARGS...]
#   COLLECTIONS   the collections to use, default all three: main, News and turn starts
#   A, B, B7      the lists whose planes the new ones keep, default lists/a, lists/b and the new bt
#   ERRORS        new codec errors, as '{"vq4b6": [GATE_UP, DOWN], "vq4b7": ERROR}'
#   STAY          how much better a change of a plane must be, default 0.1; 0 while nothing is encoded yet
# FINAL_ARGS go to all lists and can replace a default, such as --drop-error, --gate-factor, --cost or --turn.
# Fails before any work when a planned row is missing.
set -euo pipefail
umask 077
D=$(dirname -- "$(realpath -- "$0")")
out=$(realpath -m -- "${1:?name an output folder}"); shift
# shellcheck source=/dev/null
source "$D/../news-score/c3env.sh"
cd "$D"
root=${C4X_ROOT:-/home/battlefront/ai/deepseek-1214-calib/private/c4x-20261221}
read -ra collections <<< "${COLLECTIONS:-$root/collection $root/news/collection $root/starts/collection}"
errors=${ERRORS:-"{}"} A=${A:-lists/a.json} B=${B:-lists/b.json}
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
python=(chrt --idle 0 "$C3_CUDA_PY")
"${python[@]}" -c 'import sys, pathlib, arms
whole = arms.complete([pathlib.Path(p) for p in sys.argv[1:]])
print("complete:", *sorted(whole))
sys.exit(f"incomplete: {missing}" if (missing := sorted(arms.WEIGHTS.keys() - whole)) else 0)' "${collections[@]}"
mkdir -p "$out"
common=(--routes "${collections[@]}" --drop-error 1.6 --turn 0.3 --control 0 --speed-loss 0.043
    --worse-limit 0.10 --stay "${STAY:-0.1}" --cost cost-measured.json --errors "$errors" "$@")
"${python[@]}" merge.py --collection "${collections[@]}" --out "$out/importance.gguf" > "$out/importance.log" 2>&1 &
merge=$!
"${python[@]}" arms.py final "$out/a.json" "${common[@]}" --stay-near "$A" > "$out/a.log" 2>&1 &
first=$!
"${python[@]}" arms.py final "$out/b.json" "${common[@]}" --stay-near "$B" --total 82200000000 \
    --codecs vq4b6 iq2_xxs iq2_xs mxb3 > "$out/b.log" 2>&1 &
second=$!
wait "$second"
"${python[@]}" arms.py final "$out/bt.json" "${common[@]}" --stay-near "$out/b.json" --most-turn 0.8 \
    --total 82200000000 --codecs vq4b6 iq2_xxs iq2_xs mxb3 > "$out/bt.log" 2>&1
"${python[@]}" arms.py final "$out/b7.json" "${common[@]}" --stay-near "${B7:-$out/bt.json}" \
    --most-turn 0.8 --total 82200000000 --codecs vq4b6 vq4b7 iq2_xxs iq2_xs mxb3 > "$out/b7.log" 2>&1
"${python[@]}" arms.py common "$out/b.json" "$out/common-b.json" --also "$out/b7.json"
"${python[@]}" arms.py common "$out/bt.json" "$out/common-bt.json" --also "$out/b7.json"
wait "$first"
tail -n 12 "$out/a.log" "$out/b.log" "$out/bt.log" "$out/b7.log"
"${python[@]}" arms.py cover "$A" --also "$out/a.json" "$B" "$out/b.json" "$out/bt.json" "$out/b7.json" --routes "${collections[@]}" \
    --control 0 --turn 0.3 --cost cost-measured.json --errors "$errors" | tee "$out/cover.txt"
wait "$merge"; cat "$out/importance.log"
(cd "$out" && sha256sum importance.gguf a.json b.json bt.json b7.json common-b.json common-bt.json)
