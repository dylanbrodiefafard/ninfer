#!/bin/bash
# Pool the importance and build lists A, B, B with VQ4B7 (b7) and the same with more weight on
# turn control (b7t) from the finished collections (CPU only, idle priority).
#
# usage: build_final.sh OUT [FINAL_ARGS...]
#   COLLECTIONS   the collections to use, default all three: main, News and turn starts
#   A, B, B7      the lists whose planes the new ones keep, default lists/a, lists/b and the new B
#   TURN          that weight, default 0.5; it must give b7t the 3-bit share of B on turn control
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
A=${A:-lists/a.json} B=${B:-lists/b.json}
export CUDA_VISIBLE_DEVICES='' PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1
python=(chrt --idle 0 "$C3_CUDA_PY")
"${python[@]}" -c 'import sys, pathlib, arms
whole = arms.complete([pathlib.Path(p) for p in sys.argv[1:]])
print("complete:", *sorted(whole))
sys.exit(f"incomplete: {missing}" if (missing := sorted(arms.WEIGHTS.keys() - whole)) else 0)' "${collections[@]}"
mkdir -p "$out"
common=(--routes "${collections[@]}" --drop-error 1.6 --turn 0.3 --control 0 --speed-loss 0.043
    --worse-limit 0.10 --stay "${STAY:-0.1}" --cost cost-measured.json "$@")
"${python[@]}" merge.py --collection "${collections[@]}" --out "$out/importance.gguf" > "$out/importance.log" 2>&1 &
merge=$!
"${python[@]}" arms.py final "$out/a.json" "${common[@]}" --stay-near "$A" > "$out/a.log" 2>&1 &
first=$!
"${python[@]}" arms.py final "$out/b.json" "${common[@]}" --stay-near "$B" --total 82200000000 \
    --codecs vq4b6 iq2_xxs iq2_xs mxb3 > "$out/b.log" 2>&1 &
second=$!
wait "$second"
with_b7=(--total 82200000000 --codecs vq4b6 vq4b7 iq2_xxs iq2_xs mxb3 --stay-near "${B7:-$out/b.json}")
"${python[@]}" arms.py final "$out/b7.json" "${common[@]}" "${with_b7[@]}" > "$out/b7.log" 2>&1 &
third=$!
"${python[@]}" arms.py final "$out/b7t.json" "${common[@]}" "${with_b7[@]}" --turn "${TURN:-0.5}" > "$out/b7t.log" 2>&1
wait "$third"
"${python[@]}" arms.py common "$out/b.json" "$out/common.json" --also "$out/b7.json"
"${python[@]}" arms.py common "$out/b.json" "$out/common-b7t.json" --also "$out/b7t.json"
wait "$first"
tail -n 12 "$out/a.log" "$out/b.log" "$out/b7.log" "$out/b7t.log"
"${python[@]}" arms.py cover "$A" --also "$out/a.json" "$B" "$out/b.json" "$out/b7.json" "$out/b7t.json" --routes "${collections[@]}" \
    --control 0 --turn 0.3 --cost cost-measured.json | tee "$out/cover.txt"
wait "$merge"; cat "$out/importance.log"
(cd "$out" && sha256sum importance.gguf a.json b.json b7.json b7t.json common.json common-b7t.json)
