#!/usr/bin/env bash
# Container side; call through gpu-step.sh. Each arm starts a fresh server.
set -euo pipefail
kind=${1:?wide, helper, primary or qwen4}
results=${2:?fresh results directory}
dir=$(dirname "$0")
case $kind in
    wide) arms=(1 2 3); cells=(12); mode=off; budget=320; prompts=24; extra=() ;;
    helper) arms=(5 7); cells=(1 2); mode=on; budget=320; prompts=8; extra=() ;;
    primary) arms=(3 4 5); cells=(1 2); mode=off; budget=320; prompts=8; extra=() ;;
    qwen4)
        export NINFER_QWEN4_35B_A3B_WEIGHTS=/models/qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer
        export NINFER_QWEN4_35B_A3B_NGRAM_TABLE=/ai/qwen4-35b-a3b-ngram/ngram_table.int8.bin
        [[ -r $NINFER_QWEN4_35B_A3B_WEIGHTS && -r $NINFER_QWEN4_35B_A3B_NGRAM_TABLE ]] || {
            echo 'Qwen4-35B: weights or n-gram table not mounted' >&2; exit 1;
        }
        arms=(adaptive 7); cells=(1 4); mode=off; budget=320; prompts=8; extra=(--qwen4) ;;
    *) exit 64 ;;
esac
mkdir -p "$results"
for k in "${arms[@]}"; do
    fixed=()
    [[ $k == adaptive ]] || fixed=(--fixed-k "$k")
    out/tmp-qwen4m/fn-serve-run.sh speed /build/qwen4m/apps/ninfer-serve "$mode" "$results/K$k" \
        --concurrency "${cells[@]}" --tokens "$budget" --prompts-per-genre "$prompts" \
        "${fixed[@]}" "${extra[@]}"
done
for c in "${cells[@]}"; do
    for genre in prose code; do
        logs=()
        for k in "${arms[@]}"; do
            logs+=("$results/K$k/c$c-$genre.spec.jsonl")
        done
        PYTHONPATH="$dir" python3 - "$c" "$genre" "$prompts" "${logs[@]}" <<'PY'
import json, sys
from pathlib import Path
from compare import timing
c, genre, prompts = int(sys.argv[1]), sys.argv[2], int(sys.argv[3])
stats = {Path(p).parent.name: timing(Path(p), c, genre) for p in sys.argv[4:]}
print(json.dumps(stats))
for arm, result in stats.items():
    if not result['comparable'] or result['requests'] != prompts:
        raise SystemExit(f'C{c} {genre} {arm}: incomplete panel')
    if arm != 'Kadaptive' and set(result['per_arm']) - {0} != {int(arm[1:])}:
        raise SystemExit(f'C{c} {genre} {arm}: expected the fixed draft width in full batches')
PY
        [[ $kind == qwen4 ]] || python3 "$dir/replay-picker.py" -c "$c" \
            "${logs[-1]}" "${logs[@]}" >"$results/c$c-$genre-replay.json"
    done
done
if [[ $kind == wide ]]; then
    python3 - "$results/c12-prose-replay.json" "$results/c12-code-replay.json" <<'PY'
import json, sys
from collections import Counter
from pathlib import Path
counts = Counter()
for p in sys.argv[1:]:
    counts.update(json.loads(Path(p).read_text())['timing_observations'])
if any(counts[str(k)] < 280 for k in (1, 2, 3)):
    raise SystemExit(f'C12: need at least 280 full-extent timed batches per arm, got {counts}')
PY
fi
