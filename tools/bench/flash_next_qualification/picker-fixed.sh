#!/usr/bin/env bash
# Container side; call through gpu-step.sh. Each arm starts a fresh server.
set -euo pipefail
kind=${1:?wide, helper, primary or qwen4}
results=${2:?fresh results directory}
python=${3:?container Python 3.11 executable}
server=${4:?server binary}
weights=${5:?model weights}
ngram=${6:?n-gram table}
dir=$(dirname "$0")
extra=()
case $kind in
    wide) arms=(1 2 3); cells=(12); prompts=24 ;;
    helper) arms=(5 7); cells=(1 2); prompts=8; extra=(--helper-pci "${7:?helper PCI}") ;;
    primary) arms=(3 4 5); cells=(1 2); prompts=8 ;;
    qwen4) arms=(adaptive 7); cells=(1 4); prompts=8; extra=(--qwen4) ;;
    *) exit 64 ;;
esac
[[ ( $kind == helper && $# == 7 ) || ( $kind != helper && $# == 6 ) ]]
[[ -x $python && -x $server && -r $weights && -r $ngram ]]
mkdir -p "$results"
for k in "${arms[@]}"; do
    fixed=()
    [[ $k == adaptive ]] || fixed=(--fixed-k "$k")
    "$python" "$dir/serve.py" speed "$server" "$results/K$k" --weights "$weights" \
        --ngram-table "$ngram" --concurrency "${cells[@]}" --tokens 320 --prompts-per-genre "$prompts" \
        "${fixed[@]}" "${extra[@]}"
done
for c in "${cells[@]}"; do
    for genre in prose code; do
        logs=()
        replay=()
        for k in "${arms[@]}"; do
            log="$results/K$k/c$c-$genre.spec.jsonl"
            logs+=("$log")
            [[ $kind == qwen4 ]] || replay+=(--arm "$k" "$log")
        done
        PYTHONPATH="$dir" "$python" - "$c" "$genre" "$prompts" "${logs[@]}" <<'PY'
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
        [[ $kind == qwen4 ]] || "$python" "$dir/replay-picker.py" -c "$c" \
            "${replay[@]}" >"$results/c$c-$genre-replay.json"
    done
done
if [[ $kind == wide ]]; then
    "$python" - "$results/c12-prose-replay.json" "$results/c12-code-replay.json" <<'PY'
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
