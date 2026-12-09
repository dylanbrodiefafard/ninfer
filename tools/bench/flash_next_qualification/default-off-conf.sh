#!/usr/bin/env bash
# Byte identity against the pinned d55128618 binary; run under the authorized GPU wrapper.
set -euo pipefail
work=${1:?fresh result directory}
python=${2:?container Python 3.11 executable}
base=${3:?d55128618 Flash-Next parity binary}
branch=${4:?candidate Flash-Next parity binary}
weights=${5:?model weights}
ngram=${6:?n-gram table}
corpus=${7:?i32 token corpus}
[[ $# == 7 && ! -e $work && -x $python && -x $base && -x $branch && -r $weights && -r $ngram && -r $corpus ]]
mkdir -p "$work/base" "$work/branch"
"$python" - "$corpus" "$work/prompts.i32" <<'PY'
import sys
from pathlib import Path

source = Path(sys.argv[1]).read_bytes()
rows = [source[i * 4:(i + 192) * 4] for i in (0, 2048, 4096, 6144)]
if any(len(row) != 192 * 4 for row in rows) or len(set(rows)) != 4:
    raise ValueError('need four distinct 192-token prompts from the selected corpus')
Path(sys.argv[2]).write_bytes(b''.join(rows))
PY
for side in base branch; do
    binary=$base
    [[ $side != branch ]] || binary=$branch
    "$binary" --artifact "$weights" --ngram-table "$ngram" --ngram-ram-capacity 4096 \
        --mode lanes-bench --tokens "$work/prompts.i32" --sequences 4 --prompt-lengths 192 \
        --decode 256 --lanes 1,4 --kv-capacity 500000 --kv-format nvfp4 --sampler greedy \
        --spec dflash --draft-tokens 3 --out "$work/$side" >"$work/$side/run.log" 2>&1
done
for c in 1 4; do
    [[ $(wc -c <"$work/base/tokens_c$c.i32") == $((c * 256 * 4)) ]]
    cmp "$work/base/tokens_c$c.i32" "$work/branch/tokens_c$c.i32"
    printf 'default-off fixed K3 C%s: %s generated token IDs identical\n' "$c" "$((c * 256))"
done
