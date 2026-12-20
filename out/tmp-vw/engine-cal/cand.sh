#!/usr/bin/env bash
set -euo pipefail
umask 077
ulimit -c 0

worktree=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../../.." && pwd)
assets=${NINFER_ENGINE_CAL_ASSETS:-$worktree/../deepseek-1214-max-c2}
here=${NINFER_ENGINE_CAL_STATE:-$(dirname -- "${BASH_SOURCE[0]}")}
here=$(cd -- "$here" && pwd)
p=/home/battlefront/ai/deepseek-1214-calib/private/c3-tests-20261219-173141
scorer=$worktree/out/tmp-vw/engine_score.py
worker=$assets/out/tmp-vw/score-build/ninfer-score-probes
engram=/home/battlefront/ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin
packs=/mnt/mediapool/jared_things/local_llm/deepseek-1214-packs
c2=$assets/out/tmp-vw/runs/max-max-1214-protected-02/step2
w0=$packs/max-1214-protected-03/step2
queue=/tmp/ninfer-gpu-queue.lock
gpu_lock=/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock
manifest=$p/panel/manifest.json
reference=$p/res-b.json
export LD_LIBRARY_PATH=/opt/rocm/lib:/usr/local/cuda/lib64
export PYTHONDONTWRITEBYTECODE=1
cd "$worktree"

fail() { printf '%s\n' "$*" >&2; exit 1; }

if [[ ${1-} == --cpu-check ]]; then
    [[ $# == 1 ]] || fail 'usage: cand.sh [03ab] | --cpu-check'
    export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
    scratch=$(mktemp -d "$p/.engine-cand-dry.XXXXXX")
    trap 'rm -rf -- "$scratch"' EXIT
    chrt --idle 0 python3.11 "$scorer" dry-run --engine "$worker" --manifest "$manifest" \
        --reference "$reference" --allow-missing-reference --out "$scratch/dry.json"
    chrt --idle 0 python3.11 - "$scratch/dry.json" <<'PY'
import json
import sys
from pathlib import Path

counts = json.loads(Path(sys.argv[1]).read_bytes())
assert counts['dry'] == 1
print('CPU dry run: {probes} probes, {matched_reference_probes} paired, '
      '{pending_reference_probes} pending'.format(**counts))
PY
    exit 0
fi

candidates=(03u4m)  # B with 8 MB primary margin; B (03u4) has only 72 KB
if (( $# != 0 )); then
    [[ $# == 1 && $1 == 03ab ]] || fail 'usage: cand.sh [03ab] | --cpu-check'
    candidates+=(03ab)
fi
if ! IFS= read -r marker <"$here/done" || [[ $marker != ok && $marker != ok:* ]]; then
    fail 'calibration has not published an ok marker; candidate visits withheld'
fi
for path in "$p"/engine-{c2-a,c2-b,w0,report-cal}.json; do
    [[ -s $path ]] || fail "calibration output missing: $path"
done
[[ -f $queue && -f $gpu_lock ]] || fail 'GPU coordination locks missing'

# Match the reviewed calibration placement. The scorer sets the NVIDIA UUID for its child.
export ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523 HIP_VISIBLE_DEVICES=0,1
for id in "${candidates[@]}"; do
    pack=$packs/max-1214-protected-$id/step2
    out=$p/engine-$id.json
    report=$p/engine-report-$id.json
    for path in "$out" "$report"; do
        [[ ! -e $path && ! -L $path ]] || fail "output exists: $path"
    done
    [[ -s $pack/verdict && -s $pack/superset.ninfer ]] || fail "$id: published pack missing"
    flock "$queue" flock --exclusive "$gpu_lock" chrt --idle 0 \
        python3.11 "$scorer" score --execute-reviewed --engine "$worker" \
        --manifest "$manifest" --engram "$engram" --artifact "$pack/superset.ninfer" \
        --pack-seal "$pack/verdict" --out "$out"
    chrt --idle 0 python3.11 "$scorer" report --manifest "$manifest" --reference "$reference" \
        --allow-missing-reference --c2-seal "$c2/verdict" --w0-seal "$w0/verdict" \
        --candidate-seal "$pack/verdict" --c2-first "$p/engine-c2-a.json" \
        --c2-repeat "$p/engine-c2-b.json" --w0 "$p/engine-w0.json" \
        --candidate "$out" --out "$report"
    printf '%s: visit and report published\n' "$id"
done
