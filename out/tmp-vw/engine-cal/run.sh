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
smoke_source=$worktree/out/tmp-vw/engine_head_smoke.py
engram=/home/battlefront/ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin
c2=$assets/out/tmp-vw/runs/max-max-1214-protected-02/step2
w0=/mnt/mediapool/jared_things/local_llm/deepseek-1214-packs/max-1214-protected-03/step2
queue=/tmp/ninfer-gpu-queue.lock
gpu_lock=/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock
manifest=$p/panel/manifest.json
reference=$p/res-b.json
a=$p/engine-c2-a.json
b=$p/engine-c2-b.json
w=$p/engine-w0.json
report=$p/engine-report-cal.json
export LD_LIBRARY_PATH=/opt/rocm/lib:/usr/local/cuda/lib64
export PYTHONDONTWRITEBYTECODE=1
cd "$worktree"

fail() { printf '%s\n' "$*" >&2; exit 1; }
mark() {
    local tmp
    tmp=$(mktemp "$here/.done.XXXXXX") || return
    printf '%s\n' "$*" >"$tmp" && mv -fT -- "$tmp" "$here/done"
}
fenced() {
    flock "$queue" flock --exclusive "$gpu_lock" chrt --idle 0 "$@"
}
check_host() {
    local deps
    [[ -x $worker && -s $engram ]] || fail 'worker or deployed Engram missing'
    deps=$(ldd "$worker") || fail 'ldd failed'
    if [[ $deps == *'not found'* ]]; then printf '%s\n' "$deps" >&2; fail 'missing worker libraries'; fi
    [[ $deps == *libamdhip64* && $deps == *libcudart.so.13* ]] || fail 'worker is not the HIP/CUDA 13 ELF'
    [[ -f $queue && -f $gpu_lock ]] || fail 'GPU coordination locks missing'
    [[ -s $manifest && -s $reference && -w $p ]] || fail 'panel inputs or output directory unavailable'
}
check_packs() {
    PYTHONPATH="$worktree/out/tmp-vw" chrt --idle 0 python3.11 - "$c2" "$w0" <<'PY'
from pathlib import Path
import sys
from engine_score import pack_identity
from max_inputs import pack_content

failed = False
identities = []
for name, directory in zip(('c2', 'W0'), map(Path, sys.argv[1:]), strict=True):
    try:
        artifact, (identity, _) = pack_identity(directory / 'verdict')
        if artifact != (directory / 'superset.ninfer').resolve(strict=True):
            raise ValueError('wrong artifact for pack seal')
    except (OSError, ValueError, RuntimeError, KeyError) as error:
        print(f'{name}: {error}', file=sys.stderr)
        failed = True
    else:
        print(f'{name}: {artifact} (content-bound pack evidence)')
        identities.append(pack_content(identity))
if len(identities) == 2 and identities[0] == identities[1]:
    sys.exit('c2 and W0 must be distinct sealed artifacts')
sys.exit(int(failed))
PY
}
check_repeat() {
    PYTHONPATH="$worktree/out/tmp-vw" chrt --idle 0 python3.11 - "$c2/verdict" "$a" "$b" <<'PY'
from pathlib import Path
import sys
from engine_score import pack_identity, read_json, require, validate_repeat_placement, visit_artifact_matches

try:
    _, (identity, seal) = pack_identity(Path(sys.argv[1]))
    a, b = (read_json(Path(path)) for path in sys.argv[2:])
    require(a['dry'] == b['dry'] == 0 and a['visit_ns'] != b['visit_ns'],
            'c2 repeat must be an independent live visit')
    for key in ('panel', 'index'):
        require(a[key] == b[key], 'c2 repeat changed its inputs')
    require(a['stamp'][1:] == b['stamp'][1:], 'c2 repeat changed worker or Engram')
    for visit in (a, b):
        require(visit['pack_seal'] == seal and visit_artifact_matches(visit['stamp'][0], identity),
                'c2 repeat changed its artifact')
    validate_repeat_placement(a, b)
except (OSError, ValueError, TypeError, KeyError, IndexError):
    sys.exit('c2 repeat provenance or per-mode placement did not match; W0 withheld')
PY
}
visit() {
    local name=$1 pack=$2 out=$3 start=$SECONDS status=0
    fenced python3.11 "$scorer" score --execute-reviewed --engine "$worker" \
        --manifest "$manifest" --engram "$engram" --artifact "$pack/superset.ninfer" \
        --pack-seal "$pack/verdict" --out "$out" || status=$?
    printf '%s wall_s=%d status=%d (includes queue and teardown)\n' "$name" "$((SECONDS-start))" "$status"
    (( status == 0 )) || return "$status"
    log_phases "$name" "$out"
}
log_phases() {
    PYTHONPATH="$worktree/out/tmp-vw" chrt --idle 0 python3.11 - "$1" "$2" <<'PY'
from pathlib import Path
import sys
from engine_score import finite_seconds, read_json

visit = read_json(Path(sys.argv[2]))
loads = {mode: finite_seconds(t) for mode, t in visit['startup_seconds'].items()}
combined = sum(map(finite_seconds, visit['group_seconds']))
print(f'{sys.argv[1]} load_s={sum(loads.values()):.3f} '
      f'(full={loads["full"]:.3f}, replay={loads["replay"]:.3f}) '
      f'prefill_and_scoring_s={combined:.3f} (worker does not time them separately)')
PY
}

case ${1-} in
    --cpu-check)
        [[ $# == 1 ]] || fail 'usage: run.sh --cpu-check'
        export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
        check_host
        tests=$(mktemp -d "$here/.cpu.XXXXXX")
        export TMPDIR=$tests
        trap 'rm -rf -- "$tests"' EXIT
        # Exercise lock nesting and idle scheduling without touching the production locks.
        saved_queue=$queue saved_gpu_lock=$gpu_lock
        queue=$tests/queue.lock gpu_lock=$tests/gpu.lock
        fenced python3.11 - "$queue" "$gpu_lock" <<'PY'
import os
import sys
from pathlib import Path

assert os.sched_getscheduler(0) == os.SCHED_IDLE
fds = {str(p.resolve()) for p in Path('/proc/self/fd').iterdir() if p.exists()}
assert set(sys.argv[1:]) <= fds
PY
        queue=$saved_queue gpu_lock=$saved_gpu_lock
        chrt --idle 0 python3.11 -m unittest discover -s out/tmp-vw -p test_engine_score.py
        chrt --idle 0 "$smoke_source" --cpu-check --engine "$worker"
        # Dry-run the compiled worker with a synthetic panel outside the private tree.
        PYTHONPATH="$worktree/out/tmp-vw" chrt --idle 0 python3.11 - "$worker" "$tests" <<'PY'
from argparse import Namespace
from pathlib import Path
import sys
import engine_score as s
from test_engine_score import ScoreTests

worker, scratch = map(Path, sys.argv[1:])
fixture = ScoreTests()
try:
    fixture.setUp()
    s.PRIVATE = fixture.root
    manifest = fixture.root / 'manifest.json'
    reference = fixture.root / 'reference.json'
    out = fixture.root / 'dry.json'
    s.publish(manifest, fixture.manifest)
    s.publish(reference, fixture.reference(fixture.panel()))
    s.execute(Namespace(command='dry-run', manifest=manifest, reference=[reference],
                        allow_missing_reference=True, out=out, engine=worker))
    assert s.read_json(out)['probes'] == 3
    from max_profile import PACK_VERDICT_RECORD
    from max_inputs import artifact_identity

    pack = scratch / 'pack'
    pack.mkdir()
    artifact = pack / 'superset.ninfer'
    artifact.write_bytes(b'synthetic artifact')
    record = pack / PACK_VERDICT_RECORD
    s.publish(record, dict(status='PASS', supervised=True, importance=dict(kind='sealed'),
                           artifact=artifact_identity(artifact)))
    verdict = pack / 'verdict'
    s.os.link(record, verdict)
    _, (identity, seal) = s.pack_identity(verdict)
    _, (first, repeat, _, _) = fixture.visits(fixture.panel())
    for visit in (first, repeat):
        visit['stamp'][0] = s.pack_content(identity)
        visit['pack_seal'] = seal
    s.publish(scratch / 'first.json', first)
    s.publish(scratch / 'repeat.json', repeat)
    repeat['placement']['replay'][3] += 1
    s.publish(scratch / 'mismatch.json', repeat)
finally:
    fixture.doCleanups()
PY
        a=$tests/first.json b=$tests/repeat.json
        c2=$tests/pack check_repeat
        log_phases 'CPU fixture' "$a"
        if c2=$tests/pack b=$tests/mismatch.json check_repeat 2>"$tests/expected-mismatch.log"; then
            fail 'repeat-placement gate accepted the synthetic mismatch'
        fi
        if ! pack_check=$(check_packs 2>&1); then
            printf '%s\n' "$pack_check" >&2
            mark "fail: calibration not run; pack seal preflight failed: ${pack_check%%$'\n'*}"
            exit 1
        fi
        printf '%s\n' "$pack_check" 'CPU checks passed; GPU calibration not run.'
        exit 0
        ;;
    --run)
        [[ $# == 2 ]] || fail 'usage: run.sh --run /absolute/path/to/reviewed-live-head-smoke'
        smoke=$2
        ;;
    *) fail 'usage: run.sh --cpu-check | --run /absolute/path/to/reviewed-live-head-smoke' ;;
esac

exec >>"$here/timing.log" 2>&1
# Both R9700 helpers, as max-profile stage1.py:327-329 selects them. Unset or empty HIP visibility
# hides the helpers (HIP falls back to the CUDA filter); engine_score.py sets the NVIDIA UUID.
export ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523 HIP_VISIBLE_DEVICES=0,1
reason='launcher interrupted during preflight'
record_failure() {
    if (( $1 != 0 )); then mark "fail: $reason (exit $1)"; fi
}
trap 'record_failure "$?"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
rm -f -- "$here/done"
reason='host or input preflight failed'
check_host
reason='pack seal preflight failed; see timing.log'
check_packs
reason='one or more calibration outputs already exist'
for out in "$a" "$b" "$w" "$report"; do
    [[ ! -e $out && ! -L $out ]] || fail "output exists: $out"
done
reason='reviewed live-head smoke executable missing or failed; c2 visits withheld'
[[ $smoke == "$smoke_source" && -x $smoke ]] || fail "supply the reviewed smoke: $smoke_source"
# The smoke must enforce idle/RAM admission using the inherited locks and exit zero only
# after the independent live BF16-head checks for full/replay and compact decode pass.
smoke_started=$SECONDS
fenced "$smoke" --engine "$worker" --engram "$engram" --artifact "$c2/superset.ninfer" \
    --pack-seal "$c2/verdict"
printf 'c2 live-head smoke wall_s=%d (includes queue and teardown)\n' "$((SECONDS-smoke_started))"
reason='c2-A score visit or timing failed; c2-B and W0 withheld'
visit c2-A "$c2" "$a"
reason='c2-B score visit or timing failed; W0 withheld'
visit c2-B "$c2" "$b"
reason='c2 repeat placement or provenance check failed; W0 withheld'
check_repeat
reason='W0 score visit or timing failed'
visit W0 "$w0" "$w"
reason='calibration report failed'
chrt --idle 0 python3.11 "$scorer" report --manifest "$manifest" --reference "$reference" \
    --allow-missing-reference --c2-seal "$c2/verdict" --w0-seal "$w0/verdict" \
    --c2-first "$a" --c2-repeat "$b" --w0 "$w" --out "$report"
reason='report published but completion marker failed'
mark 'ok: live-head smoke, all three visits, c2 placement repeat and calibration report passed'
