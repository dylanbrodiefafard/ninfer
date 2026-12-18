# DeepSeek 1214 variable width — stage 1 handoff

## Implemented

- `cal1` and `code` in one 1214 inventory. The binder checks the whole directory before materialization, including the canonical cal1 keep, all 40 audited code masks, unique physical IDs/slots, row references, paired codec planes, unchanged core router rows, and zero padding. Legacy artifacts still use their native keep. Superset startup defaults to `code`; `--expert-profile cal1` selects the control.
- The code router projects 224 contiguous rows and ranks only the 193–201 real rows, with source-ID ties and six unbiased scores normalized once. CUDA/HIP dispatch still moves at most six entries per column; DSpark remains separate. Only selected records stream, with compact layer offsets and explicit physical-to-active upload maps. Code requires a static helper pair without flex or host spill. Extras occupy Hot before its mirrors; Cold adds no durable records. The older S10 placement replay remains a 192-slot baseline tool; expanded aggregate snapshots carry the keep identity and are not fed to that solver. The cal1 prior is a startup heuristic for code's core, not a matched code/served prior. Confirm the same core owners for the isolation A/B; the planner is deterministic for given budgets, but free memory can differ between starts.
- Per-profile selected-tensor SSD identity and directory; profile-labelled ragged numeric route snapshots carry the ordered source IDs and, on a static pair without flex, a placement digest over durable owners and both mirror sets. Off-hours tests require both profiles to reopen readable SSD frontiers and turn checkpoints, prove code cannot read populated cal1 entries, check each profile's snapshots, and compare the next numerical transitions to resident forks under matching placement in full and replay. Identity hashes only selected payloads and enabled DSpark; the hash is a separate selected-content pass. RAM is process-local.
- Delta tooling packs only the 181 extras (1,499,996,160 encoded bytes) with the pinned cal1 CPU quantizer and codec map. A collection-authority launcher runs the exact worker under the measurement watchdog and signs its passing report, worker receipt and imatrix bytes with Ed25519. The packer accepts only the pinned authority key and verifies the private imatrix snapshot it will read. Both worker and packer revalidate the v4 calibration audit and its bindings, including checkpoint shard incarnations. The packer also checks metadata and six-route support; the base and validated staging mappings close before create-only publication. Cal1 importance, full-model routing counts and unsigned worker output are not substitutes.
- P5 stocked-copy replay uses compact active offsets and resolves each selected record to its original core or extra planes. Standalone and fused ranks place unordered biased scores below `-inf` and above padding, without ever retiring an absent winner. Numerical weights still require finite inputs.
- No S-fill, >256 path, code performance claim, GPU qualification or artifact publication. Production was not touched. Read the requested quant plan from its `study/plan-snapshots/2026-12-16-deepseek-1214-quant-1218-0034.md` snapshot because the named file is not in this checkout.

## CPU evidence

Built CUDA/HIP applications, focused operators, CPU tests and the real Engine profile test in `ninfer-builder-dylan`, with no GPU devices, `nice -n 19`, `-j 4`, one build at a time. Passed the five focused CTests: artifact reader, DeepSeek expert placement/inventory, serving options, IQ pair partition CPU, IQ pair mailbox CPU. CUDA-linked CPU binaries used the CUDA ABI stub (no driver calls). Python converter, profile and independent exact IQ layout tests: 22 passed, 2 integration fixtures skipped. The specified cal1+DSpark input passed the CPU inventory admission check (1,046 objects, 7,680 core IDs); no bulk expert payload was repacked. Separate FP64 routing, fused shortlist/packet, and packed-IQ numerical oracles are in the GPU test binaries; those were built, not run. `clang-tidy --changed` was blocked by the builder's AMD clang-tidy 23, not the required 22.1.8. No GPU runs, GPU locks, or transcript reads were performed.

Review fixes: built the changed CUDA/HIP, parity and Engine test targets in the same CPU-only builder. Six CPU CTests passed (the five above plus the shared route snapshot writer). Python converter/profile/exact layout suite: 35 passed, 2 real-artifact fixture skips. Synthetic audit tests exercised stale shards (same bytes, new incarnation), stale bound inputs, failed and non-calibration audits, and wrong recipe/keep/imatrix; small mapped artifacts exercised successfully closed publication and two failure paths. That pass preceded provisioning the pinned clang-tidy. No real audit data, pack, GPU run or lock was used for these checks.

Completion-seal follow-up: Python converter/profile/exact-layout suite passed (38 passed, 2 real-artifact skips), including a forged worker receipt over a genuine audit, a forged seal reusing a genuine signature, and altered matrix/watchdog outputs. A CPU launcher smoke with a simulated watchdog confirmed success signs and failure does not. The Engine and IQ partition test binaries built in `ninfer-builder-dylan` (`nice -n 19`, `-j 4`), and the CPU inventory/placement CTest passed. The Engine extra-row lookup assertion was built but not run. Installed the pinned clang-tidy 22.1.8 at `/opt/ninfer-lint/bin/clang-tidy` using the dev-setup venv/pip path inside that builder. After correcting host index widening findings, `./scripts/run-clang-tidy.py -p /build -j 4 --changed 5293391ca^` passed on the HIP-enabled compile database (43 C++/CUDA translation units, zero diagnostics or failed runs; the runner excludes `.hip`). No collection, real pack, GPU run, or GPU lock was used.

## Off-hours commands (not run)

Use exclusive off-hours only after stopping the service and confirming the 5090 and both R9700s are idle. Calibration's watchdog takes the queue lock then GPU lock and checks headroom itself. For the pair gates/A/B take both locks in that order, and check all three GPUs before starting. Keep artifacts and scratch off the serving I/O path. Paths below are explicit; set `BUILD` to the stage-one build directory as seen from the GPU-enabled shell (for example the `ninfer-dylan-varwidth-build` volume at `/build`). The CPU-only builder used above does not expose GPUs.

```bash
set -euo pipefail
umask 077
ROOT=/ssdpool2nvme/local_llm/ninfer-dylan
WT=$ROOT/out/worktrees/deepseek-1214-varwidth
MEASURE=$ROOT/out/worktrees/deepseek-1214-measure
V4=$HOME/ai/deepseek-1214-calib/private/corrected-calib-1214-v4
SRC=/ssdpool2nvme/local_llm/models/deepseek_v4.1_flash_1214
KEEP=$V4/v4-candidates/keeps/extra-1p5.json
AUDIT=$V4/audit/calibration.receipt.json
LLAMA=$ROOT/out/tmp-1214/llama.cpp
MPY=$MEASURE/out/tmp-measure/.venv/bin/python3.11
PPY=$ROOT/out/tmp-1214/pipeline/.venv/bin/python3.11
BASE=$ROOT/out/tmp-1214-cal1/deepseek-v4.1-flash-1214-cal1-dspark.ninfer
ENGRAM=$HOME/ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin
WORK=$ROOT/out/stage1-code-qualification
CAL=$HOME/ai/deepseek-1214-calib/private/stage1-code-calibration
SUPER=$WORK/deepseek-v4.1-flash-1214-cal1-code-dspark.ninfer
BUILD=/build
HOT=0000:03:00.0
COLD=0000:16:00.0
mkdir -p "$WORK"
```

### 1. Candidate-native extras importance (1.5–2.2 GPU hours)

The worker uses only the audited v4 calibration split under the code router; replay-only prefixes advance state but do not contribute statistics. It emits aggregate collector sums/counts and a source-ID-bound receipt, using unweighted down input as in cal1. The launcher seals the completed run only after watchdog success. Keep work/decomp evaluation manifests out of calibration. With a matching sealed run, skip collection and set `CAL` to that run.

One-time authority setup: the collection operator generates a private key (`openssl genpkey -algorithm ED25519 -out "$SIGNING_KEY"` under `umask 077`) and provisions its public key (`openssl pkey -in "$SIGNING_KEY" -pubout`) at `$HOME/ai/deepseek-1214-calib/private/extras-authority.pub.pem`. Do not replace an existing trust anchor for a pack. Only the operator has access to the signing key and write access to the anchor and in-progress run; the pack preparer uses the completed bundle.

```bash
: "${SIGNING_KEY:?set to the collection operator's Ed25519 private key}"
cd "$MEASURE"
PYTHONPATH="$MEASURE:$LLAMA/gguf-py" "$MPY" \
  "$WT/tools/reference/deepseek_v4_1_flash/collect_1214_code.py" \
  --source "$SRC" --keep "$KEEP" --manifest "$V4/calibration/manifest.json" \
  --audit-receipt "$AUDIT" --out "$CAL" --signing-key "$SIGNING_KEY"
```

### 2. Delta pack and byte checks (0.4–0.9 CPU hours; optional full re-read 10–25 min)

```bash
cd "$WT"
export PYTHONPATH="$WT:$LLAMA:$LLAMA/gguf-py"
CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= \
  nice -n 19 "$PPY" -m tools.convert.deepseek_v4_1_flash.pack_1214_delta \
  --base "$BASE" --source "$SRC" --keep "$KEEP" --manifest "$V4/calibration/manifest.json" \
  --collection "$CAL" \
  --audit-receipt "$AUDIT" --threads 8 --out "$SUPER"
# Exact comparison of every retained payload, including the DSpark companion.
nice -n 19 "$PPY" - "$BASE" "$SUPER" <<'PY'
import sys
from tools.artifact.container import Artifact
from tools.convert.deepseek_v4_1_flash.profiles import validate_profile_directory
with Artifact.open(sys.argv[1]) as base, Artifact.open(sys.argv[2]) as superset:
    validate_profile_directory(superset)
    for obj in base.objects:
        other = superset.find(obj.name)
        assert obj.bytes == other.bytes, obj.name
        for start in range(0, obj.bytes, 16 << 20):
            end = start + (16 << 20)
            assert base.payload(obj)[start:end] == superset.payload(other)[start:end], obj.name
    print(len(base.objects), len(superset.objects))
PY
```

### 3. CUDA/HIP/Engine numerics (0.75–1.5 GPU hours)

Run in a GPU-enabled shell. The CUDA Op tests include unordered biased ranks, the partial final bucket, live IDs above 191 and accumulation into ragged 193/201/198 count slices. The HIP oracle runs Split48 at packet widths 47 and 48 with compact 193- and 201-pointer tables. The profile Engine tests prove cal1 and code SSD restart (frontier and turn checkpoint), code's rejection of the readable cal1 entries, the exact ragged snapshot keep, aggregate lookup totals and at least one code-extra lookup, and resident versus restored DSpark acceptance and next-token log probabilities in full and replay. Require the static placement digest to match on restart; no numerical comparison across changed placement is valid. Preserve the Hot/Cold BF16 partial boundaries. Keep stdout numeric; do not save request or response text.

```bash
exec 8>/tmp/ninfer-gpu-queue.lock
flock 8
exec 9>/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock
flock 9
nvidia-smi --query-gpu=name,memory.used,memory.free --format=csv
rocm-smi --showmemuse --showpids
# Continue only after checking these show the agreed idle devices.
export NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS="$SUPER"
export NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM="$ENGRAM"
export NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI="$HOT"
export NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI="$COLD"
for test in sqrt_softplus_route bf16_projection iq_pair_round_partition iq_pair_mailbox iq_expert_partition iq_clamped_experts; do
  "$BUILD/tests/ninfer_${test}_test"
done
for tool in memcheck racecheck; do
  for test in sqrt_softplus_route iq_pair_round_partition iq_pair_mailbox iq_expert_partition iq_clamped_experts; do
    scope=()
    case $test in sqrt_softplus_route|iq_clamped_experts) scope=(--sanitizer);; esac
    compute-sanitizer --tool "$tool" --error-exitcode 1 "$BUILD/tests/ninfer_${test}_test" "${scope[@]}"
  done
done
# Test the actual HIP executors separately on each R9700 (select by device PCI).
for pci in "$HOT" "$COLD"; do
  ordinal=$(rocm-smi --showbus --csv | awk -F, -v pci="$pci" '{gsub(/[[:space:]]/, "", $2)} tolower($2)==tolower(pci) {sub(/^card/, "", $1); print $1}')
  test -n "$ordinal"
  ROCR_VISIBLE_DEVICES="$ordinal" "$BUILD/tests/ninfer_iq_clamped_experts_helper_test"
done
"$BUILD/tests/ninfer_deepseek_v4_1_flash_engine_real_test" --expert-profiles
"$BUILD/tests/ninfer_deepseek_v4_1_flash_engine_real_test" --expert-profiles --prefill-mode replay
"$BUILD/tests/ninfer_deepseek_v4_1_flash_engine_real_test" --dspark-logprobs
```

For incumbent isolation, use the parity programs from the incumbent and this branch on the same synthetic panel and the same two ordered PCI arguments. The parity programs use durable ranked-band ownership; require matching owner digests and helper bytes before comparing exact IDs, FP32 logits and replay state taps. If placement differs, resolve the budget difference before claiming numerical equality. The production ranked-mirror A/B below is separate.

```bash
: "${INCUMBENT_PARITY:?set to ninfer_deepseek_v4_1_flash_parity from the incumbent build}"
PARITY="$BUILD/src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_parity"
P5="$BUILD/src/targets/deepseek_v4_1_flash/ninfer_deepseek_v4_1_flash_p5"
mkdir -p "$WORK/numeric"
python3.11 - "$WORK/numeric" <<'PY'
from pathlib import Path
import json, random, sys
out = Path(sys.argv[1])
for lane in range(12):
    rng = random.Random(1214 + lane)
    (out / f"lane{lane}.json").write_text(json.dumps([0] + [rng.randrange(1000, 100000) for _ in range(4608)]))
PY
pair=(--expert-helper-pci "$HOT" --expert-helper-pci "$COLD")
for arm in incumbent cal1; do
  profile=(); bin=$INCUMBENT_PARITY; artifact=$BASE
  if [[ $arm == cal1 ]]; then profile=(--expert-profile cal1); bin=$PARITY; artifact=$SUPER; fi
  common=(--weights "$artifact" --engram-tier "$ENGRAM" "${pair[@]}" "${profile[@]}"
          --out "$WORK/numeric/$arm" "$WORK/numeric/lane0.json")
  "$bin" --route decode --routes --logit-stride 32 "${common[@]}"
  "$bin" --prefill-mode replay --state-taps --tail 9 "${common[@]}"
done
python3.11 - "$WORK/numeric" <<'PY'
import filecmp, json, sys
from pathlib import Path
root = Path(sys.argv[1])
for tag in ('decode', 'step-replay'):
    old, new = (root / arm for arm in ('incumbent', 'cal1'))
    a, b = (json.loads((d / f'summary.{tag}.json').read_text()) for d in (old, new))
    assert all(a[k] == b[k] for k in ('helper_pcis', 'owner_digest', 'hot_bytes', 'cold_bytes')), 'unmatched placement'
    files = sorted(p.name for p in old.glob(f'lane0.{tag}.*'))
    assert files and files == sorted(p.name for p in new.glob(f'lane0.{tag}.*'))
    assert all(filecmp.cmp(old / name, new / name, shallow=False) for name in files), tag
PY
panels=(); for lane in {0..11}; do panels+=("$WORK/numeric/lane$lane.json"); done
"$P5" --weights "$SUPER" --engram-tier "$ENGRAM" "${pair[@]}" --kv-capacity 2970048 \
  --pair-placement ranked-mirrors --check-stocked-copies --speed-rounds 0 \
  --out "$WORK/numeric/code-stocked-copies.json" "${panels[@]}"
```

Use verification with partial commits, graph capture and published logprobs; comparisons to cal1 are not a code numerical oracle. Candidate promotion additionally needs paired quantized work/decomp KL and served code/loops/tools smoke (1–3 GPU hours for the quality panel, beyond the operator/Engine gate); the audited native pruning comparison alone is not promotion evidence.

### 4. Paired cal1 / code speed A/B (0.75–1.5 GPU hours, plus incumbent isolation if needed)

Use one free port with the locks above still held. Set `INCUMBENT` to the actual incumbent binary built on `2502f9a8b` (or the deployed binary), not another configuration from the stage-one checkout. The client below generates synthetic prompts and prints only counts and timings. It measures published tokens/s and p95 of SSE emission gaps; those gaps are not per-token device latency under speculation, so preserve the distinction. Compare the separate stamped diagnostic for settled round timing and helper readiness, not as the uninstrumented speed series. Increase `REPEATS` if three paired samples do not resolve the band.

```bash
: "${INCUMBENT:?set to the absolute incumbent ninfer-serve path}"
port=18914
cat > "$WORK/ab_client.py" <<'PY'
import concurrent.futures as cf
import json, math, sys, threading, time, urllib.request
port, c, repetitions, long = map(int, sys.argv[1:])
base = f'http://127.0.0.1:{port}'
model = json.load(urllib.request.urlopen(base+'/v1/models'))['data'][0]['id']
for r in range(repetitions + 1):
    barrier = threading.Barrier(c)
    def request(lane):
        p = {'model': model, 'messages': [{'role':'user','content':
             f'Test {r}/{lane}. ' + 'def f(x): return x + 3\n'*(2700 if long else 9) +
             'Write a complete Python module of independent number theory implementations, with tests.'}],
             'stream': True, 'stream_options': {'include_usage': True}, 'max_tokens': 512,
             'cache_write': False, 'temperature': 0.7, 'seed': 5371 + lane + 31*r}
        req = urllib.request.Request(base+'/v1/chat/completions', json.dumps(p).encode(),
                                     {'Content-Type':'application/json'})
        barrier.wait(timeout=30)
        start, stamps, n = time.monotonic(), [], None
        with urllib.request.urlopen(req, timeout=2400) as src:
            for line in src:
                if not line.startswith(b'data: ') or line.rstrip() == b'data: [DONE]':
                    continue
                frame = json.loads(line[6:])
                if frame.get('usage'):
                    n = frame['usage']['completion_tokens']
                for choice in frame.get('choices', []):
                    delta = choice.get('delta', {})
                    if delta.get('content') or delta.get('reasoning_content'):
                        stamps.append(time.monotonic())
        assert n is not None and stamps, (r, lane)
        return n, start, stamps
    with cf.ThreadPoolExecutor(c) as pool:
        rows = list(pool.map(request, range(c)))
    gaps = sorted(b-a for _,_,s in rows for a,b in zip(s,s[1:]))
    wall = max(s[-1] for _,_,s in rows) - min(start for _,start,_ in rows)
    print(json.dumps({'repeat':r,'warmup':r==0,'published':sum(n for n,_,_ in rows),
                      'wave_tokens_per_sec':sum(n for n,_,_ in rows)/wall,
                      'p95_sse_gap_ms':1000*gaps[math.ceil(.95*len(gaps))-1] if gaps else None}))
PY
for c in 1 8 12 16; do
  case $c in 1) k=5;; 8) k=4;; *) k=2;; esac
  for policy in fixed adaptive; do
    for arm in incumbent cal1 code; do
      profile=(); draft=(--draft-tokens "$k")
      bin="$BUILD/apps/ninfer-serve"; artifact="$SUPER"
      if [[ $arm == incumbent ]]; then bin=$INCUMBENT; artifact=$BASE
      else profile=(--expert-profile "$arm"); fi
      if [[ $policy == adaptive ]]; then draft=(--draft-tokens 5 --adaptive-draft); fi
      log="$WORK/$arm-$policy-c$c"
      "$bin" "$artifact" --host 127.0.0.1 --port "$port" --max-concurrency "$c" \
        --max-context 1048576 --kv-capacity 2970048 --ngram-table "$ENGRAM" \
        --expert-helper-pci "$HOT" --expert-helper-pci "$COLD" --expert-helper-roles ordered \
        --expert-residency static --spec dspark --no-thinking --no-prefix-reuse \
        "${draft[@]}" "${profile[@]}" > "$log.server" 2>&1 &
      server=$!
      trap 'kill -TERM "$server" 2>/dev/null || true; wait "$server" || true' EXIT
      until curl --silent --fail "http://127.0.0.1:$port/health" >/dev/null; do
        kill -0 "$server"; sleep 1
      done
      python3.11 "$WORK/ab_client.py" "$port" "$c" "${REPEATS:-3}" 0 > "$log.jsonl"
      if [[ $c == 8 && $policy == adaptive ]]; then
        python3.11 "$WORK/ab_client.py" "$port" "$c" "${REPEATS:-3}" 1 > "$log-long.jsonl"
      fi
      kill -TERM "$server"; wait "$server"; trap - EXIT
    done
  done
done
```

For the separate stamp run, repeat the C1/C8/C12/C16 fixed commands with `NINFER_DEEPSEEK_ROUND_TIMING=20` exported for the server and `REPEATS=1`; use the server's timing report, not the wall result, for attribution. Also repeat the long C8 code and cal1 runs with `--prefill-mode replay` appended for prefill readiness. Keep the startup budget, prompt geometry and DSpark settings fixed. Only advance a candidate if paired uninstrumented tok/s is not down more than 3% or p95 up more than 3% beyond noise at any concurrency, and the quantized quality gain survives. No result in this handoff is an A/B measurement.
