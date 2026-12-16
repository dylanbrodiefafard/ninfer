#!/usr/bin/env bash
# Entry point is gpu_run.py, which owns the host GPU locks and the container deadline.
set -euo pipefail
fail() { printf 'S33 gate failed: %s\n' "$*" >&2; exit 1; }
stage=${1:-}
case "$stage:$#:${2:-}" in
  --dry-run:1:|checks:1:|performance:1:|ladder:2:full|ladder:2:replay) ;;
  *) fail "unexpected arguments: $*" ;;
esac
if [[ $stage != --dry-run ]]; then
  : "${S33_GPU_SUPERVISED:?run through gpu_run.py under both host GPU locks}"
  : "${S33_STAGE_STOP_BY:?missing absolute stage deadline}"
fi
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
b=/build/deepseek-s33
base=/build/deepseek-next/apps/ninfer-serve
p=$b/src/targets/deepseek_v4_1_flash
scripts=$PWD/out/tmp-s33
w=$scripts/gpu
assets=/ai/deepseek-v4.1-flash-ninfer
export NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS=$assets/deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer
export NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM=$assets/deepseek-v4.1-engram-iq4nl.bin
qualified=("$w/panels/"{code2k,code4k,code8k,code32k,code100k,split4146}.json)
control=("$w/panels/"control{00..11}.json)
for input in "$NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS" "$NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM" \
             "${qualified[@]}" "${control[@]}"; do
  [[ -s $input ]] || fail "missing or empty input: $input"
done
for binary in "$base" "$b/apps/ninfer-serve" "$p/"ninfer_deepseek_v4_1_flash_{parity,p5} \
              "$b/tests/"ninfer_{iq_pair_mailbox,iq_pair_round_partition,iq_expert_partition,swa,expert_mailbox}_test \
              "$b/tests/"ninfer_deepseek_v4_1_flash_{helper,engine,prefill_replay}_real_test; do
  [[ -x $binary ]] || fail "missing executable: $binary"
done
r=$w/requal
if [[ $stage == checks || $stage == --dry-run ]]; then
  [[ ! -e $r ]] || fail "archive the previous requalification: $r"
fi

# Test names in passing CTest result lines must match the explicit set, not just the selector.
expected=(ninfer_iq_pair_mailbox_test ninfer_iq_pair_round_partition_test
          ninfer_iq_expert_partition_test ninfer_swa_test
          ninfer_expert_mailbox_prefill_sparse_test ninfer_expert_mailbox_prefill_blocked_acquire_test
          ninfer_expert_mailbox_prefill_cancel_test ninfer_expert_mailbox_host_exception_reuse_test
          ninfer_deepseek_v4_1_flash_helper_pair_replay_fault_real_test
          ninfer_deepseek_v4_1_flash_prefill_replay_real_test)
regex=$(IFS='|'; printf '^(%s)$' "${expected[*]}")
if [[ $stage == --dry-run ]]; then
  /ai/venv/bin/python3 -I -c \
    'import os,sys; sys.path.insert(0,os.getcwd()); from tools.parity.deepseek_v4_1_flash import compare; from tools.artifact import numeric'
  /ai/venv/bin/python3 -I "$scripts/ladder_ab.py" plan
  command -v compute-sanitizer
  inventory=$(ctest --test-dir "$b" -N --no-tests=error -R "$regex")
  printf '%s\n' "$inventory"
  diff -u <(printf '%s\n' "${expected[@]}" | sort) \
    <(awk '/Test +#[0-9]+:/ { print $NF }' <<<"$inventory" | sort) || fail 'unexpected CTest inventory'
  printf 'S33 dry run: loopback port and input files ready; no GPU work launched\n'
  exit 0
fi

export CUDA_VISIBLE_DEVICES=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810
export ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523 HIP_VISIBLE_DEVICES=0,1
export NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI=0000:03:00.0
export NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI=0000:16:00.0
export NINFER_EXPERT_MAILBOX_HELPER_PCI=$NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI
unset NINFER_DEEPSEEK_V4_1_FLASH_ADAPTIVE NINFER_DEEPSEEK_ROUND_TIMING
pair=(--expert-helper-pci "$NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI"
      --expert-helper-pci "$NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI")
weights=(--weights "$NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS"
         --engram-tier "$NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM")
compare() {
  /ai/venv/bin/python3 -I -c \
    'import os,runpy,sys; sys.path.insert(0,os.getcwd()); runpy.run_module("tools.parity.deepseek_v4_1_flash.compare",run_name="__main__")' "$@"
}

if [[ $stage == checks ]]; then
  mkdir "$r"  # Do not overwrite or reuse any evidence from another run.
  printf '%s\n' "${expected[@]}" | sort >"$r/ctest-expected"
  ctest --test-dir "$b" --output-on-failure --no-tests=error -R "$regex" | tee "$r/ctest.log"
  if grep -Eiq 'Skipped|Not Run|skip:' "$r/ctest.log"; then fail 'CTest skipped a gate'; fi
  awk '/Test +#[0-9]+: .*\. +Passed / { sub(/^.*Test +#[0-9]+: +/, ""); print $1 }' \
    "$r/ctest.log" | sort >"$r/ctest-passed"
  if ! diff -u "$r/ctest-expected" "$r/ctest-passed"; then fail 'unexpected CTest result set'; fi
  for tool in memcheck racecheck; do
    compute-sanitizer --tool "$tool" --error-exitcode 1 "$b/tests/ninfer_expert_mailbox_test" prefill-sparse \
      2>&1 | tee "$r/prefill-sparse-$tool.log"
    if ! grep -Eq 'ERROR SUMMARY: 0 errors|RACECHECK SUMMARY: 0 hazards' "$r/prefill-sparse-$tool.log"; then
      fail "no successful $tool result for prefill-sparse"
    fi
  done
  for suite in prefill kv-tiers; do
    "$b/tests/ninfer_deepseek_v4_1_flash_engine_real_test" "--$suite" --prefill-mode replay \
      | tee "$r/engine-$suite.log"
    if grep -Eiq 'skip:|not run' "$r/engine-$suite.log" || ! grep -qx 'PASS' "$r/engine-$suite.log"; then
      fail "Engine replay suite $suite did not pass"
    fi
  done

  # The odd prefix has live half groups at the same frontier as the other encoder state.
  python3 -I - "$w/panels/split4146.json" "$r/split4145.json" <<'PY'
import json
import sys
from pathlib import Path

ids = json.loads(Path(sys.argv[1]).read_text())
if len(ids) != 4146:
    raise SystemExit("split4146 must hold exactly 4,146 input tokens")
Path(sys.argv[2]).write_text(json.dumps(ids[:-1]))
PY

  # Split-tail state: compare only matching geometry. The Program CTest above covers deeper
  # rings with the same truncation in every arm, and RAM/SSD readback of replay state.
  for mode in full replay; do
    continuation=()
    if [[ $mode == replay ]]; then continuation=(--continuation "$r/drift"); fi
    "$p/ninfer_deepseek_v4_1_flash_parity" "${weights[@]}" "${pair[@]}" \
      --out "$r/drift" --chunk 4096 --max-context 104000 --tail 32 --state-taps \
      --prefill-mode "$mode" "${continuation[@]}" "${qualified[@]}" "$r/split4145.json" \
      2>&1 | tee "$r/drift-$mode.log"
    if ! grep -q '^deepseek expert owner map=same_layer-be5b9edda07bdaee ' "$r/drift-$mode.log"; then
      fail "the $mode diagnostic did not run on the static owner map"
    fi
  done
  compare s33-drift --engine-dir "$r/drift" --panel-dir "$w/panels" code2k code4k code8k code32k code100k \
    | tee "$r/drift.json"
  {
    compare s33-state --engine-dir "$r/drift" --panel-dir "$w/panels" split4146 &&
      compare s33-state --engine-dir "$r/drift" --panel-dir "$r" split4145
  } 2>&1 | tee "$r/state.log"
  if ! compare s33-envelope --engine-dir "$r/drift" --ref-dir "$w/ref" split4146 \
      >"$r/envelope.log" 2>&1; then
    printf 'S33 independent envelope diagnostic unavailable; see %s\n' "$r/envelope.log" >&2
  fi
  exit 0
fi

run_served() {
  local dir=$1 binary=$2
  shift 2
  python3 -I "$scripts/gpu_run.py" --serve "$dir" "$binary" "$NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS" \
    --ngram-table "$NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM" --ngram-ram-capacity 4096 \
    "${pair[@]}" --expert-residency static --prefill-chunk 4096 \
    --max-concurrency 16 --max-context 262144 --kv-capacity 3000000 --kv-ram-capacity 6144 \
    --spec dspark --adaptive-draft --temperature 1.0 --default-thinking-token-budget 8192 \
    --default-max-tokens 32768 --pending-timeout-ms 900000 "$@"
}

if [[ $stage == ladder ]]; then
  mode=$2
  dir=$r/ladder-$mode
  run_served "$dir" "$b/apps/ninfer-serve" --prefill-mode "$mode" --kv-ram-system-prompts 16 \
    --expert-route-profile "$dir/expert-routes.json" --speculation-log "$dir/speculation.jsonl" \
    -- /ai/venv/bin/python3 -I "$scripts/ladder_ab.py" arm "$dir" "$S33_STAGE_STOP_BY"
  exit 0
fi

# Uninstrumented full vs pre-S33, both using default full and measured cache-writing captures.
for arm in base s33; do
  binary=$b/apps/ninfer-serve
  if [[ $arm == base ]]; then binary=$base; fi
  dir=$r/$arm-checkpoint
  run_served "$dir" "$binary" -- python3 -I "$scripts/served.py" checkpoint-speed "$dir" \
    >"$r/$arm-checkpoint.json"
done
python3 -I "$scripts/served.py" compare-full "$r" | tee "$r/full-path-ratios.json"

for run in full1 replay1 replay2 full2; do
  mode=${run%[12]}
  dir=$r/$run
  order=()
  if [[ $run == *2 ]]; then order=(--reverse); fi
  run_served "$dir" "$b/apps/ninfer-serve" --prefill-mode "$mode" --kv-ram-system-prompts 16 \
    --request-log-jsonl "$dir/requests.jsonl" --speculation-log "$dir/speculation.jsonl" \
    -- python3 -I "$scripts/served.py" drive "$dir" "${order[@]}"
  python3 -I "$scripts/served.py" summary "$dir" --mode "$mode" >"$dir/summary.json"
done

if python3 -I "$scripts/served.py" compare-served "$r" | tee "$r/served-ratios.json"; then
  printf 'S33 gates 1–5 passed; ladder pending\n'
else
  status=${PIPESTATUS[0]}
  if (( status != 2 )); then fail 'served comparison failed'; fi
  for mode in full replay; do
    "$p/ninfer_deepseek_v4_1_flash_p5" "${weights[@]}" "${pair[@]}" \
      --prefill-mode "$mode" --prompt 2048 --steps 8 --speed-rounds 96 --teacher-forced-speed \
      --out "$r/control-$mode.json" "${control[@]}" 2>&1 | tee "$r/control-$mode.log"
    if ! grep -q '^deepseek expert owner map=same_layer-be5b9edda07bdaee ' "$r/control-$mode.log"; then
      fail "the $mode forced K0 arm did not run on the static owner map"
    fi
  done
  fail 'served decode comparison inconclusive; report the fixed-input K0 control separately'
fi
