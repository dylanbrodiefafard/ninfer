#!/usr/bin/env bash
# Entry point is gpu_run.py, which owns the host GPU locks and the container deadline.
set -euo pipefail
: "${S33_GPU_SUPERVISED:?run through gpu_run.py under both host GPU locks}"
export CUDA_VISIBLE_DEVICES=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810
export ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523 HIP_VISIBLE_DEVICES=0,1
export NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI=0000:03:00.0
export NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI=0000:16:00.0
export NINFER_EXPERT_MAILBOX_HELPER_PCI=$NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI
unset NINFER_DEEPSEEK_V4_1_FLASH_ADAPTIVE NINFER_DEEPSEEK_ROUND_TIMING
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
b=/build/deepseek-s33
base=/build/deepseek-next/apps/ninfer-serve
p=$b/src/targets/deepseek_v4_1_flash
scripts=$PWD/out/tmp-s33
w=$scripts/gpu
assets=/ai/deepseek-v4.1-flash-ninfer
export NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS=$assets/deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer
export NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM=$assets/deepseek-v4.1-engram-iq4nl.bin
pair=(--expert-helper-pci "$NINFER_DEEPSEEK_V4_1_FLASH_HELPER_PCI"
      --expert-helper-pci "$NINFER_DEEPSEEK_V4_1_FLASH_HELPER_COLD_PCI")
weights=(--weights "$NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS"
         --engram-tier "$NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM")
qualified=("$w/panels/"{code2k,code4k,code8k,code32k,code100k,split4146}.json)
control=("$w/panels/"control{00..11}.json)

fail() { printf 'S33 gate failed: %s\n' "$*" >&2; exit 1; }
for input in "$base" "$NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS" "$NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM" \
             "$w/ref/"split4146.{exact,ref_fp8}.npz "${qualified[@]}" "${control[@]}"; do
  if [[ ! -s $input ]]; then fail "missing or empty input: $input"; fi
done
mkdir "$w/run"  # Do not overwrite or reuse any evidence from another run.
r=$w/run

# Test names in passing CTest result lines must match the explicit set, not just the selector.
expected=(ninfer_iq_pair_mailbox_test ninfer_iq_pair_round_partition_test
          ninfer_iq_expert_partition_test ninfer_swa_test
          ninfer_expert_mailbox_prefill_sparse_test ninfer_expert_mailbox_prefill_blocked_acquire_test
          ninfer_expert_mailbox_prefill_cancel_test ninfer_expert_mailbox_host_exception_reuse_test
          ninfer_deepseek_v4_1_flash_helper_pair_replay_fault_real_test
          ninfer_deepseek_v4_1_flash_prefill_replay_real_test)
printf '%s\n' "${expected[@]}" | sort >"$r/ctest-expected"
regex=$(IFS='|'; printf '^(%s)$' "${expected[*]}")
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

# Compare both arms on the full arm's history and verify all independent state taps before serving.
for mode in full replay; do
  continuation=()
  if [[ $mode == replay ]]; then continuation=(--continuation "$r/quality"); fi
  "$p/ninfer_deepseek_v4_1_flash_parity" "${weights[@]}" "${pair[@]}" \
    --out "$r/quality" --chunk 4096 --max-context 104000 --tail 32 --state-taps \
    --prefill-mode "$mode" "${continuation[@]}" "${qualified[@]}" 2>&1 | tee "$r/quality-$mode.log"
  if ! grep -q '^deepseek expert owner map=same_layer-be5b9edda07bdaee ' "$r/quality-$mode.log"; then
    fail "the $mode quality arm did not run on the static owner map"
  fi
done
compare() {
  /ai/venv/bin/python3 -I -c \
    'import os,runpy,sys; sys.path.insert(0,os.getcwd()); runpy.run_module("tools.parity.deepseek_v4_1_flash.compare",run_name="__main__")' "$@"
}
compare s33-quality --engine-dir "$r/quality" --panel-dir "$w/panels" code2k code4k code8k code32k code100k \
  | tee "$r/quality.json"
compare s33-state --engine-dir "$r/quality" --ref-dir "$w/ref" split4146 | tee "$r/state.log"

start_server() {
  local binary=$1 dir=$2
  shift 2
  python3 -I "$scripts/gpu_run.py" --check-port
  mkdir "$dir"
  "$binary" "$NINFER_DEEPSEEK_V4_1_FLASH_WEIGHTS" \
    --ngram-table "$NINFER_DEEPSEEK_V4_1_FLASH_ENGRAM" --ngram-ram-capacity 4096 \
    "${pair[@]}" --expert-residency static --prefill-chunk 4096 \
    --max-concurrency 16 --max-context 262144 --kv-capacity 3000000 --kv-ram-capacity 6144 \
    --spec dspark --adaptive-draft --temperature 1.0 --default-thinking-token-budget 8192 \
    --default-max-tokens 32768 --pending-timeout-ms 900000 \
    --host 127.0.0.1 --port 18082 --model-id deepseek-v4.1-flash "$@" \
    >"$dir/server.log" 2>&1 &
  pid=$!
  local ready_by=$((SECONDS + 240))
  until curl -fsS --max-time 2 -o /dev/null http://127.0.0.1:18082/v1/models; do
    if ! kill -0 "$pid" 2>/dev/null; then fail "server exited; see $dir/server.log"; fi
    if (( SECONDS >= ready_by )); then fail "server readiness timed out: $dir"; fi
    sleep 2
  done
  if ! kill -0 "$pid" 2>/dev/null; then fail "launched server is no longer alive: $dir"; fi
}

stop_server() {
  kill -TERM "$pid"
  local stop_by=$((SECONDS + 15))
  while kill -0 "$pid" 2>/dev/null; do
    if (( SECONDS >= stop_by )); then
      kill -KILL "$pid"
      fail 'server exceeded its shutdown deadline'
    fi
    sleep 0.2
  done
  wait "$pid"
}

# Uninstrumented full vs pre-S33, both using default full and measured cache-writing captures.
for arm in base s33; do
  binary=$b/apps/ninfer-serve
  if [[ $arm == base ]]; then binary=$base; fi
  dir=$r/$arm-checkpoint
  start_server "$binary" "$dir"
  python3 -I "$scripts/served.py" checkpoint-speed "$dir" >"$dir/checkpoint.json"
  stop_server
done
python3 -I "$scripts/served.py" compare-full "$r" | tee "$r/full-path-ratios.json"

for run in full1 replay1 replay2 full2; do
  mode=${run%[12]}
  dir=$r/$run
  start_server "$b/apps/ninfer-serve" "$dir" --prefill-mode "$mode" --kv-ram-system-prompts 16 \
    --request-log-jsonl "$dir/requests.jsonl" --speculation-log "$dir/speculation.jsonl"
  order=()
  if [[ $run == *2 ]]; then order=(--reverse); fi
  python3 -I "$scripts/served.py" drive "$dir" "${order[@]}"
  stop_server
  python3 -I "$scripts/served.py" summary "$dir" --mode "$mode" >"$dir/summary.json"
done

if python3 -I "$scripts/served.py" compare-served "$r" | tee "$r/served-ratios.json"; then
  printf 'S33 GPU gates passed\n'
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
