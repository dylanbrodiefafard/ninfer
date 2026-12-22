#!/usr/bin/env bash
# R9700-only qualification of every expert codec's kernels: correctness, then speed against IQ2_XS.
# Takes the R9700 lock alone, so RTX 5090 work can run beside it. At most 15 minutes after the
# lock is granted. See RUN.md.
set -euo pipefail

repo=/ssdpool2nvme/local_llm/ninfer-dylan
lock=/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock
container=ninfer-builder-dual-gpu
# The VQ4 plans keep their own builds and results: deepseek_codec_gate.py reads the default ones.
branch=deepseek-1214-codec-r9700
default_results=$repo/out/worktrees/deepseek-1214-codec/out/tmp-mxfp4-hip/results-codec-branch
if [[ ${PLAN:-} == vq4b6 ]]; then
  branch=deepseek-1214-vq4-hip-g4
  default_results=$repo/out/worktrees/deepseek-1214-vq4-hip/out/tmp-mxfp4-hip/results-vq4b6-g4
elif [[ ${PLAN:-} == vq4b7 ]]; then
  branch=deepseek-1214-vq4b7-hip
  default_results=$repo/out/worktrees/deepseek-1214-vq4b7-hip/out/tmp-mxfp4-hip/results-vq4b7
elif [[ ${PLAN:-} == one-launch-repeat || ${PLAN:-} == one-launch-widths ]]; then
  branch=deepseek-1214-one-launch
  default_results=$repo/out/worktrees/deepseek-1214-one-launch/out/tmp-mxfp4-hip/results-$PLAN
elif [[ ${PLAN:-} == r9700-next ]]; then
  branch=deepseek-1214-r9700-next
  default_results=$repo/out/worktrees/deepseek-1214-r9700-next/out/tmp-mxfp4-hip/results-$PLAN
elif [[ -n ${PLAN:-} ]]; then
  echo "unknown PLAN=$PLAN" >&2
  exit 2
fi
build=${BUILD:-/build/$branch}
card=${CARD:-GPU-61cf1f37e8b26ed6}
results=${RESULTS:-$default_results}

if [[ ${1:-} != --locked ]]; then
  programs=(tests/ninfer_iq_clamped_experts_helper_test bench/ninfer_iq_clamped_experts_helper_bench)
  if [[ ${PLAN:-} == r9700-next ]]; then programs+=(bench/today); fi
  if [[ ${PLAN:-} == one-launch-* ]]; then programs=(bench/today bench/late_join bench/late_join_iq1 bench/separate_join); fi
  for program in "${programs[@]}"; do
    docker exec "$container" test -x "$build/$program" || { echo "missing $build/$program" >&2; exit 1; }
  done
  exec flock --exclusive "$lock" "$0" --locked
fi

deadline=$((SECONDS + 900))
if [[ ${PLAN:-} == one-launch-repeat ]]; then deadline=$((SECONDS + 420)); fi
if [[ ${PLAN:-} == one-launch-widths ]]; then deadline=$((SECONDS + 840)); fi

# The lock serializes, but the previous holder's processes may still be freeing memory, and a server
# started outside the lock shows only as used VRAM.
blocked() {
  local pci used available
  for pci in 0000:03:00.0 0000:16:00.0; do
    used=$(<"/sys/bus/pci/devices/$pci/mem_info_vram_used")
    if (( used > 2 * 1024 ** 3 )); then
      echo "R9700 $pci holds $((used >> 20)) MiB: a server or another job is using it"
      return 0
    fi
  done
  available=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if (( available < 30 )); then
    echo "MemAvailable is ${available} GB, need 30"
    return 0
  fi
  return 1
}

wait_until=$((SECONDS + 60))
while reason=$(blocked); do
  (( SECONDS < wait_until )) || { echo "gave up after 60 s: $reason" >&2; exit 1; }
  sleep 2
done

mkdir -p "$results"

# Only this shell keeps the lease pipe open for writing. When it exits, however it is stopped, the
# program's guard in the container reads end-of-file and ends the program. The docker client holds
# the inherited GPU lock until the program is gone, so the lock outlives the program.
lease=$(mktemp -u "$results/lease.XXXXXX")
mkfifo "$lease"
exec {hold}<>"$lease"

# shellcheck disable=SC2016 # expanded by the container's shell
guard='exec 3<&0
"$@" </dev/null 3<&- &
program=$!
( read -r _ <&3; kill "$program" ) >/dev/null 2>&1 &
watcher=$!
wait "$program"
status=$?
kill "$watcher" 2>/dev/null
exit "$status"'

# step LIMIT LOG PROGRAM ARGS...
step() {
  local limit=$1 log=$2
  shift 2
  local left=$((deadline - SECONDS))
  (( left > 10 )) || { echo "out of time before $log" >&2; return 1; }
  (( limit < left )) || limit=$left
  docker exec -i -e CUDA_VISIBLE_DEVICES= -e "ROCR_VISIBLE_DEVICES=$card" -e HIP_VISIBLE_DEVICES=0 \
    "$container" sh -c "$guard" guard timeout -k 5 "$limit" "$@" <"$lease" 2>&1 {hold}>&- |
    tee "$results/$log" {hold}>&-
}

# One launch per projection for all codecs of a call against one launch per codec (today), with the decode of
# 2c2f36006 in all: joins after a workgroup's projections (late_join, 174f3cd5a), the same without the touch of
# IQ1_M's next item (late_join_iq1), and that with today's separate join launches (separate_join, branch
# deepseek-1214-one-launch-separate-join). Outputs first: a single different bit ends the run. Then two rounds
# of times, the second in reverse order.
# PLAN=one-launch-repeat: 5 and 13 columns, the columns of one and of four requests, with the codec pairs of the
# spare list with IQ1_M and IQ2_XXS downs.
# PLAN=one-launch-widths: the other columns of one request, with VQ4B6 downs as well.
if [[ ${PLAN:-} == one-launch-* ]]; then
  small=vq4b6/vq4b6,mxb3/mxb3,iq2_xs/iq2_xs
  spare=vq4b6/iq1_m,mxb3/mxb3,vq4b6/iq2_xxs
  downs=vq4b6/iq1_m,mxfp4/mxfp4,iq2_xxs/iq2_xxs
  all=vq4b6/vq4b6,iq1_m/iq1_m,iq2_xxs/iq2_xxs,iq2_xs/iq2_xs,mxb3/mxb3
  builds=(today late_join late_join_iq1 separate_join)
  widths=(--tokens 3 --tokens 4 --tokens 5 --tokens 6 --tokens 7 --tokens 8 --tokens 13 --tokens 96)
  for kernels in "${builds[@]}"; do
    bench=$build/bench/$kernels
    step 60 "digest-small-$kernels.log" "$bench" --format-cost --digest --pairs "$small" "${widths[@]}"
    step 60 "digest-spare-$kernels.log" "$bench" --format-cost --digest --pairs "$spare" "${widths[@]}"
    step 60 "digest-downs-$kernels.log" "$bench" --format-cost --digest --pairs "$downs" "${widths[@]}"
    step 60 "digest-single-$kernels.log" "$bench" --mixed --digest --mode routed --owned 40 --pairs "$all" \
      --tokens 1 --tokens 2 --tokens 5 --tokens 48
    for calls in small spare downs single; do
      cmp "$results/digest-$calls-today.log" "$results/digest-$calls-$kernels.log" ||
        { echo "FAILED: the outputs of $calls differ in $kernels" >&2; exit 1; }
    done
  done
  echo "outputs are bit-identical"
  round() {
    local leg=$1 kernels=$2
    local bench=$build/bench/$kernels
    if [[ $PLAN == one-launch-repeat ]]; then
      step 60 "time-$leg-single-$kernels.log" "$bench" --mixed --mode routed --owned 40 --pairs "$all" \
        --tokens 1 --tokens 5 --tokens 13
      step 60 "time-$leg-spare-$kernels.log" "$bench" --format-cost-uneven --tokens 5 --tokens 13 --pairs "$spare"
      return
    fi
    step 60 "time-$leg-single-$kernels.log" "$bench" --mixed --mode routed --owned 40 --pairs "$all" \
      --tokens 1 --tokens 2 --tokens 3 --tokens 4 --tokens 6 --tokens 8
    step 60 "time-$leg-spare-$kernels.log" "$bench" --format-cost-uneven --pairs "$spare" \
      --tokens 3 --tokens 8
    step 60 "time-$leg-small-$kernels.log" "$bench" --format-cost-uneven --tokens 3 --tokens 5 --tokens 8 --tokens 13 \
      --pairs "$small"
  }
  for kernels in "${builds[@]}"; do round a "$kernels"; done
  for ((i = ${#builds[@]} - 1; i >= 0; --i)); do round b "${builds[i]}"; done
  echo "PASSED: bit-identical outputs; times in $results"
  exit 0
fi
# PLAN=r9700-next: every correctness mode of the test, with damaged records first, and outputs that are
# bit-identical to those of today's kernels.
if [[ ${PLAN:-} == r9700-next ]]; then
  test=$build/tests/ninfer_iq_clamped_experts_helper_test
  sum=$(docker exec "$container" sha256sum "$test" | cut -d' ' -f1)
  failed=()
  for mode in damaged mixed vq4b6-downs iq mxfp4 mxb3 vq4b6 vq4b7 narrow; do
    if [[ -f $results/$mode-rerun.sha256 && $(<"$results/$mode-rerun.sha256") == "$sum" ]]; then
      echo "$mode passed before with this binary"
      continue
    fi
    arguments=("--$mode")
    if [[ $mode == iq ]]; then arguments=(); fi
    if step 240 "$mode-rerun.log" "$test" "${arguments[@]}"; then
      echo "$sum" >"$results/$mode-rerun.sha256"
    else
      failed+=("$mode")
    fi
  done
  all=vq4b6/vq4b6,iq1_m/iq1_m,iq2_xxs/iq2_xxs,iq2_xs/iq2_xs,mxb3/mxb3,mxfp4/mxfp4,vq4b7/vq4b7
  for kernels in today ninfer_iq_clamped_experts_helper_bench; do
    bench=$build/bench/$kernels
    step 60 "digest-spare-$kernels.log" "$bench" --format-cost --digest --tokens 3 --tokens 5 --tokens 8 \
      --tokens 13 --tokens 96 --pairs vq4b6/iq1_m,mxb3/mxb3,vq4b6/iq2_xxs
    step 60 "digest-single-$kernels.log" "$bench" --mixed --digest --mode routed --owned 40 --pairs "$all" \
      --tokens 1 --tokens 5 --tokens 48
    step 60 "digest-homogeneous-$kernels.log" "$bench" --digest --mode routed --owned 40 --pairs "$all" \
      --tokens 1 --tokens 5 --tokens 48
  done
  for calls in spare single homogeneous; do
    cmp "$results/digest-$calls-today.log" \
      "$results/digest-$calls-ninfer_iq_clamped_experts_helper_bench.log" || failed+=("digest-$calls")
  done
  (( ${#failed[@]} == 0 )) || { echo "FAILED: ${failed[*]}" >&2; exit 1; }
  echo "PASSED: every correctness mode; outputs are bit-identical to today's"
  exit 0
fi
# A failed correctness step does not cost the other codecs their results; the script fails at the end.
failed=()
test=$build/tests/ninfer_iq_clamped_experts_helper_test
# ONLY=mxfp4 or ONLY=mxb3 repeats that codec's correctness alone and keeps every other result.
if [[ -n ${ONLY:-} ]]; then
  sum=$(docker exec "$container" sha256sum "$test" | cut -d' ' -f1)
  step 540 "$ONLY-rerun.log" "$test" "--$ONLY"
  # Written only after a pass: deepseek_codec_gate.py accepts the log for this binary alone.
  echo "$sum" >"$results/$ONLY-rerun.sha256"
  echo "PASSED: $ONLY correctness; log in $results/$ONLY-rerun.log"
  exit 0
fi
# PLAN=vq4b6: that codec's correctness, mixed packets of all six, and the speed of every codec without
# an R9700 timing (VQ4B6, IQ1_M, IQ2_XXS) against IQ2_XS and MXB3, in an estimated six minutes.
# PLAN=vq4b7: VQ4B7's correctness, that of VQ4B6 and MXFP4 again, since their mixed schedule changed,
# and the speed of VQ4B7 against IQ2_XXS, which it replaces, in an estimated eight minutes.
# A correctness step that passed with this binary is not repeated.
if [[ -n ${PLAN:-} ]]; then
  codec=$PLAN
  sum=$(docker exec "$container" sha256sum "$test" | cut -d' ' -f1)
  check() {
    local limit=$1 name=$2
    shift 2
    if [[ -f $results/$name.sha256 && $(<"$results/$name.sha256") == "$sum" ]]; then
      echo "$name passed before with this binary"
      return
    fi
    if step "$limit" "$name.log" "$test" "$@"; then
      echo "$sum" >"$results/$name.sha256"
    else
      failed+=("$name")
    fi
  }
  check 60 "$codec-lanes" "--$codec" lanes
  # A wrong decode makes everything after it meaningless.
  (( ${#failed[@]} == 0 )) || { echo "FAILED: ${failed[*]}" >&2; exit 1; }
  # The names that ONLY=<codec> writes and the codec gate reads.
  check 300 "$codec-rerun" "--$codec"
  if [[ $codec == vq4b7 ]]; then
    check 240 vq4b6-rerun --vq4b6
    check 240 mxfp4-rerun --mxfp4
  fi
  check 120 mixed --mixed
  bench=$build/bench/ninfer_iq_clamped_experts_helper_bench
  forward=iq2_xs/iq2_xs,iq1_m/iq1_m,vq4b6/vq4b6,iq2_xxs/iq2_xxs,mxb3/mxb3
  backward=mxb3/mxb3,iq2_xxs/iq2_xxs,vq4b6/vq4b6,iq1_m/iq1_m,iq2_xs/iq2_xs
  rival=iq1_m/iq1_m
  if [[ $codec == vq4b7 ]]; then
    forward=iq2_xs/iq2_xs,iq2_xxs/iq2_xxs,vq4b7/vq4b7,vq4b6/vq4b6
    backward=vq4b6/vq4b6,vq4b7/vq4b7,iq2_xxs/iq2_xxs,iq2_xs/iq2_xs
    rival=iq2_xxs/iq2_xxs
  fi
  uniform=(--tokens 1 --tokens 2 --tokens 4 --tokens 8)
  routed=(--mode routed --owned 40 --tokens 1 --tokens 4 --tokens 12 --tokens 48)
  step 60 uniform-a.log "$bench" --pairs "$forward" "${uniform[@]}"
  step 60 routed-a.log "$bench" --pairs "$forward" "${routed[@]}"
  step 60 routed-b.log "$bench" --pairs "$backward" "${routed[@]}"
  step 60 uniform-b.log "$bench" --pairs "$backward" "${uniform[@]}"
  python3 -I "$(dirname "$0")/summarize.py" "$results" --homogeneous | tee "$results/summary.txt"
  step 110 prefill.log "$bench" --mode routed --owned 40 --tokens 4096 \
    --pairs "iq2_xs/iq2_xs,$rival,$codec/$codec,$rival,iq2_xs/iq2_xs" ||
    echo "prefill.log is incomplete" >&2
  (( ${#failed[@]} == 0 )) || { echo "FAILED: ${failed[*]}" >&2; exit 1; }
  echo "PASSED: $codec and mixed correctness; timings in $results"
  exit 0
fi
step 180 mxb3.log "$test" --mxb3 || failed+=(mxb3)
step 180 mxfp4.log "$test" --mxfp4 || failed+=(mxfp4)
step 150 iq.log "$test" || failed+=(iq)

bench=$build/bench/ninfer_iq_clamped_experts_helper_bench
forward=iq2_xs/iq2_xs,mxb3/mxb3,mxfp4/mxfp4,mxfp4/iq2_xs,iq2_xs/mxfp4
backward=iq2_xs/mxfp4,mxfp4/iq2_xs,mxfp4/mxfp4,mxb3/mxb3,iq2_xs/iq2_xs
uniform=(--tokens 1 --tokens 2 --tokens 4 --tokens 8)
routed=(--mode routed --owned 40 --tokens 1 --tokens 4 --tokens 12 --tokens 48)
step 80 uniform-a.log "$bench" --pairs "$forward" "${uniform[@]}"
step 80 routed-a.log "$bench" --pairs "$forward" "${routed[@]}"
step 80 routed-b.log "$bench" --pairs "$backward" "${routed[@]}"
step 80 uniform-b.log "$bench" --pairs "$backward" "${uniform[@]}"
python3 -I "$(dirname "$0")/summarize.py" "$results" | tee "$results/summary.txt"

# Extras, in order of value; the deadline cuts them first. The mixed packets of all five codecs route
# the IQ2_XXS down plane, which no packet above does.
step 90 mixed.log "$test" --mixed || failed+=(mixed)
step 60 launch-cost.log "$bench" --launch-cost --pairs iq2_xs/iq2_xs --tokens 1 --tokens 4 --tokens 8 ||
  echo "launch-cost.log is incomplete" >&2
step 110 prefill.log "$bench" --mode routed --owned 40 --tokens 4096 \
  --pairs iq2_xs/iq2_xs,mxb3/mxb3,mxfp4/mxfp4,mxb3/mxb3,iq2_xs/iq2_xs ||
  echo "prefill.log is incomplete" >&2

if (( ${#failed[@]} )); then
  echo "FAILED or cut off: ${failed[*]}" >&2
  exit 1
fi
echo "PASSED: mxb3, mxfp4, iq and mixed correctness; timings in $results"
