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
elif [[ ${PLAN:-} == formats ]]; then
  branch=deepseek-1214-mixed-cost
  default_results=$repo/out/worktrees/deepseek-1214-mixed-cost/out/tmp-mxfp4-hip/results-formats
elif [[ ${PLAN:-} == formats-uneven ]]; then
  branch=deepseek-1214-mixed-cost-uneven
  default_results=$repo/out/worktrees/deepseek-1214-mixed-cost-uneven/out/tmp-mxfp4-hip/results-formats-uneven
elif [[ ${PLAN:-} == formats-pairs ]]; then
  branch=deepseek-1214-mixed-cost-uneven
  default_results=$repo/out/worktrees/deepseek-1214-mixed-cost-uneven/out/tmp-mxfp4-hip/results-formats-pairs
elif [[ -n ${PLAN:-} ]]; then
  echo "unknown PLAN=$PLAN" >&2
  exit 2
fi
build=${BUILD:-/build/$branch}
card=${CARD:-GPU-61cf1f37e8b26ed6}
results=${RESULTS:-$default_results}

if [[ ${1:-} != --locked ]]; then
  programs=(bench/ninfer_iq_clamped_experts_helper_bench)
  [[ ${PLAN:-} == formats* ]] || programs+=(tests/ninfer_iq_clamped_experts_helper_test)
  [[ ${PLAN:-} == formats-pairs ]] && programs=(bench/format_cost_c4v8 bench/format_cost_2c2f36006)
  for program in "${programs[@]}"; do
    docker exec "$container" test -x "$build/$program" || { echo "missing $build/$program" >&2; exit 1; }
  done
  exec flock --exclusive "$lock" "$0" --locked
fi

deadline=$((SECONDS + 900))
if [[ ${PLAN:-} == formats* ]]; then deadline=$((SECONDS + 300)); fi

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

# PLAN=formats: what further codecs in one call cost, for the codecs of pack B, in at most five minutes.
if [[ ${PLAN:-} == formats ]]; then
  bench=$build/bench/ninfer_iq_clamped_experts_helper_bench
  step 100 formats-a.log "$bench" --format-cost --pairs vq4b6/vq4b6,iq2_xs/iq2_xs,mxb3/mxb3
  step 100 formats-b.log "$bench" --format-cost --pairs mxb3/mxb3,iq2_xxs/iq2_xxs,vq4b6/vq4b6
  echo "PASSED: times in $results"
  exit 0
fi
# PLAN=formats-uneven: the same with one expert in each further codec, VQ4B6 having the rest.
if [[ ${PLAN:-} == formats-uneven ]]; then
  bench=$build/bench/ninfer_iq_clamped_experts_helper_bench
  step 100 uneven-a.log "$bench" --format-cost-uneven --pairs vq4b6/vq4b6,iq2_xs/iq2_xs,mxb3/mxb3
  step 100 uneven-b.log "$bench" --format-cost-uneven --pairs vq4b6/vq4b6,iq2_xxs/iq2_xxs,mxb3/mxb3
  echo "PASSED: times in $results"
  exit 0
fi
# PLAN=formats-pairs: the layers of 03u4n (own-*, each of one pair) and of the candidate packs, at the columns
# of one and of four requests with drafting, on the c4-v8 kernels and on those of 2c2f36006.
if [[ ${PLAN:-} == formats-pairs ]]; then
  pairs_step() {
    local name=$1 split=$2 pairs=$3 kernels
    for kernels in c4v8 2c2f36006; do
      step 60 "$name-$kernels.log" "$build/bench/format_cost_$kernels" "$split" --tokens 5 --tokens 13 --pairs "$pairs"
    done
  }
  pairs_step own-1 --format-cost iq1_m/iq1_m,iq2_xxs/iq1_m,iq2_xs/iq1_m
  pairs_step spare --format-cost-uneven vq4b6/iq1_m,mxb3/mxb3,vq4b6/iq2_xxs
  pairs_step b --format-cost-uneven vq4b6/vq4b6,mxb3/mxb3,iq2_xs/iq2_xs
  pairs_step own-2 --format-cost iq2_xxs/iq2_xxs,iq2_xxs/iq2_xs,iq1_m/iq2_xxs
  pairs_step a --format-cost-uneven iq1_m/iq1_m,mxb3/mxb3,iq2_xxs/iq2_xxs
  echo "PASSED: times in $results"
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
