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
elif [[ ${PLAN:-} == compare ]]; then
  branch=deepseek-1214-hip-books
  default_results=$repo/out/worktrees/$branch/out/tmp-mxfp4-hip/results-compare
elif [[ ${PLAN:-} == suite ]]; then
  branch=deepseek-1214-hip-decode
  default_results=$repo/out/worktrees/$branch/out/tmp-mxfp4-hip/results-suite
elif [[ -n ${PLAN:-} ]]; then
  echo "unknown PLAN=$PLAN" >&2
  exit 2
fi
build=${BUILD:-/build/$branch}
card=${CARD:-GPU-61cf1f37e8b26ed6}
results=${RESULTS:-$default_results}

# PLAN=compare and PLAN=suite: the benchmark programs NEW against OLD, paths in the container.
old=${OLD:-$build/compare/old}
read -ra new <<<"${NEW:-$build/bench/ninfer_iq_clamped_experts_helper_bench}"

if [[ ${1:-} != --locked ]]; then
  programs=("$build/tests/ninfer_iq_clamped_experts_helper_test"
    "$build/bench/ninfer_iq_clamped_experts_helper_bench")
  if [[ ${PLAN:-} == compare ]]; then programs=("$old" "${new[@]}"); fi
  if [[ ${PLAN:-} == suite ]]; then programs+=("$old" "${new[@]}"); fi
  for program in "${programs[@]}"; do
    docker exec "$container" test -x "$program" || { echo "missing $program" >&2; exit 1; }
  done
  exec flock --exclusive "$lock" "$0" --locked
fi

deadline=$((SECONDS + 900))
if [[ ${PLAN:-} == compare || ${PLAN:-} == suite ]]; then deadline=$((SECONDS + 720)); fi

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

# A failed correctness step does not cost the other codecs their results; the script fails at the end.
failed=()
pairs_of() {
  local codec pairs=
  for codec in "$@"; do pairs+=,$codec/$codec; done
  echo "${pairs#,}"
}
all=(vq4b6 iq1_m iq2_xxs iq2_xs mxb3 mxfp4 vq4b7)
programs=("$old" "${new[@]}")

# A digest of every output, for all formats, both schedules and every kernel width, which must equal
# the old build's.
compare_outputs() {
  local widths=() flags program schedule name t
  for t in 1 2 3 4 5 6 7 8 13 16 17 48 96 129; do widths+=(--tokens "$t"); done
  for schedule in homogeneous mixed; do
    flags=(--digest --mode routed --owned 50 --pairs "$(pairs_of "${all[@]}")" "${widths[@]}")
    if [[ $schedule == mixed ]]; then flags+=(--mixed); fi
    for program in "${programs[@]}"; do
      if [[ ${program##*/} == "${NO_DIGEST:-}" ]]; then continue; fi
      name=digest-$schedule-${program##*/}
      step 90 "$name.log" "$program" "${flags[@]}" >/dev/null &&
        cmp "$results/digest-$schedule-${old##*/}.log" "$results/$name.log" &&
        echo "$name equals ${old##*/}" || failed+=("$name")
    done
  done
}

# The times of each build in turns, forwards and backwards, for as many rounds as there are arguments,
# under the mixed schedule with 20% of the experts owned, about what a card of the server sees: 5
# tokens are a round of one request, 13 of four.
time_builds() {
  local timed_codecs order round i
  read -ra timed_codecs <<<"${CODECS:-${all[*]}}"
  order=("${!programs[@]}")
  for round in "$@"; do
    for i in "${order[@]}"; do
      step 90 "time-$round-${programs[i]##*/}.log" "${programs[i]}" \
        --pairs "$(pairs_of "${timed_codecs[@]}")" --mixed --mode routed --owned 20 \
        --tokens 1 --tokens 5 --tokens 13 --tokens 48
    done
    mapfile -t order < <(printf '%s\n' "${order[@]}" | tac)
  done
  python3 -I "$(dirname "$0")/compare.py" "$results" "${programs[@]##*/}" | tee "$results/summary.txt"
}

# NO_DIGEST names a measuring build whose outputs differ on purpose.
if [[ ${PLAN:-} == compare ]]; then
  time_builds a b c d
  compare_outputs
  (( ${#failed[@]} == 0 )) || { echo "FAILED: ${failed[*]}" >&2; exit 1; }
  echo "PASSED: outputs equal bit for bit; times in $results/summary.txt"
  exit 0
fi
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
# PLAN=suite: times and outputs of the build's benchmark (NEW) against OLD, then the correctness of
# every format from the build's test. About nine minutes.
if [[ ${PLAN:-} == suite ]]; then
  time_builds a b c d
  compare_outputs
  sum=$(docker exec "$container" sha256sum "$test" | cut -d' ' -f1)
  for part in iq mxb3 mixed vq4b6 vq4b7 mxfp4; do
    arguments=("--$part")
    if [[ $part == iq ]]; then arguments=(); fi
    # The receipt names the program that passed; deepseek_codec_gate.py reads both files.
    if step 240 "$part-rerun.log" "$test" "${arguments[@]}"; then
      echo "$sum" >"$results/$part-rerun.sha256"
    else
      failed+=("$part")
    fi
  done
  (( ${#failed[@]} == 0 )) || { echo "FAILED or cut off: ${failed[*]}" >&2; exit 1; }
  echo "PASSED: outputs equal bit for bit, every format correct; logs in $results"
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
