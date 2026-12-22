#!/usr/bin/env bash
# The overlap probe on the RTX 5090 and both R9700s, one card at a time. See RUN.md.
# Takes both GPU locks, 5090 first. About 11 minutes, at most 17 once the locks are granted.
set -euo pipefail

repo=/ssdpool2nvme/local_llm/ninfer-dylan
container=ninfer-builder-dual-gpu
build=/build/deepseek-1214-overlap-probe
work=out/worktrees/deepseek-1214-overlap-probe/out/tmp-overlap-probe
results=$repo/$work/results
inside=/src/$work
script=$repo/$work/run.sh

if [[ ${1:-} != --locked ]]; then
  (cd "$repo/$work" && sha256sum --check --quiet workload.sha256)
  docker exec "$container" sh -c "cd $build && sha256sum --check --quiet $inside/programs.sha256"
  [[ ! -e $results ]] || { echo "$results exists: move it away first" >&2; exit 1; }
  exec flock --exclusive /tmp/ninfer-gpu-queue.lock \
    flock --exclusive /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock "$script" --locked
fi

deadline=$((SECONDS + 960))
# Other agents start no build and no heavy CPU or disk work while this file exists.
mark=$repo/out/tmp-prod/TIMED-RUN
marked=0

uuid=$(nvidia-smi --query-gpu=uuid,name --format=csv,noheader | awk -F', ' '/5090/ {print $1}')
[[ $uuid == GPU-* && $uuid != *$'\n'* ]] || { echo "no single RTX 5090: $uuid" >&2; exit 1; }

# The lock serializes; the previous holder's processes may still be ending.
blocked() {
  local pci used available
  if [[ -e $mark ]]; then
    echo "$mark exists: another timed run"
    return 0
  fi
  if [[ -n $(nvidia-smi --id="$uuid" --query-compute-apps=pid --format=csv,noheader) ]]; then
    echo "a program uses the RTX 5090"
    return 0
  fi
  for pci in 0000:03:00.0 0000:16:00.0; do
    used=$(<"/sys/bus/pci/devices/$pci/mem_info_vram_used")
    if ((used > 2 * 1024 ** 3)); then
      echo "R9700 $pci holds $((used >> 20)) MiB"
      return 0
    fi
  done
  available=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
  if ((available < 30)); then
    echo "MemAvailable is $available GB, need 30"
    return 0
  fi
  return 1
}

idle=0
give_up=$((SECONDS + 60))
while ((idle < 5)); do
  if reason=$(blocked); then
    idle=0
    ((SECONDS < give_up)) || { echo "gave up after 60 s: $reason" >&2; exit 1; }
  else
    idle=$((idle + 1))
  fi
  sleep 1
done

mkdir "$results"

# When docker does not answer, a program may still be there. pgrep would hide that: it and docker
# both return 1.
# shellcheck disable=SC2329 # called by finish
running() {
  local list
  list=$(docker exec "$container" ps -eo args) || return 0
  grep -qF "$build/bench/overlap_" <<<"$list"
}

# Both locks stay held until no probe program is left, even one that SIGKILL cannot end.
# shellcheck disable=SC2329 # called by the exit trap
finish() {
  local status=$?
  trap - EXIT
  trap '' INT TERM HUP
  if running; then
    docker exec "$container" pkill -TERM -f "$build/bench/overlap_" || true
    sleep 5
    docker exec "$container" pkill -KILL -f "$build/bench/overlap_" || true
    sleep 2
    while running; do
      echo "a probe program does not end, or docker does not answer; still holding the GPU locks" >&2
      sleep 30
    done
  fi
  if ((marked)); then mv "$mark" "$mark.done-overlap"; fi
  exit "$status"
}
trap finish EXIT
trap 'exit 130' INT TERM HUP

(set -o noclobber && echo "overlap probe, pid $$" >"$mark") || { echo "$mark exists" >&2; exit 1; }
marked=1

links() {
  nvidia-smi --id="$uuid" --query-gpu=pcie.link.gen.current,pcie.link.width.current,clocks.sm,temperature.gpu \
    --format=csv,noheader | sed 's/^/link 5090: /'
  local pci port
  for pci in 0000:03:00.0 0000:16:00.0; do
    # The card's own PCIe switch is two bridges above it; the outer bridge has the slot's link.
    port=$(readlink -f "/sys/bus/pci/devices/$pci/../..")
    echo "link $pci: $(<"$port/current_link_speed") x$(<"$port/current_link_width")"
  done
}

# step LIMIT LOG PROGRAM ARGS...: the program ends itself after LIMIT seconds; `timeout` in the
# container ends it 10 s later, and the one here gives up on docker 30 s later.
step() {
  local limit=$1 log=$2 program=$3 left client i status=0
  shift 3
  left=$((deadline - SECONDS))
  ((left > 20)) || { echo "out of time before $log" >&2; return 1; }
  ((limit < left)) || limit=$left
  echo "== $log (limit $limit s)"
  timeout -k 5 $((limit + 30)) docker exec \
    -e "CUDA_VISIBLE_DEVICES=$cuda" -e "HIP_VISIBLE_DEVICES=$hip" \
    -e ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523 \
    -e DEBUG_HIP_IGNORE_STREAM_PRIORITY=0 -e GPU_MAX_HW_QUEUES=4 -e CUDA_DEVICE_MAX_CONNECTIONS=32 \
    "$container" timeout -k 5 $((limit + 10)) taskset -c 0-7,16-23 nice -n -5 \
    "$build/bench/$program" --workload "$inside/workload.bin" --limit-s "$limit" "$@" \
    >"$results/$log" 2>&1 &
  client=$!
  for ((i = 0; i < 25; ++i)); do
    kill -0 "$client" 2>/dev/null || break
    sleep 1
  done
  if kill -0 "$client" 2>/dev/null; then links >>"$results/links.log"; fi
  wait "$client" || status=$?
  tail -n 4 "$results/$log"
  if ((status != 0)); then echo "FAILED: $log ended with $status" >&2; fi
  return "$status"
}

at=$inside/results
hip=0,1 cuda=
step 60 calibrate-hot.log overlap_r9700 --card hot --calibrate --save "$at/hot.txt"
step 60 calibrate-cold.log overlap_r9700 --card cold --calibrate --save "$at/cold.txt"
hip=-1 cuda=$uuid
step 90 calibrate-5090.log overlap_5090 --card 5090 --calibrate --save "$at/5090.txt"

# A card that fails does not cost the others' results; the report names what is missing.
failed=0
hip=0,1 cuda=
step 300 hot.log overlap_r9700 --card hot --load "$at/5090.txt" --load "$at/cold.txt" \
  --chunks 3 --repeats 2 || failed=1
step 300 cold.log overlap_r9700 --card cold --load "$at/5090.txt" --load "$at/hot.txt" \
  --chunks 3 --repeats 2 || failed=1
hip=-1 cuda=$uuid
step 300 5090.log overlap_5090 --card 5090 --load "$at/hot.txt" --load "$at/cold.txt" \
  --chunks 3 --repeats 2 || failed=1

python3 -I "$repo/$work/report.py" "$results" | tee "$results/report.txt"
exit "$failed"
