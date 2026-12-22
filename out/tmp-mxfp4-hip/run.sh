#!/usr/bin/env bash
# R9700-only qualification of the MXFP4 expert kernels: correctness, then speed against IQ2_XS.
# Takes the R9700 lock alone, so RTX 5090 work can run beside it. At most 15 minutes after the
# lock is granted. See RUN.md.
set -euo pipefail

repo=/ssdpool2nvme/local_llm/ninfer-dylan
lock=/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock
container=ninfer-builder-dual-gpu
build=${BUILD:-/build/deepseek-1214-mxfp4-hip}
card=${CARD:-GPU-61cf1f37e8b26ed6}
results=${RESULTS:-$repo/out/worktrees/deepseek-1214-mxfp4-hip/out/tmp-mxfp4-hip/results}

if [[ ${1:-} != --locked ]]; then
  for program in tests/ninfer_iq_clamped_experts_helper_test bench/ninfer_iq_clamped_experts_helper_bench; do
    docker exec "$container" test -x "$build/$program" || { echo "missing $build/$program" >&2; exit 1; }
  done
  exec flock --exclusive "$lock" "$0" --locked
fi

deadline=$((SECONDS + 900))

# The lock serializes; a server started outside it still shows as used VRAM on either card.
for pci in 0000:03:00.0 0000:16:00.0; do
  used=$(<"/sys/bus/pci/devices/$pci/mem_info_vram_used")
  if (( used > 2 * 1024 ** 3 )); then
    echo "R9700 $pci holds $((used >> 20)) MiB: a server or another job is using it" >&2
    exit 1
  fi
done
available=$(awk '/MemAvailable/ {print int($2 / 1048576)}' /proc/meminfo)
(( available >= 30 )) || { echo "MemAvailable is ${available} GB, need 30" >&2; exit 1; }

mkdir -p "$results"

# step LIMIT LOG PROGRAM ARGS...: `timeout` runs inside the container, so it ends the program itself.
step() {
  local limit=$1 log=$2
  shift 2
  local left=$((deadline - SECONDS))
  (( left > 10 )) || { echo "out of time before $log" >&2; exit 1; }
  (( limit < left )) || limit=$left
  docker exec -e CUDA_VISIBLE_DEVICES= -e "ROCR_VISIBLE_DEVICES=$card" -e HIP_VISIBLE_DEVICES=0 \
    "$container" timeout -k 10 "$limit" "$@" 2>&1 | tee "$results/$log"
}

step 480 correctness.log "$build/tests/ninfer_iq_clamped_experts_helper_test" --mxfp4

bench=$build/bench/ninfer_iq_clamped_experts_helper_bench
forward=iq2_xs/iq2_xs,mxfp4/mxfp4,mxfp4/iq2_xs,iq2_xs/mxfp4
backward=iq2_xs/mxfp4,mxfp4/iq2_xs,mxfp4/mxfp4,iq2_xs/iq2_xs
uniform=(--tokens 1 --tokens 2 --tokens 3 --tokens 4 --tokens 6 --tokens 8)
routed=(--mode routed --owned 40 --tokens 1 --tokens 4 --tokens 8 --tokens 12 --tokens 48 --tokens 128)
step 100 uniform-a.log "$bench" --pairs "$forward" "${uniform[@]}"
step 100 routed-a.log "$bench" --pairs "$forward" "${routed[@]}"
step 100 routed-b.log "$bench" --pairs "$backward" "${routed[@]}"
step 100 uniform-b.log "$bench" --pairs "$backward" "${uniform[@]}"

python3 -I "$(dirname "$0")/summarize.py" "$results" | tee "$results/summary.txt"
