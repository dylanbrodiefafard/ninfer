#!/usr/bin/env bash
# Where the time of a routed-expert decode call goes on the RTX 5090, for every format at one and four
# tokens per expert. Holds the 5090 queue lock for at most 15 minutes. Run it again to resume: a finished
# step is skipped.
#
#   out/tmp-vw/expert_profile.sh BUILD_DIR RESULTS_DIR
#
# BUILD_DIR is inside the ninfer-dylan-varwidth-build volume (/build/...). Steps, most useful first:
#   timing    the calls without a profiler: mixed and uniform schedule, the draft model's calls and calls whose
#             six experts have two, three or six different formats
#   timeline  Nsight Systems: kernel times in the running graph and the gaps between kernels
#   draft     Nsight Systems: the draft model's kernels in the sanitizer cases of the Op test
#   counters  Nsight Compute, one format at a time: blocks per SM, uneven SMs, DRAM bytes, shared-memory bank
#             conflicts and the wait reasons before, inside and after the weight loop
# expert_profile_read.py prints the tables at the end; it also runs alone on RESULTS_DIR.
set -euo pipefail
(($# == 2)) || {
    echo "usage: $0 BUILD_DIR RESULTS_DIR" >&2
    exit 2
}
build=$1
mkdir -p -- "$2"
results=$(realpath -e -- "$2")
here=$(realpath -e -- "$(dirname -- "$0")")
main=/ssdpool2nvme/local_llm/ninfer-dylan
gpu=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810
image=local/ninfer-builder:dual-gpu
readonly BUDGET_SECONDS=$((15 * 60))

exec 9>/tmp/ninfer-gpu-queue.lock
flock 9
if [[ -e $main/out/tmp-prod/TIMED-RUN ]]; then
    echo "a timed GPU run is active" >&2
    exit 75
fi
if (($(awk '/MemAvailable/{print int($2 / 1048576)}' /proc/meminfo) < 30)); then
    echo "needs 30 GiB MemAvailable" >&2
    exit 75
fi
idle=0
for ((i = 0; i < 60 && idle < 5; ++i)); do
    if [[ -z $(nvidia-smi -i "$gpu" --query-compute-apps=pid --format=csv,noheader) ]]; then
        idle=$((idle + 1))
    else
        idle=0
    fi
    sleep 1
done
((idle == 5)) || {
    echo "the 5090 is not idle" >&2
    exit 75
}

start=$SECONDS
name=expert-profile-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT
failed=0

# container SECONDS COMMAND...: runs COMMAND with the GPU, the build and the results at /out.
container() {
    local limit=$1
    shift
    docker run --rm --name "$name" --runtime=runc --device "nvidia.com/gpu=$gpu" --user "$(id -u):$(id -g)" \
        --network none --cap-add SYS_NICE --cap-add SYS_ADMIN --ulimit nice=30 --env HOME=/tmp \
        --env LD_LIBRARY_PATH=/nsyslibs \
        --mount "type=bind,src=$main/out/nsyslibs,dst=/nsyslibs,readonly" \
        --mount type=volume,src=ninfer-dylan-varwidth-build,dst=/build,readonly \
        --mount "type=bind,src=$results,dst=/out" --mount "type=bind,src=$here,dst=/scripts,readonly" \
        --entrypoint nice "$image" -n -5 timeout "$limit" "$@"
}

# step NAME SECONDS COMMAND...: a failure is reported and the remaining steps still run.
step() {
    local step_name=$1 limit=$2
    shift 2
    [[ ! -e $results/$step_name.done ]] || return 0
    local began=$SECONDS left=$((BUDGET_SECONDS - (SECONDS - start)))
    if ((left < 20)); then
        echo "STOP before $step_name: 15 minutes used; run again to resume"
        exit 3
    fi
    ((limit <= left)) || limit=$left
    # ncu may report the program it stopped after the wanted kernels as failed; its report counts.
    if container "$limit" "$@" >"$results/$step_name.log" 2>&1 || [[ -s $results/$step_name.ncu-rep ]]; then
        : >"$results/$step_name.done"
        echo "done $step_name $((SECONDS - began)) s"
    else
        failed=1
        echo "FAILED $step_name $((SECONDS - began)) s: $results/$step_name.log"
        tail -n 5 "$results/$step_name.log"
    fi
}

bench=$build/bench/ninfer_iq_clamped_experts_bench
formats=(iq1_m iq2_xxs iq2_xs vq4b6 vq4b7 mxb3 mxfp4)
mixed_pairs=
for c in "${formats[@]}"; do mixed_pairs+=${mixed_pairs:+,}$c/$c; done
uniform_pairs=${mixed_pairs%,mxfp4/mxfp4}
trace=(nsys profile --trace=cuda --cuda-graph-trace=node --sample=none --cpuctxsw=none --force-overwrite=true
    --export=sqlite)
counters=gpu__time_duration.sum,dram__bytes_op_read.sum,gpc__cycles_elapsed.max
counters+=,sm__cycles_active.min,sm__cycles_active.avg,sm__cycles_active.max
counters+=,sm__ctas_launched.min,sm__ctas_launched.max,sm__ctas_launched.sum,smsp__inst_executed.sum
counters+=,sm__inst_executed_pipe_lsu_mem_shared_cmd_read.sum
counters+=,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum
counters+=,group:smsp__pcsamp_warp_stall_reasons,smsp__pcsamp_sample_count

step timing-mixed 90 "$bench" --mixed --pairs "$mixed_pairs" --per-expert 1,4
step timing-uniform 90 "$bench" --pairs "$uniform_pairs" --per-expert 1,4
step timing-draft 60 "$bench" --draft --per-expert 1,4,5,8
several=iq1_m/iq1_m+vq4b6/vq4b6,iq1_m/iq1_m+vq4b6/vq4b6+iq2_xs/iq2_xs
several+=,iq1_m/iq1_m+iq2_xxs/iq2_xxs+iq2_xs/iq2_xs+vq4b6/vq4b6+mxb3/mxb3+mxfp4/mxfp4
step timing-several 60 "$bench" --mixed --pairs "$several" --per-expert 1,4
for t in 1 4; do
    step "timeline-mixed-$t" 120 "${trace[@]}" -o "/out/timeline-mixed-$t" \
        "$bench" --mixed --pairs "$mixed_pairs" --per-expert "$t"
    step "timeline-uniform-$t" 120 "${trace[@]}" -o "/out/timeline-uniform-$t" \
        "$bench" --pairs "$uniform_pairs" --per-expert "$t"
done
step draft 120 "${trace[@]}" -o /out/draft "$build/tests/ninfer_iq_clamped_experts_test" --sanitizer
for c in "${formats[@]}"; do
    for t in 1 4; do
        # The first two calls: grouping, gate|up, down and merge each.
        step "counters-$c-$t" 90 ncu --clock-control none --warp-sampling-interval 0 --launch-count 8 --kill yes \
            --metrics "$counters" --force-overwrite --export "/out/counters-$c-$t" \
            "$bench" --mixed --chain 1 --pairs "$c/$c" --per-expert "$t"
    done
done
docker run --rm --network none --user "$(id -u):$(id -g)" --env HOME=/tmp \
    --env PYTHONPATH=/opt/nvidia/nsight-compute/2025.4.1/extras/python \
    --mount "type=bind,src=$results,dst=/out" --mount "type=bind,src=$here,dst=/scripts,readonly" \
    --entrypoint python3 "$image" /scripts/expert_profile_read.py /out | tee "$results/tables.txt"
echo "$((SECONDS - start)) s"
exit "$failed"
