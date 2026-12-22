#!/usr/bin/env bash
# RTX 5090 qualification of the kernels of a book-coded expert format, `mxb3`, `vq4b6` or `vq4b7`:
# correctness, then speed against MXFP4 and formats near it in size. Takes only the 5090 queue lock and
# holds it for at most about 15 minutes. Run it again to resume: a step that passed with the same binary
# and records is skipped.
#
#   out/tmp-vw/book_5090_qual.sh CODEC BUILD_DIR RECORDS RESULTS_DIR
#
# BOOK_ALTERNATIVE=BUILD_DIR also tests a second build and times the format with it, in turns with the first.
#
# BOOK_SHARED=1 is for a change in code that every expert format shares: the tests, memcheck or racecheck, and
# the timings against BOOK_ALTERNATIVE then cover all formats, for at most 40 minutes.
#
# BOOK_RACECHECK=1 runs racecheck instead of the other steps, for at most 30 minutes. It is too slow to
# share their budget, and a step that is cut off restarts from zero.
#
# BUILD_DIR is the build directory inside the ninfer-dylan-varwidth-build volume (/build/...), RECORDS
# the output of tools/parity/deepseek_v4_1_flash/book_records.py --codec CODEC.
set -euo pipefail
(($# == 4)) || {
    echo "usage: $0 mxb3|vq4b6|vq4b7 BUILD_DIR RECORDS RESULTS_DIR" >&2
    exit 2
}
codec=$1
case $codec in
    mxb3) baselines=(iq2_xs) ;;
    vq4b6) baselines=(iq1_m iq2_xxs iq2_xs) ;;
    vq4b7) baselines=(iq2_xxs iq2_xs vq4b6) ;;
    *)
        echo "unknown codec: $codec" >&2
        exit 2
        ;;
esac
shared=${BOOK_SHARED:-0}
test_mode=("--$codec")
sanitizer_mode=--$codec-sanitizer
if ((shared)); then
    baselines=()
    for c in iq1_m iq2_xxs iq2_xs mxb3 vq4b6 vq4b7; do
        [[ $c == "$codec" ]] || baselines+=("$c")
    done
    test_mode=()
    sanitizer_mode=--sanitizer
fi
build=$2
records=$(realpath -e -- "$3")
mkdir -p -- "$4"
results=$(realpath -e -- "$4")
gpu=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810
timed=/ssdpool2nvme/local_llm/ninfer-dylan/out/tmp-prod/TIMED-RUN
image=local/ninfer-builder:dual-gpu
racecheck=${BOOK_RACECHECK:-0}
alternative=${BOOK_ALTERNATIVE:-}
readonly BUDGET_SECONDS=$(((shared ? 40 : racecheck ? 30 : 15) * 60))

available_gib() { awk '/MemAvailable/{print int($2 / 1048576)}' /proc/meminfo; }

records_sum=$(sha256sum "$records" | cut -d' ' -f1)
exec 9>/tmp/ninfer-gpu-queue.lock
flock 9
# Checked under the lock: the wait for it can be long.
if [[ -e $timed ]]; then
    echo "a timed GPU run is active: $timed" >&2
    exit 75
fi
if (($(available_gib) < 30)); then
    echo "needs 30 GiB MemAvailable (its own peak is below 20 GiB)" >&2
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
name=$codec-5090-qual-$$
trap 'docker rm -f "$name" >/dev/null 2>&1 || true' EXIT

# step NAME SECONDS COMMAND...: runs COMMAND in the container unless NAME already passed with this
# executable and records. SECONDS catches a hang; the time left of the budget bounds it further.
step() {
    local step_name=$1 limit=$2
    shift 2
    local log=$results/$step_name.log mark=$results/$step_name.pass binary id
    for binary in "$@"; do [[ $binary == /build/* ]] && break; done
    id="$(sum_of "$binary") $records_sum $*"
    if [[ -f $mark && $(<"$mark") == "$id" ]]; then
        echo "SKIP $step_name (passed)"
        return
    fi
    local began=$SECONDS left=$((BUDGET_SECONDS - (SECONDS - start))) status=0
    if ((left < 30)); then
        echo "STOP before $step_name: $((BUDGET_SECONDS / 60)) minutes used; run again to resume"
        exit 3
    fi
    ((limit <= left)) || limit=$left
    docker run --rm --name "$name" --runtime=runc --device "nvidia.com/gpu=$gpu" \
        --user "$(id -u):$(id -g)" --network none --cap-add SYS_NICE --ulimit nice=30 --env HOME=/tmp \
        --mount type=volume,src=ninfer-dylan-varwidth-build,dst=/build,readonly \
        --mount "type=bind,src=$records,dst=/records.bin,readonly" \
        --entrypoint nice "$image" -n -5 timeout "$limit" "$@" >"$log" 2>&1 || status=$?
    if ((status == 0)); then
        echo "$id" >"$mark"
        echo "PASS $step_name $((SECONDS - began)) s"
    elif ((status == 124 && limit == left)); then
        echo "STOP in $step_name: $((BUDGET_SECONDS / 60)) minutes used; run again to resume with this step"
        exit 3
    else
        echo "FAIL $step_name (status $status) $((SECONDS - began)) s: $log"
        tail -n 20 "$log"
        exit 1
    fi
}

sum_of() {
    docker run --rm --runtime=runc --network none \
        --mount type=volume,src=ninfer-dylan-varwidth-build,dst=/build,readonly \
        --entrypoint sha256sum "$image" "$1" | cut -d' ' -f1
}

decode=$build/tests/ninfer_iq_lane_decode_test
experts=$build/tests/ninfer_iq_clamped_experts_test
bench=$build/bench/ninfer_iq_clamped_experts_bench
sanitizer=(compute-sanitizer --error-exitcode 1 --tool)
pairs=
reverse=
for c in "${baselines[@]}" "$codec" mxfp4; do
    pairs+=${pairs:+,}$c/$c
    reverse=$c/$c${reverse:+,}$reverse
done

if ((racecheck)); then
    step racecheck "$BUDGET_SECONDS" "${sanitizer[@]}" racecheck "$experts" "$sanitizer_mode"
    exit
fi
# Expected 5 s, 115 s, 55 s.
step decode 120 "$decode"
step records 400 "$experts" "--$codec-records" /records.bin
step op 1500 "$experts" "${test_mode[@]}"
step mixed 600 "$experts" --mixed
# Expected 20 s each: every pair in both orders, through the launch schedule of marked packs.
decode_widths=(--per-expert "1,2,3,4,6,8")
prefill=(--prefill 4096)
step speed-1 300 "$bench" --mixed --pairs "$pairs" "${decode_widths[@]}"
step prefill-1 300 "$bench" --mixed --pairs "$pairs" "${prefill[@]}"
if [[ -n $alternative ]]; then
    other=$alternative/bench/ninfer_iq_clamped_experts_bench
    own=$codec/$codec
    ((!shared)) || own=$pairs
    for round in 1 2; do
        step "speed-other-$round" 300 "$other" --mixed --pairs "$own" "${decode_widths[@]}"
        step "speed-own-$round" 300 "$bench" --mixed --pairs "$own" "${decode_widths[@]}"
    done
    step op-other 900 "$alternative/tests/ninfer_iq_clamped_experts_test" "--$codec"
    step prefill-other 300 "$other" --mixed --pairs "$own" "${prefill[@]}"
fi
step speed-2 300 "$bench" --mixed --pairs "$reverse" "${decode_widths[@]}"
step prefill-2 300 "$bench" --mixed --pairs "$reverse" "${prefill[@]}"
# Expected 20 s.
step memcheck 900 "${sanitizer[@]}" memcheck "$experts" "$sanitizer_mode"
grep -E "per-expert|prefill" "$results"/speed-*.log "$results"/prefill-*.log
echo "ALL PASS in $((SECONDS - start)) s"
