#!/bin/bash
# Invoked by gpu.sh with the lock of the selected cards already held.
set -euo pipefail
D=$(dirname -- "$(realpath -- "$0")")
# shellcheck source=out/tmp-vw/news-score/c3env.sh
source "$D/c3env.sh"
mode=$1 log=$2; shift 2
exec > "$log" 2>&1
trap 'rc=$?; echo "exit $rc $(date +%T)"' EXIT
printf 'locks taken %s\n' "$(date +%T)"
case $mode in
    pair) targets=(03:00.0 16:00.0) ;;
    cuda|03:00.0|16:00.0) targets=("$mode") ;;
    *) exit 2 ;;
esac

cd "$C3_CURRENT/out/tmp-vw"
manifest='' groups='' out='' reserved_shard=''
args=("$@")
while (($#)); do
    case $1 in
        --manifest) manifest=$2; shift ;;
        --manifest=*) manifest=${1#*=} ;;
        --groups) groups=$2; shift ;;
        --groups=*) groups=${1#*=} ;;
        --out) out=$2; shift ;;
        --out=*) out=${1#*=} ;;
        --shard|--shard=*) reserved_shard=1 ;;
        --device|--device=*) echo 'gpu.sh owns --device'; exit 2 ;;
    esac
    shift
done
count=${#targets[@]}
if ((count > 1)); then
    if [[ -z $manifest || $out != *.json || -n $reserved_shard ]]; then
        echo 'parallel runs require --manifest FILE --out FILE.json and own --shard'
        exit 2
    fi
    python3.11 "$D/c3panel.py" plan --manifest "$manifest" --groups "$groups" --count "$count"
fi

# ROCR accepts a KFD UUID, not a PCI string. Resolve only the two allowed discrete cards.
declare -A amd_uuid=()
for target in "${targets[@]}"; do
    if [[ $target != cuda ]]; then
        pci=/sys/bus/pci/devices/0000:$target
        [[ $(<"$pci/vendor") == 0x1002 && $(<"$pci/device") == 0x7551 ]] || exit 3
        uuid=$(<"$pci/unique_id")
        [[ $uuid =~ ^[[:xdigit:]]{16}$ && $uuid != 0000000000000000 ]] || exit 3
        amd_uuid[$target]=GPU-$uuid
    fi
done
if [[ -n ${amd_uuid[03:00.0]:-} && ${amd_uuid[03:00.0]} == "${amd_uuid[16:00.0]:-}" ]]; then
    echo 'duplicate AMD UUID'; exit 3
fi

idle_samples=0
deadline=$((SECONDS + 120))
while ((SECONDS < deadline)); do
    idle=1
    for target in "${targets[@]}"; do
        if [[ $target == cuda ]]; then
            clients=$(nvidia-smi --id="$C3_NVIDIA" --query-compute-apps=pid --format=csv,noheader)
            busy=$(nvidia-smi --id="$C3_NVIDIA" --query-gpu=utilization.gpu --format=csv,noheader,nounits)
            [[ $busy =~ ^[0-9]+$ ]] || exit 3
            [[ -z $clients && $busy == 0 ]] || idle=0
        else
            read -r busy < "/sys/bus/pci/devices/0000:$target/gpu_busy_percent"
            [[ $busy =~ ^[0-9]+$ ]] || exit 3
            [[ $busy == 0 ]] || idle=0
        fi
    done
    if ((idle)); then
        idle_samples=$((idle_samples + 1))
        # Six samples with five intervening one-second sleeps.
        if ((idle_samples == 6)); then break; fi
    else
        idle_samples=0
    fi
    sleep 1
done
if ((idle_samples != 6)); then
    echo 'target cards did not stay idle for five seconds'; exit 3
fi
avail_kib=$(awk '/^MemAvailable:/ {print $2}' /proc/meminfo)
if [[ ! $avail_kib =~ ^[0-9]+$ ]] || ((avail_kib < 45 * 1024 * 1024)); then
    echo "MemAvailable ${avail_kib:-unknown} KiB < 45 GiB"; exit 3
fi

worker() (
    local target=$1 python
    shift
    unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES CUDA_VISIBLE_DEVICES GPU_DEVICE_ORDINAL
    unset HSA_OVERRIDE_GFX_VERSION
    if [[ $target == cuda ]]; then
        export CUDA_VISIBLE_DEVICES=$C3_NVIDIA HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
        python=$C3_CUDA_PY
    else
        export ROCR_VISIBLE_DEVICES=${amd_uuid[$target]}
        export ROCM_PATH=$C3_ROCM_PATH LD_LIBRARY_PATH=$C3_ROCM_PATH/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}
        python=$C3_ROCM_PY
    fi
    # About three times the estimate; the log gains a line per layer.
    exec timeout --kill-after=30s "${NEWS_CAP_MIN:-120}m" \
        nice -n -5 "$python" -u "$D/run_news.py" "$@" --device cuda:0
)

echo "start $(date +%T) MemAvailable $avail_kib KiB"
if ((count == 1)); then
    worker "${targets[0]}" "${args[@]}"
    exit 0
fi
pids=() shards=()
for i in "${!targets[@]}"; do
    shard=${out%.json}.shard-$i.json
    shards+=("$shard")
    worker "${targets[i]}" "${args[@]}" --shard "$i/$count" --out "$shard" \
        > "${shard%.json}.log" 2>&1 &
    pids+=("$!")
done
# flock descriptors are inherited by the workers, including on interruption of this shell.
rc=0
for i in "${!pids[@]}"; do
    if wait "${pids[i]}"; then
        echo "shard $i finished (${targets[i]})"
    else
        status=$?
        echo "shard $i failed (${targets[i]}), exit $status; see ${shards[i]%.json}.log"
        rc=$status
    fi
done
exit "$rc"
