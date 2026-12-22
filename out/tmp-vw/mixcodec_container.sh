#!/usr/bin/env bash
# The host launcher owns both locks. This wrapper owns one attached GPU container.
set -euo pipefail
(( $# >= 2 )) || { echo "usage: $0 SEAL RESULTS [driver arguments]" >&2; exit 2; }
seal=$(realpath -e -- "$1")
results=$(realpath -m -- "$2")
shift 2
repo=$(git -C "$(dirname -- "$0")" rev-parse --show-toplevel)
readarray -t binding < <(python3.11 - "$seal" <<'PY'
import json, sys
s = json.load(open(sys.argv[1]))
print(s["incarnation"]["runner_image"], s["incarnation"]["diagnostic_commit"],
      s["roles"]["cuda_uuid"], s["roles"]["hot"]["uuid"] + "," + s["roles"]["cold"]["uuid"],
      s["roles"]["hot"]["pci"], s["roles"]["cold"]["pci"], sep="\n")
PY
)
(( ${#binding[@]} == 6 ))
[[ $(git -C "$repo" rev-parse HEAD) == "${binding[1]}" ]]
[[ -z $(git -C "$repo" status --porcelain --untracked-files=no) ]]
[[ $results == "$(dirname "$seal")/"* && $results != "$(dirname "$seal")" ]]
[[ -n ${NINFER_QUAL_STOP_LAUNCH_EPOCH:?} && -n ${NINFER_QUAL_BOOKING_END_EPOCH:?} ]]
mkdir -p -- "$results"

amd_devices=()
for pci in "${binding[@]:4}"; do
    nodes=(/sys/bus/pci/devices/"$pci"/drm/renderD*)
    (( ${#nodes[@]} == 1 )) && [[ -e ${nodes[0]} ]]
    node=/dev/dri/${nodes[0]##*/}
    amd_devices+=(--device "$node" --group-add "$(stat -c '%g' "$node")")
done
python=$(dirname "$(dirname "$(realpath -e "$(command -v python3.11)")")")
models=/ssdpool2nvme/local_llm/ninfer-dylan/models
parent=$(dirname -- "$seal")
engram=$HOME/ai/deepseek-v4.1-flash-1214-ninfer/engram
name=mixcodec-qual-$(id -u)-$$
child=
cleanup() {
    local status=$?
    trap '' TERM INT
    if docker inspect "$name" >/dev/null 2>&1; then
        if [[ $(docker inspect -f '{{.State.Running}}' "$name") == true ]]; then
            docker stop --time 20 "$name" >/dev/null || status=1
        fi
        docker rm -f "$name" >/dev/null || status=1
    fi
    if [[ -n $child ]] && kill -0 "$child" 2>/dev/null; then
        kill -TERM "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    fi
    exit "$status"
}
trap cleanup EXIT
trap 'exit 143' TERM
trap 'exit 130' INT

# ROCr is restricted by UUID and render node; verify that the selected UUIDs still bind the
# intended physical cards before the Python driver can start any qualification cell.
docker run --name "$name" --pull=never --init --runtime=runc --device "nvidia.com/gpu=${binding[2]}"     --user "$(id -u):$(id -g)" --group-add "$(stat -c '%g' /dev/kfd)" --env HOME=/tmp \
    --device /dev/kfd "${amd_devices[@]}" --network none --ipc host \
    --security-opt seccomp=unconfined --cap-add SYS_NICE --cap-add SYS_PTRACE \
    --ulimit memlock=-1 --ulimit nice=30 \
    --mount "type=bind,src=$python,dst=/qual-python,readonly" \
    --mount "type=bind,src=$repo,dst=$repo,readonly" \
    --mount "type=bind,src=$models,dst=$models,readonly" \
    --mount "type=bind,src=$parent,dst=$parent,readonly" \
    --mount "type=bind,src=$results,dst=$results" \
    --mount "type=bind,src=$engram,dst=$engram,readonly" \
    --mount type=volume,src=ninfer-dual-gpu-build-cache,dst=/prod-build,readonly \
    --env "CUDA_VISIBLE_DEVICES=${binding[2]}" --env "ROCR_VISIBLE_DEVICES=${binding[3]}" \
    --env NINFER_QUAL_STOP_LAUNCH_EPOCH --env NINFER_QUAL_BOOKING_END_EPOCH \
    --env "PYTHONPATH=$repo" --env PYTHONDONTWRITEBYTECODE=1 \
    --workdir "$repo" --entrypoint /bin/bash "${binding[0]}" -euc '
        export PATH=/qual-python/bin:$PATH
        exec nice -n -5 python3.11 out/tmp-vw/mixcodec_qual.py --check-node --seal "$@"
    ' _ "$seal" --results "$results" "$@" &
child=$!
wait "$child"
