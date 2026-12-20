#!/usr/bin/env bash
# DeepSeek-V4.1-Flash dual-card server for the user's VM traffic, the Flash-Next production
# server's replacement on the same port (cutover and rollback: start-deepseek-serve.md beside this
# file). Two R9700 expert helpers with static residency, adaptive DSpark, the 4 GiB Engram RAM
# tier, a 6 GiB KV RAM tier with system-prompt entries, and speculation and route telemetry.
# Holds both GPU locks while it runs. Refuses to start while Flash-Next production (or any other
# ninfer-serve in the container) runs: stop that first; this script never stops it.
#
# Environment (defaults are the production values):
#   DEEPSEEK_SERVE_BUILD     build directory in the container, holding apps/ninfer-serve; set it
#                            to the qualified integration build before cutover
#   DEEPSEEK_SERVE_MODEL_ID  the served model id; MUST be agreed with the user before cutover
#                            (clients and Gateway route by it; Flash-Next serves `qwen`)
#   DEEPSEEK_SERVE_HOST, DEEPSEEK_SERVE_PORT  bind address (a dry run uses 127.0.0.1 and another
#                            port, so VM traffic never reaches it)
#   DEEPSEEK_SERVE_TELEMETRY directory in the container for the speculation log and route profile
#                            snapshots (a dry run uses its own, so production telemetry stays clean)
#   DEEPSEEK_SERVE_INCIDENT_LOG  on (default) captures private request JSONL and console logs; off keeps caller output
#   DEEPSEEK_SERVE_RECOVERY  on (default) or off
#   DEEPSEEK_SERVE_SAMPLER   plain (default; DeepSeek model-card preset T=1.0, top-p 1.0; user 2026-12-16) or pless (T=1.0)
#   DEEPSEEK_SERVE_PREFILL   full (default) or replay (128-token decoder bounded replay; needs a build with it)
#   DEEPSEEK_SERVE_KV_CAPACITY  KV pool tokens (default 3000000)
#   DEEPSEEK_SERVE_MAX_CONTEXT  per-request context tokens (default 262144; DeepSeek allows up to 1048576)
#   DEEPSEEK_SERVE_DEFAULT_MAX_TOKENS  output limit for requests that omit max_tokens (default 32768)
#   DEEPSEEK_SERVE_ARTIFACT  base+DSpark .ninfer in the container (default: the 1017 GSQ-RCO Coder artifact)
#   DEEPSEEK_SERVE_NGRAM_TABLE  Engram table matching the artifact's checkpoint (default: the 1017 table)
set -uo pipefail
print_argv=false
if [[ ${1:-} == --print-argv ]]; then
  print_argv=true
  shift
fi
if (( $# != 0 )); then
  echo "Usage: $0 [--print-argv]" >&2
  exit 2
fi

uuid=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810  # RTX 5090; fixed because host NVML can be out of step with the loaded driver
build=${DEEPSEEK_SERVE_BUILD:-/build/deepseek-merge}
# The served model id must be agreed with the user before cutover; `deepseek` until then.
model_id=${DEEPSEEK_SERVE_MODEL_ID:-deepseek}
host=${DEEPSEEK_SERVE_HOST:-0.0.0.0}
port=${DEEPSEEK_SERVE_PORT:-8002}
telemetry=${DEEPSEEK_SERVE_TELEMETRY:-/src/out/serve}
art=/ai/deepseek-v4.1-flash-ninfer
artifact=${DEEPSEEK_SERVE_ARTIFACT:-$art/deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer}
ngram_table=${DEEPSEEK_SERVE_NGRAM_TABLE:-$art/deepseek-v4.1-engram-iq4nl.bin}
container=ninfer-builder-dual-gpu

recovery=()
case ${DEEPSEEK_SERVE_RECOVERY:-on} in
  on) ;;
  off) recovery=(--no-generation-recovery) ;;
  *) echo 'DEEPSEEK_SERVE_RECOVERY must be on or off' >&2; exit 2 ;;
esac
sampler_mode=${DEEPSEEK_SERVE_SAMPLER:-plain}
case $sampler_mode in
  pless) sampler=(--temperature 1.0) ;;
  plain) sampler=(--no-p-less-sampling) ;;
  *) echo 'DEEPSEEK_SERVE_SAMPLER must be pless or plain' >&2; exit 2 ;;
esac

case ${DEEPSEEK_SERVE_PREFILL:-full} in
  full) prefill=() ;;
  replay) prefill=(--prefill-mode replay) ;;
  *) echo 'DEEPSEEK_SERVE_PREFILL must be full or replay' >&2; exit 2 ;;
esac

incident_log=()
runner=(nice -n -10)
case ${DEEPSEEK_SERVE_INCIDENT_LOG:-on} in
  on)
    # /ai is mounted read-only. Reserve Docker exec's stdout for JSONL and send both
    # server console streams to stderr; the host opens the two private files directly.
    incident_log=(--request-log-jsonl /dev/fd/3)
    runner=(sh -c 'exec 3>&1 1>&2; exec "$@"' sh "${runner[@]}")
    ;;
  off) ;;
  *) echo 'DEEPSEEK_SERVE_INCIDENT_LOG must be on or off' >&2; exit 2 ;;
esac

server_argv=(
  "$build/apps/ninfer-serve" "$artifact"
  --ngram-table "$ngram_table"
  --ngram-ram-capacity 4096
  --expert-helper-pci 0000:03:00.0 --expert-helper-pci 0000:16:00.0
  --expert-residency static
  --spec dspark --adaptive-draft
  --expert-route-profile "$telemetry/deepseek-expert-route-profile.json"
  --speculation-log "$telemetry/deepseek-speculation.jsonl"
  --host "$host" --port "$port" --model-id "$model_id"
  --max-concurrency 16 --max-context "${DEEPSEEK_SERVE_MAX_CONTEXT:-262144}" --kv-capacity "${DEEPSEEK_SERVE_KV_CAPACITY:-3000000}"
  --kv-ram-capacity 6144 --kv-ram-system-prompts 16
  --default-thinking-token-budget 8192
  --pending-timeout-ms 900000 --default-max-tokens "${DEEPSEEK_SERVE_DEFAULT_MAX_TOKENS:-32768}"
  "${recovery[@]}" "${sampler[@]}" "${prefill[@]}" "${incident_log[@]}"
)
if $print_argv; then
  printf '%q ' "${server_argv[@]}"
  printf '\n'
  exit 0
fi

# Fail fast instead of queueing behind production's GPU locks: Flash-Next production holds both
# for its whole run. Its start script execs into flock and `docker exec`, whose host command lines
# name the server binary, as does the server itself inside the container.
if pgrep -f '/apps/ninfer-serve( |$)' >/dev/null ||
    docker exec "$container" pgrep -f '/apps/ninfer-serve( |$)' >/dev/null 2>&1; then
  echo 'Flash-Next production (or another ninfer-serve) is running in '"$container"'; stop it first' >&2
  exit 1
fi
if ! docker exec "$container" test -x "$build/apps/ninfer-serve"; then
  echo "no ninfer-serve in $build (set DEEPSEEK_SERVE_BUILD to the qualified build)" >&2
  exit 1
fi

if ((${#incident_log[@]})); then
  root=/home/battlefront/ai/deepseek-1214-calib/private/prod-incidents
  # Hash the launched files in their container namespace, once per campaign.
  digests=$(docker exec "$container" sh -c 'sha256sum < "$1" && sha256sum < "$2"' sh \
    "$artifact" "${server_argv[0]}") || exit 1
  read -r artifact_sha _ <<< "${digests%%$'\n'*}"
  read -r server_sha _ <<< "${digests##*$'\n'}"
  image=$(docker inspect -f '{{.Config.Image}} {{.Image}}' "$container") || exit 1
  started=$(date -u '+%Y-%m-%dT%H:%M:%S.%NZ') || exit 1
  campaign=$root/${started//:/}-${artifact_sha:0:12}
  (
    umask 077
    mkdir -p -- "$root" && mkdir -- "$campaign" || exit 1
    : > "$campaign/request.jsonl" && : > "$campaign/console.log" || exit 1
    python3.11 - "$started" "$artifact_sha" "$server_sha" "$image" "$sampler_mode" \
      "${server_argv[@]}" > "$campaign/manifest.json" <<'PY'
import json
import sys

started, artifact_sha, server_sha, image, sampler, *argv = sys.argv[1:]
image_name, image_id = image.split()
json.dump({
    "start_time_utc": started,
    "artifact_path": argv[1],
    "artifact_sha256": artifact_sha,
    "server_sha256": server_sha,
    "image": image_name,
    "image_id": image_id,
    "sampler_defaults": {
        "mode": sampler, "p_less": sampler == "pless", "temperature": 1.0,
        "top_p": 1.0, "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0,
        "frequency_penalty": 0.0, "omitted_seed": "random",
    },
    "server_argv": argv,
}, sys.stdout, indent=2)
print()
PY
  ) || exit 1
fi

# The clients reach the server on docker network `proxy` as `ninfer` / 172.20.0.19. A
# recreated container loses that attachment, so restore it before serving.
if [[ "$(docker inspect "$container" -f '{{with index .NetworkSettings.Networks "proxy"}}{{.IPAddress}} {{.Aliases}}{{end}}')" != "172.20.0.19 [ninfer]" ]]; then
  docker network disconnect proxy "$container" >/dev/null 2>&1
  docker network connect --ip 172.20.0.19 --alias ninfer proxy "$container" ||
    { echo "cannot attach $container to network proxy as ninfer/172.20.0.19" >&2; exit 1; }
fi
if ((${#incident_log[@]})); then
  printf 'Private incident capture: %s\n' "$campaign" >&2
  exec >> "$campaign/request.jsonl" 2>> "$campaign/console.log" || exit 1
fi
exec flock /tmp/ninfer-gpu-queue.lock flock --exclusive /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock \
  docker exec -e CUDA_VISIBLE_DEVICES="$uuid" -e ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523 -e HIP_VISIBLE_DEVICES=0,1 \
  "$container" "${runner[@]}" "${server_argv[@]}"
