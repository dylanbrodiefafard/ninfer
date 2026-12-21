#!/usr/bin/env bash
# Launch one selected 1214 pack. Preflight only inspects files and existing containers.
set -euo pipefail

usage() {
  printf 'Usage: %s --pack <campaign-id> (--dry-run|--execute) [--accept-gate-status]\n' "$0"
  cat <<'HELP'

One-time cutover: disable the legacy start jobs and stop any legacy server.
If the old builder still owns the alias, release it (do not reconnect it as ninfer):
  docker network disconnect proxy ninfer-builder-dual-gpu

Stop/restart, or recover after a reboot (manual; the builder need not be up):
  1. If present: docker stop --time 60 ninfer-serve-1214-prod
     Confirm `docker ps -a --filter name=^/ninfer-serve-1214-prod$` has no row.
  2. After Docker, the model/build storage and the proxy are up, set PACK to the
     chosen campaign ID and run:
     out/tmp-prod/start-deepseek-1214.sh --pack "$PACK" --dry-run
     out/tmp-prod/start-deepseek-1214.sh --pack "$PACK" --execute
     Add --accept-gate-status only after reviewing the displayed gate statuses.
  3. Once initialized, check readiness on the proxy network:
     docker exec gateway-container python -c 'import urllib.request as u; print(u.urlopen("http://ninfer:8002/health", timeout=5).status)'
     A container ID is not readiness. If startup fails, check the private console.log.

Execution rehashes the read-only pack, Engram and server before loading the model
(about 224 GB total for 03u4n/03n, roughly two minutes at 2 GB/s aggregate).
Dry run does not read the large files in full.
Do not modify deployed inputs in place or unlink/replace the GPU lock files
while production or qualification is active.
HELP
}

if [[ $# == 1 && $1 == --help ]]; then
  usage
  exit 0
fi
if [[ $# -lt 3 || $# -gt 4 || $1 != --pack || ! $2 =~ ^[a-z0-9][a-z0-9-]*$ ||
      ( $3 != --dry-run && $3 != --execute ) || ( $# == 4 && $4 != --accept-gate-status ) ]]; then
  usage >&2
  exit 2
fi

pack=$2
mode=$3
accept=false
[[ $# != 4 ]] || accept=true
checkout=/ssdpool2nvme/local_llm/ninfer-dylan
legacy_container=ninfer-builder-dual-gpu
launch_container=ninfer-serve-1214-prod
proxy_network=proxy
proxy_alias=ninfer
build_reader=ninfer-builder-dylan
port=8002
build_volume=ninfer-dylan-varwidth-build
build_subpath=deepseek-1214-max-c2
build="/build/$build_subpath"
server="$build/apps/ninfer-serve"
pack_dir="deepseek-1214-packs/$pack/step2"
artifact="/models/$pack_dir/superset.ninfer"
artifact_host="$checkout$artifact"
run="$checkout/out/worktrees/deepseek-1214-max-c2/out/tmp-vw/runs/max-$pack"
engram=/ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin
engram_host="/home/battlefront$engram"
# Full table SHA-256 of the unchanged Engram instance sealed by 03u4n 4b.
engram_sha=321a822ed5c54a3ad7907d3234187ff614ea698599111d772d50db14ce881757
incident_root=/home/battlefront/ai/deepseek-1214-calib/private/prod-incidents
queue_lock=/tmp/ninfer-gpu-queue.lock
gpu_lock=/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock
primary_gpu=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

bindings=$(python3.11 - "$run" "$artifact_host" "$build" "$accept" <<'PY'
import fcntl
import hashlib
import json
import os
import re
import sys
from pathlib import Path


SHA = r"[0-9a-f]{64}"
STAGES = {
    "step0": "0", "step1": "1", "step2": "2", "step3": "3",
    "step4-leak": "4b", "step4": "4a", "step4-speed": "4 (speed only)",
}


def verdict(run, directory, stage):
    path = directory / "verdict"
    ref = {"path": str(path.relative_to(run))}
    try:
        fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY)
        try:
            fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
            raw = path.read_bytes()
            ref["sha256"] = hashlib.sha256(raw).hexdigest()
            if raw in (b"PASS\n", b"FAIL\n"):
                status = raw.decode().strip()
                receipt = {}
                if status == "PASS" and stage not in ("step0", "step1", "step4-speed"):
                    status = "UNBOUND"
            else:
                receipt = json.loads(raw)
                status = receipt["status"]
                if status not in ("PASS", "FAIL"):
                    raise ValueError("unknown status")
                record = "verdict.pack-record" if stage == "step2" else "verdict.record"
                published = (directory / record).exists() and path.samefile(directory / record)
                # Failed checks may be published without a record; never take pins from them.
                if not published and status == "PASS":
                    status = "UNBOUND"
                if not published:
                    receipt = {}
            return ref, status, receipt
        finally:
            os.close(fd)
    except FileNotFoundError:
        return ref, "MISSING", {}
    except BlockingIOError:
        return ref, "PUBLISHING", {}
    except (OSError, ValueError, KeyError, TypeError):
        return ref, "UNREADABLE", {}


def gate_attempts(run):
    directories = {stage: {1: run / stage} for stage in STAGES if stage != "step4-speed"}
    for path in run.iterdir():
        match = re.fullmatch(r"(step[0-4](?:-leak|-speed)?)(?:-attempt-([1-9][0-9]*))?", path.name)
        if match and match[1] in STAGES and path.is_dir():
            directories.setdefault(match[1], {})[int(match[2] or 1)] = path
    return {
        stage: [verdict(run, paths[n], stage) for n in sorted(paths)]
        for stage in STAGES if (paths := directories.get(stage))
    }


def snapshot(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def valid_sha(value):
    return isinstance(value, str) and re.fullmatch(SHA, value) is not None


def select_pin(attempts, build, instance):
    pins = []
    for ref, _, receipt in attempts:
        artifact, exe = receipt.get("artifact"), receipt.get("executable")
        if (isinstance(artifact, dict) and isinstance(exe, dict)
                and valid_sha(artifact.get("sha256")) and valid_sha(exe.get("server_sha256"))
                and exe.get("build_dir") == build
                and re.fullmatch(r"sha256:" + SHA, str(exe.get("image_id")))):
            pins.append((ref, receipt))
    # Prefer the newest pin for this exact instance, then try the newest pin by content.
    return next((pin for pin in reversed(pins) if pin[1]["artifact"].get("snapshot") == instance),
                pins[-1] if pins else ({}, {}))


def bound_leak(receipt, step3):
    judgement = receipt.get("judgement")
    return (bool(step3) and receipt.get("numerics") == step3
            and receipt.get("incident_status") == "pass"
            and valid_sha(receipt.get("binding_sha256"))
            and receipt.get("release_rule") in ("strict", "beat-cal1")
            and isinstance(judgement, dict) and judgement.get("release_rule") == receipt["release_rule"]
            and all(valid_sha(judgement.get(key)) for key in ("worklist_sha256", "judged_sha256")))


def bound_pack(path, ref, receipt, identity):
    importance = receipt.get("importance")
    if (receipt.get("supervised") is not True or not isinstance(importance, dict)
            or importance.get("kind") != "sealed"):
        return False
    try:
        digest = json.loads(path.with_name("pack-digest.json").read_bytes())
        return (digest["verdict_sha256"] == ref["sha256"]
                and digest["artifact"] == receipt["artifact"]
                and valid_sha(digest["sha256"])
                and (not identity or digest["sha256"] == identity["sha256"]))
    except (OSError, ValueError, KeyError, TypeError):
        return False


def gate_statuses(run, attempts, step3, pin):
    gates = {}
    leak_refs = []
    for stage, records in attempts.items():
        rows = []
        for ref, status, receipt in records:
            if status == "PASS" and stage == "step2":
                if not bound_pack(run / ref["path"], ref, receipt, pin.get("artifact")):
                    status = "UNBOUND"
            if status == "PASS" and stage == "step3" and ref != step3:
                status = "UNBOUND"
            if status == "PASS" and stage == "step4-leak":
                if bound_leak(receipt, step3):
                    leak_refs.append(dict(ref, binding_sha256=receipt["binding_sha256"],
                                          release_rule=receipt["release_rule"]))
                else:
                    status = "UNBOUND"
            if status == "PASS" and stage == "step4":
                leak = receipt.get("leak")
                if (not step3 or receipt.get("numerics") != step3
                        or receipt.get("artifact") != pin["artifact"]
                        or receipt.get("executable") != pin["executable"]
                        or not receipt.get("readouts") or not isinstance(leak, dict)
                        or not any(all(leak.get(k) == v for k, v in bound.items())
                                   for bound in leak_refs)):
                    status = "UNBOUND"
            print(f"Gate {STAGES[stage]} {ref['path']}: {status}", file=sys.stderr)
            rows.append(dict(ref, status=status))
        # Report every attempt, but use the most recent attempt for the owner's decision.
        gates[STAGES[stage]] = {"status": rows[-1]["status"], "attempts": rows}
    return gates


def main():
    run, artifact = map(Path, sys.argv[1:3])
    build, accept = sys.argv[3:]
    attempts = gate_attempts(run)
    step3, pin = select_pin(attempts["step3"], build, snapshot(artifact.stat()))
    gates = gate_statuses(run, attempts, step3, pin)
    if not pin:
        raise ValueError("no published step 3 receipt with pack and server identity pins")
    non_passing = [gate for gate, result in gates.items() if result["status"] != "PASS"]
    decision = dict(owner_accepted_gate_status=accept == "true", non_passing_gates=non_passing,
                    gates=gates)
    print(pin["executable"]["server_sha256"], pin["executable"]["image_id"],
          pin["artifact"]["sha256"], run / step3["path"], step3["sha256"],
          "true" if non_passing else "false", json.dumps(decision), sep="\n")


try:
    main()
except (OSError, ValueError) as exc:
    sys.exit(f"Receipt preflight: {exc}")
PY
) || fail 'could not select step 3 pins'
mapfile -t pins <<< "$bindings"
server_sha=${pins[0]}
pinned_image=${pins[1]}
artifact_sha=${pins[2]}
step3_receipt=${pins[3]}
step3_sha=${pins[4]}
gates_non_passing=${pins[5]}
gate_decision=${pins[6]}
# A stopped or absent builder is fine. A live legacy server or another owner of the
# proxy DNS name is not, even though its separate network namespace can bind the same port.
legacy=$(docker ps -q --filter "name=^/${legacy_container}$") || fail 'cannot check legacy container'
if [[ -n $legacy ]]; then
  processes=$(docker top "$legacy" -eo pid,comm) || fail "cannot inspect processes in $legacy_container"
  if grep -Eq '[[:blank:]]ninfer-serve[[:blank:]]*$' <<< "$processes"; then
    fail "ninfer-serve is already running in $legacy_container; nothing was stopped"
  fi
fi
companion=$(docker ps -aq --filter "name=^/${launch_container}$") || fail 'cannot check the production container name'
[[ -z $companion ]] || fail "$launch_container already exists; nothing was stopped"
endpoints=$(docker network inspect -f '{{range $id, $endpoint := .Containers}}{{println $id}}{{end}}' "$proxy_network") ||
  fail "cannot inspect Docker network $proxy_network"
if [[ -n $endpoints ]]; then
  mapfile -t endpoint_ids <<< "$endpoints"
  names=$(docker container inspect -f '{{with index .NetworkSettings.Networks "proxy"}}{{range .DNSNames}}{{println .}}{{end}}{{end}}' \
    "${endpoint_ids[@]}") || fail "cannot inspect DNS names on $proxy_network"
  if grep -Fxiq -- "$proxy_alias" <<< "$names"; then
    message="$proxy_alias already exists on $proxy_network; release the old alias before execute (see --help)"
    [[ $mode == --dry-run ]] || fail "$message"
    printf 'Cutover required: %s\n' "$message" >&2
  fi
fi

[[ -f $artifact_host && -s $artifact_host && -r $artifact_host ]] || fail "pack missing or unreadable: $artifact_host"
[[ -f $engram_host && -s $engram_host && -r $engram_host ]] || fail "1214 Engram table missing or unreadable: $engram_host"
docker image inspect -f 'Launch image: {{.Id}}' "$pinned_image" || fail 'pinned launch image is not local'

if [[ $mode == --dry-run ]]; then
  # Read the named volume through its existing full mount, not a transient qualification arm.
  docker inspect -f '{{range .Mounts}}{{if and (eq .Destination "/build") (eq .Type "volume")}}{{println .Name}}{{end}}{{end}}' \
    "$build_reader" | grep -Fxq "$build_volume" || fail "$build_reader does not expose $build_volume at /build"
  actual=$(docker exec "$build_reader" sh -ec 'test -x "$1"; sha256sum -- "$1"' sh "$server") ||
    fail 'cannot read the gated server from the build volume'
  [[ ${actual%% *} == "$server_sha" ]] || fail "server SHA-256 does not match $server_sha"
  printf 'Server SHA-256 PASS: %s\n' "$server_sha"
fi

started=$(date -u '+%Y-%m-%dT%H:%M:%S.%NZ')
start_id="$pack/${started//:/}-${artifact_sha:0:12}"
incident="$incident_root/$start_id"
telemetry="out/serve/deepseek-1214/$start_id"
server_argv=(
  "$server" "$artifact" --expert-profile decomp
  --ngram-table "$engram" --ngram-ram-capacity 4096
  --expert-helper-pci 0000:03:00.0 --expert-helper-pci 0000:16:00.0 --expert-residency static
  --spec dspark --adaptive-draft --prefill-mode replay
  --expert-route-profile "/src/$telemetry/deepseek-expert-route-profile.json"
  --speculation-log "/src/$telemetry/deepseek-speculation.jsonl"
  --host 0.0.0.0 --port "$port" --model-id deepseek
  --max-concurrency 16 --max-context 262144 --kv-capacity 2970000
  --kv-ram-capacity 6144 --kv-ram-system-prompts 16
  --default-thinking-token-budget 8192 --pending-timeout-ms 900000 --default-max-tokens 32768
  --temperature 1.0 --top-p 1.0 --no-p-less-sampling
  --request-log-jsonl /dev/fd/3
)
# Hash the files in the server's namespace. The single-file model mounts and open
# executable descriptor keep atomic host replacements from changing what is served.
launch_check=$(cat <<'SH'
exec >>/incident/console.log 2>&1 3>>/incident/request.jsonl
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
pack_sha=$1; table_sha=$2; binary_sha=$3; table=$4; shift 4
# flock locks the host inodes via descriptors inherited by the actual server, not Docker.
exec 8</locks/gpu-queue 9</locks/gpu
flock -n 8 || fail 'GPU queue lock is busy or unavailable'
flock -n 9 || fail 'GPU coordination lock is busy or unavailable'

format='%d:%i:%s:%y:%z'
verify() {
  before=$(stat -Lc "$format" -- "$2") || return 1
  actual=$(openssl dgst -sha256 -r < "$2") || return 1
  [ "${actual%% *}" = "$3" ] || fail "Mounted $1 SHA-256 does not match its pin"
  [ "$(stat -Lc "$format" -- "$2")" = "$before" ] || fail "Mounted $1 changed during hashing"
}
exec 7<"$1"
test -x /proc/self/fd/7 || fail 'Pinned server is not executable'
printf 'Rehashing mounted pack, Engram and server before startup.\n'
# The large files are on separate storage; hash them concurrently.
verify Engram "$table" "$table_sha" &
table_pid=$!
verify pack "$2" "$pack_sha" &
pack_pid=$!
wait "$table_pid" || fail 'Engram verification failed'
wait "$pack_pid" || fail 'pack verification failed'
verify server /proc/self/fd/7 "$binary_sha" || fail 'server verification failed'
printf 'Mounted file SHA-256 checks passed; starting server.\n'
exec nice -n -10 /bin/bash -c 'exec -a "$0" /proc/self/fd/7 "$@"' "$@"
SH
)
docker_argv=(
  docker run --detach --rm --init --log-driver none --pull=never --name "$launch_container"
  --network "$proxy_network" --network-alias "$proxy_alias" --entrypoint /bin/sh --workdir /src
  --device "nvidia.com/gpu=$primary_gpu" --device /dev/kfd
  --device /dev/dri/renderD128 --device /dev/dri/renderD129 --group-add 993
  --cap-add SYS_NICE --ulimit core=0:0 --ulimit memlock=-1:-1 --ulimit nice=30:30
  -e "CUDA_VISIBLE_DEVICES=$primary_gpu"
  -e 'ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523' -e 'HIP_VISIBLE_DEVICES=0,1'
  --mount "type=volume,src=$build_volume,dst=$build,volume-subpath=$build_subpath,volume-nocopy,readonly"
  --mount "type=bind,src=$artifact_host,dst=$artifact,readonly"
  --mount "type=bind,src=$engram_host,dst=$engram,readonly"
  --mount "type=bind,src=$queue_lock,dst=/locks/gpu-queue,readonly"
  --mount "type=bind,src=$gpu_lock,dst=/locks/gpu,readonly"
  --mount "type=bind,src=$incident/console.log,dst=/incident/console.log"
  --mount "type=bind,src=$incident/request.jsonl,dst=/incident/request.jsonl"
  --mount "type=bind,src=$checkout/$telemetry,dst=/src/$telemetry"
  "$pinned_image" -ec "$launch_check" sh "$artifact_sha" "$engram_sha" "$server_sha" "$engram" "${server_argv[@]}"
)

if [[ $mode == --dry-run ]]; then
  printf 'Docker argv: '; printf '%q ' "${docker_argv[@]}"; printf '\n'
  printf 'Incident files: %s/{request.jsonl,console.log,manifest.json}\n' "$incident"
  printf 'Manifest gate decision: %s\n' "$gate_decision"
fi
if [[ $gates_non_passing == true && $accept != true ]]; then
  fail 'review the non-passing gate statuses and use --accept-gate-status to proceed'
fi
if [[ $mode == --dry-run ]]; then
  printf 'Dry run PASS; nothing launched.\n'
  exit 0
fi

# A reboot can clear /tmp; open without truncating or replacing an existing lock inode.
: >> "$queue_lock"
: >> "$gpu_lock"
umask 077
mkdir -p -- "${incident%/*}" "$checkout/${telemetry%/*}"
mkdir -- "$incident" "$checkout/$telemetry"
: > "$incident/console.log"
: > "$incident/request.jsonl"
python3.11 - "$started" "$pack" "$artifact_sha" "$server_sha" "$pinned_image" "$engram" "$engram_sha" \
  "$step3_receipt" "$step3_sha" "$gate_decision" "$build_volume" "$build_subpath" "$proxy_network" \
  "$proxy_alias" "$launch_container" "${server_argv[@]}" > "$incident/manifest.json" <<'PY'
import json
import sys

(started, pack, artifact_sha, server_sha, image_id, engram, engram_sha, step3, step3_sha,
 decision, volume, subpath, network, alias, container, *argv) = sys.argv[1:]
json.dump({
    "start_time_utc": started,
    "pack": pack,
    "artifact_path": argv[1],
    "artifact_sha256": artifact_sha,
    "server_sha256": server_sha,
    "image_id": image_id,
    "build_volume": volume,
    "build_subpath": subpath,
    "network": network,
    "network_alias": alias,
    "launch_container": container,
    "engram_path": engram,
    "engram_sha256": engram_sha,
    "step3_receipt": step3,
    "step3_receipt_sha256": step3_sha,
    "gate_decision": json.loads(decision),
    "sampler_defaults": {
        "mode": "plain", "p_less": False, "temperature": 1.0, "top_p": 1.0,
        "top_k": 0, "min_p": 0.0, "presence_penalty": 0.0,
        "frequency_penalty": 0.0, "omitted_seed": "random",
    },
    "server_argv": argv,
}, sys.stdout, indent=2)
print()
PY
printf 'Private incident capture: %s (startup status in console.log)\n' "$incident" >&2
exec "${docker_argv[@]}"
