#!/usr/bin/env bash
# Launch one selected 1214 pack. Preflight only inspects files and existing containers.
set -euo pipefail

if [[ $# -lt 3 || $# -gt 4 || $1 != --pack || ! $2 =~ ^[a-z0-9][a-z0-9-]*$ ||
      ( $3 != --dry-run && $3 != --execute ) || ( $# == 4 && $4 != --accept-gate-status ) ]]; then
  printf 'Usage: %s --pack <campaign-id> (--dry-run|--execute) [--accept-gate-status]\n' "$0" >&2
  exit 2
fi

pack=$2
mode=$3
accept=false
[[ $# != 4 ]] || accept=true
checkout=/ssdpool2nvme/local_llm/ninfer-dylan
container=ninfer-builder-dual-gpu
launch_container=ninfer-serve-1214-prod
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
incident_root=/home/battlefront/ai/deepseek-1214-calib/private/prod-incidents
queue_lock=/tmp/ninfer-gpu-queue.lock
gpu_lock=/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock
primary_gpu=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

if [[ $mode == --execute ]]; then
  # Hold both locks across preflight and the attached Docker run. Never queue a launch.
  exec 8>> "$queue_lock" 9>> "$gpu_lock"
  flock -n 8 || fail 'GPU queue lock is busy or unavailable'
  flock -n 9 || fail 'GPU coordination lock is busy or unavailable'
fi

instance_format='%d:%i:%s:%y:%z'
pack_instance=$(TZ=UTC stat -Lc "$instance_format" -- "$artifact_host") || fail 'cannot stat deployed pack'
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


def check_pack(source, path, instance, identity):
    if instance == identity.get("snapshot"):
        print("Pack: SHA-256 from step 3 matches the unchanged file instance", file=sys.stderr)
    else:
        print(f"Pack: hashing {instance[2]} bytes against step 3", file=sys.stderr)
        if hashlib.file_digest(source, "sha256").hexdigest() != identity["sha256"]:
            raise ValueError("deployed pack SHA-256 does not match step 3")
    if instance != snapshot(os.fstat(source.fileno())) or instance != snapshot(path.stat()):
        raise ValueError("deployed pack changed during verification")


def main():
    run, artifact = map(Path, sys.argv[1:3])
    build, accept = sys.argv[3:]
    attempts = gate_attempts(run)
    with artifact.open("rb") as source:
        instance = snapshot(os.fstat(source.fileno()))
        step3, pin = select_pin(attempts["step3"], build, instance)
        gates = gate_statuses(run, attempts, step3, pin)
        if not pin:
            raise ValueError("no published step 3 receipt with pack and server identity pins")
        check_pack(source, artifact, instance, pin["artifact"])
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
) || fail 'could not verify pack and step 3 pins'
mapfile -t pins <<< "$bindings"
server_sha=${pins[0]}
pinned_image=${pins[1]}
artifact_sha=${pins[2]}
step3_receipt=${pins[3]}
step3_sha=${pins[4]}
gates_non_passing=${pins[5]}
gate_decision=${pins[6]}
[[ $(TZ=UTC stat -Lc "$instance_format" -- "$artifact_host") == "$pack_instance" ]] ||
  fail 'deployed pack changed during preflight'

# The old container keeps the proxy address. Check its processes (including pre-bind startup)
# and listeners in its network namespace, plus host listeners on the production port.
production_id=$(docker inspect -f '{{.Id}}' "$container") || fail "cannot inspect $container"
proxy=$(docker inspect -f '{{.State.Running}} {{with index .NetworkSettings.Networks "proxy"}}{{.IPAddress}} {{.Aliases}}{{end}}' "$production_id") ||
  fail 'cannot inspect the production network'
[[ $proxy == 'true 172.20.0.19 [ninfer]' ]] || fail 'expected running production network anchor ninfer/172.20.0.19'
processes=$(docker top "$production_id" -eo pid,comm) || fail "cannot inspect processes in $container"
if grep -Eq '[[:blank:]]ninfer-serve$' <<< "$processes"; then
  fail "ninfer-serve is already running in $container; nothing was stopped"
fi
companion=$(docker ps -aq --filter "name=^/${launch_container}$") || fail 'cannot check the production companion name'
[[ -z $companion ]] || fail "$launch_container already exists; nothing was stopped"
printf -v port_hex '%04X' "$port"
listeners=$(docker exec "$production_id" awk -v "port=:$port_hex" \
  '$2 ~ (port "$") && $4 == "0A" {print $2}' /proc/net/tcp /proc/net/tcp6) ||
  fail "cannot inspect port $port in $container"
[[ -z $listeners ]] || fail "port $port is in use in $container's network namespace"
listeners=$(ss -H -ltn "sport = :$port") || fail "cannot inspect host port $port"
[[ -z $listeners ]] || fail "host port $port is in use"
printf 'Production idle: port %s and %s\n' "$port" "$container"

[[ -s $engram_host && -r $engram_host ]] || fail "1214 Engram table missing or unreadable: $engram_host"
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
# Verify the mounted inputs in the launch container itself before touching the GPU. FD 3
# carries JSONL only, even if the pre-exec checks or the server print to standard output.
launch_check=$(cat <<'SH'
exec 3>&1 1>&2
stamp=$1; digest=$2; format=$3; table=$4; shift 4
if [ "$(TZ=UTC stat -Lc "$format" -- "$2")" != "$stamp" ]; then
  echo "Mounted pack is not the verified file instance" >&2; exit 1
fi
test -r "$table" && test -s "$table" || { echo "Mounted Engram table is unreadable" >&2; exit 1; }
test -x "$1" || { echo "Pinned server is not executable" >&2; exit 1; }
actual=$(sha256sum -- "$1")
if [ "${actual%% *}" != "$digest" ]; then
  echo "Mounted server SHA-256 does not match its pin" >&2; exit 1
fi
exec nice -n -10 "$@"
SH
)
docker_argv=(
  docker run --rm --init --pull=never --name "$launch_container"
  --network "container:$production_id" --entrypoint /bin/sh --workdir /src
  --device "nvidia.com/gpu=$primary_gpu" --device /dev/kfd
  --device /dev/dri/renderD128 --device /dev/dri/renderD129 --group-add 993
  --cap-add SYS_NICE --ulimit core=0:0 --ulimit memlock=-1:-1 --ulimit nice=30:30
  -e "CUDA_VISIBLE_DEVICES=$primary_gpu"
  -e 'ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523' -e 'HIP_VISIBLE_DEVICES=0,1'
  --mount "type=volume,src=$build_volume,dst=$build,volume-subpath=$build_subpath,volume-nocopy,readonly"
  --mount "type=bind,src=$artifact_host,dst=$artifact,readonly"
  --mount "type=bind,src=$engram_host,dst=$engram,readonly"
  --mount "type=bind,src=$checkout/$telemetry,dst=/src/$telemetry"
  "$pinned_image" -ec "$launch_check" sh "$pack_instance" "$server_sha" "$instance_format" "$engram" "${server_argv[@]}"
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

umask 077
mkdir -p -- "${incident%/*}" "$checkout/${telemetry%/*}"
mkdir -- "$incident" "$checkout/$telemetry"
python3.11 - "$started" "$pack" "$artifact_sha" "$server_sha" "$pinned_image" "$engram" \
  "$step3_receipt" "$step3_sha" "$gate_decision" "$build_volume" "$build_subpath" "$container" \
  "$launch_container" "${server_argv[@]}" > "$incident/manifest.json" <<'PY'
import json
import sys

(started, pack, artifact_sha, server_sha, image_id, engram, step3, step3_sha, decision,
 volume, subpath, network_container, container, *argv) = sys.argv[1:]
json.dump({
    "start_time_utc": started,
    "pack": pack,
    "artifact_path": argv[1],
    "artifact_sha256": artifact_sha,
    "server_sha256": server_sha,
    "image_id": image_id,
    "build_volume": volume,
    "build_subpath": subpath,
    "network_container": network_container,
    "launch_container": container,
    "engram_path": engram,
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
printf 'Private incident capture: %s\n' "$incident" >&2
exec "${docker_argv[@]}" > "$incident/request.jsonl" 2> "$incident/console.log"
