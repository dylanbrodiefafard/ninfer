#!/usr/bin/env bash
# Launch one receipt-qualified 1214 pack. A dry run checks the live deployment without changing it.
set -euo pipefail

if [[ $# != 3 || $1 != --pack || ! $2 =~ ^[a-z0-9][a-z0-9-]*$ || ( $3 != --dry-run && $3 != --execute ) ]]; then
  printf 'Usage: %s --pack <campaign-id> (--dry-run|--execute)\n' "$0" >&2
  exit 2
fi

pack=$2
mode=$3
checkout=/ssdpool2nvme/local_llm/ninfer-dylan
container=ninfer-builder-dual-gpu
pack_dir="deepseek-1214-packs/$pack/step2"
artifact="/models/$pack_dir/superset.ninfer"
artifact_host="$checkout/models/$pack_dir/superset.ninfer"
run="$checkout/out/worktrees/deepseek-1214-max-c2/out/tmp-vw/runs/max-$pack"
engram=/ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin
incident_root=/home/battlefront/ai/deepseek-1214-calib/private/prod-incidents
queue_lock=/tmp/ninfer-gpu-queue.lock
gpu_lock=/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

if [[ $mode == --execute ]]; then
  # Hold both locks across preflight and foreground docker exec. Never queue another launch.
  exec 8>> "$queue_lock" 9>> "$gpu_lock"
  flock -n 8 || fail 'GPU queue lock is busy or unavailable'
  flock -n 9 || fail 'GPU coordination lock is busy or unavailable'
fi

bindings=$(python3.11 - "$run" "$artifact_host" <<'PY'
import fcntl
import hashlib
import json
import os
import re
import sys
from pathlib import Path


def require(condition, message):
    if not condition:
        raise ValueError(message)


def published(path, record="verdict.record"):
    fd = os.open(path.parent, os.O_RDONLY | os.O_DIRECTORY)
    try:
        fcntl.flock(fd, fcntl.LOCK_SH | fcntl.LOCK_NB)
        raw = path.read_bytes()
        if raw == b"FAIL\n":
            return None, None
        receipt = json.loads(raw)
        if receipt.get("status") != "PASS":
            return None, None
        require(path.samefile(path.with_name(record)), f"unpublished PASS: {path}")
        return receipt, hashlib.sha256(raw).hexdigest()
    finally:
        os.close(fd)


def candidates(run, pattern):
    receipts = []
    for path in sorted(run.glob("step*/verdict")):
        if re.fullmatch(pattern, path.parent.name):
            receipt, digest = published(path)
            if receipt is not None:
                receipts.append((receipt, dict(path=str(path.relative_to(run)), sha256=digest)))
    return receipts


def snapshot(info):
    return [info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns, info.st_ctime_ns]


def check_pack(artifact, expected, sealed_snapshot):
    with artifact.open("rb") as source:
        before = snapshot(os.fstat(source.fileno()))
        if before == sealed_snapshot:
            print("Pack: reusing content receipt for the unchanged sealed file", file=sys.stderr)
        else:
            digest = hashlib.sha256()
            read_bytes = 0
            print(f"Pack: hashing {before[2]} bytes", file=sys.stderr)
            while chunk := source.read(64 << 20):
                digest.update(chunk)
                read_bytes += len(chunk)
                if read_bytes % (4 << 30) == 0:
                    print(f"Pack: hashed {read_bytes}/{before[2]} bytes", file=sys.stderr)
            require(digest.hexdigest() == expected, "deployed pack SHA-256 mismatch")
            print(f"Pack: hashed {read_bytes}/{before[2]} bytes", file=sys.stderr)
        require(before == snapshot(os.fstat(source.fileno())) == snapshot(artifact.stat()),
                "deployed pack changed during verification")


def main():
    run, artifact = map(Path, sys.argv[1:])
    step2, seal_sha = published(artifact.with_name("verdict"), "verdict.pack-record")
    digest = json.loads(artifact.with_name("pack-digest.json").read_bytes())
    sha = digest["sha256"]
    require(re.fullmatch(r"[0-9a-f]{64}", sha), "invalid pack digest")
    require(step2 and step2["supervised"] is True and step2["importance"]["kind"] == "sealed"
            and digest["verdict_sha256"] == seal_sha and digest["artifact"] == step2["artifact"],
            "pack digest does not bind the published step 2 seal")

    numerics = candidates(run, r"step3(?:-attempt-[0-9]+)?")
    releases = candidates(run, r"step4(?:-attempt-[0-9]+)?")
    matching = [(receipt, ref) for receipt, ref in numerics
                if receipt["artifact"] == {"sha256": sha, "snapshot": digest["artifact"]}]
    qualified = [(receipt, ref, release_ref) for receipt, ref in matching
                 for release, release_ref in releases
                 if release.get("numerics") == ref and release.get("artifact") == receipt["artifact"]
                 and release.get("executable") == receipt["executable"]
                 and release.get("leak") and release.get("readouts")]
    require(len(qualified) <= 1, "ambiguous matching 4a PASS receipts")
    if qualified:
        receipt, ref, release_ref = qualified[0]
        release_path = f'{run / release_ref["path"]}'
    else:
        # An unambiguous step 3 pin still lets a blocked dry run print the proposed argv.
        require(len(matching) == 1, "need one selected step 3 PASS matching the pack digest")
        receipt, ref = matching[0]
        release_path = ""

    exe = receipt["executable"]
    build, server_sha, image = exe["build_dir"], exe["server_sha256"], exe["image_id"]
    require(re.fullmatch(r"/build/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*(?:/[a-zA-Z0-9_-][a-zA-Z0-9_.-]*)*", build)
            and re.fullmatch(r"[0-9a-f]{64}", server_sha)
            and re.fullmatch(r"sha256:[0-9a-f]{64}", image), "invalid executable pin")
    check_pack(artifact, sha, digest["artifact"])
    print(build, server_sha, image, sha, run / ref["path"], release_path, sep="\n")


try:
    main()
except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
    sys.exit(f"Receipt preflight: {exc}")
PY
) || fail 'pack or step 3 receipt verification failed'
mapfile -t pins <<< "$bindings"
build=${pins[0]}
server_sha=${pins[1]}
pinned_image=${pins[2]}
artifact_sha=${pins[3]}
step3_receipt=${pins[4]}
release_receipt=${pins[5]:-}
server="$build/apps/ninfer-serve"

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
  --host 0.0.0.0 --port 8002 --model-id deepseek
  --max-concurrency 16 --max-context 262144 --kv-capacity 2970000
  --kv-ram-capacity 6144 --kv-ram-system-prompts 16
  --default-thinking-token-budget 8192 --pending-timeout-ms 900000 --default-max-tokens 32768
  --temperature 1.0 --top-p 1.0 --no-p-less-sampling
  --request-log-jsonl /dev/fd/3
)
# Recovery is enabled by default; the server has only a disable flag. With no TTY, FD 3
# carries only JSONL while both console streams go to Docker's stderr.
docker_argv=(
  docker exec -e CUDA_VISIBLE_DEVICES=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810
  -e 'ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523' -e 'HIP_VISIBLE_DEVICES=0,1'
  "$container" sh -c 'exec 3>&1 1>&2; exec "$@"' sh nice -n -10 "${server_argv[@]}"
)

if [[ $mode == --dry-run ]]; then
  printf 'Docker argv: '; printf '%q ' "${docker_argv[@]}"; printf '\n'
  printf 'Server argv: '; printf '%q ' "${server_argv[@]}"; printf '\n'
  printf 'Incident files: %s/{request.jsonl,console.log,manifest.json}\n' "$incident"
fi
printf 'Step 3 PASS: %s\n' "$step3_receipt"

blocked=0
block() { printf 'BLOCKED: %s\n' "$*" >&2; blocked=1; }
[[ -n $release_receipt ]] || block 'no published final 4a PASS binding this pack and step 3 receipt'

# Do not print process command lines; they are not needed to rule out another server.
check_idle() {
  local status=0
  "$@" >/dev/null || status=$?
  case $status in
    0) block 'another ninfer-serve is running; this launcher will not stop it' ;;
    1) ;;
    *) block "could not check for a running server ($1 exit $status)" ;;
  esac
}
check_idle pgrep -f '/apps/[n]infer-serve( |$)'
check_idle docker exec "$container" pgrep -f '/apps/[n]infer-serve( |$)'

if deployment=$(docker inspect -f '{{.State.Running}} {{.Config.Image}} {{.Image}}' "$container"); then
  read -r running image_name image_id <<< "$deployment"
  [[ $running == true ]] || block "$container is not running"
  [[ $image_id == "$pinned_image" ]] || block "image $image_id does not match $pinned_image"
  proxy=$(docker inspect -f '{{with index .NetworkSettings.Networks "proxy"}}{{.IPAddress}} {{.Aliases}}{{end}}' "$container") ||
    fail 'could not inspect proxy attachment'
  [[ $proxy == '172.20.0.19 [ninfer]' ]] || block 'expected proxy attachment as ninfer/172.20.0.19'
else
  block "could not inspect $container"
fi

if host_instance=$(TZ=UTC stat -Lc '%d:%i:%s:%y:%z' -- "$artifact_host") &&
    container_instance=$(docker exec -e TZ=UTC "$container" stat -Lc '%d:%i:%s:%y:%z' -- "$artifact"); then
  [[ $host_instance == "$container_instance" ]] || block 'container artifact is not the verified host file'
else
  block 'could not verify the mounted pack'
fi
if ! docker exec "$container" test -s "$engram" || ! docker exec "$container" test -r "$engram"; then
  block "1214 Engram table missing or unreadable: $engram"
fi

if docker exec "$container" test -x "$server"; then
  printf 'Hashing server: %s\n' "$server" >&2
  if actual=$(docker exec "$container" sha256sum -- "$server"); then
    [[ ${actual%% *} == "$server_sha" ]] || block "server SHA-256 does not match $server_sha"
  else
    block 'could not hash the server binary'
  fi
else
  block "pinned server is missing or not executable in $container: $server"
fi

(( blocked == 0 )) || exit 1
if [[ $mode == --dry-run ]]; then
  printf 'Dry run PASS; nothing launched.\n'
  exit 0
fi

umask 077
mkdir -p -- "${incident%/*}" "$checkout/${telemetry%/*}"
mkdir -- "$incident" "$checkout/$telemetry"
python3.11 - "$started" "$pack" "$artifact_sha" "$server_sha" "$image_name" "$image_id" \
  "$engram" "$step3_receipt" "$release_receipt" "${server_argv[@]}" > "$incident/manifest.json" <<'PY'
import json
import sys

started, pack, artifact_sha, server_sha, image, image_id, engram, step3, release, *argv = sys.argv[1:]
json.dump({
    "start_time_utc": started,
    "pack": pack,
    "artifact_path": argv[1],
    "artifact_sha256": artifact_sha,
    "server_sha256": server_sha,
    "image": image,
    "image_id": image_id,
    "engram_path": engram,
    "step3_receipt": step3,
    "release_receipt": release,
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
