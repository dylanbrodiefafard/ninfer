#!/usr/bin/env bash
# Launch one selected 1214 pack. Preflight only inspects files and existing containers.
set -euo pipefail

usage() {
  printf 'Usage: %s --pack <campaign-id> (--dry-run|--execute) [--build deepseek-1214-anon-mailbox|deepseek-1214-release-next|deepseek-1214-next-typed|deepseek-1214-c4-v9k|deepseek-1214-c4-v9|deepseek-1214-c4-v8|deepseek-1214-c4-v7|deepseek-1214-c4-vq4|deepseek-1214-c4-server|deepseek-main-cand1222|deepseek-main-next|deepseek-main|deepseek-1214-max-c2] [--allow-rollback] [--accept-gate-status] [--yes]\n' "$0"
  printf '       %s --rollback-network (--dry-run|--execute)\n' "$0"
  cat <<'HELP'

Manual cutover: disable any legacy start jobs, stop any legacy server, and drain
active and queued GPU jobs. If the old builder still owns the ninfer alias,
execute shows the exact disconnect command and asks before removing its entire
proxy endpoint. --yes skips only that confirmation; dry run never disconnects.

Production defaults to the deepseek-main-cand1222 build; each main build needs its own
completed gate. The expert pair split comes from that gate's receipt alone: complete.json of
deepseek_candidate_gate.py names layer-balanced only after its A/B passed. To undo a balanced
split, run that gate with --keep-ranked and its unfinished parts, or start an older build. --allow-rollback permits a
lineage exception after printing the missing commits; it does not waive build or gate pins.
A dry run can preview a pending main gate or an occupied proxy without changing either.

A pack qualified by deepseek_pack_gate.py starts with the build it was tested on, --build deepseek-1214-anon-mailbox, deepseek-1214-release-next, deepseek-1214-next-typed, deepseek-1214-c4-v9k, deepseek-1214-c4-v9, deepseek-1214-c4-v8, deepseek-1214-c4-v7 or deepseek-1214-c4-server. Its receipt
out/tmp-prod/deepseek-pack-gate/<pack>/complete.json supplies every pin, the pair split,
--expert-primary-pins and, for a pack that needs it, --expert-helper-margin (c4-v9 and later only), and the file of --expert-placement-counts (release-next and anon-mailbox only), all as tested; without it, or with another pack or server, nothing starts.
A receipt that leaves out a measured part, or whose coding score is clearly worse or unknown, also needs
--accept-gate-status; the reason goes into the manifest.
For anon-mailbox the receipt also says whether ROCr keeps its own host buffers in driver memory, which the
kernel cannot move or swap. The server starts as it was tested; attempt.json records it.
Back to 03u4n on its previous build, after stopping the container:
     out/tmp-prod/start-deepseek-1214.sh --pack max-1214-protected-03u4n --execute \
       --allow-rollback --accept-gate-status --yes

Stop/restart, or recover after a reboot (manual):
  1. If present: docker stop --time 60 ninfer-serve-1214-prod
     Confirm `docker ps -a --filter name=^/ninfer-serve-1214-prod$` has no row.
  2. After Docker, the model/build storage and the proxy are up, set PACK to the
     chosen campaign ID and run:
     out/tmp-prod/start-deepseek-1214.sh --pack "$PACK" --dry-run
     out/tmp-prod/start-deepseek-1214.sh --pack "$PACK" --execute
     Add --accept-gate-status only after reviewing the displayed gate statuses.
  3. Execute waits for HTTP readiness inside the exact new container before recording
     a deployment. If startup fails, inspect attempt.json and the private console.log.
  4. It then checks that the private client reaches production through the user unit
     ninfer-serve-forward.service. A failed check only warns: the deployment stands.
     The unit resolves the container's address when it starts, so after a restart it can
     still forward to the old one:
     systemctl --user restart ninfer-serve-forward.service

Manual cal1 rollback (from /ssdpool2nvme/local_llm/ninfer-dylan):
  1. Do not launch 1214 again. Stop it if present:
     docker stop --time 60 ninfer-serve-1214-prod
     Require `docker ps -a --filter 'name=^/ninfer-serve-1214-prod$'` to return no row.
     Keep other GPU jobs out. Ensure ninfer-builder-dual-gpu is running without
     a legacy server, and ninfer and 172.20.0.19 are free on proxy or already
     owned by that builder at that address.
  2. If the builder has no proxy endpoint, restore it:
     docker network connect --ip 172.20.0.19 --alias ninfer proxy ninfer-builder-dual-gpu
     Or use --rollback-network --execute (preview with --rollback-network --dry-run).
     The helper refuses any existing builder proxy attachment. If it is already
     correct, skip this step; if it differs, disconnect only the builder's proxy
     endpoint first. Do not displace an unrelated alias or address owner.
  3. DEEPSEEK_SERVE_INCIDENT_LOG=off bash out/tmp-prod/start-clientlog-2026-12-16.sh
  4. Require HTTP 200 through the proxy network's alias, not host loopback. This uses the
     builder's local image in a throwaway container:
     docker run --rm --pull never --network proxy --entrypoint python3 \
       "$(docker inspect -f '{{.Image}}' ninfer-builder-dual-gpu)" \
       -c 'import urllib.request as u; print(u.urlopen("http://ninfer:8002/health", timeout=5).status)'
  5. Point the private client's forward at the builder. The user unit
     ninfer-serve-forward.service targets the container ninfer-serve-1214-prod on the
     proxy network, so the VM has no server until this is done:
     systemctl --user edit --full ninfer-serve-forward.service
       (in ExecStart, replace ninfer-serve-1214-prod with ninfer-builder-dual-gpu)
     systemctl --user restart ninfer-serve-forward.service
     ssh -o BatchMode=yes -o ConnectTimeout=5 user@192.0.2.1 \
       curl -fsS --max-time 5 http://127.0.0.1:8081/health
     Change the name back before the next 1214 start.

Execution rehashes the read-only pack, Engram and server before loading the model
(about 224 GB total for 03u4n/03n; allow roughly 2½ minutes for hashing alone).
Follow the printed console.log path for each input's size and elapsed hash time.
Dry run does not read the large files in full or take GPU locks.
Do not modify deployed inputs in place or unlink/replace the GPU lock files
while production or qualification is active.
HELP
}

if [[ $# == 1 && $1 == --help ]]; then
  usage
  exit 0
fi
usage_error() { usage >&2; exit 2; }

accept=false
yes=false
rollback=false
rocr_env=()
allow_rollback=()
build_choice=
case ${1-} in
  --rollback-network)
    [[ $# == 2 ]] || usage_error
    rollback=true
    mode=$2
    ;;
  --pack)
    [[ $# -ge 3 && $2 =~ ^[a-z0-9][a-z0-9-]*$ ]] || usage_error
    pack=$2
    mode=$3
    shift 3
    while (($#)); do
      case $1 in
        --accept-gate-status) [[ $accept == false ]] || usage_error; accept=true ;;
        --yes) [[ $yes == false ]] || usage_error; yes=true ;;
        --allow-rollback) ((${#allow_rollback[@]} == 0)) || usage_error; allow_rollback=("$1") ;;
        --build)
          [[ -z $build_choice && ${2-} =~ ^(deepseek-1214-anon-mailbox|deepseek-1214-release-next|deepseek-1214-next-typed|deepseek-1214-c4-v9k|deepseek-1214-c4-v9|deepseek-1214-c4-v8|deepseek-1214-c4-v7|deepseek-1214-c4-vq4|deepseek-1214-c4-server|deepseek-main-cand1222|deepseek-main-next|deepseek-main|deepseek-1214-max-c2)$ ]] || usage_error
          build_choice=$2; shift ;;
        *) usage_error ;;
      esac
      shift
    done
    ;;
  *) usage_error ;;
esac
[[ $mode == --dry-run || $mode == --execute ]] || usage_error

checkout=/ssdpool2nvme/local_llm/ninfer-dylan
legacy_container=ninfer-builder-dual-gpu
launch_container=ninfer-serve-1214-prod
proxy_network=proxy
proxy_alias=ninfer
legacy_proxy_ip=172.20.0.19
build_reader=ninfer-builder-dylan
port=8002
build_volume=ninfer-dylan-varwidth-build
build_subpath=${build_choice:-deepseek-main-cand1222}
# The served context limit, and the one that the build's gate must have run with. They differ only
# for deepseek-main-next: its gate ran at 262144, and the owner accepted the larger limit for it on
# 2026-12-21, because its server code already served 1M-token prompts on 2026-12-17.
case $build_subpath in
  deepseek-1214-anon-mailbox | deepseek-1214-release-next | deepseek-1214-next-typed | deepseek-1214-c4-v9k | deepseek-1214-c4-v9 | deepseek-1214-c4-v8 | deepseek-1214-c4-v7 | deepseek-1214-c4-vq4 | deepseek-1214-c4-server | deepseek-main-cand1222) max_context=409600 gate_context=409600 ;;
  deepseek-main-next) max_context=409600 gate_context=262144 ;;
  *) max_context=262144 gate_context=262144 ;;
esac
pack_gate_build=/build/deepseek-1214-max-c2
build="/build/$build_subpath"
server="$build/apps/ninfer-serve"
engram=/ai/deepseek-v4.1-flash-1214-ninfer/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin
engram_host="/home/battlefront$engram"
# Full table SHA-256 of the unchanged Engram instance sealed by 03u4n 4b.
engram_sha=321a822ed5c54a3ad7907d3234187ff614ea698599111d772d50db14ce881757
incident_root=/home/battlefront/ai/deepseek-1214-calib/private/prod-incidents
queue_lock=/tmp/ninfer-gpu-queue.lock
gpu_lock=/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock
primary_gpu=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810

vm_check=(
  timeout 20 ssh -n -o BatchMode=yes -o ConnectTimeout=5 user@192.0.2.1
  curl -fsS --max-time 5 -o /dev/null http://127.0.0.1:8081/health
)

fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }

# The private client reaches production through a separate user unit, which may still be reconnecting.
# Its state never changes the outcome of a start that is already ready.
check_vm() {
  local attempt
  for attempt in 1 2 3; do
    if "${vm_check[@]}"; then
      printf 'private client reaches production.\n'
      return 0
    fi
    [[ $attempt == 3 ]] || sleep 5
  done
  printf 'WARNING: production is ready, but the private client cannot reach it on 127.0.0.1:8081.\n' >&2
  printf 'WARNING: check ninfer-serve-forward.service: it must target %s; then run\n' "$launch_container" >&2
  printf 'WARNING:   systemctl --user restart ninfer-serve-forward.service\n' >&2
}

check_companion() {
  local companion
  companion=$(docker ps -aq --filter "name=^/${launch_container}$") || fail 'cannot check the production container name'
  [[ -z $companion ]] || fail "$launch_container already exists; nothing was stopped"
}

check_legacy() {
  local processes
  legacy=$(docker ps -q --filter "name=^/${legacy_container}$") || fail 'cannot check legacy container'
  if [[ -n $legacy ]]; then
    processes=$(docker top "$legacy" -eo pid,comm) || fail "cannot inspect processes in $legacy_container"
    if grep -Eq '[[:blank:]]ninfer-serve[[:blank:]]*$' <<< "$processes"; then
      fail "ninfer-serve is already running in $legacy_container; nothing was stopped"
    fi
  fi
}

inspect_proxy() {
  local endpoints rows line owner ip name
  local -a endpoint_ids endpoint
  builder_alias=false
  endpoints=$(docker network inspect -f '{{range $id, $endpoint := .Containers}}{{println $id}}{{end}}' "$proxy_network") ||
    fail "cannot inspect Docker network $proxy_network"
  [[ -n $endpoints ]] || return 0
  mapfile -t endpoint_ids <<< "$endpoints"
  rows=$(docker container inspect -f '{{.Name}} {{with index .NetworkSettings.Networks "proxy"}}{{.IPAddress}}{{range .DNSNames}} {{.}}{{end}}{{end}}' \
    "${endpoint_ids[@]}") || fail "cannot inspect endpoints on $proxy_network"
  while read -r line; do
    read -r -a endpoint <<< "$line"
    owner=${endpoint[0]}
    ip=${endpoint[1]-}
    if [[ $owner == "/$legacy_container" ]]; then
      [[ $rollback == false ]] || fail "$legacy_container is already attached to $proxy_network"
    elif [[ $rollback == true && $ip == "$legacy_proxy_ip" ]]; then
      fail "$owner already uses $legacy_proxy_ip on $proxy_network"
    fi
    for name in "${endpoint[@]:2}"; do
      [[ ${name,,} == "$proxy_alias" ]] || continue
      [[ $owner == "/$legacy_container" ]] || fail "$owner already owns $proxy_alias on $proxy_network"
      builder_alias=true
    done
  done <<< "$rows"
}

print_command() {
  printf '%q' "$1"
  shift
  printf ' %q' "$@"
  printf '\n'
}

if [[ $rollback == true ]]; then
  check_companion
  inspect_proxy
  check_legacy
  [[ -n $legacy ]] || fail "$legacy_container must already be running"
  connect=(docker network connect --ip "$legacy_proxy_ip" --alias "$proxy_alias" "$proxy_network" "$legacy_container")
  print_command "${connect[@]}"
  [[ $mode == --execute ]] || exit 0
  exec "${connect[@]}"
fi

check_gpu_locks() {
  python3.11 - "$queue_lock" "$gpu_lock" <<'PY'
import os
import sys
from pathlib import Path


paths = {}
for arg in sys.argv[1:]:
    path = Path(arg)
    try:
        info = path.stat()
    except FileNotFoundError:
        continue  # /tmp can be empty after a reboot.
    paths[(os.major(info.st_dev), os.minor(info.st_dev), info.st_ino)] = path

# Match host inodes even if the holder opened a bind mount or another path.
# A blocked flock has an extra '->' field and is not a holder.
busy = False
with open("/proc/locks", encoding="ascii") as locks:
    for line in locks:
        fields = line.split()
        if fields[1] != "FLOCK":
            continue
        pid = fields[4]
        major, minor, inode = fields[5].split(":")
        path = paths.get((int(major, 16), int(minor, 16), int(inode)))
        if path is None:
            continue
        try:
            command = Path(f"/proc/{pid}/comm").read_text(errors="replace").strip()
        except OSError:
            command = "unavailable"
        print(f"ERROR: {path} held by PID {pid} ({command})", file=sys.stderr)
        busy = True
sys.exit(busy)
PY
}

if [[ $mode == --execute ]]; then
  check_gpu_locks || fail 'GPU lock preflight failed; nothing was launched'
fi

pack_dir="deepseek-1214-packs/$pack/step2"
artifact="/models/$pack_dir/superset.ninfer"
artifact_host="$checkout$artifact"
run="$checkout/out/worktrees/deepseek-1214-max-c2/out/tmp-vw/runs/max-$pack"
primary_pins=()
helper_margin=()
placement_counts=()
counts_mount=()
# Equal limits forbid the kernel to swap any of the server out, such as the unpinned Engram rows. The
# server needs about 15 GB of the 64; page cache counts too, but the kernel reclaims it at the limit.
# deepseek_pack_gate.py runs its server parts with the same limits.
memory_limit=()
[[ $build_subpath != deepseek-1214-@(anon-mailbox|release-next) ]] || memory_limit=(--memory 64g --memory-swap 64g)

# A pack of deepseek_pack_gate.py: one receipt pins the pack, server, image, split and pins together.
pack_receipt="$checkout/out/tmp-prod/deepseek-pack-gate/$pack/complete.json"
[[ $build_subpath != deepseek-1214-@(anon-mailbox|release-next|next-typed) ]] ||
  pack_receipt="$checkout/out/tmp-prod/$build_subpath-packs/$pack/complete.json"
read_pack_receipt() {
  [[ -f $pack_receipt ]] || fail "no complete pack gate receipt: $pack_receipt"
  python3.11 - "$pack_receipt" "$pack" "$engram_sha" "$max_context" "$build_subpath" <<'PY'
import hashlib
import json
import re
import sys
from pathlib import Path

path, pack, engram, context, build = sys.argv[1:]
raw = Path(path).read_bytes()
receipt = json.loads(raw)
expected = {"status": "complete", "pack": pack, "engram_sha256": engram, "max_context": int(context)}
wrong = [key for key, value in expected.items() if receipt.get(key) != value]
wrong += [
    key
    for key, pattern in {
        "artifact_sha256": "[0-9a-f]{64}",
        "release_sha256": "[0-9a-f]{64}",
        "image": "sha256:[0-9a-f]{64}",
        "source_revision": "[0-9a-f]{40}",
        "expert_pair_split": "ranked|layer-balanced",
        "expert_primary_pins": "auto|none",
    }.items()
    if not re.fullmatch(pattern, str(receipt.get(key)))
]
margin = receipt.get("helper_margin_mib", 512)  # Older gates have no other margin.
if margin not in (128, 512) or margin != 512 and build not in (
    "deepseek-1214-c4-v9", "deepseek-1214-c4-v9k", "deepseek-1214-next-typed", "deepseek-1214-release-next", "deepseek-1214-anon-mailbox"
):
    wrong.append(f"helper_margin_mib {margin} on {build}")
counts = receipt.get("placement_counts") or {"path": "", "sha256": "compiled"}
if counts["path"] and build not in ("deepseek-1214-release-next", "deepseek-1214-anon-mailbox"):
    wrong.append(f"placement_counts on {build}")
elif counts["path"] and (
    not Path(counts["path"]).is_file()
    or hashlib.sha256(Path(counts["path"]).read_bytes()).hexdigest() != counts["sha256"]
):
    wrong.append(f"placement_counts {counts['path']}")
# Only this build's gates test the setting, and its receipt must say with which one.
rocr = receipt.get("rocr_driver_memory", False)
if not isinstance(rocr, bool) or build != "deepseek-1214-anon-mailbox" and rocr or build == "deepseek-1214-anon-mailbox" and "rocr_driver_memory" not in receipt:
    wrong.append(f"rocr_driver_memory on {build}")
parts = Path(path).parent
blocking = {"correct", "startup", "longctx", "server"}
measured = {"speed", "coding", "turns", "leaks", "replies", "starts"}
present, missing = set(receipt.get("parts") or {}), set(receipt.get("missing_parts") or [])
if not blocking <= present or present | missing != blocking | measured or present & missing:
    wrong.append("the list of parts")
if missing and not receipt.get("missing_reason"):
    wrong.append("missing_reason")
wrong += [
    f"part {name}"
    for name, digest in (receipt.get("parts") or {"": None}).items()
    if not (parts / f"{name}.json").is_file()
    or hashlib.sha256((parts / f"{name}.json").read_bytes()).hexdigest() != digest
]
if wrong:
    sys.exit(f"Pack gate receipt {path} does not match: {', '.join(wrong)}")
decision = {"pack_gate": path, "coding_clearly_worse": receipt.get("coding_clearly_worse"),
            "missing_parts": sorted(missing), "missing_reason": receipt.get("missing_reason")}
flagged = bool(missing) or receipt.get("coding_clearly_worse") is not False
if missing:
    print(f"The gate receipt leaves out: {', '.join(sorted(missing))}"
          f" ({receipt['missing_reason']})", file=sys.stderr)
print(receipt["release_sha256"], receipt["image"], receipt["artifact_sha256"], path,
      hashlib.sha256(raw).hexdigest(), "true" if flagged else "false", json.dumps(decision),
      receipt["source_revision"], receipt["expert_pair_split"], receipt["expert_primary_pins"],
      margin, counts["sha256"], counts["path"], "driver" if rocr else "default", sep="\n")
PY
}

if [[ $build_subpath == deepseek-1214-@(anon-mailbox|release-next|next-typed|c4-v9k|c4-v9|c4-v8|c4-v7|c4-vq4|c4-server) ]]; then
  bindings=$(read_pack_receipt) || fail 'the pack gate receipt does not admit this start'
  if [[ ! -f $artifact_host ]]; then
    artifact="/models/deepseek-1214-packs/$pack/superset.ninfer"
    artifact_host="$checkout$artifact"
  fi
else
bindings=$(python3.11 - "$run" "$artifact_host" "$pack_gate_build" "$accept" <<'PY'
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
fi
mapfile -t pins <<< "$bindings"
server_sha=${pins[0]}
pinned_image=${pins[1]}
artifact_sha=${pins[2]}
step3_receipt=${pins[3]}
step3_sha=${pins[4]}
gates_non_passing=${pins[5]}
gate_decision=${pins[6]}
# The max-c2 receipt continues to pin the qualified pack and image. For main, the separate
# Engine/served campaign binds the replacement executable to those same inputs.
legacy_server_sha=$server_sha
if [[ $build == "$pack_gate_build" ]]; then
  [[ $server_sha == 50f515b7624b66af6febc906827fb9f0c7bc7e9801ccd29096261ad7469df097 ]] ||
    fail 'no source revision mapping for that max-c2 binary'
  revision=5bda55aba93f0ae1134a6a2dfb6a8e5cb7c51301
else
  identity=$(docker exec "$build_reader" sh -ec 'test -x "$1/apps/ninfer-serve"; cat "$1/source-revision"' sh "$build") ||
    fail 'cannot read the main build identity'
  [[ $identity =~ ^([0-9a-f]{40})\ ([0-9a-f]{64})$ ]] || fail 'invalid main build identity'
  revision=${BASH_REMATCH[1]}
  revision_server_sha=${BASH_REMATCH[2]}
fi
lineage=(python3.11 "$(dirname -- "$0")/deepseek_main_lineage.py" "$checkout" "$incident_root" "$revision" "${allow_rollback[@]}")
source_revision=$("${lineage[@]}") || fail 'source lineage preflight failed'
printf 'Source revision: %s\n' "$source_revision"

# Older builds do not know the split option, and their receipts do not name a split.
pair_split=()
if [[ $mode == --dry-run || $build != "$pack_gate_build" ]]; then
  docker inspect -f '{{range .Mounts}}{{if and (eq .Destination "/build") (eq .Type "volume")}}{{println .Name}}{{end}}{{end}}' \
    "$build_reader" | grep -Fxq "$build_volume" || fail "$build_reader does not expose $build_volume at /build"
  actual=$(docker exec "$build_reader" sh -ec 'test -x "$1"; sha256sum -- "$1"' sh "$server") ||
    fail 'cannot read the server from the build volume'
  if [[ $build == "$pack_gate_build" ]]; then
    [[ ${actual%% *} == "$server_sha" ]] || fail "server SHA-256 does not match $server_sha"
  else
    server_sha=${actual%% *}
    [[ $server_sha == "$revision_server_sha" ]] || fail 'main server SHA-256 differs from its build identity'
  fi
  if [[ $build_subpath == deepseek-1214-@(anon-mailbox|release-next|next-typed|c4-v9k|c4-v9|c4-v8|c4-v7|c4-vq4|c4-server) ]]; then
    [[ $server_sha == "${pins[0]}" && $source_revision == "${pins[7]}" ]] ||
      fail 'the pack gate ran another server than this build'
    pair_split=(--expert-pair-split "${pins[8]}")
    [[ ${pins[9]} == auto ]] || primary_pins=(--expert-primary-pins "${pins[9]}")
    [[ ${pins[10]} == 512 ]] || helper_margin=(--expert-helper-margin "${pins[10]}")
    [[ ${pins[13]} != driver ]] || rocr_env=(-e HSA_USE_SVM=0 -e HSA_USERPTR_FOR_PAGED_MEM=0)
    if [[ ${pins[11]} != compiled ]]; then
      # The path that the pack gate used, which the option also names.
      placement_counts=(--expert-placement-counts "${pins[11]}:/packs/placement-counts.txt")
      counts_mount=(--mount "type=bind,src=${pins[12]},dst=/packs/placement-counts.txt,readonly")
    fi
    printf 'Pack gate receipt: %s\nExpert pair split: %s\nPrimary pins: %s\nHelper margin: %s MiB\nPlacement counts: %s %s\nROCr host memory: %s\n' \
      "$pack_receipt" "${pins[8]}" "${pins[9]}" "${pins[10]}" "${pins[11]}" "${pins[12]}" "${pins[13]}"
  elif [[ $build != "$pack_gate_build" ]]; then
    release_gate="$checkout/out/tmp-prod/$build_subpath-gate/complete.json"
    if [[ ! -f $release_gate && $mode == --dry-run ]]; then
      printf 'Main release gate pending: %s (execute will refuse).\n' "$release_gate"
    else
      jq -e --arg revision "$source_revision" --arg server "$server_sha" \
        --arg old "$legacy_server_sha" --arg pack "$artifact_sha" --arg engram "$engram_sha" \
        --arg image "$pinned_image" --arg context "$gate_context" \
        '.status == "complete" and .source_revision == $revision and .release_sha256 == $server
         and .production_sha256 == $old and .artifact_sha256 == $pack and .engram_sha256 == $engram
         and .image == $image and .argv[(.argv | index("--max-context")) + 1] == $context' "$release_gate" >/dev/null || fail 'no matching completed main release gate'
      printf 'Main release gate receipt: %s\n' "$release_gate"
      split=$(jq -r '.expert_pair_split // "ranked"' "$release_gate") || fail 'cannot read the gate receipt'
      case $split in
        ranked) ;;
        layer-balanced) pair_split=(--expert-pair-split layer-balanced) ;;
        *) fail "unknown expert pair split in the gate receipt: $split" ;;
      esac
      printf 'Expert pair split: %s\n' "$split"
      [[ $max_context == "$gate_context" ]] ||
        printf 'Context limit: serving %s; the gate ran at %s (accepted by the owner).\n' "$max_context" "$gate_context"
    fi
  fi
  printf 'Server SHA-256: %s\n' "$server_sha"
fi

builder_alias=false
if [[ $mode == --execute ]]; then
  check_legacy
  check_companion
  inspect_proxy
elif [[ -z $(docker ps -q --filter "name=^/${launch_container}$") ]]; then
  inspect_proxy
else
  printf 'Production is running; preview only. Execute will refuse until it is stopped.\n'
fi
disconnect=(docker network disconnect "$proxy_network" "$legacy_container")
if [[ $builder_alias == true && $mode == --dry-run ]]; then
  printf 'Cutover command: ' >&2
  print_command "${disconnect[@]}" >&2
fi

[[ -f $artifact_host && -s $artifact_host && -r $artifact_host ]] || fail "pack missing or unreadable: $artifact_host"
[[ -f $engram_host && -s $engram_host && -r $engram_host ]] || fail "1214 Engram table missing or unreadable: $engram_host"
docker image inspect -f 'Launch image: {{.Id}}' "$pinned_image" || fail 'pinned launch image is not local'

started=$(date -u '+%Y-%m-%dT%H:%M:%S.%NZ')
start_id="$pack/${started//:/}-${artifact_sha:0:12}"
incident="$incident_root/$start_id"
telemetry="out/serve/deepseek-1214/$start_id"
server_argv=(
  "$server" "$artifact" --expert-profile decomp
  --ngram-table "$engram" --ngram-ram-capacity 4096
  --expert-helper-pci 0000:03:00.0 --expert-helper-pci 0000:16:00.0 --expert-residency static
  "${pair_split[@]}" "${primary_pins[@]}" "${helper_margin[@]}" "${placement_counts[@]}"
  --spec dspark --adaptive-draft --prefill-mode replay
  --expert-route-profile "/src/$telemetry/deepseek-expert-route-profile.json"
  --speculation-log "/src/$telemetry/deepseek-speculation.jsonl"
  --host 0.0.0.0 --port "$port" --model-id deepseek
  --max-concurrency 16 --max-context "$max_context" --kv-capacity 2970000
  --kv-ram-capacity 6144 --kv-ram-system-prompts 48
  --default-thinking-token-budget 8192 --pending-timeout-ms 900000 --default-max-tokens 32768
  --temperature 1.0 --top-p 1.0 --no-p-less-sampling
  --request-log-jsonl /dev/fd/3
)
# Hash the files in the server's namespace. The single-file model mounts and open
# executable descriptor keep atomic host replacements from changing what is served.
launch_entry=$(cat <<'SH'
exec >>/incident/console.log 2>&1 3>>/incident/request.jsonl
# Keep the acquiring PID through server exec so host lock diagnostics name the live holder.
exec flock -n -F --verbose /locks/gpu-queue flock -n -F --verbose /locks/gpu /bin/sh -ec "$@"
SH
)
launch_check=$(cat <<'SH'
fail() { printf 'ERROR: %s\n' "$*" >&2; exit 1; }
pack_sha=$1; table_sha=$2; binary_sha=$3; table=$4; shift 4
format='%s:%d:%i:%y:%z'
verify() {
  before=$(stat -Lc "$format" -- "$2") || return 1
  started=$(date +%s) || return 1
  actual=$(openssl dgst -sha256 -r < "$2") || return 1
  [ "${actual%% *}" = "$3" ] || fail "Mounted $1 SHA-256 does not match its pin"
  [ "$(stat -Lc "$format" -- "$2")" = "$before" ] || fail "Mounted $1 changed during hashing"
  finished=$(date +%s) || return 1
  printf 'Mounted %s SHA-256 PASS: %s bytes in %s s\n' "$1" "${before%%:*}" "$((finished - started))"
}
exec 7<"$1"
test -x /proc/self/fd/7 || fail 'Pinned server is not executable'
printf 'Rehashing mounted pack, Engram and server before startup.\n'
# The large files are on separate storage; hash them concurrently.
verify Engram "$table" "$table_sha" &
table_pid=$!
verify pack "$2" "$pack_sha" &
pack_pid=$!
verify server /proc/self/fd/7 "$binary_sha" || fail 'server verification failed'
wait "$table_pid" || fail 'Engram verification failed'
wait "$pack_pid" || fail 'pack verification failed'
printf 'Mounted file SHA-256 checks passed; starting server.\n'
exec nice -n -10 /bin/bash -c 'exec -a "$0" /proc/self/fd/7 "$@"' "$@"
SH
)
docker_argv=(
  docker run --detach --rm --init --log-driver none --pull=never --name "$launch_container"
  --network "$proxy_network" --network-alias "$proxy_alias" --entrypoint /bin/sh --workdir /src
  --device "nvidia.com/gpu=$primary_gpu" --device /dev/kfd
  --device /dev/dri/renderD128 --device /dev/dri/renderD129 --group-add 993
  "${memory_limit[@]}"
  --cap-add SYS_NICE --ulimit core=0:0 --ulimit memlock=-1:-1 --ulimit nice=30:30
  -e "CUDA_VISIBLE_DEVICES=$primary_gpu"
  -e 'ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523' -e 'HIP_VISIBLE_DEVICES=0,1'
  "${rocr_env[@]}"
  --mount "type=volume,src=$build_volume,dst=$build,volume-subpath=$build_subpath,volume-nocopy,readonly"
  --mount "type=bind,src=$artifact_host,dst=$artifact,readonly"
  --mount "type=bind,src=$engram_host,dst=$engram,readonly"
  "${counts_mount[@]}"
  --mount "type=bind,src=$queue_lock,dst=/locks/gpu-queue,readonly"
  --mount "type=bind,src=$gpu_lock,dst=/locks/gpu,readonly"
  --mount "type=bind,src=$incident/console.log,dst=/incident/console.log"
  --mount "type=bind,src=$incident/request.jsonl,dst=/incident/request.jsonl"
  --mount "type=bind,src=$checkout/$telemetry,dst=/src/$telemetry"
  "$pinned_image" -ec "$launch_entry" sh "$launch_check" sh "$artifact_sha" "$engram_sha" "$server_sha" "$engram" "${server_argv[@]}"
)

if [[ $mode == --dry-run ]]; then
  printf 'Docker argv: '; printf '%q ' "${docker_argv[@]}"; printf '\n'
  printf 'Incident files: %s/{request.jsonl,console.log,attempt.json,manifest.json}\n' "$incident"
  printf 'Manifest gate decision: %s\n' "$gate_decision"
  printf 'private client check after readiness: '; print_command "${vm_check[@]}"
fi
if [[ $gates_non_passing == true && $accept != true ]]; then
  fail 'review the non-passing gate statuses and use --accept-gate-status to proceed'
fi
if [[ $mode == --dry-run ]]; then
  printf 'Dry run PASS; nothing launched.\n'
  exit 0
fi

if [[ $builder_alias == true ]]; then
  printf 'Cutover command: ' >&2
  print_command "${disconnect[@]}" >&2
  if [[ $yes == false ]]; then
    [[ -t 0 ]] || fail 'interactive confirmation required for proxy cutover (or use --yes)'
    printf 'Disconnect the builder proxy endpoint and launch 1214? [y/N] ' >&2
    read -r answer && [[ ${answer,,} == y || ${answer,,} == yes ]] || fail 'cutover cancelled'
  fi
fi
# Check again after preflight and any prompt. The wrapper still acquires the locks
# itself so they survive client exit and a competitor cannot race into GPU use.
check_gpu_locks || fail 'GPU lock preflight failed; nothing was launched'
"${lineage[@]}" >/dev/null || fail 'source lineage changed during preflight'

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
  "$proxy_alias" "$launch_container" "$source_revision" "${allow_rollback[0]:-}" "${#rocr_env[@]}" "${server_argv[@]}" \
  > "$incident/attempt.tmp" <<'PY'
import json
import sys

(started, pack, artifact_sha, server_sha, image_id, engram, engram_sha, step3, step3_sha,
 decision, volume, subpath, network, alias, container, source_revision, rollback, rocr_env, *argv) = sys.argv[1:]
json.dump({
    "start_time_utc": started,
    "pack": pack,
    "artifact_path": argv[1],
    "artifact_sha256": artifact_sha,
    "server_sha256": server_sha,
    "image_id": image_id,
    "build_volume": volume,
    "build_subpath": subpath,
    "source_revision": source_revision,
    "lineage_override": bool(rollback),
    "rocr_driver_memory": rocr_env != "0",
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
mv -T -- "$incident/attempt.tmp" "$incident/attempt.json"
if [[ $builder_alias == true ]]; then
  "${disconnect[@]}" || fail 'could not disconnect the builder proxy endpoint; nothing was launched'
fi
printf 'Startup and hash progress: %s/console.log\n' "$incident" >&2
container_id=$("${docker_argv[@]}") || fail "could not launch; attempt recorded in $incident"
[[ $container_id =~ ^[0-9a-f]{64}$ ]] || fail 'unexpected container ID; no deployment recorded'
printf 'Waiting for readiness of %s\n' "$container_id" >&2
ready_deadline=$((SECONDS + 900))
while ((SECONDS < ready_deadline)); do
  [[ $(docker inspect -f '{{.State.Running}}' "$container_id") == true ]] ||
    fail "server exited before readiness; attempt recorded in $incident"
  if docker exec "$container_id" python3 -c '
import http.client
import sys

try:
    connection = http.client.HTTPConnection("127.0.0.1", int(sys.argv[1]), timeout=2)
    connection.request("GET", "/health")
    ready = connection.getresponse().status == 200
    connection.close()
except (OSError, http.client.HTTPException):
    ready = False
sys.exit(not ready)
' "$port"; then
    ready_time=$(date -u '+%Y-%m-%dT%H:%M:%S.%NZ')
    jq --arg time "$ready_time" --arg cid "$container_id" \
      '. + {ready_time_utc: $time, container_id: $cid}' \
      "$incident/attempt.json" > "$incident/manifest.tmp"
    mv -T -- "$incident/manifest.tmp" "$incident/manifest.json"
    printf 'Ready deployment: %s/manifest.json\n' "$incident"
    check_vm
    exit 0
  fi
  sleep 2
done
fail "readiness timed out; attempt recorded in $incident"
