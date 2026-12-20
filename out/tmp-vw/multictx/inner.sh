#!/bin/bash
# One arm under both GPU locks (started by run_arm.sh through setsid, so this shell leads its own
# session and process group; every child inherits the lock descriptors and stays in the group).
#   1. 5 s of continuous idle, by timestamps with no sample gap above 2 s, on the serving 5090
#      (by UUID) and both R9700s; a failed query is not idle.
#   2. Host MemAvailable >= 25 GiB at admission (4b's floor).
#   3. cmd.py checks the private root before anything is written, then writes the docker command
#      and the cidfile path (the container's immutable ID).
#   4. The container runs; one watchdog stops it below 20 GiB MemAvailable or at the 4.5 h cap and
#      keeps re-issuing stop/kill every 30 s until the container exits.
#   5. Teardown: the container must be absent by name and by ID, with both docker queries
#      succeeding; until then the locks stay held. Then every other process of this group is
#      terminated and verified gone, and only then does this shell return and flock unlock.
# Prints status words and counts only.
set -uo pipefail
ROOT=$1; ARM=$2; PROFILE=$3; shift 3
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
UUID=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810
NAME=multictx-$ARM
umask 077
read -r -a STAT < /proc/$$/stat
# Fields after "(comm)": state ppid pgrp; comm is "bash" here, so plain splitting is safe.
[ "${STAT[4]}" = "$$" ] || { echo "not a process-group leader; start through run_arm.sh"; exit 7; }
echo "lock acquired $(date +%T)"

# A sleep without a child process: read with a timeout on a pipe this shell also writes.
exec {NAPFD}<> <(:)
nap() { read -r -t "$1" -u "$NAPFD" _ || true; }
now_ms() { NOW=$(( ${EPOCHREALTIME/./} / 1000 )); }
avail_gib() { awk '/^MemAvailable:/{print int($2/1048576)}' /proc/meminfo; }

sample_idle() {  # 0 idle, 1 busy, 2 query failed
  local apps util h c
  apps=$(nvidia-smi -i "$UUID" --query-compute-apps=pid --format=csv,noheader) || return 2
  util=$(nvidia-smi -i "$UUID" --query-gpu=utilization.gpu --format=csv,noheader,nounits) || return 2
  util=${util//[[:space:]]/}
  read -r h < /sys/bus/pci/devices/0000:03:00.0/gpu_busy_percent || return 2
  read -r c < /sys/bus/pci/devices/0000:16:00.0/gpu_busy_percent || return 2
  [[ $util =~ ^[0-9]+$ && $h =~ ^[0-9]+$ && $c =~ ^[0-9]+$ ]] || return 2
  [ -z "${apps//[[:space:]]/}" ] && [ "$util" -eq 0 ] && [ "$h" -eq 0 ] && [ "$c" -eq 0 ] && return 0
  return 1
}

now_ms; deadline=$((NOW + 900000)); idle_since=""; last=0
while :; do
  sample_idle; state=$?
  now_ms
  if [ $state -eq 0 ]; then
    if [ -z "$idle_since" ] || [ $((NOW - last)) -gt 2000 ]; then idle_since=$NOW; fi
    [ $((NOW - idle_since)) -ge 5000 ] && break
  else
    idle_since=""
    [ $state -eq 2 ] && echo "idle query failed"
  fi
  last=$NOW
  [ "$NOW" -gt "$deadline" ] && { echo "GPUs not idle"; exit 4; }
  nap 1
done
echo "gpus idle $(date +%T)"
avail=$(avail_gib); echo "available_gib=$avail"
[ "$avail" -ge 25 ] || { echo "host RAM below 25 GiB at admission"; exit 3; }

paths=$(python3.11 "$HERE/cmd.py" "$ROOT" "$ARM" "$PROFILE" --name "$NAME" --write "$@") || exit 2
read -r CMD CID <<< "$paths"

container_state() {  # 0 gone, 1 present, 2 query failed
  local found id
  found=$(docker ps -a -q --no-trunc --filter "name=^/${NAME}\$") || return 2
  [ -n "$found" ] && return 1
  if [ -s "$CID" ]; then
    read -r id < "$CID" || return 2
    found=$(docker ps -a -q --no-trunc --filter "id=$id") || return 2
    [ -n "$found" ] && return 1
  fi
  return 0
}
stop_container() {
  docker stop -t 150 "$NAME" >/dev/null 2>&1 || docker kill "$NAME" >/dev/null 2>&1 || true
}
teardown() {  # Returns only when the container is verified absent; the locks stay held until then.
  local i=0
  stop_container
  while :; do
    container_state && return 0
    i=$((i + 1))
    if [ $((i % 6)) -eq 0 ]; then
      docker kill "$NAME" >/dev/null 2>&1; docker rm -f "$NAME" >/dev/null 2>&1
      [ -s "$CID" ] && { read -r id < "$CID" && docker rm -f "$id" >/dev/null 2>&1; }
    fi
    [ $i -eq 60 ] && echo "container removal not verified after 5 min; holding the locks"
    nap 5
  done
}
signal_group() {  # Send $1 to every other process of this process group (builtins only).
  local d line rest
  OTHERS=0
  for d in /proc/[0-9]*; do
    [ "${d#/proc/}" = "$$" ] && continue
    { read -r line < "$d/stat"; } 2>/dev/null || continue
    rest=${line##*) }
    read -r _ _ pgrp _ <<< "$rest"
    if [ "$pgrp" = "$$" ]; then
      OTHERS=$((OTHERS + 1))
      [ -n "$1" ] && kill "-$1" "${d#/proc/}" 2>/dev/null
    fi
  done
}
reap_group() {
  local i
  signal_group TERM
  for ((i = 0; i < 20; i++)); do signal_group ""; [ $OTHERS -eq 0 ] && return 0; nap 0.5; done
  signal_group KILL
  for ((i = 0; i < 20; i++)); do signal_group ""; [ $OTHERS -eq 0 ] && return 0; nap 0.5; done
  return 1
}

container_state; state=$?
[ $state -eq 0 ] || { echo "container name or ID in use, or docker query failed"; exit 5; }
# From here on a signal stops the container instead of ending this shell, so the locks cannot
# be released while it runs.
trap 'echo "signal; stopping"; stop_container' INT TERM HUP
python3 -c "import json,os,sys; c=json.load(open(sys.argv[1])); os.execvp(c[0], c)" "$CMD" &
JOB=$!
(
  start=$SECONDS; stopping=""; last_stop=0
  while kill -0 "$JOB" 2>/dev/null; do
    if [ -z "$stopping" ]; then
      if [ "$(avail_gib)" -lt 20 ]; then echo "host RAM below 20 GiB; stopping"; stopping=1; fi
      if [ $((SECONDS - start)) -ge 16200 ]; then echo "4.5 h cap; stopping"; stopping=1; fi
    fi
    if [ -n "$stopping" ] && [ $((SECONDS - last_stop)) -ge 30 ]; then
      last_stop=$SECONDS; stop_container
    fi
    nap 5
  done
) &
rc=0
while kill -0 "$JOB" 2>/dev/null; do wait "$JOB"; rc=$?; done
teardown
trap '' INT TERM HUP
reap_group || { echo "group processes survive KILL"; exit 8; }
echo "container rc=$rc gone=yes $(date +%T)"
exit $rc
