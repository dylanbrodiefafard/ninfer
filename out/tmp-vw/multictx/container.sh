# shellcheck shell=bash
# Docker lifecycle for an arm. NAME and CID identify the container; nap is owned by inner.sh.

docker_bounded() {
  local seconds=$1
  shift
  timeout --foreground --kill-after=1s "${seconds}s" docker "$@"
}

container_id() {
  ID=
  if [ -s "$CID" ]; then
    # Docker writes 64 hex digits without a newline. read would fail at that EOF.
    ID=$(< "$CID") || return 1
    [[ $ID =~ ^[0-9a-f]{64}$ ]] || return 1
  fi
}

container_state() {  # 0 absent, 1 present, 2 verification failed
  local found ID
  container_id || return 2
  found=$(docker_bounded 5 ps -a -q --no-trunc --filter "name=^/${NAME}\$") || return 2
  [ -n "$found" ] && return 1
  if [ -n "$ID" ]; then
    found=$(docker_bounded 5 ps -a -q --no-trunc --filter "id=$ID") || return 2
    [ -n "$found" ] && return 1
  fi
  return 0
}

stop_container() {
  docker_bounded 155 stop -t 150 "$NAME" >/dev/null 2>&1 ||
    docker_bounded 5 kill "$NAME" >/dev/null 2>&1 || true
}

teardown() {
  local ID i state
  container_state; state=$?
  [ "$state" -eq 0 ] && return 0
  [ "$state" -eq 1 ] && stop_container
  for ((i = 0; i < 5; i++)); do
    container_state && return 0
    docker_bounded 5 rm -f "$NAME" >/dev/null 2>&1 || true
    if container_id && [ -n "$ID" ]; then
      docker_bounded 5 rm -f "$ID" >/dev/null 2>&1 || true
    fi
    nap 5
  done
  container_state && return 0
  echo "container removal not verified; teardown exhausted (exit 9); inspect Docker before another arm" >&2
  return 9
}
