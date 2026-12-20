#!/bin/bash
# One multi-context arm on the 5090 + both R9700s, under both GPU locks (4b's order).
# inner.sh runs as the leader of its own session and process group (setsid), so before it
# returns, and so before flock releases the locks, it can kill and verify every process that
# inherited the lock descriptors.
# usage: run_arm.sh ROOT ARM PROFILE [cmd.py options] [-- worker options]
set -uo pipefail
ROOT=$1; ARM=$2; PROFILE=$3; shift 3
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
umask 077
echo "waiting for locks $(date +%T)"
flock /tmp/ninfer-gpu-queue.lock flock --exclusive /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock \
  setsid --wait bash "$HERE/inner.sh" "$ROOT" "$ARM" "$PROFILE" "$@"
rc=$?
echo "arm $ARM rc=$rc $(date +%T)"
exit $rc
