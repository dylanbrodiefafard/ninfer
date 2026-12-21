#!/bin/bash
# One multi-context arm on the 5090 + both R9700s, under both GPU locks (4b's order).
# flock supervisors retain both descriptors until inner.sh exits; arm descendants cannot
# prolong either lock. setsid lets inner.sh terminate its own group without hitting flock.
# usage: run_arm.sh ROOT ARM PROFILE --superset PATH [cmd.py options] [-- worker options]
set -uo pipefail
ROOT=$1; ARM=$2; PROFILE=$3; shift 3
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
umask 077
echo "waiting for locks $(date +%T)"
flock --close /tmp/ninfer-gpu-queue.lock \
  flock --close --exclusive /ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock \
  setsid --wait bash "$HERE/inner.sh" "$ROOT" "$ARM" "$PROFILE" "$@"
rc=$?
echo "arm $ARM rc=$rc $(date +%T)"
exit $rc
