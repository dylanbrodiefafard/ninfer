#!/bin/bash
# One multi-context arm on the 5090 + both R9700s, under both GPU locks (4b's order).
# usage: run_arm.sh ROOT ARM PROFILE --superset PATH [cmd.py options] [-- worker options]
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
exec python3.11 "$HERE/run_arm.py" "$@"
