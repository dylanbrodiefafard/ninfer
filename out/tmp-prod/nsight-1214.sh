#!/usr/bin/env bash
set -euo pipefail
exec python3.11 -B "$(dirname -- "${BASH_SOURCE[0]}")/nsight_1214.py" "$@"
