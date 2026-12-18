#!/usr/bin/env bash
set -euo pipefail
exec python3.11 "$(dirname -- "${BASH_SOURCE[0]}")/stage1.py" 4 "$@"
