#!/usr/bin/env bash
set -euo pipefail
exec chrt --idle 0 python3.11 "$(dirname -- "${BASH_SOURCE[0]}")/max_profile.py" 3 "$@"
