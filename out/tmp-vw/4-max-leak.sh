#!/usr/bin/env bash
set -euo pipefail
exec nice -n 19 ionice -c3 python3.11 "$(dirname -- "${BASH_SOURCE[0]}")/max_profile.py" 5 "$@"
