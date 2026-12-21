#!/usr/bin/env bash
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1
read -r started _ < /proc/uptime
script=$(timeout --signal=KILL 2s realpath -- "$0" 2>/dev/null)
exec /home/battlefront/.local/bin/python3.11 "${script%/*}/pm6_production.py" "$started" "$@"
