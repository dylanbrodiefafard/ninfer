#!/usr/bin/env bash
set -euo pipefail
umask 077
export PYTHONDONTWRITEBYTECODE=1
here=$(dirname -- "$(realpath -- "$0")")
exec python3.11 "$here/pm6_production.py" "$@"
