#!/usr/bin/env bash
set -euo pipefail
# The supervisor exposes devices only to its fenced, single-server block containers.
# Response IDs stay in mode-0600 sidecars under the campaign's private ABBA directory.
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES=''
exec nice -n 19 ionice -c3 python3.11 "$(dirname -- "${BASH_SOURCE[0]}")/max_profile.py" 5 "$@"
