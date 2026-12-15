#!/usr/bin/env bash
# Run inside the isolated builder via locked_exec.py; children inherit both GPU locks.
set -euo pipefail

arm=${1:?expected arm A or B}
case "$arm" in A|B) ;; *) exit 2 ;; esac
code=${2:?expected code panel path}
prose=${3:?expected prose panel path}
b=/build/deepseek-placement/$arm
a=/ai/deepseek-v4.1-flash-ninfer
runs=$(dirname -- "$0")/runs
w=$runs/quality-$arm
mkdir -p -- "$runs"
mkdir -- "$w"

export CUDA_VISIBLE_DEVICES=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810
export ROCR_VISIBLE_DEVICES=GPU-61cf1f37e8b26ed6,GPU-c2146e1b61370523 HIP_VISIBLE_DEVICES=0,1
unset NINFER_DEEPSEEK_ROUND_TIMING

python3 -I - "$w" "$code" "$prose" <<'PY'
import json
import sys
from pathlib import Path

output, code, prose = map(Path, sys.argv[1:])
for name, path in (("code", code), ("prose", prose)):
    panel = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(panel, list) or len(panel) < 12:
        raise SystemExit(f"{path}: expected at least 12 token rows")
    for lane, row in enumerate(panel[:12]):
        if (not isinstance(row, list) or len(row) < 1100 + 8 * lane + 32
                or not all(type(token) is int and 0 <= token < 129280 for token in row)):
            raise SystemExit(f"{path}: invalid or short token row {lane}")
        (output / f"{name}-{lane:02d}.json").write_text(json.dumps(row) + "\n", encoding="utf-8")
PY

common=(--weights "$a/deepseek-v4.1-flash-gsq-rco-coder-dspark.ninfer"
        --engram-tier "$a/deepseek-v4.1-engram-iq4nl.bin"
        --expert-helper-pci 0000:03:00.0 --expert-helper-pci 0000:16:00.0)
for panel in code prose; do
    "$b/ninfer_deepseek_v4_1_flash_p5" "${common[@]}" \
        --kv-capacity 3000000 --speed-rounds 0 --out "$w/p5-$panel.json" \
        "$w/$panel-"{00..11}.json
done
"$b/ninfer_deepseek_v4_1_flash_dspark" "${common[@]}" \
    --skip-accept --skip-speed --out "$w/dspark.json" "$w/code-00.json" "$w/prose-00.json"
