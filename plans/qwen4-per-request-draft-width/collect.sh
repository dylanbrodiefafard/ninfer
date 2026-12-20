#!/bin/bash
# Replay data for plans/qwen4-per-request-draft-width.md: fixed DFlash2 arms K1..K7 at C4 and C8,
# p-less sampling, 4,096-token prompts and 768 outputs, with per-row speculation logs, over a prose
# and a code token stream (plans/qwen4-35b-a3b.md@7093d671d §1.4 builds both). Runs in the ninfer-builder
# container. Usage: collect.sh OUT_DIR PROSE_TOKENS CODE_TOKENS; then replay.py OUT_DIR.
set -euo pipefail
out=$1
prose=$2
code=$3
parity=/build/src/targets/qwen4_35b_a3b/ninfer_qwen4_35b_a3b_parity
for set in prose code; do
  tokens=$prose
  [ "$set" = code ] && tokens=$code
  for k in 1 2 3 4 5 6 7; do
    dir=$out/${set}_k$k
    rm -rf "$dir"
    mkdir -p "$dir"
    "$parity" --artifact /models/qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer \
      --ngram-table /models/qwen4-35b-a3b-ngram/ngram_table.int8.bin \
      --tokens "$tokens" --mode lanes-bench --lanes 4,8 --prompt-lengths 4096 --decode 768 \
      --context 8192 --sampler p-less --spec dflash --draft-tokens "$k" --speculation-log \
      --out "$dir" > "$dir/log.txt" 2>&1
    echo "$set K$k done"
  done
done
