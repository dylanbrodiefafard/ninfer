#!/bin/bash
# CPU runner: no GPU visible, 8 threads, nice 19. usage: cpu.sh script.py args...
W=/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees
R=/ssdpool2nvme/local_llm/ninfer-dylan
export PYTHONPATH=/tmp/claude-1000/s/926272966620/scratchpad/attr:$W/deepseek-1214-max-c2:$W/deepseek-1214-measure:$W/deepseek-1214-max-c2/tools/reference/deepseek_v4_1_flash:$R/out/tmp-1214/llama.cpp/gguf-py
export CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES='' ROCR_VISIBLE_DEVICES='' OMP_NUM_THREADS=8 MKL_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8
TMPDIR=$(cat /tmp/claude-1000/s/926272966620/scratchpad/attr/PRIV)/tmp
export TMPDIR
mkdir -p "$TMPDIR" && chmod 700 "$TMPDIR"
cd "$W/deepseek-1214-max-c2/out/tmp-vw" || exit 1
exec nice -n 19 $W/deepseek-1214-measure/out/tmp-measure/.venv/bin/python3.11 -u "$@"
