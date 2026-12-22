# shellcheck shell=bash disable=SC2034  # gpu-inner.sh reads these variables.
# Shared measurement import paths. Sourcing this file does not query or initialize GPUs.
C3_ROOT=/ssdpool2nvme/local_llm
C3_REPO=$C3_ROOT/ninfer-dylan
C3_WORKTREES=$C3_REPO/out/worktrees
C3_CURRENT=$C3_WORKTREES/deepseek-1214-max-c2
C3_MEASURE=$C3_WORKTREES/deepseek-1214-measure
C3_CUDA_PY=$C3_MEASURE/out/tmp-measure/.venv/bin/python3.11
C3_ROCM_PY=$C3_ROOT/.venv-ninfer-r9700-py311/bin/python3.11
C3_ROCM_PATH=/opt/rocm/core-10.0
C3_NVIDIA=GPU-2c11f547-4542-3c8e-19b2-2ed0ce6fc810
export PYTHONPATH=$C3_CURRENT:$C3_MEASURE:$C3_CURRENT/tools/reference/deepseek_v4_1_flash:$C3_REPO/out/tmp-1214/llama.cpp/gguf-py
export TORCHINDUCTOR_COMPILE_THREADS=1 OMP_NUM_THREADS=8
# Run limits, overridable by the caller: free host memory at the start, minutes per worker, and
# minutes without a log line before a worker counts as stalled.
: "${NEWS_MIN_GIB:=75}" "${NEWS_CAP_MIN:=120}" "${NEWS_STALL_MIN:=20}"
