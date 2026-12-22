#!/bin/bash
# Run pack.py with the converter environment, on the CPU only.
#
# usage: run.sh WORK COMMAND [pack.py options]
#   WORK     output directory on NVMe, for example /ssdpool2nvme/local_llm/ninfer-dylan/models/deepseek-1214-packs/NAME
#   COMMAND  encode, assemble or verify; run them in this order. Each may be repeated.
# LIST and IMPORTANCE name the expert list and merge.py's output.
set -euo pipefail
umask 077
D=$(dirname -- "$(realpath -- "$0")")
repo=/ssdpool2nvme/local_llm/ninfer-dylan
packs=$repo/models/deepseek-1214-packs
work=${1:?WORK} command=${2:?COMMAND}
shift 2
export PYTHONPATH=$D/../../..:$repo/out/tmp-1214/llama.cpp:$repo/out/tmp-1214/llama.cpp/gguf-py
export PYTHONDONTWRITEBYTECODE=1 CUDA_VISIBLE_DEVICES='' HIP_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Beside production's R9700s: no huge pages, and freed memory stays with the process instead of being
# requested again for every plane. A verifying worker then stays at its peak of about 1.4 GB, also during a pause.
export NUMPY_MADVISE_HUGEPAGE=0 MALLOC_MMAP_MAX_=0 MALLOC_TRIM_THRESHOLD_=4294967296
# The base is 03n, not the pack that production serves; their dense models are the same bytes.
exec /ssdpool2nvme/local_llm/.venv-qwen4-py311/bin/python3.11 -u \
    "$D/pack.py" "$command" --work "$work" --list "${LIST:?}" --importance "${IMPORTANCE:?}" \
    --base "$packs/max-1214-protected-03n/step2/superset.ninfer" \
    --protected "$packs/max-1214-protected-03u4n/step1/native.json" "$@"
