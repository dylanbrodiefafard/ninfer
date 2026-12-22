#!/bin/bash
# The main collection, then the News collection when its corpus exists by then. Both use collect.sh
# unchanged; News has its own folder, so it can be built while the main sweeps run.
#
# usage: collect_all.sh --until TIME
#        collect_all.sh --build-news      CPU only; run it when the hosted News set is complete
# Exit status as collect.sh; 76 means the main sweeps are complete and News was not built in time.
set -euo pipefail
umask 077
D=$(dirname -- "$(realpath -- "$0")")
root=${C4X_ROOT:-/home/battlefront/ai/deepseek-1214-calib/private/c4x-20261221}
news=$root/news
if [[ ${1:-} == --build-news ]]; then
    measure=/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-measure
    [[ ! -e $news/panel ]] || { echo "$news/panel exists; move it away to rebuild" >&2; exit 2; }
    # The test manifest names files by absolute path, so the panel is built in place. The corpus
    # manifest is written last: the collection never sees half a corpus.
    PYTHONPATH=$measure CUDA_VISIBLE_DEVICES='' OMP_NUM_THREADS=2 PYTHONDONTWRITEBYTECODE=1 \
        chrt --idle 0 "$measure/out/tmp-measure/.venv/bin/python3.11" "$D/inputs.py" "$news/panel" --news
    C4X_ROOT=$news exec "$D/collect.sh" --check
fi
[[ ${1:-} == --until && $# == 2 ]] || { sed -n '5,7p' "$0"; exit 2; }
"$D/collect.sh" --until "$2"
if [[ ! -f $news/panel/corpus/manifest.json ]]; then
    echo 'main sweeps complete; the News corpus is not built'
    exit 76
fi
C4X_ROOT=$news "$D/collect.sh" --until "$2"
