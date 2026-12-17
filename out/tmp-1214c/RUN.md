# Assemble calibrated DeepSeek-V4.1-Flash-1214 (CPU)

Use the measurement rerun made with `kept-experts-1214-cal1m.json`, not
`calibration-1m-12170234`. The old collector GGUF has the right format and shape but its expert
rows (the first axis of the `[192, input_width]` statistics arrays) refer to the old 1017 keep order. A matching shape does not prove a matching keep order. For the rerun, supply the
**absolute** 1214 keep path to the collector's `--kept` and leave that file unchanged. Wait for
its `summary.json` with `status: complete`. Do not inspect or copy transcript text.

## Build and publish

In a Bash shell, set `CAL_RUN` to the exact new measurement directory (no glob or “latest”). Run
this entire block. It uses the checked-in successor to the dry pipeline's `pipeline/dry.py` and
its existing pinned llama.cpp CPU executable and Python environment. No C++ build is needed.

```bash
set -euo pipefail
export CUDA_VISIBLE_DEVICES= HIP_VISIBLE_DEVICES= ROCR_VISIBLE_DEVICES= HF_HUB_OFFLINE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=8
root=/ssdpool2nvme/local_llm/ninfer-dylan
cd "$root/out/worktrees/deepseek-1214"
: "${CAL_RUN:?Set CAL_RUN to the absolute directory of the completed 1214-keep rerun}"
measure=$root/out/worktrees/deepseek-1214-measure
keep=$measure/out/tmp-measure/kept-experts-1214-cal1m.json
pipeline=$root/out/tmp-1214
py=$pipeline/pipeline/.venv/bin/python3.11
export PYTHONPATH="$pipeline/llama.cpp:$pipeline/llama.cpp/gguf-py"
native=/mnt/mediapool/jared_things/local_llm/models/deepseek_v4.1_flash_1214
family=$HOME/ai/deepseek-v4.1-flash-1214-ninfer
out=$family/cal1
engram=$family/engram/deepseek-v4.1-flash-1214-engram-iq4nl.bin
scratch=$root/out/tmp-1214-cal1
text=$scratch/text
base=$scratch/deepseek-v4.1-flash-1214-cal1.ninfer
spark=$scratch/deepseek-v4.1-flash-1214-cal1-dspark.ninfer
draft_keep=$PWD/tools/convert/deepseek_v4_1_flash/dspark_kept_experts.json
imatrix=$CAL_RUN/imatrix-llama-collector.gguf
cal_keep=$("$py" - "$CAL_RUN/summary.json" <<'PY'
import json, sys
from pathlib import Path
s = json.loads(Path(sys.argv[1]).read_text())
p = Path(s['keep_list'])
if s['status'] != 'complete' or not p.is_absolute() or not p.is_file():
    raise SystemExit('Need a complete calibration receipt naming its absolute keep path')
print(p)
PY
)
test -s "$imatrix" && test -s "$engram" || { echo 'Missing collector GGUF or 1214 Engram tier' >&2; exit 1; }
test ! -e "$out" && test ! -L "$out" || { echo "Destination already exists: $out" >&2; exit 1; }
mkdir -p "$scratch"
df -B1 "$scratch" "$family"
# On a fresh run allow 240 GB scratch and at least 155 GB under $family.
# The packer can resume completed layers/shards with identical inputs. The two
# .ninfer tools are create-only; do not rerun those commands over existing outputs.
time nice -n 19 "$py" -m tools.convert.deepseek_v4_1_flash.pack_1214 \
    --source "$native" --keep "$keep" --imatrix "$imatrix" --imatrix-kept "$cal_keep" \
    --output "$text" --threads 8 2>&1 | tee "$scratch/pack.log"
time nice -n 19 "$py" -m tools.convert.deepseek_v4_1_flash.convert \
    --source 1214 --gguf-dir "$text" --kept-experts "$text/kept-experts.json" --out "$base"
time nice -n 19 "$py" -m tools.reference.deepseek_v4_1_flash.verify_artifact \
    --source 1214 --gguf-dir "$text" --kept-experts "$text/kept-experts.json" --artifact "$base" --workers 8

# Check the already byte-verified 1214 Engram tier against this artifact; no bulk rewrite or copy.
"$py" - "$base" "$engram" <<'PY'
import json, sys
from tools.artifact.container import Artifact
from tools.convert.deepseek_v4_1_flash.checkpoint import ENGRAM_SOURCE_SHA256, artifact_checkpoint
from tools.reference.deepseek_v4_1_flash.verify_engram_tier import BINDING_TENSORS, PAGE, content_identity
with Artifact(sys.argv[1]) as base, open(sys.argv[2], 'rb') as tier:
    header = json.loads(tier.read(PAGE).rstrip(b'\0'))
    if (artifact_checkpoint(base) != '1214'
        or header['source']['sha256'] != ENGRAM_SOURCE_SHA256['1214']
        or header['artifact_binding'] != content_identity(base, BINDING_TENSORS)):
        raise SystemExit('1214 Engram source or artifact binding mismatch')
print('1214 Engram source identity and four-tensor binding match')
PY

time nice -n 19 "$py" -m tools.convert.deepseek_v4_1_flash.append_dspark \
    --checkpoint 1214 --dspark-dir "$native" --kept-experts "$draft_keep" \
    --base-artifact "$base" --out "$spark"
time nice -n 19 "$py" -m tools.reference.deepseek_v4_1_flash.verify_dspark \
    --dspark-dir "$native" --kept-experts "$draft_keep" --base-artifact "$base" --artifact "$spark" --workers 4

mkdir "$out"
time ionice -c2 -n7 rsync --bwlimit=140000 -- \
    "$base" "$base.conversion.json" "$base.p1.json" \
    "$spark" "$spark.conversion.json" "$spark.dspark.p1.json" "$text/kept-experts.json" "$out/"
ln -s -- "$engram" "$out/"
# Keep the GGUF shards on scratch for measurement, but expose them beside the runnable set.
ln -s -- "$text" "$out/text-gguf"
```

The main keep list selects gate/up/down source slices and `ffn_gate_inp.weight`,
`exp_probs_b.bias`, and `exp_probs_b_vl.bias` rows in the same ascending order. The codec map is
unchanged. The `.ninfer` converter repacks expert records exactly, stores the text router and
bias (not the VL bias), and writes the `[40,192]` checkpoint IDs as provenance. The binder checks
shape and layout and executes on local expert indices; it does not look up a 1017 list or remap
router outputs. The existing compiled placement prior is a separate performance policy based on
older served traffic in local slot order; this assembly does not qualify placement for the new
keep list. DSpark copies the base bytes and uses native 1214 MTP shards 44–46 with its separate
three-stage 64-of-128 keep input. The four Engram hash tensors and source table do not depend on
main expert pruning or calibration; reuse the verified tier, not the 1017 tier.

## Measurement inputs

Use the explicit paths below in the measurement worktree, not the historical dry-evaluation
wrapper. This is the CPU preflight only; a later actual evaluation is outside this CPU runbook.
The measurement tool compares JSON IDs and order before evaluating. `--engram`, if requested
for an additional Engram A/B, takes the two raw 1214 Q2_K GGUF shards, not the runtime tier.

```bash
(
    cd "$measure"
    unset PYTHONPATH
    shards=("$out/text-gguf"/DeepSeek-V4.1-Flash-1214-Coder-layout-IQ2_XXS-0000{1,2,3,4,5}-of-00006.gguf)
    out/tmp-measure/.venv/bin/python3.11 -m tools.reference.deepseek_v4_1_flash.measure_1214 \
        --source "$native" --kept "$keep" --quant "${shards[@]}" --quant-kept "$out/kept-experts.json" \
        --manifest out/tmp-measure/evaluation-750k.json --out out/tmp-measure/preflight-1214-cal1 --dry-run
)
```

## Time and disk budget

Estimates, not timings of a calibrated build. Dry 1214 with the same codec map took 2 h 37 min
for the 40-layer text pack (8 CPU threads, low priority); budget **3 h** with collector I/O and
load variability. Base conversion was **10 min**; budget **30–45 min** for exhaustive base P1
(1017 reference: 27.5 min on 8 workers). Allow **5–10 min** for DSpark append and **3 min** for
its 4-worker P1. The serialized 148.60 GB publish is **at least 17 min** at 140,000 KiB/s; allow
**20 min**. Engram header check takes seconds; no new Engram build. Allow roughly **4–4.5 h**
after calibration.

| Location | Bytes from dry build; calibrated geometry is unchanged |
|---|---:|
| Scratch text GGUFs | 72,123,565,856 |
| Scratch text packing peak | <100 GB including one ten-layer shard assembled beside its layer parts |
| Base `.ninfer` | 72,122,124,032 |
| DSpark `.ninfer` | 76,478,166,016 |
| Scratch peak with both artifacts plus GGUFs | 220,723,855,904 plus small logs/receipts; allow 240 GB |
| New final NVMe allocation (`cal1`) | 148,600,290,048 plus small receipts and links; allow 155 GB |
| Existing shared Engram (unchanged) | 129,530,646,528; zero additional allocation |

The root NVMe had about 184.7 GB available when checked (about 172 GiB). **Do not move or delete
anything for the split scratch/publish layout above** if at least 155 GB is still available. If
all five GGUFs must also physically live on root NVMe, the total then needs 220.72 GB plus margin;
free at least about 36 GB at that snapshot (51 GB if 170 GB means decimal), plus margin. Moving
the dry GGUFs to scratch would suffice; do not duplicate Engram onto root NVMe.

## Prep verification (no build of the set)

Five existing artifact/DeepSeek/frontend CPU CTests passed in `ninfer-builder-dual-gpu` with the
published dry DSpark artifact. Eleven focused Python converter tests passed; the unrelated
route-count test with the pre-existing stale `5 served rounds` expectation was excluded. Python
compilation and the packer, converter, verifier, appender and measurement help paths passed.
Pairing the old calibration keep with the 1214 export keep was rejected before creating output.
On the published dry base the verifier matched its real keep provenance and rejected the 1214
list; the same base matched the existing 1214 Engram source and four-tensor binding.
`pack_1214 --spot-layer 18 --imatrix OLD_COLLECTOR` checked the collector format/coverage only
and converted one native layer with three 1214 retained experts (IDs 3, 196, 383), using a flat
imatrix for the spot. Gate and both bias rows matched source words exactly. The independent
E2M1/scale check matched 27 MXFP4 rows across gate/up/down exactly; sampled IQ2_XXS relative RMSE
was 0.352–0.354, cosine 0.940–0.941. The temporary conversion used about 532 MB and took about
19 s after startup on four threads. The old collector was never used to quantize 1214-kept slots.
No calibrated model, GPU inference, or task-quality measurement was run.
