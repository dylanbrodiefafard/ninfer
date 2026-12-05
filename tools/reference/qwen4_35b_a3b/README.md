# Qwen4-35B-A3B reference tools

Target-private correctness tools for the `qwen4-35b-a3b` identity in development
([plan](../../../plans/qwen4-35b-a3b.md), stage S1). They need the BF16 checkpoint
(`Qwen/Qwen4-35B-A3B`) and run on the CPU with Python 3.11, `torch`, `numpy`, `safetensors` and
`transformers>=5.26` (the first release with `qwen4_moe`).

- `hf_forward.py`: the Hugging Face reference forward. It runs the unmodified Transformers
  `Qwen4MoeTextModel` layer by layer from the checkpoint (one decoder layer resident at a time),
  in FP32 or HF's native BF16, and dumps the per-layer hyper-connection residuals and the head's
  log-probabilities.
- `compare.py`: compares dumps in that layout: per-layer residual error, KL, top-1 agreement.
- `route_profile.py`: packages per-panel routed-expert counts as route-profile JSON (the
  Flash-Next server profile shape) and reports how many lookups the coldest records carry.

## The study harness

The teacher logits, residual dumps and calibration route counts come from the layer-streamed study
harness `fnstudy` of the original S1/S2 study, which is not in this repository and is not needed
to convert or qualify the model (plan Section 1.4 uses `hf_forward.py` directly). It serves both Qwen4-family checkpoints;
`FN_TARGET=qwen4-35b-a3b` selects this geometry. The harness stays outside the repository because
it is the quantization-study workspace that S2 extends: it owns the EVAL/CALIB/HOLDOUT panels,
the variant, GPTQ and calibration machinery, the GGUF and DFlash study code and the Flash-Next
results that later studies compare against. Its precision profile (BF16 weights and projection
outputs; FP32 residual, norms, routing, recurrence and head) is an implementation choice that
the parity check below measures against the FP32 reference.

Panels are shared with the Flash-Next study: the Qwen4 tokenizer has the same vocabulary and
merges, and every EVAL, CALIB and parity sequence re-encodes to identical ids under it.

## Commands

The harness side, on the original machine only (`STUDY` is the study tree, `OUT` its output root):

```bash
export FN_TARGET=qwen4-35b-a3b FN_THREADS=12
python3.11 $STUDY/scripts/qwen4_parity.py                  # parity/harness: 5 x 512 dump
python3.11 $STUDY/scripts/qwen4_teacher.py --panel eval    # teacher/, routes/eval/
python3.11 $STUDY/scripts/qwen4_teacher.py --panel calib   # teacher/, routes/calib/
```

The HF reference and the comparisons, from the repository root:

```bash
OUT=<reference output directory>
CKPT=$MODELS/qwen4-35b-a3b-bf16
for dtype in float32 bfloat16; do
  python3.11 -m tools.reference.qwen4_35b_a3b.hf_forward --checkpoint $CKPT \
    --tokens $OUT/parity/harness/tokens.npy --dtype $dtype --out $OUT/parity/hf-$dtype
done
python3.11 -m tools.reference.qwen4_35b_a3b.compare --reference $OUT/parity/hf-float32 \
  --candidate $OUT/parity/harness --candidate $OUT/parity/hf-bfloat16 --json $OUT/parity/compare.json
python3.11 -m tools.reference.qwen4_35b_a3b.route_profile --out-dir $OUT/routes \
  --panel calib $OUT/routes/calib/routing_counts.npy --panel eval $OUT/routes/eval/routing_counts.npy
```
