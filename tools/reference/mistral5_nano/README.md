# Mistral 5 Nano reference tools

Target-private correctness tools for the Mistral 5 Nano identity. The model has no Hugging Face Transformers
implementation, so `model.py` is the reference: a layer-streamed PyTorch forward of the text trunk
written from [the reference specification](../../../docs/maintainer/mistral5-nano-model.md), and
`parity.py` checks it against llama.cpp, an independent implementation.

Requirements: the Mistral-format checkpoint `mistralai/NemoChonk-Nano-95B-A7B-Preview` (revision
`8b1fcd46`), one CUDA GPU with about 12 GiB free, Python 3.11 with `torch` (CUDA), `numpy` and
`safetensors`. Converting the GGUF also needs `transformers` and `mistral_common==2.0.0rc1`.

- `checkpoint.py`: block layout (spec Section 0), lazy shard access, and the exact codecs: MXFP4
  decode, the MXFP8 weight cast, and the ceil-power-of-two FP8 group quantizer used for MXFP8
  activations, the FP8 KV cache and the indexer rows.
- `model.py`: the trunk in FP32 with two profiles. Oracle B uses BF16 linears and exact KV and
  indexer values; oracle A is the reference's served function (MXFP8 W8A8 linears, FP8 KV, FP8
  indexer). Routed-expert activations are exact in both, and the residual streams are FP32.
  `MtpDrafter` is the MTP head and its sequential three-step drafting, evaluated teacher-forced
  from every base position at once.
- `parity.py`: runs a profile on the tokens of a `llama-perplexity --kl-divergence-base` file and
  reports KL(llama || reference), top-1 agreement and both perplexities over the scored positions.
- `encode_prompt.py`: encodes a user message as a chat prompt, or documents as plain text after
  BOS, with mistral_common.
- `frontend_goldens.py`: writes `tests/fixtures/frontend/mistral5_goldens.json`, mistral_common's
  token IDs for pre-tokenizer texts and v15 chat prompts, which the frontend test reproduces with
  `NINFER_MISTRAL5_FRONTEND_DIR` naming the directory that holds `tekken.json`
  (`python3.11 -m tools.reference.mistral5_nano.frontend_goldens --checkpoint $MODEL --out
  tests/fixtures/frontend/mistral5_goldens.json`).
- `llama_greedy.cpp`: greedy continuation of a token prompt with llama.cpp.
- `acceptance.py`: on prompt and greedy-continuation pairs, the reference's greedy agreement with
  the continuation and the MTP drafter's teacher-forced acceptance, for both MTP shortcut inputs
  (`x0`, the spec; `r1`, the fork's possible aliasing).
- `format_study.py`: the format study. Every candidate storage format runs
  teacher-forced against oracle A, scored by KL(oracle A || variant), top-1 agreement and NLL
  change, with oracle B as the scale of the served quantization; oracle A's routed-expert counts
  give static-placement hit rates at chosen VRAM slot counts.
- `head_study.py`: makes a token panel of public texts and compares the MXFP8 output head, also with
  its best logits rescored, with the BF16 one on the same final hidden states, against the rule of the
  artifact contract's Section 9 (commands in [the parity driver's README](../../parity/mistral5_nano/README.md)).

## Commands

llama.cpp at `e922afc6e` (which contains Nano support, ggml-org/llama.cpp #35028), built with CUDA
for `sm_120a`; `MODEL` is the checkpoint directory and `S1` an output directory:

```bash
# GGUF with BF16 dense weights and the checkpoint's MXFP4 experts, no MTP head (oracle B's weights)
python convert_hf_to_gguf.py $MODEL --mistral-format --outtype bf16 --no-mtp \
  --outfile $S1/nano-bf16-mxfp4.gguf

# Goldens: 4 x 1024 tokens (dense attention) and 1 x 4096 tokens (indexer selection active)
llama-perplexity -m $S1/nano-bf16-mxfp4.gguf -f $S1/panel1k.txt -c 1024 -b 1024 --chunks 4 \
  -ngl 99 --n-cpu-moe 99 --kl-divergence-base $S1/llama-1k.kld
llama-perplexity -m $S1/nano-bf16-mxfp4.gguf -f $S1/panel4k.txt -c 4096 -b 4096 -ub 1024 \
  --chunks 1 -ngl 99 --n-cpu-moe 99 --kl-divergence-base $S1/llama-4k.kld
```

From the repository root:

```bash
for profile in oracle-b oracle-a; do
  python3.11 -m tools.reference.mistral5_nano.parity --checkpoint $MODEL \
    --llama-logits $S1/llama-1k.kld --profile $profile --out $S1/parity-1k
done
```

Each run writes `<profile>.json` (the metrics) and `<profile>.pt` (final normed hidden states,
routed-expert counts [28, 512] and the evaluated tokens).

Generation agreement and MTP acceptance, with `LLAMA` the llama.cpp checkout and `llama_greedy`
built in the builder container (the pinned llama.cpp exports no CMake package):

```bash
g++ -O2 -std=c++17 -Wall -Wextra -Werror tools/reference/mistral5_nano/llama_greedy.cpp \
  -I$LLAMA/include -I$LLAMA/ggml/include -L$LLAMA/build/bin -lllama -lggml -lggml-base \
  -Wl,--allow-shlib-undefined -Wl,-rpath,$LLAMA/build/bin -o $S1/llama_greedy
python3.11 -m tools.reference.mistral5_nano.encode_prompt --checkpoint $MODEL \
  --out $S1/prompt-code.i32 --message "Write a Python function that merges overlapping intervals in a list \
of [start, end] pairs, explain its complexity, and give two test cases."
$S1/llama_greedy $S1/nano-bf16-mxfp4.gguf $S1/prompt-code.i32 900 $S1/gen-code.i32
python3.11 -m tools.reference.mistral5_nano.acceptance --checkpoint $MODEL --profile oracle-a \
  --pair $S1/prompt-code.i32 $S1/gen-code.i32 --out $S1/acceptance-oracle-a.json
```

Format study on held-out panels (`S2` an output directory; the `S1` files give the chat panels
and the placement prior):

```bash
E="python3.11 -m tools.reference.mistral5_nano.encode_prompt --checkpoint $MODEL"
$E --out $S2/text-opdev.i32 --document docs/maintainer/op-development.md
$E --out $S2/text-kiter.i32 --document docs/maintainer/kernel-iteration.md
$E --out $S2/text-code.i32 --document src/ops/launcher/gqa_attention_decode.cu --max-tokens 2048
$E --out $S2/long-kvdoc.i32 --document docs/maintainer/paged-kv-cache.md --max-tokens 6144
python3.11 -m tools.reference.mistral5_nano.format_study --checkpoint $MODEL \
  --text $S2/text-opdev.i32 $S2/text-kiter.i32 $S2/text-code.i32 --long $S2/long-kvdoc.i32 \
  --chat $S1/prompt-code.i32 $S1/gen-code.i32 --chat $S1/prompt-prose.i32 $S1/gen-prose.i32 \
  --prior $S1/parity-1k/oracle-a.pt $S1/parity-4k/oracle-a.pt \
  --slots 4000 5000 6058 6668 6813 8000 10000 --out $S2
```

The format assignment it informed is in the artifact contract
([`mistral5-nano-artifact.md`](../../../docs/maintainer/mistral5-nano-artifact.md), Section 3).

Precision audit of the routed experts: block exponent range, saturated
and narrow block shares, zero codes, largest magnitude and Frobenius norm of every expert matrix,
ranked against the format-study panels' routing frequency. It reads the stored MXFP4 codes on the CPU
(about half an hour) and needs no GPU:

```bash
python3.11 -m tools.reference.mistral5_nano.expert_audit --checkpoint $MODEL \
  --routes $S2/oracle-a-routes.pt --out $S11/expert-audit.json
```
