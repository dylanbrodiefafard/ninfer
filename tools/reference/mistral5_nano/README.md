# Mistral 5 Nano reference tools

Target-private correctness tools for the Mistral 5 Nano identity in development
([plan](../../../plans/mistral5-nano.md), stage S1). The model has no Hugging Face Transformers
implementation, so `model.py` is the reference: a layer-streamed PyTorch forward of the text trunk
written from [the reference specification](../../../plans/mistral5-nano/reference-spec.md), and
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
- `encode_prompt.py`: encodes a user message as a chat prompt with mistral_common.
- `llama_greedy.cpp`: greedy continuation of a token prompt with llama.cpp.
- `acceptance.py`: on prompt and greedy-continuation pairs, the reference's greedy agreement with
  the continuation and the MTP drafter's teacher-forced acceptance, for both MTP shortcut inputs
  (`x0`, the spec; `r1`, the fork's possible aliasing).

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
  --out $S1/prompt-code.i32 "Write a Python function that merges overlapping intervals in a list \
of [start, end] pairs, explain its complexity, and give two test cases."
$S1/llama_greedy $S1/nano-bf16-mxfp4.gguf $S1/prompt-code.i32 900 $S1/gen-code.i32
python3.11 -m tools.reference.mistral5_nano.acceptance --checkpoint $MODEL --profile oracle-a \
  --pair $S1/prompt-code.i32 $S1/gen-code.i32 --out $S1/acceptance-oracle-a.json
```

The S1 results are recorded in the plan's Section 9.1.
