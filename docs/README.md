# NInfer documentation

Start with the [project README](../README.md) to build NInfer, download a published artifact, and
run the CLI or HTTP server.

## User guides

| Document | Purpose |
|---|---|
| [CLI](cli.md) | text, chat-history, image/video input, output streams, sampling, DFlash, and common runtime options |
| [HTTP serving](serving.md) | OpenAI Responses/Chat Completions, Anthropic Messages, state, streaming, token counting, authentication, and tool calls |
| [Performance](performance.md) | RTX 5090 single-request and concurrent-decode results, MTP/DFlash measurements, and reproduction commands |
| [CLI examples](../examples/cli/) | committed text, multimodal, thinking, long-decode, and long-context inputs |

The executable `--help` output is the exact source for command-line option spelling and defaults.

## Model artifacts

| Model | Weights | Download | Artifact contract |
|---|---|---|---|
| Qwen3.8-27B | `nvfp4` | [Hugging Face](https://huggingface.co/Ostfralla/Qwen3.8-27B-NVFP4-NInfer) | [artifact contract](maintainer/qwen3.8-27b-artifact.md) |

## Repository-local guides

- [Benchmarks](../bench/README.md)
- [Tests](../tests/README.md)
- [Maintainer tools](../tools/README.md)
- [Capability evaluation](../eval/README.md)

## Maintainer references

- [Remaining repository experiments](../research/inference-engine-triage/phase7-experiments.md)
  records all 18 subsequent candidate decisions, five retained implementations,
  numerical qualification and measured gains; `phase7-ledger.json` tracks completion.

- [RTX 5090 inference research](../research/rtx5090-inference/README.md) preserves the external
  investigation; [experimental applicability](../research/rtx5090-inference/experimental-review.md)
  updates its local assumptions for Qwen3.8-27B NVFP4 on this branch.

The active references under [`maintainer/`](maintainer/) record current architecture, model,
artifact, and maintenance contracts. These files are not additional user workflows or installed
API documentation.

Runtime and Op references:

- [Small-scale concurrent inference architecture](maintainer/concurrent-inference-architecture.md)
- [Paged KV context storage, ownership, and capacity model](maintainer/paged-kv-cache.md)
- [Op admission, contracts, ownership, qualification, and performance rules](maintainer/op-development.md)
- [Kernel iteration layers 0–3](maintainer/kernel-iteration.md)
- [NVFP4 decode-band Linear mapping (RTX 5090)](maintainer/nvfp4-decode-linear.md)
- [Performance enhancements that did not move tok/s](maintainer/performance_enhancements.md)
- [DFlash2 chain verify speed and historical tree A/Bs](maintainer/dflash2-tree-speed.md)
- [ReplaySSM GDN technical reference](maintainer/replayssm-gdn.md)
- [Linear benchmark contract and registered suites](maintainer/linear-benchmark.md)
- [Ladder benchmark: sampler and model quality at low GPU cost](maintainer/ladder-benchmark.md)
- [Code-quality gates: warnings, clang-tidy, formatters, linters, sanitizers](maintainer/code-quality.md)
- [Merging into master: the full gate set and how to record it](maintainer/merging-to-master.md)
- [Upstream (Neroued/ninfer) sync log and review watermark](maintainer/upstream-sync.md)

Artifact and model references:

- [NInfer artifact container](maintainer/artifact-container.md)
- [Persistent tensor numeric formats](maintainer/tensor-formats.md)
- [Persistent storage layouts](maintainer/storage-layouts.md)
- [Qwen3.6-family 27B model semantics and family/Variant structure](maintainer/qwen3.6-27b-model.md)
- [Qwen3.8-27B artifact contract: inventory, formats, conversion, and binding](maintainer/qwen3.8-27b-artifact.md)
- [Qwen3.8-Flash-Next artifact: inventory, formats, routed-expert records, and conversion](maintainer/qwen3.8-flash-next-artifact.md)
- [Qwen4-35B-A3B artifact and n-gram table: inventory, formats, conversion, and binding](maintainer/qwen4-35b-a3b-artifact.md)
- [Mistral 5 Nano artifact: inventory, formats, routed-expert records, conversion, and binding](maintainer/mistral5-nano-artifact.md)

Pending plans:

- [Qwen3.8-Flash-Next target](maintainer/qwen3.8-flash-next-plan.md) records the measured
  baseline to beat, the memory budgets, the Program and Engine-integration design, measurements,
  and the open phases.

- [Flash-Next adaptive expert residency](maintainer/qwen3.8-flash-next-adaptive-residency.md)
  designs adaptive expert placement across the RTX 5090, the R9700 helper, host RAM and the
  artifact, in four phases with their gates.

- [Qwen4-35B-A3B target](../plans/qwen4-35b-a3b.md) records the Qwen4-35B-A3B identity: the
  shared Qwen4-family runtime, Op geometry, numeric formats, the VRAM budget for 600K shared KV
  at C1–C8, expert and n-gram residency, and the stages with their gates.

- [Mistral 5 Nano target](../plans/mistral5-nano.md) plans the Mistral 5 Nano identity: native
  MXFP4 experts with single-copy VRAM/host residency, the Op and format decisions, the VRAM
  budget, the MTP drafter, and the stages with their gates; its
  [reference specification](../plans/mistral5-nano/reference-spec.md) defines the model's
  mathematics.

- [DFlash A8 verification follow-ups](maintainer/dflash-a8-followups.md) lists measured
  attribution and candidate speedups after the A8/A8 default, with per-candidate outcomes.

- [Elastic concurrency lanes](maintainer/elastic-concurrency.md) records the measured per-lane
  memory cost and candidate designs for trading idle lanes back to the KV pool.

- [Softmax Attention organization and migration](maintainer/softmax-attention.md) describes the
  single target state for an unfinished source and public-contract cutover; it is not the current
  implementation map.
