# NInfer — NVIDIA GeForce RTX 5090

Run **Qwen3.8-27B on one RTX 5090**, with up to **twelve requests at once**.
NInfer is a C++/CUDA engine with kernels and CUDA Graphs tuned for `sm_120a`.
The recommended model combines [Ostfralla’s NVFP4 weights](https://huggingface.co/Ostfralla/Qwen3.8-27B-NVFP4-NInfer)
with a locally converted DFlash2 companion; setup is below.

## Features

- Terminal chat, OpenAI Chat Completions and Responses, and Anthropic Messages, with streaming
  and separate reasoning output.
- Tool calls, JSON Schema and EBNF constraints. Clients execute the tools.
- Images and video with `--vision`.
- DFlash2 speculative decoding with adaptive draft lengths.
- Conversation caching in GPU memory, RAM and SSD; `cache_write: false` for disposable turns.
- Sampling controls, token log probabilities, Prometheus metrics and JSON statistics.

Twelve agents can work in parallel on one resident model. Additional requests wait in a bounded
FIFO queue; idle conversations can move to RAM and resume without processing their history
again. A twelve-session check verified cache reuse through six active lanes. Restore cost depends
on history size and host bandwidth; the throughput benchmarks below cover one and six through twelve
requests.

Use **NVFP4 KV cache**, the default. W4A4 is used for prefill and some generation shapes;
generation also uses A16 and W4A8, with W4A8 used for most DFlash2 verification.
**MTP execution is disabled** on the Qwen models; existing MTP tensors may remain in their
artifacts. Mistral 5 Nano drafts with its own MTP head.

Multi-GPU execution, active-context offload and preemptive scheduling are not supported.

## Performance and quality

Measured **2026-10-18, 2026-10-21 and 2026-11-08 on one RTX 5090**, Release build, CUDA Graphs, NVFP4 KV,
Vision off and a 600 W power cap. The DFlash2 artifact uses NVFP4 matrices and BF16 selector
codebooks, adaptive drafting up to seven tokens and the optimized proposal head.

The workloads match the AMD fork’s README: the same messages, thinking settings, prefill corpus,
warmup and repetition counts. Prefill uses this engine’s default 4,096-token chunk.

**Prompt processing (prefill), one request, 4,096-token chunks:**

| Prompt tokens | Average tokens/s |
|---:|---:|
| 8,192 | 15,385 |
| 32,768 | 12,294 |
| 65,536 | 9,652 |
| 131,072 | 6,747 |
| 245,760 | 4,433 |

Prefill uses a separate greedy token-corpus workload. Rates exclude model loading and request
preparation.

**Answer generation with p-less sampling at temperature 1.5:**

| Workload | Prompt tokens | C1 | C6 | C7 | C8 | C9 | C10 | C11 | C12 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| English story | 146 | 186 | 779 | 841 | 949 | 980 | 1,072 | 1,005 | 1,100 |
| Python package | 171 | 312 | 1,057* | — | — | — | — | — | — |
| Math reasoning | 346 | 287 | 970 | 1,033 | 1,150 | 1,156 | 1,225 | 1,223 | 1,266 |
| Document summary 8K | 8,192 | 228 | 815 | 892 | 981 | 989 | 1,092 | 1,055 | 1,125 |
| Document summary 32K | 32,779 | 226 | 718 | 803 | 856 | 822 | 933 | 900 | 966 |

Values are tokens/s; CN is N concurrent requests, reported as a total.

Each request generates 512 tokens, including reasoning. Both tables report means of three runs
after one warmup. Generation rates exclude prompt processing: each prompt is cached before timing,
and each concurrent total counts only intervals with all C requests decoding. Divide by C for
the average per active request.

C6/C7/C8 use matched measurements from October 21 and C9–C12 matched measurements from
November 8. C1, prefill and the starred Python-package C6 result are from October 18.
Python-package retries on October 22 at C6, C7 and C8 all triggered the benchmark's raw
`<tool_call>` output guard; no fresh Python-package results are reported, and C9–C12 exclude it.

Across the four matched workloads, C7 improves steady decode throughput by 6.5–11.9% over C6,
and C8 by 18.5–21.8%. Separate complete-wave measurements, including request initialization,
HTTP overhead and partial-batch tails, improve by 7.1–14.3% and 19.6–20.8%, respectively.

A same-day November 8 C8 reference on the same build measures 972, 1,206, 1,032 and 811
tokens/s on the four workloads. Against it, on the story, math and 8K workloads, C10 improves
steady decode throughput by 1.6–10.3% and C12 by 5.0–13.1%; C9 ranges from −4.2% to +0.8% and
C11 from +1.4% to +3.3%. The verification projections with at most 6,144 outputs cost the same
from 33 to 48 verify columns, so 36 or 44 columns cost as much as 48. From batch nine, adaptive
drafting can also choose two draft tokens, which fit the 32-column cost step at C9/C10. The C8
and C9 32K references include waves in which adaptive drafting settled on four draft tokens,
which ran slower; the performance guide gives the repeat measurements.

Prompt content and sampling affect draft acceptance and speed. These are throughput workloads;
the 512-token budget does not complete the long story and code tasks. Settings, variation and
reproduction commands are in the performance guide's [C9–C12](docs/performance.md#c9c12-aggregate-scaling-2026-11-08)
and [C7/C8](docs/performance.md#c7c8-aggregate-scaling-2026-10-21) sections.
[Historical machine-readable results](bench/results/readme-benchmarks-20261018.json) preserve the
October 18 means, sample standard deviations and configuration; the performance guide records
the October 21 report locations.

**Historical accuracy: Ostfralla base artifact with MTP**

| KV cache | AIME 2025 | AIME 2026 | GPQA-Diamond |
|---|---:|---:|---:|
| NVFP4 | 93.33% (28/30) | 100.00% (30/30) | 92.42% (183/198) |

EvalScope 1.9.0, thinking enabled, MTP with three draft tokens, 262,144-token context, one sample
per problem, temperature 0.6, top-p 0.95, top-k 20, presence penalty 1.0 and seed 42. These are
single-sample scores, not pass@k or an evaluation of the DFlash2 speed configuration.

Separate exact-answer needle-retrieval tests passed both standard and multikey cases through
260K with NVFP4 KV. Test conditions, limitations, accuracy reproduction and historical results
are in [docs/performance.md](docs/performance.md).

### Compared with llama.cpp

Measured **2026-11-24 on the same RTX 5090**: 600 reasoning tasks from NInfer's ladder benchmark,
the same tasks on both engines, each with a 4,096-token reasoning budget. NInfer ran p-less
sampling at its default temperature of 1.5. llama.cpp (master `33aeb17`) ran the sampler the
Qwen3.8-27B model card recommends for thinking mode (temperature 1.0, top-p 0.95, top-k 20) on
an NVFP4 GGUF of the same model, with the speculative-decoding setting that measured fastest
for each row.

| | NInfer | llama.cpp | Difference |
|---|---:|---:|---:|
| Tasks solved | 55.5% | 50.2% | +5.3 points |
| Output tokens/s, twelve concurrent requests | 1,403 | 832 | 1.69× |
| Output tokens/s, one request | 339 | 238 | 1.42× |

- **Accuracy.** The 5.3 points have a 95% interval of 0.7 to 9.8, at the same number of output
  tokens per task. The gain is the sampler's: with the model card's sampler NInfer solves 48.5%,
  level with llama.cpp (−1.7 points, interval −6.5 to +3.0), and at 1,359 tokens/s it is still
  1.63× as fast.
- **Throughput.** llama.cpp gains from more slots than NInfer has lanes: 907 tokens/s at sixteen
  and 970 at twenty, which fills the card's memory. NInfer's twelve lanes produce 1.45× that.
- **One request.** llama.cpp's fastest single-request setting uses a DFlash2 drafter and its
  fastest twelve-slot setting uses MTP drafts, so its two rows come from different server
  configurations. NInfer's come from one twelve-lane server.

The two engines do not hold identical weights. The GGUF
([`utautako/Qwen3.8-27B-NVFP4-MTP-Q8attn-GGUF`](https://huggingface.co/utautako/Qwen3.8-27B-NVFP4-MTP-Q8attn-GGUF))
keeps NVFP4 MLP matrices and 8-bit attention; NInfer's artifact is NVFP4 throughout, with an
NVFP4 KV cache. These rates are whole reasoning trials of about 3,800 output tokens, prompt
processing included, so they are not comparable with the generation table above. Settings, the
llama.cpp tuning runs and the limits of the comparison are in the
[ladder benchmark reference](docs/maintainer/ladder-benchmark.md#qwen38-27b-nvfp4-p-less-temperature-and-llamacpp-2026-11-24).

## Build

Requires 64-bit Linux, an RTX 5090, a CUDA 13.1-compatible NVIDIA driver, CUDA Toolkit 13.1 or
newer, CMake ≥3.28 and a C++20 compiler. Only CUDA architecture `120a` is supported.

On Ubuntu 24.04, after installing the CUDA toolchain:

```bash
sudo apt-get install build-essential cmake ninja-build git patch pkg-config python3 \
  libavcodec-dev libavformat-dev libavutil-dev libswscale-dev \
  libcurl4-openssl-dev libssl-dev libzstd-dev

git clone --branch experimental https://github.com/dylanbrodiefafard/ninfer.git
cd ninfer

cmake -S . -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel 8
```

The executables are `build/apps/ninfer` and `build/apps/ninfer-serve`; run them from the build
tree. On other distributions, use FFmpeg development libraries (`libavformat`/`libavcodec` ≥60,
`libavutil` ≥58, `libswscale` ≥7), libcurl ≥7.85, OpenSSL (`libcrypto`) and zstd. CMake fetches pinned grammar dependencies.
Tests and benchmarks are opt-in targets.

## Prepare the recommended model

The conversion appends the [z-lab DFlash2 companion](https://huggingface.co/z-lab/Qwen3.8-27B-DFlash2)
as NVFP4 matrices with BF16 selector codebooks. Ostfralla’s main-model weights stay unchanged.

Download the base and pinned companion with the Hugging Face CLI:

```bash
hf download Ostfralla/Qwen3.8-27B-NVFP4-NInfer \
  qwen3_8_27b_nvfp4.ninfer --local-dir models

hf download z-lab/Qwen3.8-27B-DFlash2 \
  --revision 50307d4c4cde6860d4eee73e2547cd786fe8e8a4 \
  --local-dir models/Qwen3.8-27B-DFlash2
```

With Python 3.11, CUDA-enabled PyTorch, NumPy and safetensors, create the combined artifact:

```bash
python3.11 -m tools.convert.qwen3_8_27b.convert_nvfp4 \
  --base-artifact models/qwen3_8_27b_nvfp4.ninfer \
  --dflash-model models/Qwen3.8-27B-DFlash2 \
  --dflash-format nvfp4 --dflash-codebook bf16 \
  --out models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer --device cuda
```

The combined artifact enables adaptive DFlash2 automatically, with up to seven draft tokens and
the optimized proposal head. The base alone runs without speculation. See the
[artifact guide](docs/maintainer/qwen3.8-27b-artifact.md) for conversion details.

## P-less and epsilon sampling

NInfer uses p-less sampling, which derives its cutoff from the model’s probability distribution,
together with an epsilon-sampling probability floor of 1/1024 and a small logit-precision margin. This replaces top-k, top-p, min-p and
presence/frequency penalties. The default temperature is **1.5**.

Use `--temperature` to tune sampling, `--greedy` for argmax, or `--no-p-less-sampling` for
conventional filters and penalties. The [CLI guide](docs/cli.md) and `--help` list the controls.

**Measured on Qwen3.8-27B NVFP4 with DFlash2, twelve concurrent requests, in two campaigns on
separate sets of tasks (2026-11-23 and 2026-11-24):**

| Sampler | Temperature | Accuracy 2026-11-23 (items) | Accuracy 2026-11-24 (items) | Draft acceptance | Tokens/s per request |
|---|---:|---:|---:|---:|---:|
| p-less | greedy | 56.8% (2,058) | 57.5% (600) | 79.6% | 123.0 |
| p-less | 1.0 | 56.1% (2,058) | 55.2% (600) | 79.2% | 122.6 |
| p-less (default) | 1.5 | 56.0% (2,059) | 55.5% (600) | 78.7% | 122.1 |
| p-less | 1.75 | — | 52.2% (600) | 77.1% | 121.0 |
| p-less | 2.0 | 44.2% (303) | 48.5% (303) | 73.9% | 118.6 |
| top-p 0.95, top-k 20 | 0.6 | 52.6% (2,725) | — | 78.9% | 121.9 |
| top-p 0.95, top-k 20 (model card) | 1.0 | 47.7% (1,105) | 48.5% (600) | 75.1% | 119.0 |
| top-p 0.95, top-k 20 | 1.5 | 24.1% (304) | — | 67.7% | 111.8 |
| top-p 0.95, top-k 20 | 2.0 | 1.7% (305) | — | 46.3% | 87.9 |

P-less at its default temperature is more accurate than the conventional sampler in both
campaigns, at the same output-token cost and the same speed. It is **3.7 points** above the best
conventional setting tested, temperature 0.6 (95% interval 1.2 to 6.1, on 2,059 shared items),
and **7.0 points** above the setting the Qwen3.8-27B model card recommends for thinking mode,
temperature 1.0 (2.5 to 11.7, on 600 shared items). The conventional filters lose accuracy and
DFlash2 draft acceptance with every step up in temperature; p-less keeps both through 1.5.

P-less has no single best temperature on these tasks. Over the 2,658 items of both campaigns,
greedy decoding, 1.0 and 1.5 lie within 1.4 points of each other, which the measurement does not
separate (95% intervals of ±2.6 points). Temperature 1.75 is 3.3 points below 1.5 and 5.3 below
greedy decoding, and 2.0 is 10 points below 1.5, so **the default of 1.5 is the highest
temperature that costs no measured accuracy**.

The workload is NInfer's ladder benchmark: generated reasoning tasks in five families (program
tracing, exact multiplication, route finding, subset sum and constraint satisfaction), placed at
the difficulty the model solves about half the time with a 4,096-token reasoning budget. The
campaigns used different tasks, and the multiplication family was redefined between them, so
compare accuracies within a column. Draft acceptance and tokens/s cover both campaigns. Settings
with fewer items were eliminated early and ran only the first items, so compare them through the
paired differences in the full results. Three limits apply: about three trials in four reach the
reasoning budget, so the differences are mostly in the answer given after reasoning is closed;
the best conventional setting was the lowest temperature tested, so a lower one may narrow the
gap; and this is one model on synthetic tasks. Full results, intervals and method are in the
ladder benchmark reference, for
[2026-11-23](docs/maintainer/ladder-benchmark.md#qwen38-27b-nvfp4-with-dflash2-p-less-against-the-conventional-sampler-2026-11-23)
and
[2026-11-24](docs/maintainer/ladder-benchmark.md#qwen38-27b-nvfp4-p-less-temperature-and-llamacpp-2026-11-24).

Papers:

- [p-less Sampling: A Robust Hyperparameter-Free Approach for LLM Decoding](https://arxiv.org/abs/2509.23234) — Tan, Wu and Howard (2025).
- [Truncation Sampling as Language Model Desmoothing](https://aclanthology.org/2022.findings-emnlp.249/) — Hewitt, Manning and Liang (2022); introduces epsilon sampling.

### Loop recovery

Reasoning loops have been rare in local use; their frequency has not been systematically measured.
Recovery excludes the token continuing a detected reasoning cycle, preserves reasoning-end and
stop tokens, and leaves grammar-constrained tool-call output intact. Persistent repeated reasoning
or confirmed duplicate tool-call loops can trigger up to **two internal retries** within the
original output budget. Back-to-back identical calls are withheld when unchanged tool results
and repeated reasoning confirm an unproductive loop; legitimate repeats remain possible.

Retries preserve the prompt and real tool results, omit the failed attempt from the retry context,
and add feedback asking for progress. Already streamed text remains visible. If recovery fails after
two retries, the request returns an error. Long reasoning alone does not trigger recovery; internal
retries exclude media and raw output. Mistral 5 Nano has no retries: a loop in its reasoning or tool
arguments is cut and the same attempt continues from before it. See the [serving guide](docs/serving.md#function-tools) for the full conditions.

## Run

Generate an answer with the combined artifact:

```bash
build/apps/ninfer models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  --prompt "Explain prefill and decode in three sentences." \
  --max-context 16384 --max-new 256 --kv-dtype nvfp4
```

Answer text streams to stdout; reasoning, progress and statistics go to stderr. For chat history
or media, use `--messages FILE` instead of `--prompt`, and add `--vision` for images or video.
[Example inputs](examples/cli/) are included.

Start a server for eight active agents, with a RAM prefix cache for idle conversations:

```bash
build/apps/ninfer-serve models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  --host 127.0.0.1 --port 8080 \
  --max-context 262144 --max-concurrency 8 --kv-dtype nvfp4 \
  --kv-ram-capacity 8192 --pending-timeout-ms 900000
```

The RAM cache reserves 8 GiB of pinned host memory. The preparation and queue timeout is
15 minutes instead of the five-minute default, giving extra agents time to wait. Backend, Vision
and concurrency settings are fixed at startup. Use `--spec none` to disable speculation, or
`--spec dflash --draft-tokens N` to set a draft length explicitly.

From a second terminal:

```bash
curl http://127.0.0.1:8080/health
curl http://127.0.0.1:8080/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -d '{"model":"qwen3.8-27b","messages":[{"role":"user","content":"Say hello."}],"max_tokens":128}'
```

For OpenAI-compatible clients, set the base URL to `http://127.0.0.1:8080/v1` and the model to
`qwen3.8-27b`. Use `--model-id` to serve a different model alias.

## Context and caching

`--max-context` limits prompt and answer combined, up to **262,144 tokens per request**.
The default `--kv-capacity auto` sizes a shared token pool from free VRAM, leaving **32 MiB
headroom**. Active and retained histories share this pool; the server reports its capacity at
startup. Use `--kv-capacity N` for a fixed token budget.

Higher startup concurrency (`--max-concurrency C`) reserves more memory for request and draft
state, leaving less for the shared KV pool. Automatic capacity is capped at `C × --max-context`,
rounded to pages. The pool is shared rather than split into fixed per-request quotas; each request
still has its own `--max-context` ceiling.

Measured on the RTX 5090 with the recommended DFlash2 artifact, 262,144-token context,
4,096-token prefill chunks, adaptive drafting up to seven tokens, the optimized proposal head,
CUDA Graphs, NVFP4 KV and 32 MiB headroom. Vision and RAM/SSD tiers were off (2026-11-08).

| Startup concurrency (C) | Shared KV capacity (tokens, total) |
|---:|---:|
| 1 | 262,144 |
| 2 | 524,288 |
| 3 | 742,208 |
| 4 | 724,096 |
| 5 | 706,496 |
| 6 | 688,704 |
| 7 | 670,720 |
| 8 | 652,544 |
| 9 | 633,600 |
| 10 | 612,736 |
| 11 | 591,744 |
| 12 | 570,560 |

These are shared totals across active and retained histories. C1 and C2 reach the concurrency cap;
C3–C12 are limited by VRAM. Available memory and enabled features can change the result. See the
[capacity measurements](docs/performance.md#dflash2-automatic-kv-capacity) for commands and results.

The 32 MiB margin suits a **headless, dedicated GPU**. If the GPU also drives a desktop or runs
other workloads, increase `--kv-capacity-headroom MiB` to cover their peak memory use.
Shared-display and concurrent-load configurations have not been tested.

RAM and SSD caches retain idle history; they do not extend an active request beyond GPU capacity.
Both are off by default. Set `--kv-ram-capacity MiB` to fit available host RAM. Disk caching
requires the RAM tier; add `--kv-disk-capacity 25600 --kv-disk-location /path/to/ssd/ninfer-cache`
for 25 GiB of persistent storage. See the [cache guide](docs/maintainer/paged-kv-cache.md).

Keep system prefixes stable for persistent reuse. In harnesses such as OpenCode, remove an
unnecessary daily date from the initial prefix, or place it after stable history: a changed date
invalidates reuse after that point. NInfer does not remove dates itself.

## Qwen4-35B-A3B

NInfer also serves **Qwen4-35B-A3B** (`qwen4-35b-a3b/nvfp4-fp8`), a text-only mixture-of-experts
model with 3B active parameters, on one RTX 5090. All 10,240 routed experts are NVFP4 and stay in
VRAM beside a shared NVFP4 KV pool; sensitive projections are FP8. Its 8-bit n-gram table
(`ngram_table.int8.bin`) stays on the SSD. The optional DFlash2 companion
([RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2)) enables
adaptive drafting of up to seven tokens. The
[artifact guide](docs/maintainer/qwen4-35b-a3b-artifact.md#8-conversion-and-validation) converts
[Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) without calibration data (about
15 minutes on the RTX 5090), then builds the n-gram table and appends the companion.

```bash
build/apps/ninfer-serve models/qwen4-35b-a3b-nvfp4-fp8-dflash.ninfer \
  --ngram-table /path/to/qwen4-35b-a3b-ngram/ngram_table.int8.bin \
  --host 127.0.0.1 --port 8080 \
  --max-context 131072 --max-concurrency 8
```

`--kv-capacity auto` (the default) gives the KV pool every whole page that fits beside the experts,
up to `--max-concurrency × --max-context`: about 1.03 million tokens at eight requests and 964,000
at twelve with 128K contexts. A prompt is processed in 4,096-token steps, between which other
requests decode. Tools, constraints, reasoning budgets, logprobs and p-less sampling work as for
the 27B; Vision, context checkpoints, INT8 KV, sparse or Sage attention and MTP execution are
unsupported.

**Decode across concurrency** (2026-12-06, `lanes-bench`: 4,096-token prompts, 1,024 outputs
per request, p-less sampling at temperature 1.5, NVFP4 KV; total tokens per second):

| C | Prose, no drafting | Prose, adaptive | Prose, best fixed width | Code, no drafting | Code, adaptive | Code, best fixed width |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 265 | 436 | 536 (K5) | 267 | 643 | 781 (K5) |
| 2 | 493 | 698 | 741 (K4) | 455 | 1,038 | 1,136 (K5) |
| 4 | 836 | 1,142 | 1,135 (K3) | 782 | 1,617 | 1,656 (K7) |
| 6 | 1,050 | 1,332 | 1,362 (K2) | 1,025 | 1,952 | 1,986 (K5) |
| 8 | 1,258 | 1,495 | 1,524 (K2) | 1,283 | 2,087 | 2,251 (K3) |
| 10 | 1,452 | 1,665 | 1,728 (K2) | 1,452 | 2,354 | 2,432 (K3) |
| 12 | 1,622 | 1,808 | 1,855 (K1) | 1,677 | 2,493 | 2,538 (K3) |

Every concurrency from 1 to 12, all fixed widths and the method are in
[performance.md](docs/performance.md#qwen4-35b-a3b-decode-across-concurrency-2026-12-06).
The adaptive column there was measured with the earlier online picker. The chain controller
that replaced it runs at .978–.991 of the width that was fastest at C1 and C4 in an earlier
all-width campaign
([2026-12-21](docs/performance.md#adaptive-chain-controller-against-the-best-fixed-width-2026-12-21)).
Single runs at C1 compare different sampled texts and vary by up to ±30% across seeds.

Through `ninfer-serve` with one user and thinking off, decode reaches a median of 848 tokens per
second on short chat prompts and 447, 423 and 421 at 32K, 128K and 240K prompts, with prefill of
15,000-18,000 tokens per second at those lengths. The highest published RTX 5090 numbers for this
model, which use other prompts and settings, are 445 on short prompts (Basalt with MTP; SGLang's
512 launch figure used simulated acceptance) and 348-388 at 30K-240K (Basalt).

Quality of the calibration-free conversion: mean KL against the BF16 model 0.047 with 90% top-1
agreement on documentation and source text; the needle is retrieved at every position at 32K, 128K
and 262K with NVFP4 and BF16 KV; structured long-context suites match Qwen3.8-27B and
Flash-Next.

## Mistral 5 Nano

NInfer also serves **Mistral 5 Nano** (`mistral5-nano/mxfp4-mxfp8`,
[mistralai/NemoChonk-Nano-95B-A7B-Preview](https://huggingface.co/mistralai/NemoChonk-Nano-95B-A7B-Preview)),
a text-only mixture-of-experts model with 6.7B active parameters and a 1M-token context. Its 14,848 routed experts (its MTP head's
included) keep their native MXFP4 records (46.2 GiB): the VRAM left after the weights and KV pool
(about 23 GiB), plus the KV pages no request is using, caches the
recently used ones, the rest stay in pinned host memory (`--expert-ram-capacity`, all of them by
default), and any the host pool cannot hold are read from the artifact. The
KV pool holds the FP8 state of its sparse-attention blocks (`--kv-dtype fp8`, its only format
and the default for it). The [artifact guide](docs/maintainer/mistral5-nano-artifact.md#7-conversion-and-validation)
converts the checkpoint without re-quantizing the experts.

```bash
build/apps/ninfer-serve models/mistral5-nano-mxfp4-mxfp8.ninfer \
  --host 127.0.0.1 --port 8080 --max-context 131072 --max-concurrency 4
```

One to twenty-four requests share the KV pool with the same retention, RAM/SSD tiers and suspension as
the other models (more than sixteen has not been measured yet); prompts are processed in `--prefill-chunk` steps, 16,384 tokens by default.
P-less sampling defaults to temperature 1.0, chosen by the ladder benchmark. Reasoning effort is `low`,
`high` (the default) or `max`, and reasoning cannot be disabled. Its MTP head drafts up to three
tokens per round (`--spec mtp`, on by default with an adaptive draft count). Tool calls, forced
tool choice and JSON responses follow mistral-common's grammar; EBNF grammars, Vision and CUDA
Graphs are not supported. First greedy output matches llama.cpp token for token.

On an RTX 5090 with every routed expert held in VRAM or pinned host memory (2026-12-20, p-less
sampling, 4,096 generated tokens at 16K context), one request decodes at about 160 tokens per
second without drafting and 228 with adaptive MTP; four reach about 480 and 580 in total, and
twelve about 970 and 760. A 32K-token prompt prefills in about 3.2 s, and a 128K-token
prompt in 15.5 s.

## Qwen3.8-Flash-Next

NInfer also serves **Qwen3.8-Flash-Next** (`qwen3.8-flash-next/f3-fp8-nvfp4`), a 180B
mixture-of-experts model whose 24,576 routed experts live in pinned host RAM behind a VRAM expert
cache, with its 8-bit n-gram table read from an SSD. Qwen3.8-27B remains the recommended model.
The [artifact guide](docs/maintainer/qwen3.8-flash-next-artifact.md) covers the conversion; the
52 GB n-gram table (`ngram_table.int8.bin`) stays outside the artifact. Loading takes about a
minute and needs at least 70 GB of free host RAM, of which the experts pin about 50 GB. With the
experimental expert helper (`--expert-helper-pci`) the host pins only the tail records neither GPU
holds, about 6 GB at `--kv-capacity 800000`; `--expert-residency adaptive` adds 8 empty records
per codec of slack, about 38 MB, and moves records between the cards and host RAM while serving.

```bash
build/apps/ninfer-serve models/qwen3.8-flash-next-f3-fp8-nvfp4.ninfer \
  --ngram-table /path/to/qwen3.8-flash-next-ngram/ngram_table.int8.bin \
  --host 127.0.0.1 --port 8080 \
  --max-context 262144 --max-concurrency 4 --kv-capacity 500000
```

`--kv-capacity N` is the QSA attention state all requests share (NVFP4, about 11.4 KiB per
token): 500,000 tokens for four agents or 600,000 for six are the intended settings. The expert
cache takes the GPU memory left after it, so a smaller pool raises the expert hit rate.
`--kv-capacity auto` reserves `--max-concurrency × --max-context` tokens. Up to twelve requests
run in one decode batch; a prompt is processed in 16,384-token steps, between which other
requests decode and a short prompt may start. `--qsa-select-budget 512|1024|2048` sets the QSA
blocks each query attends to (default 512). Routed experts use E4M3 activations with FP32 row
scales by default (`--expert-prefill-activation a8`). This speeds up prefill at the cost of
higher measured mean KL. Use `--expert-prefill-activation a16` for BF16 routed-expert prefill.
Dense prefill, decode, and verification stay A16.

Exact-prefix reuse retains complete QSA/GDN/PLE state and prefills only a new suffix. The shared
RAM and inclusive SSD cache tiers preserve evicted continuations; RAM-on requests use funded
output windows and may suspend under KV pressure. The optional DFlash2 artifact
`qwen3.8-flash-next-f3-fp8-nvfp4-dflash.ninfer` enables adaptive chain drafting. On the primary
alone, the FX1 table selects K3 at compact C1–C2, K2 at C3–C5 and K1 at C6–C12. With
`--expert-helper-pci`, the online picker selects up to K7 at C1–C2 and K5 at C3–C12.
It uses the full shared head; base artifacts stay non-speculative. Use
`--spec none` to disable it, or `--spec dflash --draft-tokens K` for a fixed K in 0..7. Retention and host tiers preserve complete
speculative continuation. Context checkpoints, the optimized proposal-head flag, explicit verify
widths, Vision and INT8 KV are unsupported.
Tools, constraints, reasoning budgets, logprobs and p-less sampling work as for the 27B.
[Native Gen5 measurements](docs/performance.md#flash-next-native-dflash2-gen5-2026-11-17)
compare the product default, the base artifact, Strata, and RAM conversation TTFT. Speculation is workload-dependent;
the base artifact wins the measured high-concurrency HTTP cases.

### Experimental R9700 expert helper

Flash-Next accepts one `--expert-helper-pci DOMAIN:BUS:DEVICE.FUNCTION` in a build configured with
`-DNINFER_ENABLE_HIP_EXPERT_HELPER=ON`. It selects one gfx1201 Radeon AI PRO R9700 that computes
an immutable subset of the routed experts in decode, verification and prefill; one RTX 5090
remains the primary. Routing, shared experts, the draft network and all request state stay on
CUDA. This is not a general ROCm port or
a multi-GPU Engine. The flag defaults off; ordinary OFF builds discover no HIP toolchain and
reject the option explicitly. See the [dual-card build recipe](docs/maintainer/code-quality.md#opt-in-dual-card-development-container).

Mistral 5 Nano accepts up to two distinct helpers by repeating the flag. With two helpers,
`--expert-helper-dispatch paired` opts into paired decode and verification sends for
qualification. Independently, `--expert-helper-return concurrent[:W]` opts into concurrent
FP32 returns at packed widths of at least W (default 33). Both paths default to serial.
`--routed-prepare published` opts into a separate qualification path for a layout without host
homes. It requires a helper and does not change prefill; omission keeps host preparation.
See the [CLI setup](docs/cli.md#experimental-expert-helper) for placement and device visibility.

Flash-Next helper runs need `ROCR_VISIBLE_DEVICES=<R9700 ROCm UUID>` (the `Uuid` of the `gfx1201` agent
in `rocminfo`) and `HIP_VISIBLE_DEVICES=0` in the environment: the HIP runtime also honors
`CUDA_VISIBLE_DEVICES` as its device filter, so a `CUDA_VISIBLE_DEVICES` that selects the NVIDIA
primary hides the R9700 unless `HIP_VISIBLE_DEVICES` is set, and startup then fails naming this
cause. The dual-card container script sets both.

Placement uses a compiled routing profile, not a runtime JSON sidecar. Startup copies original
expert records without repacking, checks their bytes and a mailbox nonce, and fails rather than
falling back if the selected device or exchange is unusable. Extra host memory includes two
16 MiB upload buffers (released after upload) and exchange storage sized to the prefill ring and
decode packet capacities. Helper VRAM is separate from the CUDA KV budget. The helper rounds its
FP32 sum to BF16 on export; the primary widens it for the FP32 join and rounds the sum to BF16
before residual injection. Cross-mode arithmetic need not be bitwise identical. Helper-enabled inference,
startup/lifecycle and end-to-end performance qualification are **pending**; no speedup or
production-readiness claim is made. Ordinary Flash-Next measurements above are CUDA-only.

## Docker

Requires Docker and the NVIDIA Container Toolkit on a Linux host with the supported GPU and
driver. Prepare the combined DFlash2 model in `models/`, then:

```bash
docker build --tag ninfer:local .
docker run --rm \
  --gpus '"device=0"' \
  --publish 127.0.0.1:8080:8080 \
  --volume "$PWD/models:/models:ro" \
  ninfer:local \
  ninfer-serve /models/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer \
  --host 0.0.0.0 --max-context 262144 --max-concurrency 6 --kv-dtype nvfp4
```

The same image can run `ninfer` for CLI requests.

## Documentation

- [CLI guide](docs/cli.md) — input, sampling, media, speculation and prefix storage.
- [HTTP serving](docs/serving.md) — APIs, tools, constraints, scoring, state and metrics.
- [Performance](docs/performance.md) — benchmarks, quality results, methods and limitations.
- [Documentation index](docs/README.md) — architecture, artifact formats and conversion.
- [Tests](tests/README.md) and [contributing](CONTRIBUTING.md) — development workflows.

## License

This fork of [Neroued/NInfer](https://github.com/Neroued/ninfer) is licensed under
[Apache-2.0](LICENSE). Model weights are supplied separately; their sources and conversion
provenance are in the artifact guides. Vendored dependencies retain their licenses in `third_party/`.
