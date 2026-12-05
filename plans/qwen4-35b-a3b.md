# Qwen4-35B-A3B target plan (2026-12-04)

This active plan defines the `qwen4-35b-a3b` identity in development: one RTX 5090 (`sm_120a`),
text only, all routed experts resident in fixed VRAM slots, 600K tokens of shared NVFP4 QSA KV for
one to eight concurrent requests, and causal DFlash2 as the only drafter. It holds the design,
the stage gates and the risks until the identity is delivered and its stable facts move into an
artifact contract (`docs/maintainer/qwen4-35b-a3b-artifact.md`) and the active references.

Values marked **[est]** are calculations from checkpoint shapes or scaled measurements, not
measurements of this target; a stage gate replaces each one with a measurement.

## 1. Local prerequisites

| Input | Path |
|---|---|
| BF16 checkpoint (`Qwen/Qwen4-35B-A3B`) | `/ssdpool2nvme/local_llm/models/qwen4-35b-a3b-bf16` |
| Causal DFlash2 drafter (`RadixArk/Qwen4-35B-A3B-Dflash2`) | `/ssdpool2nvme/local_llm/models/qwen4-35b-a3b-dflash2` |
| Upstream source | remote `upstream`, branch `dev` (Neroued/ninfer) |

## 2. Model facts

Read from the checkpoint `config.json` and `modeling_qwen4_moe.py`:

| Fact | Value |
|---|---:|
| hidden width | 2048 |
| layers | 40: GDN, except QSA layers 3, 7, ..., 39 (every fourth) |
| vocabulary rows (embedding and head, untied) | 248320 |
| hyper-connection streams / rank | 4 / 256 (flat width 8192) |
| GDN key heads x width / value heads x width | 16 x 128 / 32 x 128 |
| QSA query heads / KV heads / head width | 16 / 2 / 256 (GQA group 8) |
| QSA indexer query heads x width / key width / budget | 4 x 128 / 128 / 2048 tokens |
| RoPE | partial 0.25 (64 rotated features), interleaved MRoPE `[11,11,10]`, theta 1e7 |
| routed experts per layer / per token | 256 / 8, softmax top-k renormalized, sigmoid shared gate |
| expert and shared-expert intermediate width | 512 |
| PLE layer | 1 (zero-based; the checkpoint's `ple_layer_ids` is `[2]`) |
| n-gram heads / row width / rows | 16 / 128 / 160,003,584 (128 shards of 1,250,028) |
| native positions | 1,048,576 |
| MTP | one hybrid QSA/MoE layer (0.86B parameters); not executed |
| Vision | 27-layer ViT; not part of this identity |

The drafter has five causal sliding-attention layers (window 2048), hidden width 2048,
intermediate width 6144, 16 query and 2 KV heads of width 128, block 8, mask token 248077,
selector rank 256 and target feature layers `[19,23,27,31,35]`.

## 3. Upstream inventory

Upstream implements Qwen4-35B-A3B and Flash-Next (its former `qwen4_exp`) in one config-driven
family package, `src/models/qwen4` (`docs/maintainer/qwen4_exp-model.md`). The work lies after
this fork's upstream watermark `92835052` (`docs/maintainer/upstream-sync.md`) and is dated
2026-12-04/05.

| Area | Upstream commits | Content |
|---|---|---|
| MoE | `2cfc0d1fb`, `1de1376c2`, `f7afbbb3d`, `b2b595ffe` | NVFP4 `h2048_i512_e256_k8` over a dense 3-D bank, FP8 shared expert, fused T=1..16, TMA router |
| QSA | `08dfdf1b7`, `e4671ba37`, `2d1eba3c6`, `8490d7bf8`, `ed93a4de1` | 16/2-head group-8 attention, split-D, indexer radix top-k, block-union sparse GQA, graph buckets |
| Hyper-connection | `6d1c9fa70`, `a20447370`, `8c7f058ac` | h2048 norm/combine, FP8 mix, fused `hc_combine_norm_mix` |
| GDN | `53cf4f616`, `65676ce0d` | FP8 `[12288,2048]` projection fused with the convolution, register-direct recurrence |
| Linear and PLE | `49dab0678`, `7596432bc`, `69a97660f`, `ee2044983`, `a9cebd3b3` | FP8 `[2048,2048]`, `[2048,4096]`, `[248320,2048]`, split shapes, PLE width 128, host NF4 table |
| Conversion | `fd2710a48`, `424c733b9`, `9cff12810` | converter, recipes, Q8 DFlash2 codebooks |
| Execution | `b6d18d472`, `5e1838029`, `f137bad8d`, `e66c49a1c`, `2fa1f0927` | Program, PLE driver, fused execution |
| DFlash2 | `cb6b94f05`, `edee54290`, `7475be956` | causal sliding-window GQA, `candidate_selector`, `stream_mean`, execution, example default |
| Frontend and serving | `85a856487`, `9ac6919c6` | Qwen4 chat/reasoning/tool protocol, `reasoning_effort` `xhigh`/`high`/`low`/`off` |
| Tests | the commits above | `tests/models/qwen4/*`, `tests/convert/test_qwen4.py`, `qwen4_goldens.json`, Op tests |

Upstream's recipe (`tools/convert/official_recipes.py`, `_qwen4_35b_a3b`) stores routed experts
as NVFP4 with MSE-searched scales and A4 activations; GDN, QSA, hyper-connection, shared-expert
and MTP projections, the embedding and the head as FP8 row-scaled round-to-nearest; the router,
GDN a/b, norms and hyper-connection inject as BF16; and the PLE table as NF4 in host RAM. Its
34.2 GB artifact keeps about 20.5 GiB of weights on the RTX 5090, with FP8 KV and a 262,144-token
request limit.

Upstream's Qwen4 code depends on generic machinery this fork does not have and does not adopt:
ContextBucket, the flat DecodeGraphSuite, ragged multi-request prefill, the adaptive speculative
controller, `models::Vocabulary`, the ReplaySSM redesign and the `Weight`/`MemoryArena` Op ABI.
The fork has native equivalents (ConcurrentExecutor, `EngineProgram`, the paged KV pool and
tiers, DFlash2 chain verification). The port therefore takes upstream's mathematics, conversion
semantics, chat template and test goldens, and uses its kernels as tuning references only.

## 4. Architecture

The Flash-Next Program (`src/targets/qwen3_8_flash_next/impl/runtime`, `impl/engine`) becomes a
shared Qwen4-family runtime with compile-time geometry, `src/targets/qwen4`. Two leaf targets
instantiate it:
`qwen3_8_flash_next` (with the gfx1201 helper placement enabled by a compile-time trait) and
`qwen4_35b_a3b` (no helper). Each leaf owns its identity, binder, `LoadedModel` and geometry
values.

- AGENTS.md forbids a copied Program in a target package; the shared Qwen3.6-family runtime is
  the precedent for a family runtime with leaf targets.
- Compile-time geometry keeps every fixed-shape Op contract and `static_assert` meaningful;
  upstream's runtime-configured package gives that up.
- The extraction is a pure refactor for Flash-Next and is gated by bitwise-identical Flash-Next
  output (Section 9, S4).

### 4.1 Op decisions

Each Op keeps its contract and gains a registered Qwen4 geometry with its own oracle cases. Upstream
kernels for the same shapes inform tile choices.

| Op | Flash-Next geometry | Qwen4 geometry | Decision |
|---|---|---|---|
| `hyper_connection` | hidden 2560, rank 320 | 2048, 256 | parameterize |
| `ple` | 16 x 160, hidden 2560 | 16 x 128, hidden 2048 | parameterize; int8 rows and the n-gram RAM tier remain |
| `moe_route` | 512 experts, top-10, 544 control rows | 256, top-8, 288 control rows | parameterize |
| `moe_expert_record`, `moe_experts`, expert cache | H 2560, I 640; 2,764,800 B NVFP4 record | H 2048, I 512; 1,769,472 B NVFP4 record | parameterize; the slot/tail expert table stays (upstream's dense bank cannot address slots) |
| `qsa` (append, indexer, sparse GQA) | 24/2 heads, group 12, capacity 262,144 | 16/2, group 8, capacity 1,048,576 | parameterize; 8-row MMA groups; capacity lift |
| `gdn_input_proj` (with convolution) | `[16384,2560]` | FP8 `[12288,2048]` | register the shape |
| `gdn_gating_proj`, `gdn_replay` | 96 rows, Hv 48 | 64 rows, Hv 32 | parameterize; `gated_delta_net` is already generic |
| `attn_input_proj` | NVFP4 `[13312,2560]` | NVFP4 `[9216,2048]` | register the shape |
| FP8 linear | Flash-Next shapes | `[2048,4096]`, `[248320,2048]` | register the shapes |
| DFlash2 drafter Ops | hidden 2560, 32/8 heads, block attention | hidden 2048, 16/2 heads, causal | parameterize; add the causal mask variant with upstream `cb6b94f05` semantics |

## 5. Numeric formats

The assignment follows the Flash-Next precision study (`/home/battlefront/ai/study/results/dense/
REPORT.md`, `formats/REPORT.md`); S2 measures it on Qwen4 before conversion is fixed.

| Tensor class | Format |
|---|---|
| routed experts and the shared expert | `E2M1G16_E4M3FN` records (NVFP4), GPTQ with MSE block scales |
| GDN input and output, attention output, hyper-connection down/up, output head | `FP8_E4M3FN_ROW_BF16S`, GPTQ |
| attention input parent | NVFP4 (FP8 costs 0.08 GiB more) |
| QSA indexer, MoE control (router, shared gate), hyper-connection norms and inject, GDN a/b and convolution, PLE projections, all norms | BF16 (`A_log`, `dt_bias` FP32) |
| token embedding | BF16, mapped host memory |
| n-gram table | int8 rows (2 + 128 bytes), 20.8 GB, external page-aligned file on disk (Section 7.1) |
| DFlash2 drafter | NVFP4 matrices, BF16 selector codebooks |
| QSA KV | NVFP4-G16 (BF16 for identity work) |

F3 expert records are not used: on Flash-Next, all-NVFP4-GPTQ experts measured KL 0.073 against
0.124 for the F3/NVFP4 mix, and the VRAM budget below holds every NVFP4 record.

## 6. VRAM budget: 600K shared KV, C1–C8, DFlash2 resident

Assumptions: usable device memory is 31.84 GiB (32,607 MiB as the driver reports it); the
widest decode is C8 at verify width 8 (K7), 64 columns per round, with graphs for K0–7 at every
C; prefill uses 4,096-token sub-chunks within 16,384-token super-chunks; NVFP4 QSA KV costs
9,720 bytes per token (Flash-Next's 11.4 KiB per token scaled from 12 to 10 QSA layers). Each
lane's two continuation images (GDN, PLE and logits) live in a pinned host slab, about 1 GB for
eight lanes, and use no device memory. Idle retention holds pages inside the 600K pool.

| Item | GiB |
|---|---:|
| CUDA context and driver [est] | 0.60 |
| routed experts, 10,240 NVFP4 records in fixed slots | 16.88 |
| dense weights and FP8 head [est] | 2.09 |
| DFlash2 weights: NVFP4 matrices 0.14, BF16 codebooks 0.24 [est] | 0.37 |
| QSA KV, 600K x 9,720 bytes | 5.43 |
| 8 lanes: GDN 62.9 MB, convolution 1.5 MB, PLE 0.15 MB, sampling counts 1 MB, W8 verify records 6 MB [est] | 0.54 |
| DFlash2 state, 8 lanes: 2048-token cyclic context over 5 layers, pending features, calibration [est] | 0.08 |
| workspace, C8 x W8 decode and 4096/16384 prefill [est, unmeasured] | 1.60 |
| CUDA graphs, K0–7 x C1–8 [est] | 0.35 |
| **allocated** | **27.94** |
| spare: flex expert slots or about 430K further KV tokens | 3.90 |
| **total** | **31.84** |

The workspace estimate is the least certain row:

| Workspace | Spare |
|---:|---:|
| 1.0 GiB | 4.50 GiB |
| 1.6 GiB | 3.90 GiB |
| 3.0 GiB | 2.50 GiB |
| 4.0 GiB | 1.50 GiB |

## 7. Expert placement and tail policy

Every routed record occupies a fixed VRAM slot by default; the host tail is empty. A tail is
configured only when the measured workspace exceeds about 5.5 GiB or the KV capacity exceeds
about 1.0M shared tokens, and then holds the coldest records by the placement prior.

The cost of a tail makes the empty default the right choice. A mapped host read costs about
37 us per record (Flash-Next's 42 us per 2.0 MB record scaled to 1.77 MB,
`docs/maintainer/qwen3.8-flash-next-adaptive-residency.md`). For a 1 GiB tail (607 records,
5.9%) carrying an assumed 0.5–1.5% of lookups (Flash-Next's coldest 7.9% of records carried
0.7–0.9% of live lookups):

| Case | Tail reads | Added time | Share of round [est] |
|---|---:|---:|---:|
| C1, no speculation | 1.6–4.8 per token | 0.06–0.18 ms | 2–4% |
| C1, K7 | 13–38 per round | 0.5–1.4 ms | 8–20% |
| C8, W4–W8 | 80–200 distinct records per round | 3–7.5 ms | 15–35% |

The placement prior is the CALIB route count per record from the S1 reference harness. Live
`expert_route_profile` telemetry validates it, because Flash-Next's offline profile predicted a
0.10% tail share against 0.7–0.9% live.

### 7.1 N-gram table residency

The 20.8 GB n-gram table stays on disk; host RAM holds only a small cache of it. Qwen4 uses
Flash-Next's reader (`src/targets/qwen3_8_flash_next/impl/ngram_table.*`): the `int8_row` codec,
the host-side hash, an external `--ngram-table` file of whole 4 KiB pages read with `O_DIRECT` on
an I/O thread pool, an 8-way set-associative LRU row cache, and the opt-in `--ngram-ram-capacity`
tier of a scale-ranked row subset. The DeepSeek target extracts the page reader, row cache and RAM
tier from this reader into the core `PagedRowStore` (`src/core/paged_row_store.*` on the
`deepseek-v4.1-flash` branch) and keeps Flash-Next on it with exact output equality. Qwen4 adopts
that split: `PagedRowStore` owns the I/O and caching, and the family runtime owns the codec, hash
and resident-row ranking. If the extraction has not reached this branch's base when S5 starts,
S5 ports it first rather than adding a second reader.

The row width becomes 128, so a 130-byte record and 31 records per page. The default host
footprint is the row cache alone: 2^20 rows, about 130 MB. `--ngram-ram-capacity` stays off by
default, as for Flash-Next. S8 measures the miss rate and round time with the tier off, at 1 GiB
and at 4 GiB; the default grows only if a larger tier gives a large decode speedup.

Miss cost. Each token reads 16 rows, so a C8 round at verify width 8 makes 1,024 row lookups and a
C1 K7 round makes 128. On DeepSeek with a 4 GiB tier, code traffic was served almost entirely
from RAM, while prose issued 90–235 page reads per round at C8/C12 and delayed the first GPU
node by 0.36–0.59 ms against 0.05 ms with none (`plans/deepseek-v4.1-flash.md`, Section 8.4, on
that branch). Starting the row reads before graph launch (S15d there) changed no code-panel
decode speed beyond −0.1%, and prose was not measured. With the small default cache, Qwen4 prose
is expected to miss more often [est]: 300–600 page reads per C8 round at about 2.3–3.4 us each,
0.7–2 ms per round (3–10% of a C8 round), and at most about 0.4 ms per C1 K7 round (under 5%).
S8 measures this cost and decides the tier default.

## 8. Drafter

Causal DFlash2 is the only drafter, chain-only K0–7 with the per-batch K table and request-local
acceptance step-down that Flash-Next uses. MTP execution stays disabled: on Qwen3.8-27B, DFlash4
beat MTP3/4/5 at every concurrency C1–C4 (`docs/performance.md`, final configuration sweep).
Qwen3.6-35B-A3B is the counter-evidence: there MTP3 beat DFlash v1 (block 8) on code, story and
translation (`docs/performance.md`, "Decode throughput versus MTP3"). Stage S7a therefore A/Bs
the two drafters on Qwen4; MTP is built only if it wins.

## 9. Stages

| Stage | Work | Gate |
|---|---|---|
| S0 | Upstream-sync verdicts for the commits after `92835052`; advance the watermark | documentation review |
| S1 | BF16 reference harness for Qwen4 (layer-streamed, generalized from the Flash-Next study harness): teacher logits, residual dumps, CALIB route counts, DFlash2 acceptance | the harness reproduces the HF `modeling_qwen4_moe.py` forward on a short panel |
| S2 | Quantization study: expert GPTQ+MSE against upstream's MSE round-to-nearest, shared expert NVFP4 against FP8, dense FP8 GPTQ against round-to-nearest | paired KL, top-1 and perplexity intervals on EVAL, HOLDOUT and confirmation panels select the recipe |
| S3 | Op geometry parameterization (Section 4.1) | FP64 oracle tests at Qwen4 shapes, compute-sanitizer memcheck and racecheck on changed kernels, `tools.kdev` speed sanity; Flash-Next Op tests unchanged |
| S4 | Family Program extraction | Flash-Next greedy output and continuation tests bitwise identical; real-artifact Engine suite with the helper off and on |
| S5 | Artifact contract, converter (exact repack of study payloads), binder, n-gram table builder and reader on `PagedRowStore` (Section 7.1), identity registration | exact codec oracle; every table row and page byte checked against the checkpoint shards; binder contract tests; the real artifact binds |
| S6 | Qwen4 text path | teacher-forced parity against the harness running the same quantized weights; chunked prefill against single steps; KL against BF16 within the S2 recipe value; retrieval sweep at 32K, 128K, 260K (the 27B maximum, the main pass gate), 600K and 1M, several depths and multiple keys per context, NVFP4 against BF16 KV; 600K and 1M failures are recorded as capacity data, not blockers |
| S7 | Causal DFlash2 companion (append converter, drafter Ops, execution) | greedy output identical with speculation on and off; per-hop acceptance against the harness; retained, RAM and SSD continuation round trips |
| S7a | DFlash2 against MTP A/B: build an MTP chain only on an experiment branch, with p-less sampling at C1, C4 and C8 | MTP enters the product only if it beats adaptive DFlash2 across the workload set; otherwise the branch is discarded |
| S7b | Kernel tuning, after S6 passes accuracy and the 260K retrieval gate (and S7 for drafter Ops): profile a whole decode round at C1, C4 and C8 (p-less), rank Ops by round share, and tune each hot Op through `docs/maintainer/kernel-iteration.md` Layers 0–3 (`tools.kdev` recipe, bound, mma, Op sweep, production path) at Qwen4 shapes and the widths that occur | every Op above 2% of a round reaches at least 80% of its `tools.kdev` bound, or the record states why it cannot; FP64 oracles and sanitizers still pass; bitwise or oracle-checked outputs; end-to-end round time measured on a quiet host |
| S8 | Measure workspace and graph memory at C8/W8; finalize fixed-slot placement and the default KV capacity; measure n-gram misses and round time with the RAM tier off, at 1 GiB and at 4 GiB on code and prose | Section 6 table confirmed or corrected; p-less decode speed at C1, C4, C8 and C12 at 600K; the n-gram tier default (Section 7.1) decided |
| S9 | Frontend and serving: Qwen4 template, `reasoning_effort`, tool protocol | upstream frontend goldens; OpenAI and Anthropic schema tests |

### 9.1 S1 results (2026-12-04)

The study harness `fnstudy` (`/home/battlefront/ai/study`) serves both Qwen4-family checkpoints;
`FN_TARGET=qwen4-35b-a3b` selects this geometry. It runs on the CPU (Ryzen 9 7950X3D, 12 threads,
torch 2.15). The HF reference and its tools are in `tools/reference/qwen4_35b_a3b/`, whose
README gives the commands and says why the harness stays outside the repository. Outputs are
under `/ssdpool2nvme/local_llm/qwen4-study`. The EVAL/CALIB panels are reused unchanged: the
Qwen4 tokenizer has the Flash-Next vocabulary and merges, and every panel sequence re-encodes to
identical ids.

**HF parity.** Panel: 5 x 512 tokens (`parity_4x512` plus row 0 with EOS at 100, 101 and 300,
which exercises the n-gram reset). Reference: the unmodified Transformers 5.26.0
`Qwen4MoeTextModel` in FP32. The checkpoint's n-gram hash constants equal HF's derivation.

| Candidate | Residual rel. L2, layer 0 / 19 / 39 | KL mean / max | Top-1 |
|---|---|---|---:|
| harness (A16: BF16 weights and projection outputs, FP32 residual) | 0.49% / 6.4% / 5.0% | 0.0070 / 0.58 | 97.3% |
| HF native BF16 | 1.34% / 10.0% / 7.1% | 0.0127 / 1.20 | 96.0% |

On every layer the harness is closer to the FP32 reference than HF's own BF16 execution is. Its
remaining distance is the BF16 rounding of weights and projection outputs, not a semantic
difference. Both BF16 profiles diverge most in the middle layers, peaking near layer 19.

**Teacher dumps.** BF16 teacher perplexity: EVAL 8.52 (16 x 2048) and CALIB 9.12 (32 x 2048).
Code, docs and news are within 10% of Flash-Next. The chat sources, which are recorded
Flash-Next sessions in Flash-Next's tool and reasoning protocol, reach perplexity 54 (EVAL) and
75 (CALIB). The worst tokens are protocol tokens; for example, Qwen4 predicts `<|endoftext|>`
after a tool-call `<|im_end|>`. S2 should therefore not read chat KL as model quality until those
sequences are re-rendered in the Qwen4 template.

**Route skew.** CALIB route counts are `routes/calib/routing_counts.npy`, `[40, 256]`, 524,288
selections per layer, plus `route-profile-calib.json` in the Flash-Next route-profile JSON shape.
Share of lookups in the coldest records:

| Panel | Coldest 5% (512 records) | Coldest 10% (1,024 records) | Zero-count records |
|---|---:|---:|---:|
| CALIB, own ranking | 0.26% | 1.03% | 12 |
| EVAL, own ranking | 0.21% | 0.93% | 19 |
| EVAL, CALIB ranking | 0.52% | 1.64% | — |

The DFlash2 acceptance part of S1 is not done yet.

## 10. Risks

1. The Program extraction can regress the qualified Flash-Next identity; S4's bitwise gate and
   helper-on suite bound this.
2. Workspace is unmeasured. The QSA indexer at 600K–1M (150K–262K blocks against a 4,096-token
   prefill sub-chunk) must tile its scores, or the zero-tail budget fails.
3. QSA at 600K–1M needs the capacity lift, and decode reads each lane's FP32 sealed block keys,
   about 0.8 GB per step at 600K.
4. Qwen4 DFlash2 acceptance on this fork's workloads is unmeasured, and causal draft attention is
   a new mask variant.
5. Qwen4 quantization sensitivity is unmeasured until S2.
6. Offline route counts mispredict live traffic; placement uses live telemetry.
7. Upstream's Qwen4 code is days old and not qualified; it is a reference, not an authority.
8. N-gram misses on prose: with only the default row cache in RAM, page reads can add
   0.7–2 ms to a C8 round [est]; S8 measures this before the tier default is fixed. Host memory
   stays small: the BF16 embedding (1.0 GB), the row cache (about 130 MB) and the pinned
   continuation slab (about 1 GB), plus any opt-in tier.
