# Upstream sync log

Upstream is [Neroued/ninfer](https://github.com/Neroued/ninfer) (`git remote add upstream
https://github.com/Neroued/ninfer`), branch `dev`. This fork diverged heavily after the merge-base,
so upstream work is ported by hand, not merged.

## Review watermark

| Field | Value |
|---|---|
| Last upstream commit reviewed | `7475be956c7e6e59875a955f49117318944a9d96` (`chore(config): default RTX 5090 Qwen4-35B-A3B example to DFlash2`) |
| Merge-base | `0c94153b` (2026-08-16) |
| Reviewed on | 2026-12-04 |

The next review starts from `git log 7475be95..upstream/dev`; every commit up to and including
the watermark has been judged and needs no second pass.

## AMD fork review

Secondary source: `jmander11/ninfer-amd-r9700`. The October 19 review used the sibling
`ninfer-amd-r9700` checkout through `702d2c86a`; the November 5 review used
`ninfer-amd-r9700-2` experimental through `dffe22bd` and its uncommitted JSON grammar fix.
These reviews do not advance the upstream `dev` watermark.

Selected ports are tokenizer merges, schema-number precision, and LayerNorm overflow handling
(detailed below), plus the response-JSON whitespace fix and matcher/speculative-mask regressions.
JSON whitespace preserves schema assertions and property order.

JSON qualification (2026-11-06): RTX 5090, `sm_120a`, CUDA 13.1/GCC 13 Release builder,
NVFP4 KV, and the explicit `qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer` DFlash2 artifact.
The warnings-as-errors build passes. Fast-suite checks plus the focused frontend rerun pass
(133 checks); two optional artifact checks skip. The real-artifact
`ninfer_qwen3_8_27b_output_constraint_real_test` passes ordinary
and DFlash mixed C3 execution, free-form JSON strings, schema values, EOS, streaming/logprobs,
and cached compilation; both DFlash passes exercise nine speculative rounds. Changed-line
clang-tidy reports zero diagnostics across four translation units, and pinned format/lint
checks pass.

Remaining candidates are server reasoning-effort defaults/logging (`258830b8`), a startup
watchdog (`4d5eca67`), and secondary-cleanup handling (`2024fb8e`). The cleanup change needs
adaptation to native request retirement and shutdown regressions. The matcher fix (`9c3beaac`)
addresses an AMD mailbox lifecycle absent from CUDA's graph-host-node/event implementation.

Unselected optional features include counted-string masks, dependency vendoring, richer schema
composition, choices/regex, provisional tool-argument events, and message-relative media paths.
HIP kernels, cache formats, dispatch ordering, tuning constants, and AMD measurements require
native CUDA evaluation. AMD MTP and C12/C16 execution are outside the current product contract.

### December 6 review: `dffe22bd..f44b8e84f`

Reviewed every commit after `dffe22bd` in `ninfer-amd-r9700` experimental through `f44b8e84f`
(2026-11-17); `ninfer-amd-r9700-2` holds no commit beyond it. The fork's executor and KV-pressure
policy descend from ours, so the executor ports map onto the shared `ConcurrentExecutor`, which
the 27B and Flash-Next RAM-on paths use. The final designs are ported and adapted, not copied.

| Fork commit | Item | Decision |
|---|---|---|
| `82f4ecace`, `7605b0b2b` | Latest-first KV pressure: one blocked lane beside a peer opens pressure; no incumbent epoch, drain or queued-replacement transaction; newer-only victims; ingress waits for suspended or blocked work; resume margin; all-or-nothing donor shrink | Ported (final `7605b0b2b` rules) |
| `dbc4fa504`, `789dad11e` | Retained-lane reclaim: release only what a reservation needs; no host wait while peers can run; protect a parked admission's fork source and victims; pressure planning releases nothing; capture a retained lane a reuse does not extend | Ported with adaptations: a victim whose save would wait for a disk write is passed over instead of making the reclaim pending; saves are recorded per retained continuation so a later admission does not save it again; Flash-Next implements the extension test from its reuse frontier. Engine-fatal diagnostics dump and `CapacityExhausted` not ported |
| `e64148457`, `789dad11e` | Parked admission re-fits before reserving; an unfundable reservation requeues as a stale plan; a requeued untouched in-place admission keeps its retained conversation | Ported (`789dad11e` form: a refusal after the re-fit stays Engine-fatal) |
| `d55d9cb9e` | Tool grammar: previews and draft masks walk one matcher with accept/rollback; each `</tool_call>` candidate decoded once | Ported. Our pinned xgrammar has no `max_tokens`/`max_chars` budget rules, so no forked fallback is kept. The linear `decode_call` rewrite is not ported: with each candidate decoded once, per-round work no longer grows with output length, and the rewrite changes which blank-run LF frames a value |
| `03dd5b828` | A live-credit probe that cannot fit evicts nothing; ordinary entries go before system prefixes (LRU) | Ported, with the largest-hole test accounting for block alignment |
| `1a0c58104` | 32 HTTP workers beyond the generation capacity | Ported |
| `665400f94` | Media private-range filter matches 198.18.0.0/15 | Ported |
| `5f55920dc` | Disk cache registry survives a rejected duplicate open | Ported |
| `8f0a04f26` | Adaptive round-time samples skip rounds that overlap KV copies | Ported for the 27B DFlash path only; MTP execution is disabled and Flash-Next and DeepSeek use static tables |
| `ccf0a4b14` | Checkpoint restore H2D on the copy stream | Deferred: 27B only, a few ms per restore |
| `f82847557` | Skip unobservable DFlash prefill context appends | Deferred: prefill-only, small |
| `dbc4fa504` (decode membership rebuild) | Rebuild membership after a donor shrink | Rejected: draft width is already clamped to the reserved window; the fork's failure needed MTP |
| `5dcce7659`, `c5f94c5c9`, `3972065cc`, `9c8cf9fd8`, `d677d3015` | `/v1/score` 499, gfx1201 chunk cap, HIP graph allowance, MTP fold, R9700 GDN prefill | Not applicable |
| `76e15df5d`, `48a8b33a2`, `64a22d7fd`, `c3ce4772b`, `b2763e488`, `254db26f0`, `ea9102835` | AMD KV codecs (NVFP4/TQ), packed-attention partitions, DFlash attention tuning | Not applicable: AMD kernels and cache formats; our helper runs only routed experts |
| `d3376fddb`, `87f1ca64b`, `2e1f5895a`, `67b28aa97`, `ad5e5e4a5`, `a36528e57` | Test isolation, benchmark and measurement tooling, shellcheck config | No action: fork tooling |
| `432f112fa`, `dc50c3014`, `fde0bd864`, `b8fdcb1f6`, `c4077a745`, `ee1fd827c`, `48d7bce69`, `1aff0526d`, `a86da8a9b`, `f315fc08c`, `6bdf09568`, `6c90592a4`, `f44b8e84f`, merges `bdfae65ea`, `4c7acd60b`, `879d0042a`, `ccbe9f815`, `468447b9e` | JSON whitespace (already ported), tests, measurements, docs, merges | No action |

## Review of 92835052..7475be95 (2026-12-04)

Reviewed all 195 commits at the fetched `upstream/dev` snapshot (2026-11-10 through
2026-12-05, upstream time). Every commit was triaged by subject and changed paths. Every commit
touching shared frontend, grammar, graph, core or serving code, and every kernel commit at a
shape the fork runs, was judged from its diff.

This review prepares the Qwen4-35B-A3B port. Upstream `qwen4_exp` is upstream's
Qwen3.8-Flash-Next model, renamed `qwen4` in `2fa1f0927`. From that commit on, the Qwen4 work
targets Qwen4-35B-A3B: hidden 2048, 256 routed experts with top-8, QSA with 16 query and 2 KV
heads, hyper-connections, PLE, GDN and causal DFlash2. The port takes upstream's mathematics,
quantization recipe, kernels and chat frontend as references. It does not take upstream's
Program or infrastructure, because the fork has native equivalents of ContextBucket,
DecodeGraphSuite, ragged prefill, the adaptive speculation controller, Vocabulary, ReplaySSM and
the Weight/Arena Op ABI. Each reference is read at upstream head `7475be95`, not replayed commit
by commit.

The verdict categories are:

- **Port in S*n* as reference**: Qwen4-35B-A3B material that the named port stage reads at head
  (S3 Op parameterization, S5 converter and recipe, S6 main path, S7 causal DFlash2, S9 frontend
  and serving).
- **Folded into S3**: an intermediate Qwen4-family kernel state (Qwen4 dense, hidden 5120) that a
  later commit supersedes; S3 reads the Op at head and ports none of these shapes.
- **Existing equivalent**: the fork already delivers the behavior natively.
- **Not selected**: applies to a shape or contract the fork shares, but is not ported.
- **Not applicable**: fixes or tooling for upstream structures the fork does not have.
- **Exclude**: outside the product contract (Inkling2, GLM5Next, DGX Spark, KDA, Kpool/MLA).

Counts: 35 port references (19 S3, 3 S5, 6 S6, 3 S7, 4 S9; several also serve a second stage),
9 folded into S3, 46 existing equivalents, 13 not selected, 30 not applicable, 62 excluded.

### Qwen4-35B-A3B references by stage

| Stage | Upstream commits |
|---|---|
| S3 Op parameterization | `e66c49a1`, `ee204498`, `6d1c9fa7`, `08dfdf1b`, `2cfc0d1f`, `53cf4f61`, `49dab067`, `a9cebd3b`, `a2044737`, `b2b595ff`, `ed93a4de`, `1de1376c`, `7596432b`, `65676ce0`, `8c7f058a`, `e4671ba3`, `2d1eba3c`, `69a97660`, `f7afbbb3` |
| S5 converter and recipe | `2519b6fd`, `fd2710a4`, `9cff1281`, also `424c733b` |
| S6 main path | `2fa1f092`, `f137bad8`, `5e183802`, `b6d18d47`, `7525a87e`, `0cb166e4`, also `e66c49a1` and `a9cebd3b` |
| S7 causal DFlash2 | `cb6b94f0`, `424c733b`, `edee5429` |
| S9 frontend and serving | `85a85648`, `ce8f9746`, `9ac6919c`, `7475be95`, also `0cb166e4` |

### Evaluated candidates

No upstream correctness fix in this range applies to code the fork runs. The performance items
below share a shape or Op family with the product; none is ported without native evidence.

| Upstream | Item | Decision |
|---|---|---|
| `dc2a56fb` | Vectorized code and scale loads in the NVFP4 A16 sliced-K decode MMA at n5120_k6144, the 27B attention-output shape | Not selected. Upstream's kernel tree differs; worth a `tools.kdev` bound check against the native 27B decode route. |
| `bc72f853` | Programmatic dependent launch overlapping A4 activation quantization with the NVFP4 GEMM | Not selected. Prefill only, and the fork's NVFP4 routes do not use programmatic launch; try it under `tools.kdev` if 27B prefill work resumes. |
| `3fb2bd62` | Tile tuning of the n96_k5120 GDN control projection, the 27B gate shape | Not selected. The native `gdn_gating_proj` route is retained; the projection is a small share of a round. |
| `e4671ba3`, `2d1eba3c`, `8c7f058a`, `65676ce0` | QSA indexer radix top-k, block-union sparse GQA, fused HC combine/norm/mix, register-direct GDN recurrence | Port in S3 for Qwen4. After S3, the same ideas are candidates for Flash-Next's own QSA, HC and GDN Ops, judged with native measurements. |
| `8e464812` | xgrammar backports of token-boundary handling and LRU value release | Not applicable. The token-boundary fix covers a byte literal that ends inside a token before token-level free text; the fork's Qwen grammars have no token edges (`any_text` compiles to byte classes), and its Mistral v15 grammars reach their free text (`ExcludeToken`) only after a special token. Pinned v0.2.5 stores raw pointers in its LRU list, so eviction already releases the cached value. |
| `22c225b6` | Memset nodes in switchable graph sections trigger Xid 31 | Not applicable. The fork never enables or disables graph nodes. |
| `40dec5ff` | `cudaStreamGetDevice` on a capturing stream fails on CUDA 13.3 | Not applicable. The fork never queries a capturing stream's device, and its toolchain is CUDA 13.1. |
| `4461c968` | Malformed tool-call history returns 400 | Existing equivalent. `prompt_input` rejects invalid and non-object arguments as invalid input. |
| `ed0dcce7` | Optional BF16 GDN recurrent state | Not selected. FP32 GDN state is the fork's state contract. |

### Per-commit dispositions

| Upstream | Item | Disposition |
|---|---|---|
| `77418cfe` | fix(inference): eliminate redundant prompt work and prefill splits | Not applicable: upstream Jinja rendering and prefill planner. |
| `52e7cd7e` | perf(text): reduce Jinja rendering overhead | Not applicable: no Jinja engine. |
| `e8059c32` | fix(cache): preserve current input recovery under pressure | Not applicable: upstream context-cache recovery. |
| `4461c968` | fix(frontend): reject malformed tool history as invalid input | Existing equivalent: `prompt_input` rejects invalid or non-object tool arguments with a 400. |
| `13ebb92f` | fix(text): correct Jinja capture lifetimes and iteration | Not applicable: no Jinja engine. |
| `2ebf2937` | feat(linear): add tuned RTX 5090 NVFP4 dense FFN shapes | Not selected: Qwen4 dense H5120/I14336 shapes; retain native NVFP4 routes. |
| `f918cbdf` | feat(linear): add RTX 5090 FP8 projections and shared row views | Not selected: FP8 profile shapes outside the NVFP4 product. |
| `31a338eb` | feat(linear): add RTX 5090 Q4 full-vocabulary projection | Not selected: Q4 K5120 vocabulary head; no fork consumer. |
| `3b7229da` | feat(gated-residual): add RTX 5090 H5120 and FP8 mixing | Folded into S3: FP8 HC mix read at head (`6d1c9fa70`, `a20447370`); H5120 not ported. |
| `016b93ba` | perf(rmsnorm): specialize RTX 5090 whole-vector 20480 reduction | Folded into S3: HC-width RMSNorm read at head (d=8192, `7596432bc`). |
| `676e119c` | feat(qsa): add RTX 5090 four-head cache preparation | Folded into S3: QSA prepare read at head; four-head shape not ported. |
| `d01e04ba` | feat(qsa): add and tune four-head sparse GQA for current KV formats | Folded into S3: QSA sparse GQA read at head; four-head shape not ported. |
| `8c1e0c00` | perf(hc): accelerate small-column FP8 residual mixing | Folded into S3: FP8 HC mix read at head. |
| `0ae2e301` | perf(linear): tune RTX 5090 NVFP4 FFN decode tiles | Not selected: Qwen4 dense FFN tiles; retain native routes. |
| `51e30a8c` | perf(qsa): keep decode tile addresses in warp registers | Folded into S3: QSA decode tiles read at head. |
| `1fdb3716` | fix(context): correct multimodal prefix lookup and recovery work | Not applicable: upstream multimodal prefix cache. |
| `3b76b98c` | fix(context): unify reclamation and retention cost accounting | Not applicable: upstream context reclamation cost model. |
| `47bfd71a` | perf(ops): improve qwen4 dense decode kernels | Folded into S3: FP8 HC mix and GDN transition read at head. |
| `d076a505` | perf(hc): pipeline small-token FP8 mix kernels | Folded into S3: FP8 HC mix read at head. |
| `3fb2bd62` | perf(gdn): tune RTX 5090 control projection tiles | Not selected: n96_k5120 GDN control matches the 27B gate shape, but the fork keeps its native `gdn_gating_proj`; idea only. |
| `83fad460` | perf(linear): tune RTX 5090 FP8 vocabulary projection | Not selected: FP8 K5120 vocabulary head outside the product. |
| `0d32c2a6` | perf(gdn): prefetch ReplaySSM record inputs | Existing equivalent: native ReplaySSM. |
| `b31539c3` | perf(hc): overlap small-token mix stages | Folded into S3: FP8 HC mix read at head. |
| `dc2a56fb` | perf(linear): reduce NVFP4 decode staging overhead | Not selected: vectorized A16 code/scale loads at n5120_k6144 (27B attention output) are a decode idea needing native `tools.kdev` evidence. |
| `ca2c80da` | perf(linear): specialize Q4 draft head geometry | Not selected: K5120 Q4 draft head; Qwen4 proposal shapes come from `49dab0678`. |
| `bc72f853` | perf(linear): overlap NVFP4 activation quantization | Not selected: programmatic-launch overlap of A4 activation quantization is a prefill idea needing native evidence. |
| `8e464812` | fix(grammar): backport cache and token boundary fixes | Not applicable: no fork grammar has a byte literal before token-level free text (the Mistral v15 grammars enter it only after a special token), and pinned xgrammar v0.2.5 keeps raw pointers in its LRU list. |
| `9dd11157` | feat(linear): extend 34816-row NVFP4 A16 SwiGLU | Not selected: 27B n34816 A16 SwiGLU; retain native routes. |
| `7b87d895` | feat(linear): extend 28672-row NVFP4 A16 SwiGLU | Not selected: Qwen4 dense n28672 SwiGLU. |
| `b9907b64` | test(linear): cover NVFP4 A16 prefill contracts | Not applicable: tests for upstream linear kernels. |
| `bea6de86` | test(gdn): verify NVFP4 A16 state and benchmark contracts | Not applicable: tests for upstream GDN kernels. |
| `54466d12` | feat(runtime): expand concurrent execution capacity | Not applicable: upstream runtime capacity rewrite. |
| `d9ad9dea` | docs: consolidate architecture and usage guides | Not applicable: upstream documentation. |
| `a107b983` | perf(moe): optimize Spark block-scaled execution | Exclude: Spark MoE. |
| `0386059d` | feat(bench): use JSONL decode saturation workloads | Not applicable: upstream benchmark harness. |
| `454b922f` | docs: publish Flash Next Spark performance | Exclude: Spark performance documentation. |
| `0b346813` | perf(hc): refine Spark block mix dispatch | Exclude: Spark HC dispatch. |
| `72d72df3` | perf(models): shard HC and mHC sequences on Spark | Exclude: Spark sequence sharding. |
| `69b54747` | docs(perf): refresh Flash Next prefill measurements | Exclude: Spark performance documentation. |
| `ebdc67e5` | fix(cache): share retained prefixes across requests | Not applicable: upstream shared-prefix context cache. |
| `a3a3dd5b` | docs: plan dynamic speculative verification | Existing equivalent: native adaptive speculation. |
| `2492b0d2` | feat(ops,core): decouple proposal and verification widths across ops, records and graphs | Existing equivalent: native adaptive speculation and verify widths. |
| `706c896c` | feat(speculative): add optional context reservations and deterministic round geometry | Existing equivalent: native adaptive speculation. |
| `b846f087` | feat(qwen3_5): support dynamic speculative execution across mtp, dflash and dflash2 | Existing equivalent: native adaptive speculation. |
| `9073da51` | feat(qwen4_exp): support dynamic speculative execution and fused mtp graph gating | Existing equivalent: native adaptive speculation. |
| `35c70243` | feat(glm5next): support dynamic speculative execution and fused mtp graph gating | Exclude: GLM5Next. |
| `22f2e08f` | feat(ops): add ContextBucket contract, flat-graph patch harness and bench workloads | Existing equivalent: native ContextBucket. |
| `8d787285` | feat(ops): migrate qsa_indexer to ContextBucket and optimize bucket fast paths | Existing equivalent: native ContextBucket. |
| `520d9ce6` | feat(ops): migrate kpool_indexer to ContextBucket and fix ragged BF16 scheduling | Exclude: Kpool/MLA. |
| `4b7a5dee` | feat(ops): migrate qsa_sparse_gqa and kpool_sparse_mla to ContextBucket | Existing equivalent: native ContextBucket (Kpool part excluded). |
| `934994d5` | feat(ops): migrate sliding_window and context attention to ContextBucket | Existing equivalent: native ContextBucket. |
| `22db5620` | feat(ops): migrate causal_softmax_attention to ContextBucket with dynamic batch split pool | Existing equivalent: native ContextBucket. |
| `cbd9cded` | feat(models): adapt model execution to ContextBucket and restore full engine build | Existing equivalent: native ContextBucket. |
| `2d26188b` | feat(models): add flat kernel-slice graph patching and unified DecodeGraphSuite | Existing equivalent: native DecodeGraphSuite. |
| `6befabca` | refactor(glm5next): migrate decode graphs onto unified flat DecodeGraphSuite | Exclude: GLM5Next. |
| `2d46299c` | refactor(qwen4_exp): unify device and host-PLE decode graphs onto flat DecodeGraphSuite | Existing equivalent: native DecodeGraphSuite. |
| `73db35ee` | refactor(qwen3_5): migrate decode graphs onto DecodeGraphSuite and remove legacy child-graph hooks | Existing equivalent: native DecodeGraphSuite. |
| `90bae8dd` | feat(ops): add probability confidence readouts for speculative control | Existing equivalent: native adaptive speculation. |
| `58a54998` | feat(speculative): add physical cost model, corner calibration schedule, and adaptive controller | Existing equivalent: native adaptive speculation. |
| `d1e00f8b` | feat(speculative): wire cross-round adaptive controller and startup calibration across models | Existing equivalent: native adaptive speculation. |
| `e1852c20` | feat(speculative): add split-proposal narrowing, KV-gated mid-width graphs, and survival shrinkage | Existing equivalent: native adaptive speculation. |
| `70b74e84` | fix(speculative): refine masked split-proposal grants, prefix inheritance, and offload capacity bound | Existing equivalent: native adaptive speculation. |
| `df59d316` | feat(speculative): add length policy, startup calibration phase, and shared session helpers | Existing equivalent: native adaptive speculation. |
| `ba078e63` | feat(observability): distinguish speculative bypass from fallback across engine, logs, and dashboard | Not applicable: upstream observability and dashboard. |
| `9ebb72ed` | docs: align speculative execution, flat decode graphs, observability, and deployment examples | Not applicable: upstream documentation. |
| `2519b6fd` | feat(convert): replace grouped absmax with 1D discrete FP16 MSE quantization | Port in S5 as reference: `grouped_mse` FP16-scale search for the Q4/Q8 recipe codecs. |
| `74d0c827` | feat(ops): add ragged sequence prefill contracts and reference tests | Existing equivalent: native ragged prefill. |
| `362a0c56` | perf(tests): parallelize op test fixtures, oracles, and ctest scheduling | Not applicable: upstream test scheduling. |
| `2b375f7d` | feat(runtime): add multi-request prefill water-filling scheduler and session transactions | Existing equivalent: native ragged prefill. |
| `ad99d8c2` | feat(glm5next): implement ragged packed multi-request prefill | Exclude: GLM5Next. |
| `c90f2112` | feat(qwen3_5): implement ragged packed multi-request prefill | Existing equivalent: native ragged prefill. |
| `c39c171c` | feat(qwen4_exp): implement ragged packed multi-request prefill | Existing equivalent: native ragged prefill. |
| `c53a3341` | fix(prefill): resolve review findings in packed prefill, runtime cancel, and op guards | Existing equivalent: native ragged prefill. |
| `80c20078` | fix(runtime): count distinct materializing requests in prefill coalescing | Existing equivalent: native ragged prefill. |
| `63348f95` | feat(bench): add packed ragged benchmarks for conv, ple, gdn, and kda | Not applicable: upstream benchmarks. |
| `0e734136` | perf(ops): implement native varlen causal conv and kda input proj | Existing equivalent: native ragged prefill (KDA part excluded). |
| `6ea0a734` | perf(ops): implement native varlen ple lookup, conv, and state extract | Existing equivalent: native ragged prefill. |
| `a22ab9cf` | perf(ops): implement native varlen gated delta net recurrence | Existing equivalent: native ragged prefill. |
| `ad7d9c04` | perf(ops): implement native varlen kimi delta attention recurrence | Exclude: KDA. |
| `9bf72a9d` | feat(bench): add packed ragged benchmark for causal softmax attention | Not applicable: upstream benchmarks. |
| `279b11bd` | perf(ops): implement native varlen causal softmax attention | Existing equivalent: native ragged prefill. |
| `875768f7` | feat(bench): add packed ragged benchmarks for qsa pipeline | Not applicable: upstream benchmarks. |
| `05bdc598` | perf(ops): implement native varlen qsa prepare, indexer, and sparse gqa | Existing equivalent: native ragged prefill. |
| `1c4cc3db` | feat(bench): add packed ragged benchmarks for kpool mla pipeline | Exclude: Kpool/MLA. |
| `d662f80a` | perf(ops): implement native varlen kpool mla pipeline on spark | Exclude: Kpool/MLA on Spark. |
| `d0896e1f` | perf(ops): add native ragged kv_cache_append and migrate qwen3_5 mtp | Existing equivalent: native ragged prefill. |
| `cb90980e` | perf(ops): add scatter_ragged_last_columns and remove packed tail copies | Existing equivalent: native ragged prefill. |
| `c4390d74` | perf(ops): add native ragged D128 kv_cache_append and context_kv_materialize | Existing equivalent: native ragged prefill. |
| `a05e48f5` | perf(models): migrate qwen3_5 and glm5next packed dflash context to single-pass ragged | Existing equivalent: native ragged prefill. |
| `29279919` | fix(tests): update qwen3_5 mtp history real test for packed prefill sampling | Not applicable: upstream test. |
| `df6e0563` | refactor(models): gather packed prefill sampled hidden states in single pass | Existing equivalent: native ragged prefill. |
| `92942a15` | refactor(ops): split ragged causal softmax attention dispatch | Existing equivalent: native ragged prefill. |
| `e9549f96` | docs: document multi-request packed prefill, varlen ops, and grouped_mse | Not applicable: upstream documentation. |
| `65148de2` | perf(ops): redesign ReplaySSM records and linear streaming fold | Existing equivalent: native ReplaySSM. |
| `a3f439d3` | docs: update maintainer ReplaySSM contracts and verification rules | Existing equivalent: native ReplaySSM. |
| `ed0dcce7` | feat(ops,engine): add configurable BF16 linear attention recurrent state | Not selected: FP32 GDN state stays the state contract. |
| `4ad5fe14` | docs: document linear_state_dtype option and recurrent state contracts | Not selected: documents the BF16 linear-state option. |
| `40dec5ff` | fix(models,core): pass CudaExecutionView into graph capture callbacks | Not applicable: the fork never queries a capturing stream's device. |
| `da2c3929` | fix(core): support programmatic edges in DecodeGraphKernelPatch | Existing equivalent: native DecodeGraphSuite. |
| `35c28b50` | feat(core): unify D128 BF16/FP8 paged and cyclic KV cache storage | Not applicable: upstream KV storage containers. |
| `05834649` | feat(linear): add RTX 5090 BF16 linear_projection shapes | Exclude: Inkling2. |
| `f81318ed` | feat(linear): add RTX 5090 BF16 linear_split shapes | Exclude: Inkling2. |
| `77804442` | feat(linear): add RTX 5090 BF16 linear_pair 1024x2304 shape | Exclude: Inkling2. |
| `38d7a3bd` | feat(linear): add RTX 5090 BF16 linear_add 2304x3072 and 2304x9216 shapes | Exclude: Inkling2. |
| `418b4368` | feat(linear): add RTX 5090 BF16 linear_bias shapes | Exclude: Inkling2. |
| `ac2f786d` | feat(linear): add RTX 5090 BF16 linear_swiglu 18432x2304 shape | Exclude: Inkling2. |
| `605b4582` | feat(kv-cache): support 1024-slot cyclic prefix and ragged kv_cache_append on RTX 5090 | Exclude: Inkling2. |
| `526f576b` | feat(normalization): add H=2304 support to rmsnorm_pack_tail | Exclude: Inkling2. |
| `5e736de9` | feat(rope): add (24, 8) pair profile to rmsnorm_rope | Exclude: Inkling2. |
| `e3d18f86` | feat(rope): add 2D pairwise-interleaved rope_2d_interleaved op | Exclude: Inkling2. |
| `f05ec5cc` | feat(attention): add (24, 8) G=3 profile to sliding_window_attention | Exclude: Inkling2. |
| `0381bda6` | feat(attention): add (24, 8) G=3 1M profile to context_softmax_attention | Exclude: Inkling2. |
| `54e54d93` | feat(moe): add RTX 5090 topk_sigmoid_route for H=2304, E=128, K=8 | Exclude: Inkling2. |
| `6d2c21fb` | feat(moe): add RTX 5090 softcapped NVFP4_MUL and MXFP8 routed_swiglu | Exclude: Inkling2. |
| `66b7fefc` | feat(sampling): generalize sparse draft speculative_accept for arbitrary token domains | Exclude: Inkling2. |
| `c389f52e` | feat(elementwise): add logit_softcap op | Exclude: Inkling2. |
| `da593638` | feat(normalization): add weighted_sum_rmsnorm op | Exclude: Inkling2. |
| `2630b64e` | feat(normalization): add scaled_residual_add_layer_norm op | Exclude: Inkling2. |
| `17d46a79` | feat(ops): add block_attn_res op | Exclude: Inkling2. |
| `7facb623` | feat(ops): add short_conv op with fused block_attn_res path | Exclude: Inkling2. |
| `07b4b693` | feat(ops): add RTX 5090 loop_message_blend_rmsnorm op | Exclude: Inkling2. |
| `7d8d0fac` | feat(sampling): add RTX 5090 markov_head ops | Exclude: Inkling2. |
| `67780650` | feat(attention): add RTX 5090 relative_attention_prepare and cyclic KV commit (BF16+FP8) | Exclude: Inkling2. |
| `330f38c0` | feat(attention): add RTX 5090 relative_softmax_attention (BF16+FP8 KV) | Exclude: Inkling2. |
| `52d00192` | docs(inkling2): document RTX 5090 extended and new operator contracts | Exclude: Inkling2. |
| `91b225ef` | docs(inkling2): specify full-model RTX 5090 integration plan and component contracts | Exclude: Inkling2. |
| `770c398c` | feat(convert): add Inkling2 checkpoint adapter and official recipe | Exclude: Inkling2. |
| `7ad5d4db` | feat(text): add o200k BPE pre-tokenizer split mode | Exclude: Inkling2 o200k tokenizer. |
| `dd900668` | feat(inkling2): add Inkling frontend, block output decoder, and image processor | Exclude: Inkling2. |
| `1492eb7c` | feat(config): add swa_kv_dtype and dspark speculative backend options | Exclude: Inkling2 configuration. |
| `afb4ee56` | feat(inkling2): add config, model definition, and weight loading | Exclude: Inkling2. |
| `5c5684d1` | feat(linear): add RTX 5090 BF16 32x2304 pair projection | Exclude: Inkling2. |
| `bcd4e594` | fix(convert): align Inkling2 attention packing groups with split kernels | Exclude: Inkling2. |
| `7ae7dc26` | fix(inkling2): disable thinking in constrained grammars when thinking is off | Exclude: Inkling2. |
| `d3028fce` | feat(inkling2): add state, modular text execution, CUDA graph, and engine registration | Exclude: Inkling2. |
| `88fa42de` | feat(inkling2): add PE-Lang vision encoder and multimodal execution | Exclude: Inkling2. |
| `04983e9f` | feat(attention): add block-wide cyclic sliding window attention for (24, 8) | Exclude: Inkling2. |
| `19d23a91` | feat(inkling2): add DSpark speculative backend and Markov RNN head | Exclude: Inkling2. |
| `e450a13e` | test(inkling2): accept calibrated AllowA4 NVFP4_MUL uses in loading test | Exclude: Inkling2. |
| `2d862b58` | perf(ops): eliminate FP64 RMS fallback and widen cluster prefill in loop_message | Exclude: Inkling2. |
| `243b0c59` | perf(ops): optimize RTX 5090 relative attention decode, verify, and prefill | Exclude: Inkling2. |
| `2185621f` | perf(ops): optimize softcapped NVFP4 and MXFP8 MoE kernels for rtx5090 | Exclude: Inkling2. |
| `2a910d34` | perf(ops): optimize block_attn_res and short_conv for rtx5090 | Exclude: Inkling2. |
| `cc8e8153` | perf(inkling2): optimize markov_head, adaptive dspark graphs, and resident decision | Exclude: Inkling2. |
| `ba3e4163` | fix(speculative): fix DSpark adaptive depth recovery and cost features | Exclude: Inkling2 DSpark. |
| `89bce4f8` | fix(inkling2): enforce direct body output when thinking is disabled | Exclude: Inkling2. |
| `b2514a7a` | chore(bench): support dspark7, swa-kv-dtype, and synthetic jsonl fixture | Exclude: Inkling2 benchmarks. |
| `38d71306` | chore(bench): support custom saturation messages in concurrency runner | Not applicable: upstream benchmark harness. |
| `5bba04ab` | docs(performance): add Inkling-2-Mini RTX 5090 serving performance page | Exclude: Inkling2. |
| `346ae67e` | docs(model-card): add Inkling-2-Mini model card and evaluation report | Exclude: Inkling2. |
| `e6a41189` | docs(inkling2): add deployment example, user guides, and architecture reference | Exclude: Inkling2. |
| `5aaa6486` | docs(agents): clarify floating-point and speculative decoding validation | Not applicable: upstream agent instructions. |
| `afeab9fc` | refactor(sampling): unify vocabulary sampling ops and models::Vocabulary | Existing equivalent: native Vocabulary. |
| `22c225b6` | fix(graph): forbid memset nodes in switchable sections and linear_topk merge | Not applicable: the fork never enables or disables graph nodes. |
| `2fa1f092` | refactor(qwen4): evolve qwen4_exp to qwen4 with legacy artifact compatibility | Port in S6 as reference: Qwen4 config and definition; legacy `qwen4_exp` compatibility not ported. |
| `e66c49a1` | feat(qwen4): support FP8 HC mix, 1-parent QSA, and quantized embeddings | Port in S3 and S6 as reference: FP8 HC mix, one-parent QSA, quantized embeddings. |
| `ee204498` | feat(ops): register Qwen4 FP8 A8 activation quantization widths | Port in S3 as reference: FP8 A8 quantization widths. |
| `6d1c9fa7` | feat(ops): add RTX 5090 gated_residual h2048 norm_combine and FP8 mix | Port in S3 as reference: h2048 HC combine and FP8 mix. |
| `08dfdf1b` | feat(ops): add RTX 5090 QSA q16/kv2 ratio-8 support and split-D optimization | Port in S3 as reference: QSA q16/kv2 ratio 8. |
| `2cfc0d1f` | feat(ops): add RTX 5090 NVFP4 h2048_i512_e256_k8 MoE and FP8 shared | Port in S3 as reference: NVFP4 h2048_i512_e256_k8 MoE, FP8 shared expert. |
| `fd2710a4` | feat(convert): add Qwen4-35B-A3B converter, 3D NVFP4 bank encoding, and official recipes | Port in S5 as reference: converter, 3D NVFP4 bank encoding, official recipe. |
| `53cf4f61` | feat(ops): add RTX 5090 GDN input_conv FP8 [12288, 2048] support | Port in S3 as reference: GDN FP8 input_conv [12288, 2048]. |
| `85a85648` | feat(qwen4): decouple Qwen4 chat/reasoning/tool frontend protocol and template | Port in S9 as reference: chat, reasoning and tool frontend. |
| `49dab067` | feat(ops): add RTX 5090 Qwen4 linear, split, Q4 proposal, BF16 PLE, and FP8 embedding shapes | Port in S3 as reference: linear, split, Q4 proposal, PLE and embedding shapes. |
| `a9cebd3b` | feat(qwen4): generalize PLE width (128/160) and add Host RAM placement | Port in S3 and S6 as reference: PLE width 128/160; host placement policy not ported. |
| `ce8f9746` | chore(qwen4): wire default_sampling_defaults in startup and document GDN FP8 shape | Port in S9 as reference: default sampling parameters. |
| `a2044737` | refactor(ops): split RTX 5090 FP8 hc_mix by shape and harden invariants | Port in S3 as reference: FP8 HC mix by shape. |
| `b2b595ff` | refactor(ops): harden NVFP4 h2048 MoE absent-expert safety, TMA layering, and shape dispatch | Port in S3 as reference: MoE absent-expert safety and dispatch. |
| `ed93a4de` | refactor(ops): clean up QSA q16/kv2 layering, planning authority, and dead instantiations | Port in S3 as reference: QSA q16/kv2 final layering. |
| `f137bad8` | refactor(qwen4): decouple FFN, PLE driver, and MTP for Dense/MoE family | Port in S6 as reference: Dense/MoE FFN and PLE driver split. |
| `896d268f` | fix(runtime): pack shared blocks in context capacity estimate and raise WSL2 default headroom | Existing equivalent: native KV capacity sizing and `--kv-capacity-headroom`. |
| `a235e5ba` | revert(runtime): restore uniform 512MiB default memory headroom | Existing equivalent: `--kv-capacity-headroom`. |
| `1de1376c` | perf(moe): fuse h2048 small-batch T=1..16, persistent TMA down, and TMA router | Port in S3 as reference: fused small-batch MoE, TMA down and router. |
| `7596432b` | perf(ops): tune Q4/FP8 LM head & splits, d=8192 RMSNorm, and cluster-fused PLE | Port in S3 as reference: Q4/FP8 LM head, d=8192 RMSNorm, fused PLE. |
| `65676ce0` | perf(gdn): register-direct recurrence, qkh-dedup prepare, and fused input-conv control | Port in S3 as reference: GDN recurrence, prepare and input-conv control. |
| `5e183802` | perf(qwen4): optimize PLE host/NEON pipeline and fuse resident graph decision/prefix | Port in S6 as reference: resident decision/prefix fusion; NEON host PLE not ported. |
| `8c7f058a` | perf(hc): add fused hc_combine_norm_mix for RTX 5090 decode and prefill | Port in S3 as reference: fused `hc_combine_norm_mix`. |
| `e4671ba3` | perf(qsa): accelerate RTX 5090 indexer with SIMT micro-batch scoring, radix top-k, and M1 buckets | Port in S3 as reference: QSA indexer scoring and radix top-k. |
| `2d1eba3c` | perf(qsa): add block-union sparse GQA, rectangular prepare-update fusion, and M1 buckets | Port in S3 as reference: block-union sparse GQA, prepare-update fusion. |
| `69a97660` | feat(ops): replace gated_fp8 with generalized gated_rmsnorm_linear | Port in S3 as reference: `gated_rmsnorm_linear`. |
| `b6d18d47` | perf(qwen4): wire fused HC, GDN, PLE, and QSA ops into execution | Port in S6 as reference: fused-op wiring in the layer schedule. |
| `f7afbbb3` | perf(moe): enable single-pass 8192-token slice for h2048 nvfp4 | Port in S3 as reference: 8192-token MoE prefill slice. |
| `613fcccf` | fix(tests): gate rtx5090-only dense qwen4 loading tests by target | Not applicable: upstream test gating. |
| `8490d7bf` | fix(qsa): support CUDA graph bucket patching up to 256 slots on RTX 5090 | Existing equivalent: native graph patching. |
| `7525a87e` | fix(qwen4): restore global RMSNorm for MTP pre_fc_norm_hidden | Port in S6 as reference: MTP `pre_fc_norm_hidden` is a global RMSNorm. |
| `9ac6919c` | fix(serve): accept Qwen4 reasoning_effort=off in chat_template_kwargs | Port in S9 as reference: `reasoning_effort=off` in `chat_template_kwargs`. |
| `0cb166e4` | docs(qwen4): add Qwen4-35B-A3B config example, user guides, architecture reference, and eval config | Port in S6 and S9 as reference: architecture reference, user guides. |
| `50894343` | fix(engine): allow non-owner resident units to reclaim cold cache under pressure | Not applicable: upstream resident-unit cache reclaim. |
| `85ccbb83` | chore(eval): tune Qwen4-35B-A3B text_full thinking budget and long_context spec | Not applicable: upstream evaluation configuration. |
| `cbe31803` | perf(context): eliminate quadratic reclaim, restore, and pause CPU stalls | Not applicable: upstream context directories. |
| `cb6b94f0` | feat(ops): add Qwen4-35B-A3B DFlash2 operators and RTX 5090 shapes | Port in S7 as reference: Qwen4 DFlash2 operators and shapes. |
| `424c733b` | feat(convert,dflash): support causal DFlash2 config, Q8 codebooks, and Qwen4 DFlash2 recipe | Port in S5 and S7 as reference: causal DFlash2 config, Q8 codebooks, recipe. |
| `9cff1281` | test(convert): cover Qwen4 causal DFlash2 and Q8 mixed recipe | Port in S5 as reference: converter tests for causal DFlash2 and Q8. |
| `edee5429` | feat(qwen4): support causal DFlash2 speculative decoding | Port in S7 as reference: causal DFlash2 execution. |
| `7475be95` | chore(config): default RTX 5090 Qwen4-35B-A3B example to DFlash2 | Port in S9 as reference: DFlash2 as the serving default. |

## Review of 27df5a34..92835052 (2026-11-09)

Reviewed all 237 commits at the fetched `upstream/dev` snapshot (2026-10-19 through
2026-11-09). Every commit was triaged by subject and changed paths; every commit touching shared
serving, frontend, media, artifact, core, grammar, or public Engine code, and every candidate
fix, was judged from its diff. No commit was selected for porting.

### Evaluated candidates

| Upstream | Item | Decision |
|---|---|---|
| `a062e016` | Listener uses `SO_REUSEADDR` instead of httplib's default `SO_REUSEPORT` | Not selected. The fork keeps httplib's default socket options, so a second same-user server can bind the same port. Small port if that becomes a problem. |
| `58733a86`, `1e902680` | libjpeg decoding matched to Pillow; bilinear full-chroma swscale conversion | Not selected. The fork's `SWS_POINT` chroma conversion differs from Pillow. A port adds a libjpeg-turbo dependency and `setjmp` error handling, raises video-frame conversion cost, and changes decoded pixels under existing media cache identities. |
| `45f74287` | Streams wait for Engine admission before sending SSE headers | Not selected. Most capacity errors already fail at submission with an HTTP status; waiting would withhold headers for the whole queue wait. |
| `d602894a` | Workspace layout cursor survives an overflow exception | Not selected. Reachable only through u64 overflow, which real shapes cannot produce. |
| `4ec903a0` | Direct I/O windows planned from per-file `statx` alignment | Not selected. The fork's fixed 4 KiB direct-I/O planning loads correctly from the local ZFS pool; port it if a load ever fails with `EINVAL`. |
| `1407c62f` | Tool strings compiled as one terminal byte automaton | Not selected. Rewrites upstream's vendored xgrammar; the fork pins xgrammar v0.2.5 with its own patches and has no measured tool-grammar compile-latency need. |
| `5bad0c16` | Bank-conflict swizzle for staged NVFP4 code rows | Not selected. Lives in upstream's A16 kernel tree, which the fork lacks; any analogous change needs native `tools.kdev` evidence. |
| `9822c38d` | Whitespace in JSON output | Already ported as `61275549`. |
| `6dd2b1b4` | Configurable startup memory headroom | Existing equivalent: `--kv-capacity-headroom`. |
| `419d637d`, `2b13afa5` | Thinking-token counting without a budget; token counts in context errors | Existing equivalents: reasoning tokens count independently of a budget, and context-capacity errors already report prompt and capacity tokens. |
| `704fa68d`, `41da21f4`, `a754fcf3`, `77c2e5e2`, `76b5370b`, `77241ffb` | Terminal-publication ordering, fragmentation, starvation, preemption, and reclaim fixes | Not applicable: they fix upstream's unified context pool and preemptive scheduler, which the bounded FIFO Engine does not use. |

### Excluded by product contract

The remaining commits are outside the current product: DGX Spark/GB10 shape tuning (MXFP8,
Block-FP8, BF16, and NVFP4 `dgx_spark` schedules); GLM5Next, including its DFlash2 integration;
Qwen4-exp; MoE and expert/tensor parallelism; KDA, Kpool/MLA, QSA, and mHC operators;
FP4-Local checkpoints; NCCL and native distributed collectives; upstream's unified context
pool, observability snapshot API, and monitoring dashboard; and benchmark, evaluation, and
documentation changes for those paths. The large mixed refactors among them (`697979a4`,
`2705a728`, `5551d9b1`, `5b834fc3`, `e0114c70`) replace upstream runtime architecture rather
than fix behavior shared with this fork.

## Review of e31bc99b..27df5a34 (2026-10-19)

Reviewed all 226 commits at the fetched `upstream/dev` snapshot. These are selective ports into
the fixed RTX 5090 product, with no upstream ancestry merge.

### Selected ports and existing equivalents

| Source | RTX 5090 decision |
|---|---|
| `4201b5d2` | Not applicable: the Engine retains one exclusive prefill owner through finalization. No decode or admission can overwrite the initialized DFlash ingress between chunks; its stable lane and KV binding do not migrate. Upstream uses a different scheduling/state-slot model. |
| `a8e212ac`, AMD `7bcc26a67` | Ported per-encode BPE scratch and adjacency/generation-checked heap merges above 64 bytes. Kept this fork's packed emission tables and scalar short-word route. Equal ranks select the leftmost pair. Context migration/Jinja changes in the source commit are not imported. |
| `81c8ce09`, AMD `7bcc26a67` | Ported decimal source-preservation checks at raw HTTP, CLI messages, and Engine schema-string boundaries. Exact integer literals remain integers; inexact schema assertions reject before serialization with a source pointer. Broader number/tuple language expansion is not selected. |
| `91d568a6`, AMD `7bcc26a67` | Adapted the finite LayerNorm overflow finding to CUDA. Ordinary FP32 Welford routes remain; rows with overflowed moments or variance-plus-epsilon use an exceptional FP64 evaluation before BF16 publication. No AMD normalization or Spark dispatch is imported. |
| `75a89050` | No blanket cancellation fence: startup-owned buffers and same-compute-stream reuse preserve device lifetime. Startup/failure cleanup already fences before release. This retains the commit-tail overlap rather than imposing an unneeded wait. |
| `064965c7` | Production page publication already passes its caller stream; the source activation-store/default-stream path is absent. |
| `911d34db`, `452c3f5f` | Existing native copy holds preserve admission sources. Upstream's preemptive context forest, recovery scorer, and reclaim machinery are absent; the bounded FIFO scheduler and RAM/disk ownership remain. |
| `68c54356` | No Jinja trimming path: the native Qwen frontend owns its source boundaries. |
| `abb7f14f`, `08902f73`, `eb6696ae`, `41e50d0d` | Existing metrics, EBNF/JSON constraints, and constrained tool calls cover the corresponding product needs. No replacement runtime or grammar integration is imported. |
| `1cfdb4d6` | Native pair widening requires CUDA 13.2; the supported toolchain is CUDA 13.1. Existing exact codec expansion remains. |

Implementation commits: tokenizer `3db63dbb`, LayerNorm `f4b8aa25`, and schema precision
`12e3e78c`.

### Candidates not selected

The attention rewrites (`23b0997d` through `a012e2bc`, `7f6aafed`, `d44ab584`) use upstream's
own cache layouts, work partitions, and graph topology. This fork retains its qualified
NVFP4/INT8/BF16 attention and compact C<=6 verification routes. No comparative operator or
Engine speed claim is made, and no upstream schedule threshold is adopted without native
qualification. The same applies to matching BF16 Vision shapes in upstream's linear tuning;
matching dimensions alone do not establish a faster route.

Spark, multi-rank execution, new checkpoints, MoE offload, QSA/PLE/HC, and the upstream
preemptive scheduler are outside the product contract.

### Verification

Qualification used the RTX 5090, `sm_120a`, CUDA 13.1/GCC 13 Release builder and the explicit
`qwen3.8-nvfp4-flash2-nvfp4-bf16codebook-from-bf16/qwen3_8_27b_nvfp4_dflash_nvfp4.ninfer`
artifact under the existing models mount. Engine and HTTP checks used NVFP4 KV.

- Warnings-as-errors CLI/server and affected-test builds pass. The final fast suite passes
  132 non-real checks; two optional artifact load-plan checks skip. All nine final focused CTest checks pass, including C3 real-model constrained
  generation with ordinary decode and DFlash, frontend/tool grammar, three protocol schemas,
  raw JSON/CLI input, runtime mechanisms, and LayerNorm.
- Raw HTTP checks pass all 14 schema-number rejections: response schemas on Chat/Responses,
  tool schemas on all three protocols, and Responses/Anthropic tools with an extraneous
  `function` field, with streaming both enabled and disabled. Errors are HTTP 400
  before SSE and retain the assertion pointer. Valid constrained Chat generation passes in
  non-streaming and SSE modes after the rejections.
- Tokenizer correctness compares exact IDs against 28 frozen independent official-tokenizer
  goldens, including Unicode, rank ties, long words, and the short/heap boundary. The existing
  official tokenizer/frontend and literal-provenance checks also pass.
- LayerNorm compares BF16 output directly with the existing independent naive FP64 formula
  from represented BF16 inputs, weights, and bias at Vision D1152. Cases cover aligned warp
  and unaligned scalar routes, ordinary and near-constant data, finite extreme BF16 values,
  and finite variance whose addition to epsilon overflows FP32. The existing numerical
  criterion is unchanged: relative L2 1.9e-3, gross absolute 2e-4, and gross relative to maximum
  reference 2.7e-3. Moment-overflow fixtures use exactly representable nontrivial affine outputs to
  isolate normalization overflow from BF16 rounding ties. Memcheck reports zero errors and
  racecheck reports zero errors/warnings. LayerNorm is included in both sanitizer labels.
- Independent reviews of tokenizer invariants/benchmark scope, schema admission/error
  contracts, and LayerNorm mathematics/synchronization completed without unresolved findings.
  Active schema locations are selected by protocol, including flat tools carrying extraneous
  `function` metadata; unsupported Anthropic output formats keep their existing classification.
- Clang-tidy 22.1.8 reports zero diagnostics across 12 affected translation units. Pinned
  formatter/linter/file checks, changed-document reference review, and `git diff --check` pass.

Tokenizer-only timing used the Ryzen 9 7950X3D, GCC 13 `-O3 -std=c++20`, and the same official
Qwen3.8 tokenizer before/after the port. ABBA order used five samples per invocation, 100
encodes per sample for ordinary/identifier text and ten for the long word. Combined median
microseconds per encode were 75.15 -> 67.62 for 5,700 bytes of ordinary prose, 91.09 -> 87.79
for 6,600 bytes of identifiers, and 58,903 -> 694.5 for one 8,192-byte word (84.8x). Token counts
matched. These are CPU tokenizer measurements; no Engine TTFT, decode-throughput, or CUDA
speedup is claimed.

### Per-commit dispositions

The following table accounts for every commit in the reviewed range. “Retain” selects the
current implementation; “exclude” identifies work outside the product contract. The detailed
selected and cross-cutting decisions above govern mixed-purpose commits.

| Upstream | Item | Disposition |
|---|---|---|
| `23b0997d` | perf: reorganize and tune bf16 causal attention | Retain native attention layouts, dispatch, and graph contracts. |
| `4e8939d6` | perf: reorganize and tune fp8 causal attention | Retain native attention layouts, dispatch, and graph contracts. |
| `98ba2dac` | perf: stabilize bf16 attention graphs and live partitioning | Retain native attention layouts, dispatch, and graph contracts. |
| `5a15a166` | perf: unify fp8 attention graphs and query tiling | Retain native attention layouts, dispatch, and graph contracts. |
| `20a36378` | perf: organize and tune int8 causal attention | Retain native attention layouts, dispatch, and graph contracts. |
| `1192ad76` | perf: organize and tune nvfp4 causal attention | Retain native attention layouts, dispatch, and graph contracts. |
| `a637f28f` | perf: organize and tune k8v4 causal attention | Retain native attention layouts, dispatch, and graph contracts. |
| `1737ca11` | refactor: share causal attention primitives | Retain native attention layouts, dispatch, and graph contracts. |
| `a012e2bc` | fix: align attention qualification and engine graph planning | Retain native attention layouts, dispatch, and graph contracts. |
| `582c9a8f` | fix(bench): use varied inputs and restore mutable operands | Retain independent native benchmark/test fixtures. |
| `909fb087` | perf(linear): optimize fp8 34816x5120 with tma split-k | Retain qualified native routes; no unmeasured schedule import. |
| `344d69b8` | perf(linear): tune fp8 14336x5120 for mxfp8 | Retain qualified native routes; no unmeasured schedule import. |
| `7489500d` | perf(linear): tune fp8 16384x5120 decode and tma schedules | Retain qualified native routes; no unmeasured schedule import. |
| `b3f018ab` | perf(linear): tune fp8 5120x6144 tma schedules | Retain qualified native routes; no unmeasured schedule import. |
| `7ede9b44` | perf(linear): tune fp8 5120x17408 tma and split-k routes | Retain qualified native routes; no unmeasured schedule import. |
| `40bfe7dc` | perf(ops): tune fp8 fused projections with tma split-k | Retain qualified native routes; no unmeasured schedule import. |
| `7f6aafed` | perf(attention): optimize fp8 and k8v4 prefill with split-kv | Retain native attention layouts, dispatch, and graph contracts. |
| `c1c48a6a` | bench(serve): make kv cache dtype configurable | Native benchmarks already select KV dtype. |
| `d23835c1` | docs(perf): refresh qwen3.8 fp8 kv serving results | Retain native authorities/tooling; no product change. |
| `84cf93e4` | perf(linear): use native fp8 to bf16 conversion | Retain native codec routes; no FP8 weight-profile expansion. |
| `1cfdb4d6` | perf(linear): use native nvfp4 a16 decoding | Exclude CUDA 13.2-only expansion on CUDA 13.1. |
| `4201b5d2` | fix(runtime): bind dflash prefill controls per chunk | Retain exclusive prefill; no interleaved decode/state-slot migration. |
| `d44ab584` | perf(attention): extend grouped small prefill | Retain native attention layouts, dispatch, and graph contracts. |
| `a667efdd` | refactor(rope): derive launch capacity from device sm count | Retain native ownership and module organization. |
| `417eb3d6` | refactor(ops): derive norm and moe launches from device sm count | Exclude other hardware, model, or distributed execution. |
| `e621c7d6` | refactor(attention): derive launch plans from device sm count | Retain native ownership and module organization. |
| `064965c7` | refactor(kv): require explicit publication streams | Already explicit production publication streams. |
| `75a89050` | fix(runtime): wait for compute before request cleanup | Retain same-stream cancellation and existing failure fences. |
| `b9114396` | feat(runtime): replace context cache and add preemptive scheduling | Exclude upstream context/model runtime replacement. |
| `a8e212ac` | perf(engine): reduce preparation and context management overhead | Port tokenizer; retain native context/transfer ownership. |
| `f854788b` | bench: expand ttft workloads and recovery diagnostics | Retain native workload/recovery diagnostics. |
| `c772812b` | fix: align serving benchmarks and docs with runtime contracts | Retain native serving benchmark contract. |
| `abb7f14f` | feat(serve): expose prometheus runtime and request metrics | Retain existing metrics contract. |
| `68c54356` | fix(frontend): preserve cache boundaries through template trimming | No Jinja consumer. |
| `7e2973ee` | build: vendor xgrammar cpu core | Retain pinned patched CPU grammar dependency. |
| `911d34db` | fix(runtime): preserve cache sources across admission waits | Retain native copy-hold source ownership. |
| `a643abcd` | docs: streamline agent guidance and align references | Retain native authorities/tooling; no product change. |
| `08902f73` | feat: add gbnf constrained decoding across generation backends | Retain EBNF constraints; no GBNF syntax expansion. |
| `eb6696ae` | feat: add json mode and schema constrained decoding | Already supports JSON/schema constraints. |
| `41e50d0d` | feat: add constrained tool calling | Already supports constrained tools. |
| `624dcdd4` | fix(bench): share cold timing quantiles | Retain native timing/report contract. |
| `35e9b5c8` | feat(ops): support and tune q8 linear 2560x6144 | Retain qualified native routes; no unmeasured schedule import. |
| `04ded76f` | feat(ops): support and tune q8 linear 12288x2560 | Retain qualified native routes; no unmeasured schedule import. |
| `8f0aa859` | feat(ops): support and tune q8 linear 10240x2560 | Retain qualified native routes; no unmeasured schedule import. |
| `58ab3f22` | feat(ops): support and tune q8 linear 6144x2560 | Retain qualified native routes; no unmeasured schedule import. |
| `471924b0` | feat(ops): support and tune bf16 linear 48x2560 | Retain qualified native routes; no unmeasured schedule import. |
| `cd521ab7` | feat(ops): support and tune q8 linear 16384x2560 | Retain qualified native routes; no unmeasured schedule import. |
| `f58e32e0` | feat(ops): support and tune bf16 linear 96x2560 | Retain qualified native routes; no unmeasured schedule import. |
| `714c5149` | feat(ops): support and tune bf16 linear 1664x2560 | Retain qualified native routes; no unmeasured schedule import. |
| `bcdcbd45` | feat(ops): support and tune compact bf16 linear 324x10240 | Retain qualified native routes; no unmeasured schedule import. |
| `8beb4cdd` | feat(ops): support and tune bf16 linear 320x10240 | Retain qualified native routes; no unmeasured schedule import. |
| `16bdb491` | feat(ops): support and tune compact bf16 linear 10240x320 | Retain qualified native routes; no unmeasured schedule import. |
| `2553e26e` | feat(ops): support and tune bf16 linear 12800x2560 | Retain qualified native routes; no unmeasured schedule import. |
| `cf91c818` | feat(ops): support and tune full-vocabulary bf16 linear 248320x2560 | Retain qualified native routes; no unmeasured schedule import. |
| `07e1f8c3` | feat(ops): support and tune bf16 linear 13952x2560 | Retain qualified native routes; no unmeasured schedule import. |
| `d0f91cd9` | feat(ops): support and tune bf16 linear 2560x6144 | Retain qualified native routes; no unmeasured schedule import. |
| `070fa61a` | feat(ops): support and tune bf16 linear 2560x2560 | Retain qualified native routes; no unmeasured schedule import. |
| `7971ff18` | feat(ops): support and tune bf16 vision linear 1152x1536 | Retain qualified native routes; no unmeasured schedule import. |
| `c02a07b4` | feat(ops): support and tune bf16 vision linear 3456x1152 | Retain qualified native routes; no unmeasured schedule import. |
| `dd73c88e` | feat(ops): support and tune bf16 vision linear 1152x1152 | Retain qualified native routes; no unmeasured schedule import. |
| `9879d052` | feat(ops): support and tune compact bf16 vision linear 4304x1152 | Retain qualified native routes; no unmeasured schedule import. |
| `a64b5eea` | feat(ops): support and tune compact bf16 vision linear 1152x4304 | Retain qualified native routes; no unmeasured schedule import. |
| `b21780f3` | feat(ops): support and tune bf16 merger linear 4608x4608 | Retain qualified native routes; no unmeasured schedule import. |
| `15cba227` | feat(ops): support and tune bf16 merger linear 2560x4608 | Retain qualified native routes; no unmeasured schedule import. |
| `8ffa3131` | feat: add choice and regex constrained decoding | Do not expand choice/regex surface. |
| `2734a56e` | feat: extend constrained decoding composition and diagnostics | Retain documented schema subset and diagnostics. |
| `81c8ce09` | feat: support tuple schemas and bounded numbers | Port source precision; retain current admitted number/array language. |
| `84d1cf02` | docs: record qwen4exp support and linear plans | Retain native authorities/tooling; no product change. |
| `d8c0fa6f` | feat: add qwen4exp weight conversion and paged nf4 | Exclude other hardware, model, or distributed execution. |
| `dc8b58fb` | docs: define independent qwen4exp op tasks | Retain native authorities/tooling; no product change. |
| `30e3a92f` | docs: plan main workspace qwen4exp tasks | Retain native authorities/tooling; no product change. |
| `be9ad8a3` | feat: define ple shared op contracts | Exclude other hardware, model, or distributed execution. |
| `a0d27b22` | feat: support mixed row spans in paged kv | Exclude upstream context/model runtime replacement. |
| `f2620157` | feat(ops): add qwen4exp gdn shapes and reorganize gdn operators | Exclude other hardware, model, or distributed execution. |
| `fbd285b5` | docs: define expert weight cache and offload design | Retain native authorities/tooling; no product change. |
| `be12563a` | feat(ops): implement ple convolution and state extraction | Exclude other hardware, model, or distributed execution. |
| `d6a8de0e` | feat(ops): add qsa split input projections | Exclude other hardware, model, or distributed execution. |
| `1a9d676e` | feat(ops): add qsa tail extraction | Exclude other hardware, model, or distributed execution. |
| `30b489f6` | feat(ops): add bf16 qsa prepare | Exclude other hardware, model, or distributed execution. |
| `d02703e2` | docs(qsa): remove intermediate bf16 key rounding | Retain native authorities/tooling; no product change. |
| `fc4e3331` | feat(ops): support quantized kv in qsa prepare | Exclude other hardware, model, or distributed execution. |
| `e70fc17f` | feat(ops): add qsa indexer | Exclude other hardware, model, or distributed execution. |
| `47cdc08a` | feat(ops): add bf16 qsa sparse gqa | Exclude other hardware, model, or distributed execution. |
| `fbcd8504` | feat(ops): support quantized kv in qsa sparse gqa | Exclude other hardware, model, or distributed execution. |
| `6a4104fd` | feat: add sigmoid gated rmsnorm and explicitly name silu gate | Exclude other hardware, model, or distributed execution. |
| `f7d3090b` | feat: add 96x2560 gdn control and reorganize norm ops | Retain qualified native routes; no unmeasured schedule import. |
| `c6f47b52` | docs: sync rmsnorm and gdn control documentation | Retain native authorities/tooling; no product change. |
| `70a11f12` | feat: add optimized hc residual ops | Exclude other hardware, model, or distributed execution. |
| `5989682a` | feat: add optimized hc block and final mix | Exclude other hardware, model, or distributed execution. |
| `642d588f` | fix(tests): synchronize hc mix fixture initialization | Exclude other hardware, model, or distributed execution. |
| `f1ace85e` | docs: consolidate model and maintenance references | Retain native authorities/tooling; no product change. |
| `3124dffe` | refactor: streamline execution and op tooling | Retain native ownership and module organization. |
| `90d25edd` | refactor(ops): establish family organization and independent linear split | Retain native ownership and module organization. |
| `7ee63999` | refactor(ops): consolidate shared implementation primitives | Exclude other hardware, model, or distributed execution. |
| `20d3a13f` | refactor(ops): organize basic operator families | Retain native ownership and module organization. |
| `1844d861` | refactor(ops): organize fused operator families | Retain native ownership and module organization. |
| `4eb2c042` | refactor(ops): unify segmented linear projections | Retain native ownership and module organization. |
| `d53eb7ae` | refactor(ops): organize remaining linear variants | Retain native ownership and module organization. |
| `6733be72` | refactor(ops): organize rope and kv cache families | Retain native ownership and module organization. |
| `c012155c` | refactor(ops): organize softmax attention family | Retain native ownership and module organization. |
| `4366c7b6` | refactor(ops): organize linear attention family | Retain native ownership and module organization. |
| `8cc45088` | refactor(ops): organize sampling and sequence operations | Retain native ownership and module organization. |
| `e6585d15` | refactor(ops): organize sparse moe execution | Exclude other hardware, model, or distributed execution. |
| `ae54c1a9` | refactor(ops): finish family migration cleanup | Retain native ownership and module organization. |
| `6e772ee3` | docs(ops): consolidate refactoring guidance | Retain native authorities/tooling; no product change. |
| `6a42de35` | refactor(core): separate memory ownership and cuda execution | Retain native ownership and module organization. |
| `74671a4e` | feat(core): add unified cpu execution foundations | Exclude upstream context/model runtime replacement. |
| `7c4c5e3e` | feat(artifact): add nvfp4 banks and block-fp8 mtp import | Retain qualified native routes; no unmeasured schedule import. |
| `c18d72db` | feat(core): add expert weight sources and gpu replica cache | Exclude upstream context/model runtime replacement. |
| `610f79e9` | refactor(ops): rebuild moe around routed expert interfaces | Exclude other hardware, model, or distributed execution. |
| `8cf26bb6` | refactor(qwen3_5): separate dense mlp and moe execution | Exclude other hardware, model, or distributed execution. |
| `8e3dff94` | feat(ops): add cpu routed swiglu for q4 experts | Exclude upstream context/model runtime replacement. |
| `c7c36e88` | feat(moe): integrate eager offload with reusable expert windows | Exclude other hardware, model, or distributed execution. |
| `fddba033` | fix(artifact): load offloaded weights directly into host backing | Exclude other hardware, model, or distributed execution. |
| `c996baa8` | perf(moe): calibrate default 35b expert priorities | Exclude other hardware, model, or distributed execution. |
| `7ff78ee8` | perf(moe): reduce cpu offload scheduling overhead | Exclude other hardware, model, or distributed execution. |
| `545a171a` | refactor(moe): share execution and offload infrastructure | Exclude other hardware, model, or distributed execution. |
| `17bea0bc` | feat(moe): support cuda graphs for offloaded execution | Exclude other hardware, model, or distributed execution. |
| `19367582` | fix(runtime): calibrate cuda graph startup memory | Retain native graph calibration and capacity planning. |
| `8cea711b` | feat(ple): add nf4 disk reading foundations | Exclude other hardware, model, or distributed execution. |
| `333b4808` | feat(ple): add asynchronous embedding preparation | Exclude other hardware, model, or distributed execution. |
| `1b50c72d` | feat(ops): implement fused ple gate | Exclude other hardware, model, or distributed execution. |
| `569861a3` | perf(ops): specialize 10240-wide offset rmsnorm | Exclude upstream context/model runtime replacement. |
| `9cdbf221` | fix(convert): allow a8 for qwen4exp mtp experts | Exclude other hardware, model, or distributed execution. |
| `69c098bf` | feat(ops): implement nvfp4 moe | Exclude other hardware, model, or distributed execution. |
| `df4ff5fe` | feat(ops): implement block-fp8 moe | Exclude other hardware, model, or distributed execution. |
| `7e691b0b` | feat(ops): add cpu nvfp4 moe and organize moe kernels | Exclude other hardware, model, or distributed execution. |
| `5ac4d9f0` | refactor(ple): separate disk preparation from upload slots | Exclude other hardware, model, or distributed execution. |
| `0a8530d4` | fix(grammar): optimize length-bounded json string masks | Retain current grammar compiler/matcher. |
| `4de9e425` | fix(convert): use dedicated flash next chat template | Retain qualified native routes; no unmeasured schedule import. |
| `9cfd5646` | refactor(models): extract shared qwen integration foundations | Retain native ownership and module organization. |
| `48d8d185` | refactor(context): unify state images and continuation ownership | Retain native ownership and module organization. |
| `e9a7de36` | refactor(context): own kv prefixes and complete snapshots | Exclude other hardware, model, or distributed execution. |
| `ee5a5ffa` | refactor(context): own asynchronous migration and pool resources | Retain native ownership and module organization. |
| `4423e0ac` | refactor(context): finish state migration cleanup | Retain native ownership and module organization. |
| `088e8da4` | feat(qwen4-exp): add loading and execution resources | Exclude other hardware, model, or distributed execution. |
| `985121d4` | feat(qwen4-exp): integrate eager text execution | Exclude other hardware, model, or distributed execution. |
| `4f31ad4a` | chore(profiling): trace qwen4-exp execution costs | Retain native authorities/tooling; no product change. |
| `afe43480` | feat(qwen4-exp): integrate eager vision execution | Exclude other hardware, model, or distributed execution. |
| `439e1075` | feat(qwen4-exp): integrate eager mtp execution | Exclude other hardware, model, or distributed execution. |
| `3444964f` | feat(qwen4-exp): integrate cuda graph execution | Exclude other hardware, model, or distributed execution. |
| `f8a774f7` | perf(qwen4-exp): apply calibrated expert cache priorities | Exclude other hardware, model, or distributed execution. |
| `93fb1874` | chore: standardize agent temporary file storage | Retain native authorities/tooling; no product change. |
| `64d10fbf` | docs(qwen4-exp): consolidate model and execution references | Retain native authorities/tooling; no product change. |
| `8ed68325` | build: separate native rtx5090 and dgx spark targets | Exclude other hardware, model, or distributed execution. |
| `f3ae9a44` | feat(engine): support native dgx spark execution | Exclude other hardware, model, or distributed execution. |
| `066714cc` | refactor(platform): unify target capabilities and roofline references | Retain native ownership and module organization. |
| `91972187` | refactor(tests): consolidate linear family suites | Retain native ownership and module organization. |
| `35aede69` | refactor(build): share ops and core libraries | Retain native ownership and module organization. |
| `f30e661f` | refactor(tests): reorganize op qualification suites | Retain native ownership and module organization. |
| `c827ac62` | perf(linear): import initial spark bf16 routes | Exclude other hardware, model, or distributed execution. |
| `54d5619b` | feat(bench): import explicit linear token lists | Retain native benchmark token controls. |
| `573b97d2` | perf(linear): import spark bf16 96x2560 route | Exclude other hardware, model, or distributed execution. |
| `26023552` | perf(linear): import spark bf16 13952x2560 route | Exclude other hardware, model, or distributed execution. |
| `02f49c7a` | perf(linear): import spark bf16 13952x2560 split | Exclude other hardware, model, or distributed execution. |
| `d0f87935` | perf(linear): import spark bf16 2560x2560 route | Exclude other hardware, model, or distributed execution. |
| `8a3d1b3a` | perf(linear): import spark bf16 12800x2560 route | Exclude other hardware, model, or distributed execution. |
| `d15b1cd4` | perf(linear): import spark bf16 324x10240 route | Exclude other hardware, model, or distributed execution. |
| `468f9b92` | perf(linear): import spark bf16 320x10240 route | Exclude other hardware, model, or distributed execution. |
| `2c8d1490` | perf(linear): import spark bf16 10240x320 route | Exclude other hardware, model, or distributed execution. |
| `82ba758f` | perf(linear): import spark bf16 1152x1536 route | Exclude other hardware, model, or distributed execution. |
| `bddd76b9` | perf(linear): import spark bf16 3456x1152 route | Exclude other hardware, model, or distributed execution. |
| `7f47cf69` | perf(linear): import spark bf16 1152x1152 route | Exclude other hardware, model, or distributed execution. |
| `994d590c` | perf(linear): import spark bf16 4304x1152 route | Exclude other hardware, model, or distributed execution. |
| `caa4a0ca` | perf(linear): import spark bf16 1152x4304 route | Exclude other hardware, model, or distributed execution. |
| `443084cb` | perf(linear): import spark bf16 4608x4608 route | Exclude other hardware, model, or distributed execution. |
| `861a042e` | perf(linear): import spark bf16 2560x4608 route | Exclude other hardware, model, or distributed execution. |
| `bd651673` | perf(linear): import spark bf16 248320x2560 route | Exclude other hardware, model, or distributed execution. |
| `04172b86` | perf(linear): import spark q8 2560x6144 route | Exclude other hardware, model, or distributed execution. |
| `c593b927` | perf(linear): import spark q8 16384x2560 route | Exclude other hardware, model, or distributed execution. |
| `c4ff6b1d` | perf(linear): import spark q8 16384x2560 split route | Exclude other hardware, model, or distributed execution. |
| `f09f791b` | perf(linear): import spark q8 12288x2560 route | Exclude other hardware, model, or distributed execution. |
| `2f59d1c6` | perf(linear): import spark q8 12288x2560 split route | Exclude other hardware, model, or distributed execution. |
| `38ce3b49` | perf(gdn): import spark control projection routes | Exclude other hardware, model, or distributed execution. |
| `bbd1b09c` | perf(gdn): import spark input convolution routes | Exclude other hardware, model, or distributed execution. |
| `a12038ab` | perf(hc): import spark gated residual mix routes | Exclude other hardware, model, or distributed execution. |
| `3008b2b0` | perf(moe): import spark nvfp4 routed execution | Exclude other hardware, model, or distributed execution. |
| `3c750745` | perf(moe): import spark nvfp4 complete execution | Exclude other hardware, model, or distributed execution. |
| `c156c479` | perf(moe): import spark fp8 routed execution | Exclude other hardware, model, or distributed execution. |
| `0aa881d4` | perf(moe): import spark fp8 complete execution | Exclude other hardware, model, or distributed execution. |
| `e3b33a2b` | perf(moe): import spark router dispatch | Exclude other hardware, model, or distributed execution. |
| `551ebef0` | test(gdn): unify numerical criteria and benchmark traffic accounting | Retain native oracle suites and measurement contracts. |
| `22470b06` | perf(gdn): tune spark recurrent execution and short prefill | Exclude other hardware, model, or distributed execution. |
| `f3f66d53` | perf(hc): tune spark residual normalization dispatch | Exclude other hardware, model, or distributed execution. |
| `18ac2480` | test(rmsnorm): cover flash next shapes and bandwidth accounting | Retain native oracle suites and measurement contracts. |
| `4d6316ee` | perf(causal-conv): reuse token windows in spark split execution | Exclude other hardware, model, or distributed execution. |
| `e05c8618` | perf(ple): tune spark fused convolution and skip idle history copies | Exclude other hardware, model, or distributed execution. |
| `f05786bb` | perf(attention): tune spark uniform vision attention tiles | Exclude other hardware, model, or distributed execution. |
| `91d568a6` | perf(vision): tune spark normalization and axial rope execution | Port finite LayerNorm overflow handling; exclude Spark tuning. |
| `26edbb81` | perf(indexing): vectorize spark bf16 embedding and feature scatter | Exclude other hardware, model, or distributed execution. |
| `2e098d5b` | perf(sampling): tune spark token decisions and scoring reductions | Exclude other hardware, model, or distributed execution. |
| `132c81a2` | test(qsa): standardize qualification and benchmark metrics | Exclude other hardware, model, or distributed execution. |
| `438ae67c` | perf(qsa): tune spark indexer and sparse attention execution | Exclude other hardware, model, or distributed execution. |
| `bc70d7c8` | feat(tools): stream native tool call arguments | Retain whole-call tool publication contract. |
| `452c3f5f` | fix(cache): unify recovery scoring and incremental reclaim | Retain native cache/recovery; affected source forest absent. |
| `1408277a` | feat(qwen4-exp): compose resident main and draft graphs | Exclude other hardware, model, or distributed execution. |
| `598285a0` | docs: settle dual-spark execution and parallel strategy | Retain native authorities/tooling; no product change. |
| `1693a6e5` | docs(glm5next): define model quantization and spark op requirements | Retain native authorities/tooling; no product change. |
| `71cdd615` | refactor(runtime): separate native sessions and rank execution | Retain native ownership and module organization. |
| `0a239945` | docs: organize glm5next references and implementation designs | Retain native authorities/tooling; no product change. |
| `f8790a78` | build: vendor tomlplusplus 3.4.0 | No TOML configuration dependency. |
| `4126ecf4` | feat(config): unify cli and serve startup configuration | Retain current CLI/server configuration and media resolution. |
| `fd1baa04` | feat(distributed): add multi-rank execution foundations | Exclude other hardware, model, or distributed execution. |
| `05327b22` | docs: clarify ownership and documentation policies | Retain native authorities/tooling; no product change. |
| `95a651aa` | feat(moe): support expert subsets in complete execution | Exclude other hardware, model, or distributed execution. |
| `68a20575` | feat(linear): add spark parallel projection shapes | Exclude other hardware, model, or distributed execution. |
| `25bd3120` | feat(linear): add spark segmented projection shapes | Exclude other hardware, model, or distributed execution. |
| `69d48cca` | feat(gdn): add spark local control projection | Exclude other hardware, model, or distributed execution. |
| `ca6a8b90` | feat(conv): support local split convolution geometry | Exclude other hardware, model, or distributed execution. |
| `98df04ff` | feat(gdn): support local projection convolution state forms | Exclude other hardware, model, or distributed execution. |
| `895ff3ae` | perf(gdn): tune local spark recurrence dispatch | Exclude other hardware, model, or distributed execution. |
| `57cbc3c9` | feat(gdn): support local recurrence records | Exclude other hardware, model, or distributed execution. |
| `d537da48` | feat(gdn): add local replay fold geometry | Exclude other hardware, model, or distributed execution. |
| `b008a162` | test(norm): qualify local sigmoid rmsnorm geometry | Exclude other hardware, model, or distributed execution. |
| `ababd1b2` | feat(qsa): support local prepare head geometry | Exclude other hardware, model, or distributed execution. |
| `6d64ee2d` | feat(qsa): support local sparse attention geometry | Exclude other hardware, model, or distributed execution. |
| `8c9d12b3` | feat(ple): add sharded ngram embedding lookup | Exclude other hardware, model, or distributed execution. |
| `a70292fc` | feat(sampling): add partitioned vocabulary decisions | Exclude other hardware, model, or distributed execution. |
| `6ccfe2a9` | feat(reduction): add partitioned vocabulary logprobs | Exclude other hardware, model, or distributed execution. |
| `b6537dad` | feat(linear): add clamped swiglu projections on spark | Exclude other hardware, model, or distributed execution. |
| `a4e3f4be` | feat(moe): add complete clamped swiglu execution | Exclude other hardware, model, or distributed execution. |
| `148c159a` | feat(moe): add corrected sigmoid routing on spark | Exclude other hardware, model, or distributed execution. |
| `2616e08d` | feat(moe): add clamped local expert execution on spark | Exclude other hardware, model, or distributed execution. |
| `88105a00` | feat(moe): add complete sigmoid expert execution | Exclude other hardware, model, or distributed execution. |
| `757194af` | test(moe): correct near-zero error criteria | Exclude other hardware, model, or distributed execution. |
| `27df5a34` | feat(distributed): prepare qwen4exp model shards | Exclude other hardware, model, or distributed execution. |

## Verdicts for 0c94153b..e31bc99b

Ported (hand-rewritten; see the fork commit for evidence):

| Upstream | Item | Fork status |
|---|---|---|
| 4cece118 | replace malformed generated UTF-8 with U+FFFD instead of failing the request | 82fb7c5f |
| 780d5767, 8eaed538 | client/tool text keeps literal provenance (no control-token parsing inside content) | 0fe9b7ff |
| ee9d5192 | W4A4 TMA token-fastest CTA raster, activation-scale box fetched once per K-tile pair | 43b49f9e |
| 5f5fccab | W4A4 TMA partial last M tile | 9b8fcce1 |
| 1d8587bc | activation scales in tiles, one TMA request per stage | e800379e |
| 1d13c213 | bind the CUDA device on Engine worker and cache I/O threads | 5b5d3caa |
| b88c0f6f | settle pageable H2D uploads; stream-order sampling-count rollback | 5d366aeb |
| b2b96bae | aligned swscale destination buffers | 610615cd |
| 79c292bc | OpenAI tool messages accept text-part arrays | 909ff2d7 |
| e3aeaf8c | non-empty Anthropic thinking signature (message id) | 565161ad |

Measured before deciding (results in docs/performance.md and the commits):

| Upstream | Question | Outcome |
|---|---|---|
| 00369f63, 1c8f8acc, 0f0899c9 | fused SwiGLU TMA floor | ported on fork evidence: TMA from T=256 with partial tiles (41f331af) |
| 92bb06eb | short-prefill causal conv route | split conv serial kernel only to T=8 (724de290) |
| 5499799d | fused DFlash draft head + top-k | not ported: head + top-k + path select are ~3% of a C=1 round, fusion bound ~2% |
| DFlash2 acceptance gap | sampler vs drafter precision | sampler: fork at upstream's sampler accepts 39.1% at 207.9 tok/s; no W8 drafter port |
| 123bf1a1 | warmup kept out of prefix caches | not ported: one tiny "hi" entry, no correctness effect |
| ce09aee5, ceba8d40 | SSE keep-alive, TCP timeouts | not ported: FIN-based cancel works; keep-alive needs a second writer thread |
| fork-only | tool schemas with format/oneOf/allOf/... returned 400 | relaxed to a superset grammar (1c0b8f5f) |

Not ported, by design:

- Upstream's resource scheduler, host context cache, state-image/paged physical containers and
  their fixes (d6af046a..d4929686 range): the fork's RAM/SSD prefix caches are a different design
  and lack those structures.
- v3 artifact/weight decoupling (99f08f00, 168fdd81, 4cde7ad0, 04350ba9): multi-model generality
  outside the product contract.
- q4/q5/q6/q8/fp8/bf16 linear tuning and template unification, sparse MoE, KDA, groupwise-int
  evals: not on the `qwen3.8-27b/nvfp4` path.
- Upstream KV formats (int8 Hadamard, fp8, nvfp4-g16, k8v4, fp16 V) and the two-stage chunked GDN
  rewrite (0784e76f): different layouts; no evidence of a gain over the fork's own paths.
- Heuristic Qwen tool-parser rewrites (3b50962b, 0c5d570c, 719d56ef, 0e4cdf84): superseded by the
  fork's grammar-constrained tool decoding.
- Upstream DFlash2 ops and integration: the fork has its own DFlash2 with adaptive draft counts and
  C<=6 packed verify; upstream fixes 03177b91, f08597d6, 863aa8a5 are already covered.
- Approximate SiLU (05507ab0): reverted upstream (c4ae8a9c); never adopted.
- Logging (spdlog), llama.cpp timings, cpp-httplib 0.54 upgrade, perplexity evaluator, jinja
  engine import: the fork has its own equivalents or does not need them.
