# Qwen3.8-Flash-Next experimental target plan

Temporary plan, started 2026-11-14 on branch `qwen3.8-flash-next`. It records the goal, the
measured baseline to beat, the budgets, the phase order, and per-item status. The target was
registered with the Engine on 2026-11-14 as the second supported identity (product contract in
`AGENTS.md`, CLI/serving/concurrency references updated together); the measurement against the
baseline below (phase 6) remains open. Remove this plan when that comparison is decided.

## Goal and constraints

- Model: `Qwen/Qwen3.8-Flash-Next` (180B: 120.8B routed experts, 51.2B n-gram table,
  about 4B dense, 4B MTP; 48 layers, hidden 2560). Text only; MTP not executed.
- Placement: the n-gram table on the ext4 boot SSD
  (`/home/battlefront/ai/qwen3.8-flash-next-ngram`); every routed expert in pinned host RAM
  with a dynamic VRAM cache; ordinary execution stays on the NVIDIA primary. The opt-in
  gfx1201 helper below accelerates only its immutable decode-expert subset.
- Budgets: at most 50 GB of host RAM for weights; one RTX 5090 (32 GB) at PCIe Gen4 x16
  (the riser is rated Gen5; Gen5 may be enabled later).
- Quality bar: teacher-forced KL against BF16 no worse than the ISTA-DASLab GSQ-RCO IQ3_S
  GGUF on the same tokens, plus a short task check.
- Drafter: DFlash2 `incoai/Qwen3.8-Flash-Next-DFlash2` with NVFP4 matrices and a BF16
  selector codebook, as in the 27B production recipe.

## Experimental gfx1201 expert helper

`--expert-helper-pci 0000:13:00.0` is an optional startup-only Engine/CLI/server setting for this
identity. It requires `NINFER_ENABLE_HIP_EXPERT_HELPER=ON`, selects one R9700 by full PCI address,
and leaves the RTX 5090 primary. OFF builds and other identities reject it; omission preserves
the ordinary path. The [helper plan](qwen3.8-flash-next-expert-helper.md) specifies compiled-CALIB
exclusive decode placement, immutable original record bytes, partial arithmetic, guarded
mailboxes and failure drains. Prefill runs on both cards (below); shared experts and drafting remain local; Engine scheduling
and continuation formats do not change. Helper memory is reported separately from CUDA KV/cache.

In helper mode the primary's fixed expert slots hold the hot set P (never evicted; with
`--expert-residency adaptive` same-codec exchanges with the helper bank and host RAM rewrite it at
settled boundaries, [§17](qwen3.8-flash-next-adaptive-residency.md#17-stage-rm-runtime-movement-between-the-5090-the-r9700-and-host-ram)).
F3 tail records and mirrors of helper-owned F3 records share flex slots by weighted
value at warm start and during refill. KV reclaims low extents first, regardless of class;
decode/verification routes of a resident mirror run on the 5090. Prefill splits by the residency
at its round's start and streams no windows
([three-tier placement](qwen3.8-flash-next-expert-helper.md#111-three-tier-placement),
[mirrors](qwen3.8-flash-next-expert-helper.md#114-mirrors-of-helper-records-in-flex-slots)).

Helper prefill ([11.2](qwen3.8-flash-next-expert-helper.md#112-prefill-on-both-cards)) sends the
helper-owned routes of every prefill sub-chunk (at most 4,096 tokens; wider `--prefill-chunk`
values are rejected with a helper) to the R9700's grouped expert route through a two-entry
pinned-host DMA ring, and joins its BF16 partial with the 5090's FP32 local partial. The helper
works on sub-chunk s while the 5090 runs the mixer and local experts of sub-chunk s + 1, so each
layer exposes only its last sub-chunk's round trip. The tail records stay mapped reads. Prefill
chunks of 1 to 4,096 tokens all use the helper. Prefill rounds fail like decode rounds: a latched
error poisons the Engine, with no fallback.

Startup logs selected hardware/toolchain, memory and record inventory, the P/H/T tiers, CALIB share, upload
checksums and the exchange nonce. Invalid selection or exchange fails before readiness, never
falls back. Runtime JSON profile loading is not supported; the served `--expert-route-profile`
file is output-only. Helper-enabled same-column numerical, graph/eager, Engine/tier and HTTP
qualification remain pending, as do end-to-end speed results. The ordinary measurements below
are not evidence for helper mode.

## Traffic-derived tuning

Collect ordinary local traffic with `--speculation-log PATH` and `--expert-route-profile PATH`.
See the [serving telemetry contract](../serving.md#flash-next-traffic-telemetry). The former
appends settled DFlash2 lane-round/request statistics without publishing any token IDs or text;
the latter keeps every five-minute cumulative routed-set snapshot of each process start. Collection does not
change K, drafter temperature, expert ownership or request scheduling.

Use `tools/debug/qwen3_8_flash_next/analyze_speculation_log.py` under `python3 -I` to rank
observed arms on measured batch costs and screen confidence-gated prefixes and a no-exploration
v5 picker (online per-request hop learning and shared maximum K). The built-in helper cost table
is from the two-panel p-less K sweep; other placements and batch/arm cells need measured costs.
Do not infer an unobserved wider arm from narrow traces, or treat a truncated walk as rejection.
Counterfactual narrower widths still need measured validation: the p-less block verifier and
symmetric proposal path are width-dependent. Re-run a paired fixed-arm comparison before changing
the policy table. The analyzer's `merge-routes` output is version-1 JSON suitable for
`tools/convert/qwen3_8_flash_next/generate_expert_helper_profile.py --input`; generate and qualify
new compiled placement only after collecting representative traffic. No runtime JSON placement
loader is used.

## Baseline to beat

Strata 0.2.13 (engine 0.1.59, `ghcr.io/niko1221/strata:0.2.13-cuda13`), IQ3_S GSQ-RCO, this
host, 2026-11-14. The n-gram table was read from SSD (`--ple-io direct`), the container was
capped at 60 GB, context 64K, and the tuner was skipped. Its DFlash2 drafter is Q4_0 with
windows of up to 6 tokens, and it serves one request at a time.

| Phase | Strata |
|---|---|
| Prefill 1K tokens | 1.2-1.4K tok/s (10-12 CPU cores) |
| Prefill 4K | 2.8-3.2K tok/s |
| Prefill 13-16K | 4.9-6.5K tok/s |
| Prefill 35K | 6.2K tok/s |
| Decode, 1024 tokens | 172-216 tok/s, 41-50% draft acceptance (15-16 CPU cores) |
| Concurrent decode, C = 1/2/4, aggregate | 201 / 207 / 197 tok/s |

Raw results: `/home/battlefront/ai/bench/results/strata-iq3s.json`, produced by
`/home/battlefront/ai/bench/serve_bench.py`, which the ninfer server is measured with too.

## Physics that set the design

- One expert holds 3 x 640 x 2560 = 4.92M weights; 48 x 512 = 24,576 experts. At IQ3_S
  (3.44 bpw) one expert is about 2.1 MB and all of them about 50 GB.
- A prompt longer than a few hundred tokens routes to nearly every expert of every layer.
  Without a resident copy, each prefill chunk moves every non-resident expert across PCIe:
  about 24 GB at Strata's 12.7K-slot cache, about 1 s at Gen4. Short-prompt prefill is
  therefore bound by expert bytes and cache size; long-prompt prefill by GPU compute.
- Decode touches 10 experts per layer per token; the measured cache hit rate decides decode
  speed. A speculative verify of k tokens touches the union of their experts (1.75x-3x the
  single-token set for 2-4 rows), so batched verification and concurrent requests multiply
  misses unless the cache absorbs them.
- The n-gram path needs 16 table rows per token: one 4 KiB direct read each, about 130K reads
  for an 8K prompt, which the engine overlaps with the layer-0 work.

## Phases

| # | Item | Status |
|---|---|---|
| 0a | Strata baseline on this host | done (table above) |
| 0b | BF16 checkpoint, IQ3_S GGUF, DFlash2 drafter downloaded | done |
| 0c | 8-bit n-gram table (`int8_row`: FP16 row scale + 160 int8, 25 rows per 4 KiB page; row-relative error 0.65% vs BF16; its model-level cost is at the perturbation floor, see below), 52.4 GB at `/home/battlefront/ai/qwen3.8-flash-next-ngram/ngram_table.int8.bin`; 2000 random rows match an independent re-encode exactly | done |
| 0d | Quality harness: layer-streaming BF16 forward with KL/top-1/PPL per variant (BF16-self, IQ3_S, NVFP4-RTN, 8-bit n-gram); validated against the FP64 reference ops of branch `qwen4` and against llama.cpp `qwen4exp` | in progress (`/home/battlefront/ai/study/fnstudy`) |
| 0e | Expert format study (`/home/battlefront/ai/study/results/formats/REPORT.md`): `mixed_mse_gptq`, 50,289,399,424 bytes (IQ3_S experts 50,292,326,400): the 1,583 most-routed experts (22.4% of calibration routes) in GPTQ NVFP4 (E4M3 scale per 16), the other 22,993 in GPTQ F3, 3-bit indices into the E2M1 subset {±0.5, ±2, ±4, ±6} with an MSE-searched E4M3 scale per 32, one FP32 scale per matrix. F3 expands to native E2M1 nibbles and duplicated 16-wide scales, so both kinds feed the same FP4 MMA. Chosen best-of-13 on EVAL (KL 0.124 vs IQ3_S 0.141, paired ΔKL 95% [-0.035, -0.002]) and confirmed on a disjoint 27-sequence HOLDOUT (`results/formats/holdout.json`: KL 0.099 vs IQ3_S 0.109, paired ΔKL [-0.028, +0.004]; the F2/NVFP4 mix is worse there, 0.126). NVFP4-GPTQ alone reaches KL 0.073 at 67.9 GB | done (A16 evidence); task check at milestone M1; A8/A4 activation quality open |
| 1 | Target package `src/targets/qwen3_8_flash_next` with its own Program (the Qwen3.6 family runtime is a dense hidden-5120 Program and does not apply), `.ninfer` converter and FP64 reference under `tools/` | open |
| 2 | Ops ported from branch `qwen4` with their oracles: gated residual (HC), QSA index/select/attention, n-gram embedding and PLE, GDN at hidden 2560, sparse MoE; the routed MoE kernel follows upstream's exact-shape `h2560_i640_e512_k10` route, re-targeted to the chosen expert format | open |
| 3 | Expert residency: pinned host arena for every expert, VRAM slot cache seeded from a routing profile with decayed-frequency replacement, per-chunk streaming of non-resident experts during prefill, overlapped with compute | open |
| 4 | N-gram reader: `O_DIRECT` page reads through a bounded set-associative row cache, issued ahead of layer 1 | open |
| 5 | DFlash2 integration with batched verification | open |
| 6 | Measurement with `serve_bench.py` at C = 1/2/4/8 against the baseline above | open |

## Verified model facts

Checked against the BF16 checkpoint headers, `qwen4:tools/reference/qwen4/` and the study's
FP64 op validation (`/home/battlefront/ai/study/NOTES.md`):

- Dense tensors per GDN layer: `in_proj_qkv` [10240,2560] (q 2048, k 2048, v 6144), `in_proj_z`
  [6144,2560], `in_proj_a`/`in_proj_b` [48,2560], `conv1d` [10240,1,4], `A_log`/`dt_bias` [48],
  `norm` [128], `out_proj` [2560,6144]. QSA layers: `q_proj` [12288,2560] (per head q 256 then gate
  256, interleaved by head), `k_proj`/`v_proj` [512,2560], `q_norm`/`k_norm` [256], `o_proj`
  [2560,6144], `indexer.index_qk_proj` [640,2560] (query 512 then key 128), indexer norms [128].
  Every layer: `mlp.gate` [512,2560], shared expert gate/up [640,2560] and down [2560,640],
  `shared_expert_gate` [1,2560], and two hyper-connections (`hc_norm` [10240], down [320,10240],
  up [10240,320], `block_inject_weight` [4,10240]). Layer 1 adds PLE: `key_proj` [10240,2560],
  `value_proj` [2560,2560], `norm_key`/`norm_query`/`norm_conv` [10240], `conv1d` [10240,1,4].
  Model level: `embed_tokens` and `lm_head` [248320,2560] (untied) and a final
  `hyper_connection_mixer` without inject; there is no other final norm.
- GDN: grouped heads (value head h uses q/k head h/3), L2-normalized q/k with epsilon inside the
  square root and an extra 1/sqrt(128) on q, g = -exp(A_log) softplus(a + dt_bias), beta =
  sigmoid(b). Its output gate is **sigmoid(z)** (Qwen3.6-27B uses SiLU) and its output norm has a
  plain gamma; every other norm is zero-centered (1 + w).
- MoE: FP32 softmax over 512, top-10 with ties to the lower expert id, renormalized; gate rows
  precede up rows; shared expert scaled by sigmoid(shared_expert_gate x).
- The ISTA "IQ3_S" GGUF mixes six expert codecs (IQ2_S, IQ3_XXS, IQ3_S, IQ4_NL, IQ4_XS, Q2_0):
  3.33 bits per weight on average.

## Op port order

Branch `qwen4` (26 commits past merge-base `13f0868a`; HEAD is 162 past it) cannot be
cherry-picked: HEAD removed BF16 Linear and several GDN launchers, rewrote the NVFP4 registry,
reformatted the tree, and added a clang-tidy gate. Its code is re-typed onto HEAD in this order,
each step with its FP64 oracle from `qwen4:tools/reference/qwen4/`:

| Step | Content | Source | Status |
|---|---|---|---|
| 1 | Dense projections at hidden 2560, A16 (BF16 activations) at every T: NVFP4 Linear [2560,6144] and split-output NVFP4 `gdn_input_proj` [16384,2560] / `attn_input_proj` [13312,2560] (rows q 6144, k 512, gate 6144, v 512 after de-interleaving), FP8_E4M3FN_ROW_BF16S `gdn_input_proj` [16384,2560] and Linear [2560,6144] (the chosen recipe's GDN in/out and attention out), FP8 vocabulary head and embedding [248320,2560]. NVFP4 weights may carry no input divisor (A16-only). The shared expert runs inside the MoE Op | HEAD templates | done (oracle tests, memcheck/racecheck, clang-tidy, pi reviews). FP8 decode at T=1: GDN in 26.7 us (94% DRAM), [2560,6144] 12.3 us (76%); [2560,6144] is latency-bound at T=24..256 (split-K would close it) |
| 2 | N-gram row hashing: on the host inside the SSD reader (step 7), since the host issues the row reads; constants from the artifact (multipliers, head offsets and sizes), signed-I64 Euclidean remainder, a lag-k predecessor becomes EOS 248044 when any of the last k tokens is EOS | `qwen4:tools/reference/qwen4/ngram.py` | done: `NgramTable` (`src/targets/qwen4/impl/ngram_table.*`) hashes on the host, reads each distinct missing page once with O_DIRECT on an I/O thread pool through an exact-LRU 8-way row cache; test matches the study's reference row ids (checkpoint constants and wrapping multipliers), the synthetic-table records, and page-read counts from an independent LRU model, and reuses the table after a failed read |
| 3 | `bf16_projection`: BF16 weights; FP32 output for the GDN a\|b gates [96,2560] (then `gdn_gating_packed`), the MoE control rows [544,2560], PLE key [10240,2560] and value [2560,2560]; BF16 output for the QSA indexer query [512,2560] and key [128,2560] (the converter splits `index_qk_proj`), which feed the BF16 QSA inputs; T=1 GEMV, T>=2 BF16 MMA | HEAD BF16 GEMV/MMA templates | done; oracle test and memcheck pass |
| 4 | Hyper-connection broadcast, read (with and without write gate), inject: FP32-internal SIMT kernels, token tiles of 8, K split 4 (`ops/hyper_connection`) | `qwen4` `gated_residual` | done; FP64-oracle test passes |
| 5 | GDN at hidden 2560 composes existing Ops: `gdn_input_proj` [16384,2560], `causal_conv1d_silu_split`, `bf16_projection` [96,2560] + `gdn_gating_packed`, the GDN core (same 16/48-head geometry as the 27B), `gated_rmsnorm` with the new sigmoid gate (`RmsNormGate::Sigmoid`), NVFP4 Linear [2560,6144] | HEAD | Ops done (sigmoid gate and packed gating tested); layer composition open; lane-batched (B<=12): `gdn_input_proj_conv_snapshot` (any W for B=1, W<=16 for B>1, in place at W=1) and `gdn_input_proj_conv_record` (chains W=1..16, trees W=2..16) admit the [16384,2560] NVFP4/FP8 parents under A16Only (one projection over all W*B columns, BF16 staging, slot-indexed convolution with split q/k/v), then the existing `gated_delta_net_snapshot` / `gated_delta_net_replay_record`; `gdn_replay_fold` admits the 36-layer pool; FP64-oracle, per-lane, memcheck/racecheck tests pass (`ninfer_lane_batched_state_bench`) |
| 6 | QSA state append, block index/select, selected attention (contiguous single-request state), then the layer composite; check the NVFP4 KV byte layout against HEAD's paged pool | `qwen4` `qsa*` | Ops done (`ops/qsa`: BF16 and NVFP4-G16 state, budgets 512/1024/2048 blocks, causal-prefix visibility, ascending block order; FP64-oracle test with an exact FP32-mean pooling boundary, memcheck, racecheck, clang-tidy; pi Sol review: no math or memory defect). Performance pass done (`ninfer_qsa_bench`, NVFP4 state, cold L2, RTX 5090): the state carries an FP32 sealed key per block (`block_keys` [128,C/4], C a multiple of 4), sealed by `qsa_state_append` (now taking the key norm weight) when a block's last slot is appended, so selection reads 512 B per block instead of rebuilding every key; streaming (W<32) and register-tiled (W>=32) FP32 scoring; radix select on an 8-CTA cluster with distributed-shared-memory histogram reductions for short chunks of rows over 8192 blocks; tensor-core attention (BF16 MMA, 12 heads of a KV group as rows, weights as BF16 hi+lo, each weight formed once), merge forms each split weight once. Decode W=1/W=12 at 256K, budget 2048: select 154/209 -> 49/66 us, attention 43/373 -> 23/64 us; prefill W=4096 at 256K: select 24.9 -> 8.0 ms, attention 78.2 -> 10.0 ms (82 TFLOP/s); no measured case regresses. FP64-oracle test extended (sealing across calls and reseal, new routes), memcheck, racecheck, clang-tidy, pi Sol reviews clean. Open: attention at W=1 stays latency-bound (16-23 us, two tiles per CTA); prefill scoring is FP32 SIMT at about 34 TFLOP/s (a tensor-core split-BF16 score would need a widened tie window); a BF16 sealed key would halve the 256K decode read but changes the score profile; then paged and batched-lane state. Paged lane-batched form done: the Ops take `QsaPagedState` (seven planes of a PageMajor `PagedKVPool` with 64-token pages, plus its block tables) and B rows of W columns with per-row lanes; the contiguous single-request form is removed. FP64-oracle tests over shuffled page tables, page-edge blocks and lanes with different frontiers, bitwise batched-vs-one-row checks, memcheck/racecheck pass. One lane against the contiguous form (NVFP4, budget 2048, cold L2): attention unchanged; select +2 us at 64K decode W=1/12, equal at 256K, +2% at W=4096; B=12 lanes at 256K: select 299/358 us, attention 72/209 us at W=1/4 |
| 7 | `ple_decode_rows` (int8_row records to BF16) and `ple_inject` (gate, conv-input norm, dilated convolution with carried BF16 history, inject), composed with `bf16_projection` key/value; SSD row reader in step 2 | `qwen4` `ple` reference | done; FP64-oracle test passes (decode rows exact; inject over chunked calls with carried history); `ple_inject` is lane-batched (B<=12 rows of W columns over per-row history slots [9,10240,S], in place) with a per-column `ple_inject_snapshot` (W<=16) for verify rollback; bitwise equal to one call per row |
| 8 | MoE routing: `bf16_projection` over the packed [544,2560] control matrix (router, shared-expert gate, zero padding) then `moe_route` (top-10, ties to the lower id, renormalized weights, shared scale), output layout as upstream's `ExpertRoutes`; token grouping, shared expert and merge belong to the routed-expert Op (step 10) | `qwen4` reference | routing done, tested |
| 9 | Expert slot cache and PCIe streaming (dynamic slot table; upstream's static windows are a reference, not the design) | new | open |
| 10 | Routed SwiGLU kernel for the chosen expert format, with `offsets[]` slot indirection as in upstream `include/ninfer/ops/moe.h` | new; needs 0e | open |

`qwen4`'s GDN layer kernels are not ported: they assume the tiled value-head order its GGUF
converter produced, while the BF16 checkpoint and HEAD's GDN core use grouped order.

## Execution design

The Qwen3.6 family runtime cannot be parameterized for this model: its layer loop adds every
block into one residual `[hidden,T]`, its leaf set is fixed to attention projection, GDN
projection and a dense post-mixer, its `ModelView` has fixed dense norms and MTP/DFlash/Vision
members, and family scheduling forbids target-dependent branches. Its Program is the Qwen4-family
runtime (`src/targets/qwen4/impl/runtime/`: `State`, `Forward`, `Program`, `ExpertHostStore`,
`ExpertResidency`, `PleRowFeeder`; `impl/engine/`: `EngineProgram`), which Flash-Next instantiates
at its compile-time geometry with the expert-helper trait (`src/targets/qwen4/impl/leaf.h`,
`src/targets/qwen3_8_flash_next/impl/geometry.h`). It reuses `LinearAttentionStatePool` (same GDN geometry), `DecodeGraph`, the arenas
and layout builders, `ops::sample`, and the Qwen3.6 frontend if the artifact embeds its resources.

Per round: embedding, `hyper_connection_broadcast`, then per layer HC read, mixer (GDN or QSA),
HC inject, HC read, routing and `moe_experts`, HC inject; layer 1 runs `ple_inject` before its
mixer read; the head is a read-only HC read and the FP8 vocabulary head.

- Decode uploads ingress and runs embedding plus layer zero in one graph, while `PleRowFeeder`
  gathers n-gram rows into a pinned frame; a second graph uploads the rows and runs layers 1..47,
  head and sampling. Prefill gathers super-chunk k+1 on a host thread while super-chunk k computes.
  Each lane's n-gram history is its last two raw tokens. Host gather duration overlaps elapsed
  stream time across the graph pair; those timing intervals are not an additive phase breakdown.
- Prefill runs layer-major over super-chunks (`ForwardOptions::super_chunk_tokens`): each layer
  runs over every sub-chunk (`max_chunk_tokens`, the Ops' width) of the super-chunk before the
  next layer, holding the super-chunk's four-stream residual (20 KiB per token) and n-gram rows
  (2.5 KiB per token). Per-layer GDN, convolution, QSA and PLE state advance sub-chunk by
  sub-chunk, so the logits are bit-identical to chunk-major prefill at the same sub-chunk width.
  A super-chunk of at least `window_min_tokens` admits nothing: each layer's non-resident expert
  records are placed (`moe_expert_cache_window`) and copied (`moe_expert_cache_fill`) once into
  one of two VRAM windows on the copy stream while the previous layer computes, and every
  sub-chunk's `moe_experts` reads them through its deferral. PCIe bytes per prompt therefore
  scale with the number of super-chunks, not sub-chunks, and the decode cache keeps its contents.
  The super-chunk is also the unit at which another lane's decode can interrupt a prefill.
- The device expert table is U64 `[48,512]` holding either a VRAM slot address or the mapped host
  address, so the routed kernel has no branch; it changes only on the device, through
  `moe_expert_cache_admit`, `_fill` and `_commit` (see "Expert residency design").
- Per-lane state: GDN pool slot (36 layers, about 113 MB per lane), PLE convolution history BF16
  `[9,10240]` (180 KiB) and sampling counts; QSA state lives in one paged pool shared by every
  lane. The n-gram row cache and the expert cache are Program-wide.

First milestone (M1) reached 2026-11-14 on the interim artifact `qwen3.8-flash-next/f3-nvfp4`
(NVFP4-RTN dense, NVFP4-RTN shared expert records, all experts in mapped host memory):
teacher-forced prefill of 4 x 512 HOLDOUT tokens (`tools/parity/qwen4`) against the
study harness running the same recipe (`study/scripts/parity_reference.py`): mean KL(reference ||
engine) 0.0133 (p50 0.0008, p90 0.031, p99 0.20), top-1 agreement 96.8%, per sequence
0.005-0.020, no non-finite values; the recipe itself is 0.101 from BF16 and the perturbation
floor is about 0.027. Prefill versus decode (512-token prefill in 128-token chunks against 504
prefilled tokens plus 8 single-token steps, 4 sequences): top-1 agrees at 32 of 32 positions,
KL below 1e-3 at 26 and at most 0.022. A full run, load included, takes about 70 s. The parity
reference for the final artifact `f3-fp8-nvfp4` (study recipe `fallback_mid_parent_hc_gptq`, the
same 4 x 512 tokens) is `study/results/parity_reference_final_4x512.npz`: the recipe is 0.060 from
BF16 (top-1 93.8%) against 0.101 for the interim recipe. Target code:
`src/targets/qwen4/impl/{config.h,model_view.h,runtime/state.*,runtime/ple_feeder.*,
runtime/forward.*}` with the leaf binder `src/targets/qwen3_8_flash_next/impl/load/binder.*`, driver
`tools/parity/qwen4/`.

M1 scope: one request, eager, BF16 QSA state, no speculation, experts read
through mapped host memory. Checked by teacher-forced logits on 4x512 tokens against the study
harness (`fnstudy/forward.py`, variants bf16 and nvfp4_rtn) and by prefill of N tokens against
prefill of N-k plus k decode steps. Then: B=1 decode graph, expert slot cache and prefill
streaming, PLE prefetch overlap, B<=12 batched forms (fused GDN projection with convolution
snapshot, slot-indexed `ple_inject`, batched QSA lanes), NVFP4 and paged QSA state, the chosen
expert codec, Engine integration, DFlash2.

## Engine integration design (2026-11-14)

The Engine's `ConcurrentExecutor<Instance>` (`src/runtime/engine/concurrent_executor.h`) needs
about 95 Program methods at compile time. Flash-Next implements the request lifecycle for real
(admission capacity, request/lane plans, per-chunk prefill, `decode_batch` over all lanes at
T=B, resolve, abort, suppression and typical-cycle hooks, reporting, `score`) and gives fixed
answers for mixed forward and context checkpoints, which it does not run. Shared RAM/SSD byte
transport and target-owned window/suspension semantics are described below.

- Batching: one forward over all lanes per round (concurrency contract §2.1); GDN through the
  lane-batched snapshot Ops (B up to 12), so Flash-Next admits C <= 12; per-lane PLE history;
  lane-batched n-gram gathers. DFlash2 fetches anchors after publication on one persistent CPU
  worker and draft columns after proposal, overlapping the latter with target layer zero.
- QSA state lives in the paged pool (`PagedKVPool`, 64-token pages = 16 QSA blocks, 7 planes per
  QSA layer); the QSA Ops take block tables and B lanes. Shared capacity is the existing
  `--kv-capacity N`: NVFP4 QSA state is about 11.4 KiB per token, so 500K tokens is about 5.8 GB
  and 600K about 7.0 GB. Automatic capacity must leave VRAM for the expert cache (`max(L, C)`
  page groups by default); the expert cache takes what remains after construction.
- Frontend: reuse `qwen3_6::Frontend`; the Flash-Next chat template differs from the 27B
  ReasoningEffort template only by HF `{% generation %}` markers (byte-identical rendering) and
  its `tokenizer_config.json` has no `chat_template` field, so the frontend maps its digest to
  ReasoningEffort and treats the field as optional; the binder keeps the frontend resources.
- Registration: `ActiveTarget` and `Engine::Impl` become a two-alternative variant (27B,
  Flash-Next) dispatched with `std::visit`; a Flash-Next package header, a split
  `LoadedModel` load protocol, `EngineOptions::ngram_table_path` (`--ngram-table`) and
  `--qsa-select-budget`. Flash-Next supports optional native DFlash2 K0..7 and rejects vision,
  context checkpoints, INT8 KV and sparse or Sage attention. AGENTS.md's product contract and
  ownership table and the concurrency document are amended together when the target is
  registered. Status: done (2026-11-14). `EngineProgram`
  (`export/ninfer/targets/qwen3_8_flash_next/package.h`, mapping in its header) adapts the
  executor to the lane Program: per-lane prompt and sampled-token bookkeeping, root masks
  re-armed per round with their OutputSession bound for per-prefix chain masks, cycle-exit and
  suppressed tokens through `set_sampling`, top-20
  logprobs and QSA pages as the executor's main KV pages. Retained-lane support is described
  below, together with its shared host tiers. `LoadedModel` loads from the registry's opened `Reader` with load progress and keeps the
  frontend resources. Real Engine test: `ninfer_qwen3_8_flash_next_engine_real_test` (C=4 against
  solo, KV-capacity waits, prefill interruption, decode and mid-prefill cancellation) and
  `..._program_parity_real_test`; serve smoke `tools/smoke/serve_contract.py --text-only`.
  Verified 2026-11-15 (RTX 5090, f3-fp8-nvfp4, NVFP4 QSA state): Engine greedy output equals the
  Program's own for 64 tokens after a 17,000-token prompt; C=4 against solo passes the logprob
  criteria (equal first token, close logprobs, near-tie at the first divergence; batched rounds
  are not bitwise B=1); KV-capacity waits, prefill interruption and both cancellations are exact;
  the OpenAI/Responses/Anthropic smoke (streaming and a grammar-constrained tool call) passes at
  `--max-concurrency 4 --kv-capacity 500000` and at `12 / 600000`, where twelve concurrent chat
  requests decode in batches of twelve.
- Order: frontend acceptance; paged lane-batched QSA Ops; lane-batched Forward (`prefill_chunk`,
  `decode(lanes)`); sampling round (per-lane config, token masks, logprobs); Program contract and
  capacity curve; registry/Engine/options/docs; Engine tests (greedy parity, C=4 vs solo, small
  kv_capacity waits, cancellation, serve contract smoke); then serve_bench at C=1/2/4/8; decode
  graphs per batch size with frontier-bucketed QSA profiles, prefill streaming window, lane
  retention for multi-turn agents.
- Risks: prefill chunks stream
  most experts over PCIe (~1 s per wide chunk) and stall other lanes' decode without a mixed
  forward; QSA paging touches tuned kernels; NVFP4 QSA state needs its needle battery.

## Retained lanes and KV tiers (2026-11-15)

Retained lanes use the executor's existing single-owner cache contract. A completed ordinary
request keeps its Program lane, QSA page mapping, exact FP32 GDN recurrent/BF16 convolution
state, BF16 PLE history and committed tokens. The last sampled token is not appended, so the
current reusable frontier excludes it. Reuse resets sampling counts, masks and RNG configuration;
raw n-gram history is reconstructed exactly from the prefix's last two IDs. An exact hit samples
from the retained BF16 vocabulary distribution rather than re-executing the last token.

A startup-prefaulted pinned slab holds two exact continuation images per lane: the frontend's
typed rewrite boundary and the occupied frontier before a new suffix. Each image contains GDN,
PLE and tail logits. Captures happen at their exact execution boundary, before output advances
state; QSA remains a prefix of the same owned pages. The adapter processes any internal checkpoint
segments within one scheduling super-chunk, so they introduce no interruption boundary. No
arbitrary longest-common-prefix rollback or page-edge approximation is allowed. Cancellation of
suffix prefill restores a complete saved frontier; cancellation after decode retains the committed
input but never the unaccepted sampled output.

On completion the lane releases growth reservation and retains only mapped prefix pages. Shared
pool pressure and lane replacement prefer empty lanes, then disposable retention, then the least
recently admitted ordinary lane. `cache_write: false` forks pages and continuation into independent
allocations without consuming its source, captures no new checkpoints and cannot persist itself.
With RAM off, an original that cannot coexist with its fork causes bounded overload.

Implementation and focused real-artifact verification use `out/sol-lanes`
(Release, CUDA 13.1, `sm_120a`, RTX 5090 / PCIe Gen5). The focused `State` and `PleRowFeeder`
tests pass: cross-lane continuation transport is byte-identical, independent copies preserve
continuation bytes, shrinking unmaps released pages and claiming preserves surviving page IDs.
The seven changed translation units pass clang-tidy with zero diagnostics and build with
`-Werror`. Read-only review findings about stale mappings, checkpoint scheduling boundaries and
service projection were corrected before GPU qualification.

The `--reuse-parity` qualification passes the cold-route floor criterion. Two synthetic prompts
(seeds 73 and 901), each split at 63 / 64 / 65 / 4097 / 16385 with a 71-token suffix and four
teacher-forced decode steps, yield 50 checked distributions. An independent cold route starts
empty and shifts its execution boundary to the split without completing a request or calling
reuse/restore. Against default cold prefill, this route gives **45/50 top-1 agreement**, KL median
**0.00246848**, p95 **0.0113539**, maximum **0.0359098**. Direct retained/split and checkpoint
restore produce **byte-identical logits to this independently shifted cold route at all 50
positions**; continuation images also restore byte-identically. Thus the 63/65-token differences
are the qualified chunk-partition numerical profile, not an additional retention error. The gate
checks top-1/KL against that measured floor, not exact top-1 at every default-cold position.
The run takes 62.49 seconds on RTX 5090 / PCIe Gen5, NVFP4 KV, Release CUDA 13.1 `sm_120a`.

The Engine lifecycle checks pass: exact hits, cached-token counts and suffix-only compute,
output-tail exclusion, source-preserving disposable forks, disposable eviction, decode
cancellation, cancelled suffix rollback, four interleaved retained continuations and eviction
under shared-pool pressure. A cold/split diagnostic first differs at the layer-0 GDN mixer;
64-token partitioning is exact, while nonaligned partitioning follows the measured route floor.
No Ops change is required by this result.

One C=1 agent-transcript replay (`test_engine_real --conversation-bench`,
`NINFER_FLASH_NEXT_BENCH_TOKENS=/src/out/flashnext/long_tokens.i32`, same process, cold pass
followed by reuse pass, one output token per turn, NVFP4 KV, 55,000-token pool) gives:

| Turn | Prompt tokens | Reused tokens | Cold TTFT (s) | Reuse TTFT (s) |
|---|---|---|---|---|
| 1 | 8192 | 0 | 1.989 | 1.659 |
| 2 | 16384 | 8192 | 2.656 | 1.679 |
| 3 | 32768 | 16384 | 5.036 | 2.530 |
| 4 | 50000 | 32768 | 8.665 | 3.613 |

This is a single representative replay, not a numerical qualification or a statistically isolated
cache-warmth A/B.

The shared RAM and inclusive SSD tiers carry named Flash-Next continuation images rather than
relabeling PLE as family hidden/GDN state. The target owns the exact image layout: all GDN
convolution/recurrent slots, PLE history and tail logits, **116,139,008 bytes** per image. QSA
pages use the existing canonical page transport. Current, rewrite and occupy rollback images
restore byte-identically in RAM and after reopening raw and Zstd disk stores at real model
geometry, with disjoint source/destination page mappings. Disk format v9 binds the image byte
extent, artifact tensor contents, QSA selection budget and the external n-gram table's complete
SHA-256 identity. Disk-enabled startup reads those tensor/table bytes to establish identity.

Real Engine checks pass for RAM and SSD: a saved occupy frontier restores on a fresh lane,
exact-hit tokens and subsequent suffix/decode equal the direct retained route, and one-lane
disposable reuse secures the original without consuming it. Nonfinal system-prefix captures
include their own tail distribution and exact system-frontier hits agree with cold execution.
RAM-on requests use funded output windows and secured live continuation images, excluded from
prefix lookup and disk. Cross-lane live resume preserves all 16 sampled output IDs with presence
and frequency penalties, including both in-place and relocated growth of the parked credit;
windows of 4, 12 and 16 tokens exercise the same accounting used for the 8192-token product cap.
The parked counts offset stays fixed when its credit grows or relocates.

### Continuations larger than the RAM tier (2026-11-19)

Serving with `--max-concurrency 4 --kv-capacity 600000 --kv-ram-capacity 3072
--kv-ram-system-prompts 3 --kv-disk-capacity 25000` lost long chats once four or five of them
shared four lanes: 22 of 1,655 requests over 6.6 hours recomputed about 157K tokens each, and the
RAM tier reported 1,334 drops. A complete continuation is about 11.4 KiB per token of NVFP4 QSA
pages plus up to three 116 MB (158 MB with DFlash2) images, so a 150K-260K-token chat needs
2-3.3 GB of contiguous arena, more than a 3 GiB arena holds once three system prompts (601 MB)
and fragmentation take their share. The RAM capture was dropped (`kv_ram_cache.cpp`, entry larger
than the arena or than any interval eviction could free), the SSD tier, fed only by RAM spills,
never saw the state, and the admission released the lane anyway (`concurrent_executor.h`,
retained-victim and `captures_lane` captures); idle expiry retried the failed capture every
timeout, which produced the drop count. Disk restores were never the constraint: they stream
through page-sized pinned windows.

The RAM tier now reports such an entry `Oversize`, and the adapter persists the retained
continuation directly from VRAM to SSD (`KVDiskCache::begin_device_spill`, paged-kv-cache.md
§10.5): same records, checks and Extend/Branch sharing, QSA pages through an eight-page pinned
bounce buffer, lane kept immutable until the entry is durable, and cancelled before any reuse or
release of the lane. Admission defers (or waits when nothing decodes), and expiry polls instead of
retrying after a timeout. The same change saves retained lanes before the executor releases them
for output-window growth, KV-pressure planning and live resume (previously released unsaved),
retains settled active requests at orderly shutdown so their state is saved, orders Flash-Next
victims by release cost (short side-request lanes first, durable-on-disk next, failed spills last),
and makes SSD capacity eviction least recently used: an extension, refresh or restore of an entry
moves it behind entries that were only created, so the longest-running chat is no longer the
first one evicted.
Verification: `ninfer_flash_next_kv_tiers_test` (oversize capture, cancelled and committed direct
spills, exact current/rewrite/rollback pages and images after reopening raw and Zstd stores,
extension sharing unchanged pages) and the Engine `--oversize-tiers` mode (admission on one lane
and idle expiry on two lanes with a 64 MiB arena, exact disk-restored logits and decode); GPU
qualification is pending.

A six-identity transcript replay through C=4 with an 8192 MiB RAM arena, 220,000-token NVFP4 pool,
one output token per turn, and the same fixed transcript as above gives mean end-to-end TTFT
(including FIFO waiting). The six identities differ at the first token and each grows unchanged
through 8K to 50K. Every identity after turn 1 restores its previous complete prefix from RAM.
Cold runs precede reuse runs in one Engine; this is one representative replay, not an isolated
cache-warmth experiment. Total run wall time is 211.50 seconds.

| Turn | Tokens per identity | Total reused tokens | RAM hits | Cold mean TTFT (s) | Reuse mean TTFT (s) |
|---|---|---|---|---|---|
| 1 | 8192 | 0 | 0/6 | 6.09943 | 5.83806 |
| 2 | 16384 | 49152 | 6/6 | 8.89488 | 5.96833 |
| 3 | 32768 | 98304 | 6/6 | 17.5465 | 9.06513 |
| 4 | 50000 | 196608 | 6/6 | 30.2631 | 12.8225 |

## DFlash2 design (2026-11-14)

The Flash-Next drafter (`/home/battlefront/ai/qwen3.8-flash-next-dflash2`) is the 27B DFlash2
network at half width: 5 sliding-window layers (window 2048), hidden 2560, intermediate 7680,
32 query / 8 KV heads of 128, block 8 (K <= 7), mask token 248077, rope theta 1e4, target
layers [5,15,25,35,45], `fc` [2560,12800], the same 256-rank selector codebooks [248320,256]; it
uses the target's embedding and head. Its features are the plain mean of the four HC streams
after each target layer's MoE inject (not an HC read).

- Reused unchanged: path-select score/top-k/walk, masked/ragged prefix preparation, the
  speculative prepare/accept/select Ops and p-less calibration, SWA, rope, rmsnorm,
  `gated_delta_net_replay_record`. New admissions: NVFP4 A16 Linear at the drafter shapes,
  `grouped_dynamic_conv` at D=2560, the path-select projection [256,2560], FP8
  `gdn_input_proj_conv_record` [16384,2560], 36-layer GDN replay fold. New Ops: stream-mean
  feature capture fused into the MoE inject, PLE record/commit. The schedule is target-owned.
- Verify is chain-only (W = K+1; QSA stores slot = position, so tree siblings collide). QSA needs
  no rollback (rejected slots lie beyond the frontier and are overwritten; a block sealed through
  a rejected slot is resealed when its last slot is re-appended). Drafted tokens need n-gram rows
  before layer 1, so a round is graph A (context append, propose, drafts to host, verify
  embedding + layer 0), a host draft-column row fetch, then graph B (layers 1..47, head, accept).
  Authoritative publication commits the input prefix and starts an asynchronous fetch for the next
  anchor, using the last published output and a snapshot of the committed raw history. Below
  `kDeferredGdnFoldMinRows` rows its GDN replay fold runs on a lowest-priority stream beside the
  next round's drafter, which reads no GDN state ([GDN fold beside the
  drafter](#gdn-fold-beside-the-drafter-2026-11-20)); larger batches defer the recurrent fold to
  the next verification's record Op ([GDN fold-on-read](#gdn-fold-on-read-2026-11-22)). The next
  round consumes it only if lane, token and both predecessors match. Fetches do not advance raw
  histories; zero publication starts no fetch. Lane reset/restore joins the worker and invalidates
  that lane's entry, so retained/RAM/SSD/live restoration needs no pending I/O in its image.
  Prefill and anchor reads serialize through the same table and bounded row cache.
- Opt-in confidence gating changes this schedule only for compact C1 sampled chains. It runs
  the drafter at the selected arm and uses the draft-readback fence to stop before the first
  low-confidence hop after hop 0. The target-only A and existing B graphs execute at the
  retained width. Their proposal tensors alias the contiguous prefix of the original C1 output;
  neither the verified draft IDs and their proposal law nor the sampler's RNG keys are rewritten.
  Each decision depends on the proposal law given the prefix, not on the current draw or later
  hops. In p-less block verification the cutoff is just a leaf of the proposal tree. Exact
  sampling assumes width-invariant logits on a shared prefix. Packed BF16 arithmetic and expert
  routing can differ by verify width, so the gate does not promise bit-identical logits, support
  membership near a tie, or an identical distribution to the wider binary execution. Round
  time includes the drafter and is bucketed by executed verify width; request hazards observe
  verified hops against the original draft arm, and exploration and cold measurements keep
  the full walk. Continuation layouts and Qwen4-35B execution do not change.
  `--dflash-confidence-widths` holds the committed frontier and teacher-forced IDs fixed across
  all pairs of C1 verify widths 2–8 on both placements, with the real artifact, NVFP4 KV and
  the production A16 verification path. Fixed K7 sizes both verification and the helper mailbox.
  For each width pair, over their shared columns, require at least 95% target top-1 agreement,
  p95 KL no greater than 0.08 and maximum KL no greater than 1.0, using the larger of the two
  directions of FP64 softmax KL at each column. This empirical drift budget is not a proof of
  width invariance or a bound on filtered or p-less support changes.
- Expert cost: replaying the split-LRU cache simulation with verify windows, expert pairs per
  step grow 1.64x at W=2, 2.69x at W=4, 4.37x at W=8; PCIe per committed token is 1.9-2.8 ms at
  W=4 (3 committed) and 1.6-3.2 ms at W=8 (4 committed) against 2.2 ms for plain decode, because
  rejected drafts route to their own experts. Expected gain about 1.0-1.5x at C=1, mainly from
  amortizing dense reads. Native measurements, rather than this replay model, select the
  [per-batch K table](#per-batch-speculation-table-2026-11-16), with smaller K at higher concurrency.
- Measured acceptance (study harness, `study/results/dflash/REPORT.md`, 837 teacher-forced
  rounds per arm on the mixed raw-document panel): conditional per-hop acceptance is 69-74% at
  every hop; mean committed length (greedy / sampled) on the recipe target with the NVFP4 drafter
  is 1.70 / 1.69 at K=1, 2.22 / 2.20 at K=2, 2.59 / 2.53 at K=3 and 3.44 / 3.30 at K=7. The
  recipe and the NVFP4 drafter each cost under 2% of committed length. By source (BF16 greedy,
  K=3), code reaches 3.35 and chat 2.20; the checkpoint README's 2.83-3.26 at K=3 are sampled
  completions of chat/math/code prompts, so serving acceptance on agent and code turns is
  expected above this panel. Replaying every verify column through the corrected split-pool
  simulator (strict capacity, fill on miss, 26.8 GB/s) and modeling dense time at the roof gives
  C=1 160 tok/s at K=2 against 147 autoregressive at 19.95 GB (190 against 165 at 23.4 GB),
  9-15%; this model predicts every speculative arm loses at C=4. That is a study projection,
  not the native result. Native DFlash2 runs K in 0..7 (block 8); adaptive drafting uses the
  shared online picker (`src/runtime/generation/adaptive_draft.h`, timed arm exploration) up to
  K3 on the primary alone, or K7 at compact C1–C2 and K5 at C3–C12 with the R9700 helper.
  The FX1 fixed-arm grid below seeds timing and pooled hazard estimates; missing arms are
  fitted online. Confirmed cells stay measured until expiry. About one round in 32 is a probe
  opportunity. Half draw uniformly among eligible drafting arms and calibrate global hazards on
  full-extent, fully published walks; the draw does not depend on the incumbent or measured
  times. The other half probe an eligible adjacent arm for timing, without training global
  hazards. The time model compares replays at the first clean incumbent's miss density
  for that batch, using a 30 µs/miss correction bounded to ±25% of the measured time.

### Native DFlash2 qualification status

The append converter and optional binder support a complete 66-tensor companion (32 NVFP4
matrices, 34 BF16 tensors), preserving base payloads. See the
[artifact contract](qwen3.8-flash-next-artifact.md#10-optional-dflash2-companion). CLI/server startup
enables adaptive drafting with a K3 ceiling when that companion is present. The native drafter
uses its five layers, independent committed-context projections and full shared FP8 head, which
every lane's draft columns read in SmallT launches of whole chains of at most 41 columns (an
Op-contract exception: the FP8 packed-sequence rule keeps independent routes elsewhere, but
`linear_packed_sequences` aggregates this head, so the default `C*K<=36` costs one head read
instead of C; a lane's logits may round differently from a solo launch, drafts are proposals and
verification is authoritative, and a fixed batch is deterministic). Graph A appends pending
context, proposes, exports IDs and starts target layer zero; host draft-column n-gram reads
overlap that layer. Anchor rows are fetched after the preceding publication (or prompt sampling),
independently of the next proposal. Graph B finishes verification and acceptance. Its shared
frontend `TokenMaskExchange` (`qwen3_6/impl/frontend/token_masks.{h,cpp}`) forks a CUDA host node
onto a dedicated mask stream after Graph A has constructed the chain IDs. For each row it calls
`OutputSession::fill_token_masks` with parents `[-1,0,1,2]` truncated to that row's valid extent.
Column zero uses committed output state; column j uses exactly the proposed prefix through j.
The host matcher overlaps target layers and joins before target argmax/acceptance; target
SamplingConfigs select masks with `allowed_token_column_stride`. Proposal sampling remains
unmasked. Each Graph B shape has masked and unmasked topologies, so batches without a
session-backed mask incur no host callback or mask transfers. This transport belongs to the
shared frontend/output semantics, not the family Program; Flash-Next owns its allocation, graph schedule, binding and acceptance.

Masks and sampling/node staging have startup-fixed addresses at the maximum chain pitch.
Bindings change only at synchronized round boundaries. Constraint errors are attributed to the
first failing node of each row by retrying prefixes on the error path. Failed tails get all-ones
device masks so the graph can finish; Forward licenses only preceding columns and retains the
raw sampled count for exact token-count rollback and to exclude matcher-truncated walks from
adaptive acceptance observations. If publication reaches that hypothetical
state, ordinary root validation fails only that request on the next round. A callback root error
is returned through `row_errors` with zero publication, while healthy rows resolve independently.
Unexpected transport/invariant errors still propagate before publication. Error paths and
Forward teardown drain the mask stream. Grammar,
replay and reasoning budgets therefore do not disable drafting. A bare one-shot bitset without
an OutputSession remains root-only because it cannot describe hypothetical histories. Suppressed
tokens still intersect every column's mask; the sampler's one-token typical exclusion remains
root-local. Budget masks can force the native reasoning close at a hypothetical boundary, then
exclude a repeated close in its descendants, without changing committed budget state.
The per-column eligibility is exact relative to ordinary root mask filling; it does not change
the cross-width model arithmetic qualification below. `--dflash-masks` on the real Engine test
runs greedy K3 and `SpeculativeBackend::None` for tools, budgets 2–6, and their combination;
it requires drafting, accepted tool drafts and budget-sweep acceptance, schema-valid calls and
exact forced-close accounting, and reports the identical token prefix only, because cross-width
greedy identity is not a contract. `--dflash-mask-program` runs mixed session/one-shot/unmasked rows in
non-lane-order compact batches with different extents, greedy and positive-temperature p-less
acceptance, committed non-root binding masks, exact published token counts, and zero-publication
rollback beside a healthy row. Its rejected-probe replay fixes a cap one token ahead of an
observed accepted reasoning draft, proving a non-root singleton close without relying on earlier
acceptance alignment. Suppressing that close exercises nonempty hypothetical licensing, exact
count rollback, unchanged adaptive observations, and request-local failure on the next root.
The mixed harness resolves rejected stop rounds with zero publication and retries with model
stops suppressed, matching the executor. CPU frontend tests compare
every K3 hypothesis mask word with an independently committed-prefix root mask and reproduce
first-node failures at columns 0–3 without advancing committed state.

After Engine output preview, authoritative prefix
counts fold the 36 GDN layers and commit only published PLE/history/features/head state. This
avoids copying a full speculative target state before each round. A K0 root is a width-one chain
record: `gdn_input_proj_conv_record` and `gated_delta_net_replay_record` read the canonical GDN
pools read-only and write width-one records, with the width-one snapshot's arithmetic, and use
Decode-purpose sampling with deferred publication. No extra model column is evaluated and no
GDN state pool is copied (see [K0 width-one record](#k0-width-one-record-2026-11-16)).
Packed verification passes the same-column numerical-floor gate; cross-width greedy identity is not a
contract, just as [27B verification differs by K](../performance.md).

The target-owned chain-recording path uses read-only GDN convolution/recurrent sources and PLE
snapshots in independent storage. Its startup-fixed `ForwardOptions::max_verify_width` is zero
by default. `ninfer_qwen3_8_flash_next_engine_real_test --verify-parity` evaluates W=2..8 at C=1,
chains starting every eight positions, against ordinary width-one decode, using the same represented weights and NVFP4 KV. Two
in-vocabulary deterministic prompts (seeds 73 and 901, lengths 1024 and 4097) each contribute 256
ordinary autoregressive steps; packed chains are teacher-forced on those sampled IDs, so
rejection cannot hide a target-distribution mismatch.

RTX 5090 / PCIe Gen5 / CUDA 13.1, Release `sm_120a`, branch `flash-next-dflash-k7`, companion
artifact `qwen3.8-flash-next-f3-fp8-nvfp4-dflash.ninfer`, per-lane context 8192, 11-lane
diagnostic Program with 90,112 shared NVFP4 KV tokens. Each width has 32 chain starts per prompt.
Separate lanes hold independent width-one checkpoints for B=W lane-batched decode (a walker lane
restarted at each chain start commits them ordinarily) and ordinary W-wide prefill. Both
references consume exactly the same teacher-forced columns as verification, never its records.
The empirical floor is the envelope of those valid routes: verification's mismatch count and KL
median/p95/p99/maximum must not exceed the respective measured-floor values (KL evaluation
allowance `1e-12`). There is no statistical confidence claim about these correlated fixed-panel
observations.

| Width | Verify and W-prefill top-1 | B=W decode top-1 | Verify and W-prefill KL median / p95 / p99 / maximum |
|---|---:|---:|---|
| 2 | 128 / 128 | 128 / 128 | 0.0000306 / 0.013388 / 0.031122 / 0.074545 |
| 3 | 191 / 192 | 190 / 192 | 0.0001280 / 0.005751 / 0.046905 / 0.058110 |
| 4 | 254 / 256 | 252 / 256 | 0.0001265 / 0.005751 / 0.046905 / 0.415244 |
| 5 | 318 / 320 | 316 / 320 | 0.0001265 / 0.006627 / 0.046905 / 0.415244 |
| 6 | 380 / 384 | 379 / 384 | 0.0001265 / 0.006996 / 0.046905 / 0.415244 |
| 7 | 443 / 448 | 441 / 448 | 0.0001022 / 0.007187 / 0.054071 / 0.675661 |
| 8 | 503 / 512 | 504 / 512 | 0.0001332 / 0.007792 / 0.054071 / 0.675661 |

Every width passes. The same-width ordinary-prefill reference reproduces the verification
statistics exactly at every reported quantile, including the tails, so W=5..8 verification adds
no error beyond ordinary W-wide prefill arithmetic. B=W decode alone is a narrower KL floor; that
comparison omits the accumulated within-window recurrent arithmetic. The 6.2-minute run replaced
a W=2,3,4 run with chain starts every four positions (top-1 255/256, 380/384, 506/512).

The complete 116,139,008-byte canonical continuation is unchanged at both initial frontiers for
every width. All 512 subsequent ordinary sampled IDs equal the independent ordinary run after
provisional verification; the n-gram feeder's repeated-proposal and EOS tests also pass.

Exact contracts remain separate: rejected verification preserves canonical state byte-for-byte;
accepted commits equal non-speculative execution with the same width; picker-forced K equals
fixed K in output. Native Program tests cover fixed/forced K0..3, K5 and K7, greedy, standard and p-less
sampling, exact token-count histograms, partial publication, cyclic wrap, and zero publication
after pending context and root-only fallback. The cyclic backup gathers 128-element head/slot
rows from physical `[128,2048,8,lanes]` storage, never a fictitious contiguous 1024-element slot.

The complete continuation is 116,139,008 bytes without speculation and 158,287,104 bytes with
DFlash2: cyclic KV, eight pending feature columns (the K7 chain width, independent of the
configured ceiling) and 256 bytes of explicit calibration metadata extend the base image. The
metadata includes the p-less draft calibration, seven hops of adaptive-width hazard failures
and absolute exposure, and a schema tag. DFlash SSD fingerprints use the same tag; reopen an
older DFlash cache only after moving it aside and choosing a fresh directory. RAM and reopened
raw/Zstd SSD transport current/rewrite/rollback images
and QSA pages byte-for-byte. Engine tests cover fixed/adaptive streamed logprobs, caller stops,
cancellation, retained lanes, RAM/SSD reuse and source-preserving disposable turns. Live RAM
suspension preserves standard and p-less sampled IDs, calibration, counts and cumulative request
statistics through physical-lane changes and in-place/relocated credit growth. New requests reset
proposal-temperature calibration and statistics. An append at the same committed conversation
frontier in VRAM/RAM/SSD with an unchanged sampling law keeps one quarter of the hazard evidence;
other prefix reuse resets it. Live Decoding restore preserves it undiminished. The Engine-wide picker excludes timing
samples submitted during KV transfers, including direct device-to-SSD spills; clean K0
replays still train the timing model. Context checkpoints
remain unsupported even when DFlash2 is active.

The native sampled study-panel check runs all 27 sequences and 31 frontiers each, K3, T=1,
top-k 20, top-p .95, with verifier-selected anchors and NVFP4 KV. Its 837 realized accept walks
reach/accept `837/590`, `590/403`, `403/283`: conditional acceptance **70.49%, 68.31%, 70.22%**,
mean L **2.52449**. The study's integrated case-c values are **70.7%, 67.5%, 71.9%**, L **2.527**.
These are descriptive comparisons, not equal draws or confidence bounds: the study integrates
accept uniforms and uses BF16 target KV/its own arithmetic profile. Native default NVFP4 KV and
represented artifact weights are used here. The study's speed estimates are not native results;
[native Engine/HTTP measurements](../performance.md#flash-next-native-dflash2-gen5-2026-11-17)
cover the product default, the base control and Strata at C=1-6 and 8, with separate RAM
conversation TTFT. The base artifact is faster in the measured C5/C6/C8 HTTP cases.

The drafter owns initialized proposal-residual and physical-head transfer panels
(2 × (2560 W + 248,320 K) bytes per configured lane for the ceiling's chain width W = K + 1:
1,510,400 at K3, 3,517,440 at K7), separate from reused context scratch. CUDA 13.1 initcheck can flag
large captured memcpy sources despite an ordered producer; an exact Cast/crop reproducer
reports errors only in the large graph route, not eager execution. No sanitizer check is disabled
and no input or arithmetic workspace is zeroed to hide a read. Focused native initcheck at C1/C2
passed K3 with one-/64-token prefixes and K0 through sixteen outputs, before the K0 width-one
record route; that route removed the strided gate copy whose false initcheck flags had required a
persistent gate-record initialization, and the initialization with it. Ordinary/deferred B2 K0
state is compared byte-for-byte at two consecutive roots, including record reuse. Full native
Program memcheck reported zero errors; the longer initcheck panel was not repeated.

### Target-side decode performance experiments (2026-11-15)

No target runtime optimization from this panel is retained: the measured candidates did not
show a speedup in the priority screens. Pre-fill grouping still needs an Op-owner change; the
low-memory K0 fix is the [width-one record route](#k0-width-one-record-2026-11-16). Native
fixed-K verification-route tracing and exact cache-policy replay are retained as diagnostic
tools; production execution is unchanged by that opt-in instrumentation.

RTX 5090, PCIe Gen5 x16, 600 W, CUDA 13.1, Release `sm_120a`, container
`ninfer-builder-flashnext`, build `out/sol-lanes`. Public Engine `lanes-bench` uses
`qwen3.8-flash-next-f3-fp8-nvfp4-dflash.ninfer`, the external int8 n-gram table,
`out/flashnext/long_tokens.i32`, 4096-token prompts, 512 greedy outputs/request, NVFP4 KV,
automatic capacity and **fixed `--context 8192`**. The measured interval excludes initial prefill
and includes request drain. The grid runs C in ascending order in one process; priority screens
run only their listed C in fresh processes. Build/GPU locks, RAM and five-second idle checks apply.

The initial frozen K0 reference at C=1/2/3/4/5/6/8 was
120.69/140.48/177.68/198.11/169.54/188.38/194.56 tok/s. It differs in arm and Op generation
from the K3 integration measurements below and is not their before/after comparator.

| C | K3 with bf16/cache/HC updates, tok/s | K3 after moe_experts grid update, tok/s |
|---:|---:|---:|
| 1 | 181.82 | 179.59 |
| 2 | 252.76 | 255.90 |
| 3 | 269.41 | 275.75 |
| 4 | 281.52 | 289.91 |
| **5** | **216.60** | **241.44** |
| 6 | 227.95 | 235.83 |
| 8 | 207.05 | 227.15 |

Generated IDs match exactly between these columns at every C. The measured C5 gain from the
moe_experts integration is **11.47%**; C1 is **1.23% lower**, so this is not a universal speedup
claim. The separate fresh C5 K3 screens measured 250.69 with the frozen initial binary, 229.31
after bf16/cache integration, and 225.20 after HC integration. Aggregate per-lane round/fallback
counts changed from 787 to 845 to 882, so those earlier end-to-end differences cannot be attributed
to kernel latency alone. No other owner's changes were reverted.

- **Picker rejected.** Shared per-hop conditional acceptance, cumulative-product expected lengths,
  slow per-arm GPU/gather/constant-host timing, content-adaptive decay, 3% switching hysteresis
  and stale-only probes measured C5 **213.66**, versus **216.85** for the existing picker. The
  same initial Op generation's fixed K1/K2/K3 measured **212.50/233.11/250.69**. The candidate was
  removed; neither a within-1% result nor a complete post-integration best-arm grid is qualified.
  A K3 prefix is not an exact fixed-shorter-K counterfactual: the drafter's symmetric non-causal
  SWA sees every live proposal column, so changing width can change the proposals themselves.
- **Commit suffix rejected.** Captured selection/scatter with asynchronous return versus matched
  eager/synchronous control measured C5 K3 **224.75/225.20** and C1 K0 **115.78/116.02** tok/s.
  Generated IDs were identical and native Program exact-state cases passed. Full fold capture
  requires device lane/count inputs: capturing the current by-value rows would freeze publication.
- **Inline fill rejected.** T1 fill/publish followed by one nondeferred expert pass measured C1
  K0 **115.25**, versus **116.02** for the matched concurrent-fill control, with identical IDs.
  Dynamic hit-only skipping still needs an Op seam or graph conditional support.
- **Admission unchanged.** Actual W4 traces contain 512 native rounds at C1 and C5. Replay starts
  from exact owners, references, hands, frequency counts and halving progress, and reproduces every
  recorded counter bucket. C1 every-miss / full frequency filter / root-only every-miss costs
  **165.7/221.7/323.4 MB misses per round**; C5 existing full filter / root-only filter costs
  **2312.6/2405.5 MB**. Variants also lose over the first 128/256 rounds. No projected tok/s is
  used for this decision. `lanes-trace --spec dflash --draft-tokens 3` exports packed
  `[rounds,48,C,4,10]` routes and frequency snapshots; `replay_cache.py --root-only` changes only
  admission eligibility, preserving all-column lookups/protection. `--check-policy` cannot silently
  skip a requested counter check; borrowed slots remain protected.

K0 cannot simply use ordinary in-place decode while preserving zero-publication/rejection bytes;
the read-only width-one record route below removes its full-pool copies without doubling GDN
state. Grouping is private to moe_experts and cannot be moved ahead of the fill through its current
completed-fill event interface. The drafter's column top-16 has since been rebuilt; see
[Drafter column top-16](#drafter-column-top-16-2026-11-16). Details are in
`out/sol/target-perf-op-handoff.md` and the measured backlog dispositions.

Qualification after integration: BF16 reference KL **0.00452**, top-1 **98.24%**; split **32/32**
(KL median `3.46203e-5`, max `0.0091751`); graph/eager B2 **128/128** and B5 **320/320** columns
bit-identical; single-token prefill/decode **128/128** exact. Native Program **71.29 s**, Engine
**95.62 s**, and W2/3/4 same-column verify-floor qualification **74.23 s** all exit zero. The
verify result matches the independently executed same-width prefill at every reported KL quantile.
Builds are `-Werror`; focused clang-tidy reports zero diagnostics. Python 3.11 compilation, Ruff,
formatting and spelling checks pass. Failed runtime candidates were screened at C5/C1 rather than
expanded into full per-candidate grids; no new sanitizer or universal speedup claim is made.

Final quality re-check (2026-11-17, `8c891bb3` Release build, after the FP8 GDN convolution
epilogue, FP8 mixer-output double buffering, the drafter K-warp split and exact top-16).
Teacher-forced parity against the study reference on `parity_4x512.npy` (2044 positions) is
unchanged: BF16 KV KL mean **0.00452** (p50 0.00021, p90 0.01021, p99 0.06716, max 0.23343),
top-1 **98.24%**; NVFP4 KV KL mean **0.01683** (p50 0.00081, p99 0.23015, max 1.61407), top-1
**96.04%**. The product server (DFlash companion, NVFP4 KV, C=1, 262144 context, thinking and
prefix reuse off) passed the standard needle battery **100/100**: standard and multi-key at
8K-128K greedy 20/20 each, multi-key p-less T=1.5 seeds 1-2 40/40, standard and multi-key at
240K/260K 10/10 each. The variable-tracking ladder (greedy, 192 output tokens; exact-set
scoring; distinct layouts, Wilson 95% intervals):

| Level | Cases (32K / 128K / 260K) | Passed | Rate, 95% interval | Calibration NVFP4 / BF16 / 27B (of 15) |
|---|---|---|---|---|
| 1x3 | 5 / 5 / 5 | 15/15 | 100% [80, 100] | 15 / 15 / 14 |
| 1x6 | 15 / 15 / 15 | 34/45 (14 / 6 / 14) | 76% [61, 86] | 11 / 10 / 11 |
| 2x6 | 15 / 15 / 15 | 13/45 (8 / 1 / 4) | 29% [18, 43] | 5 / 6 / 3 |
| 4x6 | 5 / 5 / 5 | 1/15 (0 / 0 / 1) | 7% [1, 30] | 1 / 0 / 0 |

Every level lies inside its calibration interval and at or above the 27B control, so the
kernel changes caused no measurable retrieval regression. 128K is the weakest length at 1x6
and 2x6 on this fixture set. Reports are in `out/sol/final-sweep/needle-results/`.

### Lanes-bench measurement method

`lanes-bench` times public Engine committed-token throughput after all initial prefills, including
natural request drain. Representative speed and K calibration pass `--sampler p-less` (the product
sampler; temperature 1.5 by default, `--temperature T` otherwise). The default sampler is greedy
(temperature 0): exact regression comparisons use it at matched settings, and it matches parity
builds without `--sampler`, so a base-versus-candidate A/B never silently pairs argmax with sampled
tokens. `--seed S` gives zero-based request row `i` the seed `S + i` (base seed 0), independent of
prompt offset; greedy rows ignore it. The DFlash2 p-less draft temperature follows its per-request
calibration. Each JSON row and stderr summary reports `sampler`, `temperature` and `base_seed`. A
fixed seed fixes each row's sampling draws, not the batch schedule: at C>1 the rounds a row joins
can depend on prefill and drain timing. Keep fixed-arm sweeps separate from adaptive policy
measurements. The placement tables below were measured with greedy decoding, so their acceptance and
best arms are not measurements of p-less performance.

### Per-batch speculation table (2026-11-16)

These fixed-arm measurements defined a static per-batch K table with request-local acceptance
step-down; the shared online picker (`src/runtime/generation/adaptive_draft.h`) replaced both
on 2026-12-05, and the measurements remain the evidence for the K3 primary-only ceiling. On RTX 5090 Gen5 x16, CUDA 13.1, Release `sm_120a`, baseline
`a1a5580c`, build `/build/sol-picker` in `ninfer-builder-flashnext`, the public Engine
`lanes-bench` fixed-arm grid uses the DFlash companion, external int8 n-gram table,
`out/flashnext/long_tokens.i32`, NVFP4 KV, 4096-token prompts, 512 greedy outputs, chunk 4096
and context 8192. Each arm runs C in ascending order in one process. The second C5 prompt set
uses `--prompt-offset 5`, in a fresh process per arm. Rates exclude prefill and include drain.

| C | K0 tok/s | K1 tok/s | K2 tok/s | K3 tok/s | Default K |
|---:|---:|---:|---:|---:|---:|
| 1 | 125.95 | 157.33 | 160.09 | **181.22** | 3 |
| 2 | 188.41 | 231.40 | 236.53 | **245.45** | 3 |
| 3 | 234.18 | 268.45 | **279.02** | 249.77 | 2 |
| 4 | 242.76 | 269.71 | **279.69** | 277.97 | 2 |
| **5** | **228.02** | **178.79** | **252.69** | **212.89** | **2** |
| 6 | 232.37 | **240.97** | 238.33 | 232.13 | 1 |
| 8 | 214.59 | **232.12** | 228.42 | 200.78 | 1 |
| **5, offset 5** | **229.97** | **212.73** | **255.78** | **235.72** | **2** |

C7 and C9–12 used the C8 policy. The replaced table's step-down lowered a request's ceiling after
two consecutive 32-observation windows below 55% of its width's fixed-grid calibration and
probed the earlier ceiling after 256 published rounds; fixed and forced-adaptive K bypassed it
and retain exact same-width output equality.

Final matched lanes pairs produce identical generated bytes to the selected fixed arm at every
measured C. Priority C5 is **243.12 versus 245.42 tok/s (-0.94%)** on offset 0 and
**267.42 versus 262.99 (+1.68%)** on offset 5. C1/C6 two-repeat means are **-1.49%/-1.09%**,
so a strict all-C within-1% result is not established. The controlled HTTP panel, with fixed
per-task payloads and sampling seeds, measures default/best-fixed **255.40/250.85** at C1 and
**321.60/318.24** at C5. The original random-nonce/random-seed HTTP panel misses the target
(-7.51%/-12.39%); it does not isolate policy cost, and no random-workload guarantee is claimed.

Fast CTest reports zero failures (144 registered, one unrelated weights-dependent skip). Final
DFlash Program, DFlash Engine, real Engine default and live-tier tests pass, including exact
forced/fixed output equality, rejected continuation bytes and cross-lane sampled suspension.
Both fresh read-only Sol reviews have no findings; `-Werror`, focused clang-tidy (zero
diagnostics) and changed-file quality checks pass. No kernel or Forward path changed.

Raw fixed grids: `out/sol/picker-table-fixed-offset{0,5}-k{0,1,2,3}/lanes_bench.json`.
Complete A/B tables, qualification and limitations: `out/sol/picker-table-report.md`.

### Helper-placement table (2026-11-20)

With the R9700 expert helper the helper keeps most expert records in VRAM, so a wider
verification round costs far less relative to K0 than on the primary alone, where it reads more
of the routed tail from host memory. These measurements defined the helper placement's rows of
the static table the online picker replaced; the picker measures each Program's round times
live, so placement needs no table of its own. They set the product startup ceiling with the
helper, K5 (K3 on the primary alone).

Fixed-arm fresh-process `lanes-bench`, helper on (`--expert-helper-pci`), 1,000,000-token KV pool,
context 125000, chunk 4096, super-chunk 16384, NVFP4 KV, DFlash companion,
`out/flashnext/long_tokens.i32`, 4096-token prompts, greedy outputs; RTX 5090 + R9700, Release,
build `/build/dflash-k7-dual` (`flash-next-dflash-k7` at `8ee59bb0`). C1 and C2 average prompt
offsets 0, 5 and 11 at 128 outputs; C4 and above use offset 0 at 256 outputs, where the lanes
already mix several prompts. C4 K2, C6 K1/K3, C8 K1/K2, C10 K1/K3 and C12 K1/K2/K3 come from the
same workload on `/build/flash-next-merged` (`qwen3.8-flash-next` before the small-T helper
kernel). Decode tok/s:

| C | K0 | K1 | K2 | K3 | K4 | K5 | K7 | Initial default K |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | 129.5 | 184.0 | — | 250.3 | — | **269.3** | 269.7 | 5 |
| 2 | 215.3 | 277.3 | — | 344.7 | — | **369.2** | 346.7 | 5 |
| 4 | 330.0 | 431.3 | 511.6 | 472.8 | — | **554.1** | — | 5 |
| 6 | 402.9 | 513.4 | — | **601.1** | — | — | — | 3 |
| 8 | 454.0 | 560.5 | 594.7 | **582.1** | 612.5 | 567.1 | — | 3 |
| 10 | 504.0 | 615.4 | — | **622.5** | — | — | — | 3 |
| 12 | 550.0 | 672.2 | **686.0** | 667.1 | — | — | — | 2 |

C1 per offset (0 / 5 / 11): K3 300.4 / 225.7 / 224.7, K5 354.4 / 216.0 / 237.4, K7 422.3 /
163.0 / 223.8. K7 ties K5 on the mean but loses badly on the low-acceptance prompt, so C1 takes
K5. Root cost (round time over the K0 round at the same C; round time = C × tokens per lane-round
/ tok/s):

| C | K1 | K2 | K3 | K4 | K5 | K7 |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 1.25 | — | 1.45 | — | 1.64 | 1.80 |
| 2 | 1.35 | — | 1.71 | — | 1.97 | 2.25 |
| 4 | 1.36 | 1.66 | 2.02 | — | 2.32 | — |
| 6 | 1.43 | — | 1.98 | — | — | — |
| 8 | 1.47 | 1.78 | 2.17 | 2.58 | 2.82 | — |
| 10 | 1.49 | — | 2.39 | — | — | — |
| 12 | 1.49 | 1.97 | 2.40 | — | — | — |

The primary-only K3 root costs are 1.78–3.09, so with them the first-hop check
(`1 + k × rate < root_cost`) dropped helper requests to K0 at first-hop rates the helper's K3
round repays: a high-fill C8 run (8 × 100K-token prompts, 12000 outputs) spent 37% of its rounds
at K0 and ran at 444.7 tok/s against 530.0 for fixed K3.

Run-to-run spread is large on this shared host: the same greedy C4 K3 and C8 K3 cells measured
522.3 and 630.3 tok/s on the earlier build and 472.8 and 582.1 here. Defaults above three were
therefore taken only where they beat every narrower arm by more than that spread across rows
(C1, C2 and C4 by 7–8%). C8 keeps K3: K4's 612.5 does not clear the earlier K3 run. Arms are not
measured contiguously. Raw results: `out/sol/gpu-train/helper-table/`, `k-c8`,
`k-c6c12` and `k-c10c12`.

With per-request draft-temperature calibration and p-less sampling at target temperature 1.5,
a matched fixed-width serving A/B changed the C4 default to K3. K3 beat K5 by 2.35% and 7.98%
in exact-C4 wall decode throughput (+5.04% in the ratio of arm means), clearing +2% in both
pairs. The acceptance and root-cost references are unchanged. See `out/sol/k2k3-c234/README.md`.

**Validation** (build `/build/dflash-k7-dual` at `3a1a0e07`, helper on, 1M KV; adaptive arms use
`--spec dflash --draft-tokens 5 --adaptive-draft`, the helper startup default):

| Workload | Adaptive default | Best fixed arm |
|---|---:|---:|
| C1, offsets 0 / 5 / 11, 128 outputs | 354.9 / 213.0 / 236.9 (mean 268.3) | K5 mean 269.3 |
| C8, offset 0, 256 outputs | 607.0 (all K3 rounds) | K3 582.1–630.3, K4 612.5 |
| C8 high fill: 8 × 100K-token prompts (`long_tokens_x8.i32`), 12000 outputs | 473.6 | K3 549.5 |
| Same, adaptive with a K3 ceiling | **547.4** (99.6%) | K3 549.5 |

Greedy streams depend on the verification width. At high fill the K5 default runs its first
rounds at K5 while the other lanes are still prefilling 100K-token prompts. Its eight streams
diverge from fixed K3's within 0–49 tokens, and both runs then settle into different repetitive
loops (distinct 8-gram ratios 0.02–0.12). Its round time matches fixed K3 (35.7 against 35.4 ms),
and 98% of lane-rounds draft, but tokens per lane-round differ with the text (2.12 against 2.43).
The K3-ceiling run reproduces fixed K3's 96,000 tokens exactly. It isolates the policy itself and
loses 0.4%.

Before the re-probe and full-width rows, the same high-fill default ran at 424.8 tok/s with 68% of
lane-rounds root-only. Five of eight requests stepped 3 → 0 on two first-hop windows of 0.19–0.34
(helper K3 root cost 2.17) and never recovered. A request below the shared width also held back
columns that cost only their routed-expert work: about 0.9 ms per row of three columns in a
35 ms round.

### K0..K7 chains (2026-11-19)

K was capped at three because rejected drafts route to their own experts, whose misses crossed
Gen4 PCIe. On Gen5 with the R9700 helper nearly every expert is VRAM-resident (at 1M KV only about
1,950 tail records stay in host RAM), so that cost is gone, while the study's committed length
grows from 2.59 at K3 to 3.44 at K7. The drafter's block of eight bounds K at seven.

Limits (startup ceiling K_c = `--draft-tokens`, chain width W_c = K_c + 1):

- `kDflashMaxK` 3 → 7, `kDflashWidth` 4 → 8: Program/CLI/server/parity `--draft-tokens` and
  forced K admit 0..7. State always holds eight pending feature columns per lane, so the
  continuation is 158,287,104 bytes (102,400 more) at every ceiling; the SSD fingerprint binds the
  image extent, so older entries miss rather than misread. The 256-byte metadata block holds seven
  hops of reached/accepted/low-window counters at computed offsets (228 bytes used).
- `ForwardOptions::max_verify_width` is W_c in [1,8] (it was fixed at four): verification
  records, chain targets, selector panels, token masks, the accept workspace and one graph A plus
  two graph B topologies per K in [0, K_c] and batch size are sized for the ceiling, not for K7.
  The drafter's proposal workspace and transfer panels follow W_c; its pending-append path and
  cyclic backup stay eight columns wide. The K3 default therefore keeps its memory, graph count
  and startup capture; a K7 ceiling captures 8 × lanes × 3 graphs.
- Packed verification reaches T = 12 × 8 = 96 columns. A read-only audit of every Op on the
  propose/verify/accept/commit path found every one admitting W ≤ 8, B ≤ 12 and T ≤ 96 at the real
  shapes, with no fixed-width rejection. Routes first reached above T48 (NVFP4 W4A8 panels 7–8 of
  the attention input and drafter gate/up, `bf16_projection` GEMM, NVFP4 M64 tiles) are already
  covered by their Op oracles up to T65 or beyond. Same-column model qualification at W=2..8
  passes ([verification floors](#native-dflash2-qualification-status)).
- The online picker's arms cover K0..K7 up to the startup ceiling; every arm in that range has
  captured graphs and is measured per batch size before the picker compares arms, and again
  when its timing evidence expires.

**Helper transport.** The decode mailbox capacity is `lanes × W_c` ≤ 96 tokens
(`kExpertMailboxMaxTokens`). Request DMA transfers all columns of each packet of at least 48
columns (`kExpertMailboxDmaTokens`); smaller packets use mapped transfers. On the R9700, rounds
above 48 columns take the helper Op's grouped route
(`kMoeHelperPersistentMaxTokens` = 48 bounds the persistent route); the grouped route has no
completion signal, so a one-thread publish kernel follows its
call and release-stores the staged round sequence, where the persistent route's Op publishes its
own response. `moe_expert_partition` and `hyper_connection_inject_joined` admit T ≤ 96.
Both decode routes round the helper's FP32 sum to BF16 on export. The fused join widens the helper
partial, adds the unrounded local FP32 sum, and rounds to BF16 before injection. Rounds above 48
columns also use the grouped route's BF16-rounded per-route contributions in the FP32 sums.
Routing wide verify rounds through the both-card prefill ring was rejected: it serializes requests
through a two-entry ring with host-enqueued copies and would give one round two transports.
One per-layer slot per round packet (a pipelined round's two lane halves use
one ring each), the prequeued HIP graph per round shape (48 layer programs, or 96 for a pipelined
round: [expert-helper §12](qwen3.8-flash-next-expert-helper.md#12-lane-split-pipelining-of-decode-and-verification-rounds))
and the fused BF16-response join remain the single verify design; prefill keeps its ring. The helper
pipelines only rounds with at least five active rows, verify width `W >= 3` (`K >= 2`), and
`T = rows × W <= 48`. With the K3 ceiling the maximum round width remains T48 (C12).

**Qualification** (RTX 5090 + R9700, CUDA 13.1 / ROCm core-10.0, Release, branch
`flash-next-dflash-k7` after merging `qwen3.8-flash-next` at `db3b7610`, so with the Op-published
response, the prefill ring and the grouped route's BF16 per-route contributions; DFlash
companion, NVFP4 KV). Passing: the full fast suite (156 tests); the cross-device mailbox suite
with every failure mode at T1/T20/T48/T96 (T ≤ 48 published by the stand-in Op's completion
signal, wider rounds by the publish kernel), the production helper graph at all 49 shapes of
12 lanes × 8 columns plus its zero-job exchange at T4..24 and T64/T96, the helper Op FP64 oracle
at T96 (mapped response), N70 of 96 and T20 on the 96-token workspace, and the partition test;
the real `--verify-parity` (W=2..8), `--dflash-engine`, the helper smoke with eight concurrent K7
requests (mailbox capacity 64) and the helper `lanes-check` at C1/5/12. `--dflash-program`,
`--dflash-masks`, `--dflash-mask-program` and the live/RAM/SSD/retained tier cases passed on the
branch before that merge. These are correctness results. Before the merge an all-SKIP helper
round (no compact tokens, DMA still moving all T rows) drained in 4.3 / 5.5 / 6.7 ms at
T48 / T64 / T96, against 1.6 ms at T20: a fixed per-round transport cost that any K ≥ 4 selection
must include.

**C1 spot check** (whether K > 3 pays at all; one fresh process each, helper on, 1M KV, context
125000, `long_tokens.i32` prompt 0 of 4096 tokens, 128 greedy outputs, fixed arm):

| Arm | Decode tok/s | Round, ms | Committed drafts per round | Conditional acceptance, hops 1..K |
|---|---:|---:|---:|---|
| K3 | 288.9 | 12.21 | 2.50 | .92 .91 .90 |
| K5 | 353.4 | 13.31 | 3.70 | .89 .92 .86 .95 .94 |
| K7 | 415.5 | 14.55 | 5.05 | .95 .90 .94 .94 .88 .79 .91 |

At C1 a round grows only about 0.6 ms per extra chain column, so on this high-acceptance prompt K7
commits 2.0× the drafts of K3 for 1.19× the round time (+44% tok/s). With 21 to 36 rounds per arm
and one prompt this shows that K > 3 can pay at C1, not by how much in general.

**Defaults for K4..K7.** With the expert helper the
[helper-placement table](#helper-placement-table-2026-11-20) selects K5 at C1–C3 and K3 at C4.
On the primary alone the startup ceiling stays K3; the online picker that replaced both static
tables (2026-12-05) measures round time live, but before a primary-only arm above three becomes
selectable:

1. Re-run `--verify-parity` (W=2..8 same-column floors), `--dflash-program`, `--dflash-engine`,
   `--dflash-masks`, `--dflash-mask-program`, the live/RAM/SSD tier cases, the helper smoke and
   matched default-versus-best-fixed lanes pairs.
2. Confirm on the helper-off default-KV configuration and at prompt offset 5, not only on the
   1M-KV helper configuration.
3. Re-screen dense A8 verify projections
   ([dense A8](#dense-verify-projections-a8-at-k2560-2026-11-19-rejected), rejected because the
   K1 table kept full C8 rounds at T16, while A8 already wins at T24 and T48) end to end at the
   T = 24..96 rounds a selected K ≥ 4 arm produces.

### GDN fold beside the drafter (2026-11-20)

A speculative round's head phase ran serially: Engine publication, then the 36-layer GDN replay
fold (`commit_verify`, 1.2 ms at C8), the PLE/tail-logit/pending-feature commits, the expert
refill select, then the next round's drafter and draft head. The drafter reads no GDN state and
no replay records (only the pending features, its cyclic context and token ids), and the fold
reads only the records and GDN slots, so the two can run together. The next verify's first GDN
layer is the first consumer of the folded state.

- The fold follows the commit's other work on a lowest-priority fold stream. `State` owns a GDN
  write fence: every Forward call and State GDN copy (open, pack/unpack, `copy_prefix`) orders its
  stream after it, so RAM/SSD capture, suspension, retained lanes and forks see folded state;
  graph A waits for it through a captured external event wait right before its first target
  layer.
- Graph A and the Engine's between-round expert refill run on Forward's highest-priority stream
  (`fork_priority_stream`), forked from and joined back into the main stream. At equal priority
  a grid queued behind the fold is dispatched only after the whole fold grid, which an nsys trace
  showed for the refill select (and hence graph A) before the refill moved.
- Committed state is unchanged: the fold kernel and its inputs are the same, the Flash-Next
  DFlash Program/Engine/mask/tier/retained cases pass, and lanes-bench output tokens are
  byte-identical to the base at C8 and C1.

RTX 5090 + R9700 helper, Release `sm_120a`, base `e39de321` (`/build/prefill-batch`), helper on,
1M NVFP4 KV, context 125000, adaptive default, `long_tokens.i32` 4096-token prompts, two
alternating passes:

| Workload | Base tok/s | Overlap tok/s | Change |
|---|---:|---:|---:|
| C8, 256 outputs (K3 table arm) | 586.3 / 587.1 | 589.7 / 590.2 | +0.5% |
| C1, 128 outputs (K5) | 389.0 / 390.2 | 393.1 / 390.3 | +0.4% (25 rounds; noise ±1%) |

The nsys C8 trace explains the small gain. The fold is now 86% covered by other kernels and the
graph-A-to-graph-A period falls only from 36.6 to 36.0 ms. The fold saturates HBM and keeps up to
the occupancy limit of CTAs resident on every SM, so the work beside it slows sharply: the refill
select takes 515 µs instead of 98 µs and the first drafter projections take 130 µs instead of 20
µs. Stream priority orders CTA dispatch but cannot reclaim SMs the fold's resident CTAs occupy.

Follow-up candidate, unqualified: capping the fold's residency. A one-off experiment that reserved
dynamic shared memory to limit fold CTAs per SM gave C8 590.8 (uncapped), 595.0 (3 per SM), 598.6
(2 per SM) and 593.4 (1 per SM) tok/s, single runs. A grid-stride `GdnFoldResidency::Background`
launch (two CTAs per SM, item order and arithmetic unchanged) implements that cap; it needs its
Op-test, sanitizer and A/B qualification, plus a check that a K0 round after a fold, which has no
drafter to overlap, does not lose more to the slower fold than the overlap gains.

### GDN fold-on-read (2026-11-22)

The forked fold of the previous section is mostly on the critical path: a causal A/B that
serialized it on the main stream (greedy, identical tokens) lengthened rounds by only 0.11 / 0.25 /
0.38 ms at C4 / C8 / C12 against fold times of 0.62 / 1.27 / 1.92 ms, so about 80% of the fold is
already paid as DRAM contention with the drafter. Rescheduling cannot recover it; removing the
extra state pass can. A positive commit read and wrote each lane's 113,246,208-byte FP32 state
image once more after the round's record Op had already read it.

- A commit of at least `kDeferredGdnFoldMinRows` rows (`gdn_fold_route.h`) publishes only the
  BF16 convolution history (`gdn_replay_fold` Convolution part; the next projection reads it) and
  copies the round's accepted key/value/{g,beta} records into a second, Forward-owned record bank
  on the fold stream. `State` then holds each lane as its slot plus one deferred prefix (bank row,
  count, round width); every pending lane refers to the latest deferring round.
- The next verification's `gated_delta_net_replay_record_pending` folds each row's prefix in
  registers after loading the state, stores the folded FP32 state once, and records the current
  chain from the same registers. Descriptors are device data in the verify ingress, so the
  captured graphs serve every old/new width pair. `prepare_verify` settles the prefixes of lanes
  outside the batch (`gdn_replay_fold` Recurrence part), so at most one pending generation exists
  and a deferring commit always finds the bank free.
- `State` is the one materialization point for everything else: `pack_continuation` (RAM/SSD
  capture, suspension, direct-to-SSD staging, idle eviction) and `copy_prefix` settle their source;
  `close`, `unpack_continuation` and the fork destination discard the replaced prefix; prefill,
  score and ordinary decode settle their lanes before the GDN mixer reads the slot. Images, tier
  payloads and their format are unchanged. A failure after a round's layers were submitted marks
  its pending lanes ambiguous: they refuse export and verification until closed or overwritten.
- One- and two-row batches keep the forked Complete fold, whose overlap with the drafter costs
  less there than the deferred route's fixed work (the bank copy, the convolution publication and
  a fold that no longer overlaps the drafter). The deferred route covers every width including
  K0.
- Memory: one extra key/value/gate bank, 16,768 bytes per column × 36 layers × lanes × chain
  width (41.45 MiB at 12 lanes and K5), planned with the verify storage.

RTX 5090 + R9700 helper, Release `sm_120a`, CUDA 13.1, lanes-bench greedy fixed K, 4096-token
`long_tokens.i32` prompts, 256 outputs, 1M NVFP4 KV, context 125000. Builds of this change with
deferral at every batch size and at none share one VRAM layout, so expert placement and tokens
are identical; batch-round time is decode seconds / (rounds / C), mean of two alternating pairs
(one pair at C1–C3):

| C, K | Fold at commit ms | Deferred ms | Change |
|---|---:|---:|---:|
| 1, K5 | 11.27 | 11.38 | +0.11 |
| 2, K5 | 15.23 | 15.17 | −0.06 |
| 3, K5 | 18.62 | 18.45 | −0.17 |
| 4, K5 | 23.88 | 23.67 | −0.21 (−0.9%) |
| 5, K3 | 22.71 | 22.34 | −0.37 (−1.6%) |
| 6, K3 | 25.77 | 25.34 | −0.43 (−1.7%) |
| 7, K3 | 25.36 | 24.92 | −0.44 (−1.8%) |
| 8, K3 | 25.57 | 24.89 | −0.68 (−2.6%) |
| 12, K2 | 30.36 | 29.12 | −1.23 (−4.1%) |

So `kDeferredGdnFoldMinRows` is 3. Against the unchanged base (`cad54ce8`), helper-on tokens
differ: the bank's 20–40 MiB shrink the expert cache by a few records, and helper greedy output
depends on placement, so that comparison mixes trajectories. Primary-only, where placement does
not change arithmetic, the deferred build matches the base token for token at C8 K3 (103.93 →
101.08 ms per round) and C12 K2 (141.61 → 139.87 ms), one pair each.

Qualification: `ninfer_gdn_replay_record_pending_test` (36-layer bank, C1 W1, C4 split old W6 /
current W3 with a zero prefix, C6 dense W5 over old W2, split C8 W4 and C12 W3) compares every
folded FP32 bit, record and output bit with fold-then-record, checks Convolution-then-Recurrence
against Complete byte for byte, and checks the folded state and every readout against an
independent sequential FP64 recurrence. `--gdn-deferral` (real artifact, primary only) runs one
scripted six-request Program with every commit deferred and one with none, and requires identical
greedy tokens and byte-identical continuation images across K changes including K0, zero commits,
an absent lane, ordinary decode, a fork, prompt continuation and a pack/restore round trip.

### Rejected confidence gate and cost refit (2026-11-17)

At `75d0405e`, after predictive expert staging and padding-free routing, 36 fresh-process
fixed-K arms refit `round_ms = a + c_d × drafted_columns`. Hardware and toolchain: RTX 5090,
PCIe Gen5 x16, CUDA 13.1, Release `sm_120a`, `-Werror`; private build
`/build/sol-confidence-gate` in `ninfer-builder-flashnext`. Workload: DFlash companion,
`out/flashnext/long_tokens.i32`, 4096-token prompts, 512 outputs, offsets 0 and 5, context 8192,
chunk 4096, NVFP4 KV. Sampled arms use T=1, top-p .95, top-k 20, p-less disabled,
seed `73 + row`; greedy arms use temperature zero. K0 and table K anchor each fit; C5 also
includes K3. Only full-membership, full-extent rounds after the first replay enter the fit.

| C | Sampler | Root round a, ms | c_d, ms/draft column | c_d/a | RMSE, ms | R² |
|---:|---|---:|---:|---:|---:|---:|
| 1 | greedy | 7.4993 | 1.7605 | .23475 | 2.794 | .403 |
| 1 | sampled | 7.3838 | 1.5579 | .21099 | 2.700 | .382 |
| 3 | greedy | 11.5281 | 1.7079 | .14815 | 4.296 | .533 |
| 3 | sampled | 11.7825 | 1.3412 | .11383 | 4.373 | .414 |
| 5 | greedy | 19.5559 | 2.1425 | .10956 | 5.990 | .827 |
| 5 | sampled | 19.6939 | 1.9141 | .09719 | 8.372 | .665 |
| 6 | greedy | 23.6255 | 2.8431 | .12034 | 5.684 | .668 |
| 6 | sampled | 23.7744 | 2.9047 | .12218 | 5.948 | .660 |

Confidence is an FP64 temperature-one softmax top-1 over the 16 represented raw Markov scores,
not `selector_q[0]` or the actual proposal law (one-hot for greedy). Per-C, per-width,
per-sampler conditional maps pool both offsets, use eight equal-population bins with Jeffreys
smoothing and isotonic regression, and interpolate linearly. Their product predicts prefix
survival. The marginal threshold solves the training trace's expected reward/cost fixed point;
this is a fitted policy, not measured ragged-width savings. C5 K2 thresholds are .71883 greedy
and .60500 sampled; K3 thresholds are .73213 and .62289. The stateless candidate used no
request-local correction bytes and changed no continuation or transport size.

**Not adopted.** Two alternating fresh-process pairs per C5 sampler/offset compare the gated K2
default with the ungated table policy. Rates below pool each arm's two decode intervals; prefill
and GPU-lock waiting are excluded.

| Sampler | Offset | Ungated tok/s | Gated K2 tok/s | Gain |
|---|---:|---:|---:|---:|
| greedy | 0 | 279.65 | 286.33 | +2.39% |
| greedy | 5 | 285.33 | 294.16 | +3.09% |
| sampled | 0 | 249.46 | 261.63 | +4.88% |
| sampled | 5 | 286.77 | 274.19 | -4.39% |

The candidate does not achieve the required +3% on all four C5 sets. A separate gated-K3/gated-K2
pair per set measures -6.78%/-3.47% at offset 0 (greedy/sampled), and +2.59%/+12.11% at offset 5; K3 therefore
also fails the both-set adoption condition. Qualification stopped at this priority failure:
C1/C3/C6 A/Bs, the controlled HTTP panel and extended Engine/tier qualification were not run.
All candidate runtime, Op, test and CLI changes were removed; the ungated table policy remains.
These observations do not establish an irreducible limit or a specific cause for the losses.

Data and full map knots: `out/sol/confidence-gate-data/analysis.json`; reproduction:
`out/sol/confidence-gate-refit.sh` and `out/sol/confidence-gate-analyze.py`. The acceptance
decision and direct, fresh-process A/B measurements are in `out/sol/confidence-gate-report.md`.

### K0 width-one record (2026-11-16)

A K0 root used to emulate a read-only width-one record: per GDN layer it copied the whole
convolution and recurrent pools of every configured lane into private scratch, ran the in-place
snapshot Ops there and copied the projection, key, value and gates into width-two records. That
moved about 113 MB of recurrent state per configured lane per round, read and written, and the
snapshot wrote it once more (about 340 MB of traffic per lane).

The record Ops already share the snapshot's arithmetic: at the [16384,2560] parents the record and
snapshot run the same A16 projection over the W*B packed columns and the same convolution kernel,
and `gated_delta_net_replay_record` runs the snapshot's recurrent body without its state store.
The Op domains therefore admit width-one chains (no kernel changed): `gdn_input_proj_conv_record`
[16384,2560] T=1..16 for chains (trees T>=2), `gated_delta_net_replay_record` T=1..16 for chains
(trees and the 27B accepted-history profile keep T>=2), and `gdn_replay_fold` record width 1..16.
The target sends every verify width, including K0, through the Record branch; records have the
live width, the fold reads `verify_records(width)`, and the `root_*` scratch (3,268,608 bytes per
configured lane), its strided gate copy and the gate-record initialization that only served that
copy are removed. The canonical GDN pools are read-only until the authoritative fold, so
rejection and zero publication keep every canonical byte. The PLE history copy (184,320 bytes per
lane) remains: it needs a read-only source seam in `ple_inject_snapshot`. The sampling-count
snapshot (993,280 bytes per lane) that once restored truncated publication is gone: a truncated
row's commit undoes the counts of its unpublished produced tokens from graph B's device egress
(`speculative_rollback_token_counts`, exact integer decrements that trap on underflow), with no
host round trip.

Verification (RTX 5090 Gen5, CUDA 13.1, Release `sm_120a`, build `out/opus-k0`, matched base
`out/opus-k0-base` = the same tree with the copy route restored; logs `out/opus-k0-logs`):
- Op tests: replay record now checks every case against the FP64 recurrence (W=1 dense B=1/12,
  masked B=5) and bit for bit against the same-shape snapshot; conv record W=1 B=1/5/12 against
  the FP64 oracle and bit for bit against the same-shape snapshot outputs and newest history tap,
  FP8 and NVFP4; fold W=1 B=1/5/12 with accepted and rejected roots. The fold test's FP64 oracle
  condition had never matched a registered geometry; it now runs whenever row 0 commits.
  memcheck (all three) and racecheck (record, fold) report zero errors.
- Real artifact: DFlash Program (including the two-row K0 root byte-identity against ordinary
  decode and rejection preserving the complete continuation), DFlash Engine, retained, RAM and
  SSD tiers pass; verify floor W=2/3/4 passes; lanes-check graph/eager B2 4096/4096 and B5
  10240/10240 bit-identical; BF16 parity log-probabilities and split results (32/32, max KL
  0.0091751) byte-identical to the base. `--dflash-live-tiers`, the default C=4 suite and
  `--program-parity` fail with the same first difference as before the change.
- Fixed K0 and fixed K3 lanes-bench tokens are identical to the base at C=1/4/5/6.

Public Engine lanes-bench, DFlash companion, 4096-token prompts, 512 greedy outputs per request,
`--context 8192`, NVFP4 KV, C=1,4,5,6 in one process; two repetitions in opposite build order.
ms/round is the decode interval over lane rounds / C.

| Arm | C | Base tok/s (rep 1 / 2) | After tok/s (rep 1 / 2) | ms/round (mean) | Mean change |
|---|---:|---|---|---|---:|
| K0 | 1 | 117.3 / 117.1 | 124.3 / 118.3 | 8.53 -> 8.25 | +3.5% |
| K0 | 4 | 241.2 / 228.2 | 244.0 / 240.1 | 17.06 -> 16.53 | +3.1% |
| **K0** | **5** | **217.9 / 203.7** | **225.7 / 211.4** | **23.75 -> 22.91** | **+3.7%** |
| K0 | 6 | 224.6 / 219.6 | 219.6 / 220.7 | 27.02 -> 27.26 | -0.9% |
| Adaptive | 1 | 165.3 / 158.8 | 170.4 / 160.9 | 11.60 -> 12.18 | +2.2% |
| Adaptive | 4 | 309.1 / 262.8 | 292.3 / 271.3 | 33.95 -> 36.94 | -1.5% |
| Adaptive | 5 | 253.9 / 235.4 | 254.2 / 224.9 | 48.57 -> 50.30 | -2.1% |
| Adaptive | 6 | 269.2 / 179.6 | 236.4 / 247.7 | 63.70 -> 56.86 | +7.9% |
| K3 | 1 | 182.0 / 179.9 | 172.2 / 179.8 | 14.19 -> 14.60 | -2.7% |
| K3 | 4 | 275.0 / 206.3 | 289.9 / 278.9 | 50.11 -> 41.55 | +18.2% |
| K3 | 5 | 223.4 / 198.1 | 238.3 / 223.1 | 68.98 -> 62.85 | +9.5% |
| K3 | 6 | 226.2 / 192.1 | 239.4 / 228.5 | 87.93 -> 78.14 | +11.8% |

Fixed K3 executes no changed code (identical tokens); its spread, including the disturbed second
base repetition, is the host's run-to-run noise, so no K3 regression or gain is claimed. K0 moved
in the same direction in both repetitions at C=1/4/5, in line with the removed traffic (about
0.95 ms of a 23 ms C=5 round); the C=6 difference is within the noise. Adaptive arm sequences
follow wall-clock picker timing, so their outputs and arm mixes differ and the adaptive rows are
not a controlled comparison.

Fully captured commit: rejected. nsys of forced-K0 rounds (128 per run) puts the eager commit
window (commit-ingress upload, fold, selects, scatters) at C=1 / C=5 at 155 / 788 us median span
with 134 / 765 us GPU busy (fold 108 / 733 us, about 2.1 TB/s of state traffic); the 21 / 23 us
idle is the most a single captured commit graph could remove, about 0.2% / 0.1% of a round, below
run-to-run spread. A device-metadata `gdn_replay_fold` form would have no measurable benefit and
was not added. The fold itself is now the K0 root's main remaining cost over in-place decode.
Since `round-gaps` (17bf0631b) removed the commit's stream synchronization, its 9-13 enqueue calls
are serial host time between graph B and graph A rather than overlapped GPU idle. Graph-mode nsys
at d18b34e36 measured that enqueue at 72-90 us per round, so the commit and fold were captured as
width-keyed graphs with rows padded to 12 (branch `flash-next-commit-graph-s1`, d1cd68ba4). The
result was exact (licensed tokens, counts, calibration and continuations bit-identical to the
eager path at C1/4/8/12, greedy and p-less), but its paired median round-time change was +0.22% at
C4, +0.08% at C8 and -0.29% at C12, all within repeat spread, while it added 200 graphs and about
21-25 MB of primary VRAM. It is not merged; the eager commit stays.

### Drafter column top-16 (2026-11-16)

`dflash2_path_select` / `dflash2_tree_select` take an exact top-16 of every drafter logit column
before the Markov walk. Flash-Next has no shortlist head, so each column is the full V=248320;
the previous fixed 32-split route gave 7760 rows per CTA, kept a sorted private top-16 per thread
in local memory and merged serially, and cost ~213 us per C=1 K3 round (latency bound; the
byte floor of 3 columns is under 1 us). The 64/128-split variants of that route were measured
first: 64 splits cut the Flash-Next Op 3.6-4.4x but slowed the 27B shortlist Op 24-46%; 128
splits were slower than 64 everywhere. Neither was kept.

Current design (Op header and `src/ops/kernel/dflash2_path_select.cuh`): every BF16 logit maps
to a unique 64-bit key, the value's 16-bit order key (with -0 folded onto +0) above the
complemented row, plus a sign-of-zero bit; NaN/+-inf map to 0. Unsigned key order is the Op's
rank order, so lower-row tie-breaking and finite-value exclusion are properties of the key. A
split CTA (256 threads, 16 keys per thread from two coalesced 16-byte loads, 4096 rows, 61
splits at V=248320) takes the 16th-greatest per-thread maximum as a threshold (warp bitonic sort,
then a three-level bitonic merge of the eight warp lists that every warp computes), compacts the
at most 256 keys at or above it, and ranks them by counting. A one-CTA-per-column merge repeats
this over the split keys and decodes values bit-exactly (including -0) and rows (through
`logit_token_ids`), filling ranks without a finite logit with -inf and row = rank as before.
Two barriers per CTA; no sort network over the vocabulary. V is now bounded to 262144 rows.
Eight keys per thread (twice the split CTAs) measured equal or slower and was not kept.

Qualification: the column top-16 is checked bit for bit (values and ids) against an independent
host sort at V=248320 for C*K columns 1, 3, 8 and 36, the 27B shortlist V=131072 with its row map,
V=262144, odd V and a misaligned base (row-by-row loads), V=16/100, and adversarial columns
(cross-split ties, constant, NaN payloads and +-inf with +-max finite at split/column edges,
interleaved -0/+0 leaders, subnormals, fewer than 16 finite rows with and without the row map,
all non-finite, and per-thread plateaus that reach the 256-candidate bound). A public-Op case at
V=248320, T=3, B=5 checks the selector ids exactly and q against the FP64 softmax of the oracle
top-16. A sign-of-zero mutation fails the test. compute-sanitizer memcheck and racecheck: 0
errors/hazards. clang-tidy: 0 findings.

Public Op (`ninfer_dflash2_path_select_bench`, one captured Op call with hot logits, BF16 W_h;
includes the unchanged projection and walk), median us before -> after:

| Head | Shape | Before | After |
|---|---|---:|---:|
| Flash-Next V=248320 D=2560 | T=1 B=1 | 230.7 | 15.8 |
| | T=3 B=1 (C=1 K3) | 242.0 | 26.5 |
| | T=2 B=4 | 306.0 | 25.6 |
| | T=3 B=5 (C=5 K3) | 554.9 | 35.9 |
| | T=3 B=12 | 1090.0 | 51.7 |
| 27B shortlist V=131072 D=5120 | T=7 B=1 | 87.9 | 45.2 |
| | T=3 B=12 | 176.2 | 53.6 |
| 27B full head V=248320 D=5120 | T=7 B=1 | 317.5 | 49.5 |

nsys of the after bench: split + merge are 3.6 + 2.0 us at T=3 B=1 and 7.2 + 2.0 us at T=3 B=5.
The walk kernel (`dflash2_path_select_kernel`, ~16 us) is now the largest part of the Op.

Round level: fixed-K3 lanes-bench (DFlash companion, 4096-token prompts, 512 greedy outputs per
request, context 8192, NVFP4 KV, C=1 and C=5 in one process), matched builds `out/opus-topk-base`
/ `out/opus-topk-after` (same snapshot, only the Op files differ), four repetitions in alternating
order (logs `out/opus-topk-logs`). Generated tokens are identical in every pair. C=1: base
178.3/167.9/177.7/168.8, after 169.2/179.4/182.0/181.6 tok/s (mean +2.8%); C=5: base
218.5/181.7/220.8/175.1, after 223.9/224.5/225.3/227.5 tok/s (+2.6% against the mean of the two
undisturbed base runs). The expected saving is the Op delta, about 0.22 ms of a ~14.4 ms C=1 round
(1.5%) and 0.52 ms of a ~65 ms C=5 batch round (0.8%); both measured differences are within this
host's run-to-run spread, so only the direction is claimed at the round level.

### Narrow drafter NVFP4 A16 K-warp split (2026-11-16)

The five narrow Flash-Next drafter Linear geometries use sixteen-output-row CTAs with eight
K64 warps through T=16. Two shared staging buffers overlap the next K512 group with BF16 MMA;
E2M1 codes times stored E4M3 scales widen exactly to BF16, with FP32 partials and reduction.
Packed sequences use passes of at most sixteen same-reduction columns to preserve independent
C=1 outputs. T=1, wider T, gate/up and all 27B geometries retain their existing routes.
`tools.kdev recipe --idea profiled_new_family --candidate-atom bf16 --operand-terms 1`
admitted the measured narrow points. A single-buffer candidate did not improve and was discarded.

Public Linear cold-weight medians, microseconds (RTX 5090, PCIe Gen5, CUDA 13.1, sm_120a;
150 calls per point, baseline/after/after/baseline, mean of the two medians):

| N,K | T=4 before → after | T=15 before → after |
|---|---:|---:|
| 2560,12800 feature | 32.768 → 22.528 | 34.816 → 29.488 |
| 6144,2560 QKV | 12.288 → 11.264 | 16.384 → 16.384 |
| 2560,4096 attention output | 14.336 → 10.240 | 14.336 → 12.288 |
| 2560,7680 down | 21.504 → 15.968 | 22.528 → 18.432 |
| 640,2560 conv projection | 8.192 → 6.144 | 8.192 → 8.192 |

A T=2..16 cutoff sweep found no slower median in the selected domain. The complete NVFP4 A16
Linear suite passes against the independent naive FP64 dot-product oracle, including the 27B
geometries, masked tile boundaries, graph replay and exact packed-versus-panel checks. Focused
memcheck: 0 errors; racecheck: 0 hazards; clang-tidy: 0 findings; build uses `-Werror`.
Evidence: `out/sol/small-item2-buffered-ab.log`, `small-item2-cutoff.log` and
`small-item2-buffered-oracle.log`. These are Op-level gains; no round-throughput gain is claimed
or measured because the expected round saving is below the established lanes-bench spread.

### FP8 mixer-output double buffering (2026-11-16)

The FP8 A16 mixer-output Linear `[2560,6144]` uses two K512 code/activation staging buffers
at T=9..16. Its eight K64 warp partitions, FP32 accumulation/reduction and row-scale epilogue
are unchanged. Static shared memory is 48 KiB. In this experiment the wider small-T tiles and
the vocabulary profiles were still single-buffered. `tools.kdev recipe --idea profiled_overhead`
admitted this same-family experiment against the single-buffer staging/wait attribution.

Cold public-Op medians on the RTX 5090, CUDA 13.1, sm_120a (150 repetitions, alternating
baseline/after/after/baseline, mean of two medians): T=9, 22.528 → 16.384 us (-27.3%);
T=15, 24.416 → 18.432 us (-24.5%); T=16, 23.552 → 18.432 us (-21.7%). Every width in
T=9..16 improves. The T=8 control is identical; the T=17 control differs by 0.6%.
NCU T=15 duration falls from 21.696 to 18.144 us; barrier stall share rises from 11.5% to
18.9%, so stall shares are not interpreted as recoverable latency or a measured stall-share
reduction. The kept schedule explicitly overlaps next-group copies with the current MMA.

The complete FP8 Linear FP64-oracle suite passes, including full-output mixer checks, graph
replay and both vocabulary geometries. Focused memcheck: 0 errors; racecheck: 0 hazards;
clang-tidy: 0 findings; `-Werror` build passes. Evidence: `out/sol/small-item4-ab.log`,
`small-item4-oracle.log` and `profiles/ncu/fn_small_item4_{baseline,after}.ncu-rep`.
This is an Op-only improvement; round-level measurements are omitted because the expected
round delta is below the established host spread.

### Narrow NVFP4 M32 row partition (2026-11-16, rejected)

BN16 instead of BN32 at A16 M32 was admitted by `tools.kdev --idea grid_underfill`: NCU
showed 80 CTAs and 304–337 GB/s at the four N=2560 geometries, and 20 CTAs / 81 GB/s at
N=640, K=2560. It passed the complete NVFP4 A16 FP64-oracle suite, but did not improve
cold public Linear latency (150 repetitions, baseline/after/after/baseline). At T=20,
feature `[2560,12800]` stays 38.912 us, attention output `[2560,4096]` stays 16.384 us,
mixer output `[2560,6144]` rises 20.480 → 21.504 us, down `[2560,7680]` rises
24.576 → 26.320 us, and conv `[640,2560]` stays 10.240 us. Down at T=32 regresses 16.7%.
The candidate and candidate-only tests were removed; BN32 remains selected. Evidence:
`out/sol/small-item7-{gates,ab,oracle}.log`. No round benchmark or sanitizer campaign was
run for the discarded implementation.

### FP8 GDN projection/convolution epilogue (2026-11-16)

The `[16384,2560]` FP8 GDN parent fuses convolution into its existing GEMV at W=B=1 for
both snapshot and read-only record calls. The epilogue rounds the FP32 projection to BF16
before convolution and uses the shared snapshot/record publishers, preserving the represented
record, BF16 history transition and exact snapshot-versus-record outputs. The snapshot needs
zero transient bytes instead of the 20,480-byte projection plane. Other shapes and qtypes,
including the C=5 K3 verify path and all 27B profiles, retain their existing implementations.

Cold complete-public-Op CUDA Graph medians on RTX 5090 / CUDA 13.1 / sm_120a, 150 samples per
point in baseline/final/final/baseline order: snapshot and record both improve
34.816 → 32.768 us (-5.9%, each final repetition 32.768 us). C=5 W=4 remains 38.912 us.
The 27B NVFP4/A8 W=4 control remains 36.864 us; its FP8/A16 control spans 63.488–65.280 us
with no implementation change. The public benchmark supports both parent formats and hidden
sizes via `--qtype nvfp4|fp8 --hidden 5120|2560 --policy a16|a4|a8`.

Broader fusion was rejected after the same public-Op-first qualification. Packed SIMT at
C=5 W=1 regresses snapshot 36.864 → 40.960 us and record 36.864 → 38.912 us. Gathering
complete rows from the existing K-warp MMA for a convolution epilogue regresses C=5 W=4
38.912 → 51.200 us and other measured MMA points by 10.5–56.1%. Those candidates, their
row-gather machinery and candidate-only tests were removed. `tools.kdev profiled_overhead`
admitted the bounded experiments from the same-kernel node trace / NCU attribution.

Final qualification: both complete snapshot/record FP64-oracle suites pass, including the
27B geometries, graph execution of the fused decode, exact record/snapshot equality,
source-state preservation and own-initial-slot overlap. Focused memcheck: 0 errors for each
form; racecheck: 0 hazards/errors/warnings. `-Werror` build and clang-tidy (five affected TUs,
0 diagnostics) pass; fresh read-only Sol review passes. Evidence:
`out/sol/small-item5-final-{ab,snapshot-oracle,record-oracle}.log` and the corresponding
`final-{snapshot,record}-{memcheck,racecheck}.log` files. No round-throughput gain is claimed:
C=5 K3 is unchanged, and the approximately 0.07 ms C=1 width-one round saving implied by
36 GDN layers is below the established host lanes-bench spread.

### Dense verify projections: A8 at K=2560 (2026-11-19, rejected)

The question was whether the K=2560 dense verify projections should admit `AllowA8` as the 27B
parents do, or whether their A16 small-T tiling should be fixed for T=17..48. **Neither is
taken in this experiment.** The [primary-only per-batch table](#per-batch-speculation-table-2026-11-16)
selects K1 at C=6..12, so a full-width C=8 round verifies T=16 columns. The later
[helper table](#helper-placement-table-2026-11-20) selects K3 at C=5..10, which motivates the
[Wide A16 verify schedule](#wide-a16-verify-schedule). Both historical C=8 1M lanes-bench runs
(`out/sol/gpu-train/c8/{off,on}/lanes_bench.json`, 8 lanes, 4096-token prompts, context 125000,
KV capacity 1,000,000, adaptive DFlash) record `rounds_per_draft = [0, 1118, 0, 0]` and
`[0, 1144, 0, 0]`. At T=16, A8 is no faster.

Op medians in microseconds, RTX 5090, cold L2 (256 MiB memset), 30 repetitions
(`ninfer_dense_a8_bench`, branch `flash-next-dense-a8-bench` at `4d146ded`;
`out/sol/gpu-train/night-dense-a8-four.md`). A16 is the public production route. Best A8 is
the fastest row-scaled E4M3 schedule, and its time includes the separate 4.1 us activation
quantize launch.

| Shape (read floor) | T=16 A16 / A8 | T=24 A16 / A8 | T=48 A16 / A8 |
|---|---:|---:|---:|
| FP8 GDN input [16384,2560] (25.1) | 36.4 / 34.8 | 36.9 / 34.8 | 63.5 / 35.5 |
| FP8 mixer output [2560,6144] (9.4) | 20.1 / 20.5 | 26.3 / 20.5 | 36.8 / 20.5 |
| FP8 head [248320,2560] (379.9) | 411.6 / 421.6 | 421.9 / 419.8 | 632.8 / 432.1 |
| NVFP4 attention input [13312,2560] (11.4) | 20.5 / 20.5 | 26.6 / 22.5 | 32.8 / 32.8 |

The mixer-output A8 time uses the 16-token, 64-row, K256 schedule. The 27B production 64x128
tile measures 53.2 us at every width shown. Event timing resolves about 2 us here, so differences
below that are not meaningful.

The measured crossovers are:

- **Mixer output:** A8 from about T=24. This matches the 27B FP8 post-mixer, which takes A8
  from T=22.
- **Attention input:** A8 wins only at T=24 and ties at T=16 and T=48.
- **GDN input:** A8 is at most 4% faster through T=24, and much faster only at T=33..48.
- **Head:** A16 through T=41.

The A16 fall-offs in this baseline did not come from weight re-reads; every route reads each
weight byte once:

- The small-T MMA covers all columns of its 16 output rows in one tile.
- The NVFP4 BF16-activation W4A8 path uses one M tile through T=64.
- The A16 GEMM uses a single token tile below 64 columns.

The fall-offs have three other causes:

- The GDN input at T=33..48 left the small-T MMA for the 64x64 A16 GEMM.
- The head at T=42..48 took the A16 GEMM. Its crossover `kFp8VocabularyFirstA16GemmT=42`
  was measured at K=5120.
- The mixer output's 2560 rows give a 160-CTA grid, and above T=16 each CTA staged
  `T*6144*2` activation bytes per 98 KB of weights through single-buffered K groups.

A8 at T=16 wins only if producers emit the A8 activation themselves (the GDN gated RMSNorm,
the QSA sigmoid gate, and the hyper-connection block input), removing the 4.1 us quantize.
Subtracting it gives the following saving per round:

- mixer output: about 3.7 us x 48 layers;
- GDN input: about 5.7 us x 36 layers;
- attention input: about 4.1 us x 12 layers.

The total is about **0.4 ms per round**. In-graph medians are lower than these cold-memset
medians, so the real saving is likely smaller. In the C=8 nsys trace below, the T=16 GDN input
takes 29.4 us, the mixer output 12.0 us and the attention input 15.3 us. A8 by itself, with a
separate quantize launch, saves about 0.06 ms per round (GDN input only).

C=8 round time, measured from the same lanes-bench runs. The helper-on breakdown comes from an
nsys CUDA-graph node trace of 17 full-width K1 rounds
(`out/sol/gpu-train/c8/on-c8-node.nsys-rep`, helper on, 34.6 ms wall per round):

| Per round | Helper on | 5090 only |
|---|---:|---:|
| Round (lanes-bench decode) | 34.8 ms (412.6 tok/s) | 69.1 ms (212.4 tok/s) |
| Routed experts, shared expert, MoE glue (5090 kernels) | 24.8 ms | about 59 ms (derived) |
| Head: drafter T=8, 7.4 launches | 2.77 ms | same |
| Head: verify T=16 | 0.36 ms | same |
| Dense verify projections (GDN in 1.06, mixer out 0.57, attention in 0.18 ms) | 1.81 ms | same |
| GDN core, convolution and replay fold (fold 1.13 ms) | 1.91 ms | same |
| BF16 controls/indexer projections | 0.63 ms | same |
| QSA select and attention | 0.58 ms | same |
| Other | 0.78 ms | same |

The 5090-only expert time is the round time minus the non-expert work, which does not depend on
the helper. On a 69 ms 5090-only round, the A8 and fusion saving is below 0.6%, under the
lanes-bench spread. It does not justify a numerics change. The separate drafter heads are a
larger item (about 2.4 ms per round to recover), and branch `flash-next-batched-draft-head`
aggregates them.

**Reopening conditions:**

- The per-batch table moves C=8 (or C=6..8) to K>=2, so verify widths reach T>=24.
- C=9..12 serving matters (K1, T=18..24).

At those widths, A8 with a separate quantize is worth 20-30% on the mixer output and the
attention input. The A16 head needs a K=2560 GEMM crossover at 48 or above. The GDN input needs
the small-T MMA through T=48 instead of the GEMM. Any A8 route then needs the accuracy panel
against the route floor.

### Wide A16 verify schedule

The FP8 `[16384,2560]` GDN parent uses one small-T MMA tile through T=40: T=33..40 uses
40-column capacity with four K64 warp partitions. The 64x64 GEMM serves T=41..64. In a
helper-on C8 K5 CUDA Graph node trace at T=48, the GEMM took 45.6 us per layer versus 60.6 us
for the tested 48-column small-T tile, despite the tile's cold Op bench win. The FP8
`[2560,6144]` mixer output uses two staging slots at every small-T MMA width (T=9..48). Its 16/24/32/48-column tiles use 48/64/40/56 KiB per CTA;
the 24- and 48-column tiles opt into dynamic shared memory. It keeps the same K partitions,
reduction and GEMM crossover. Both still apply the represented BF16 row scale once after
FP32 reduction, with no activation quantization. The head and attention-input routes are
unchanged and are controls in the width sweep, including T=56 and T=64.

## N-gram read budget

Random 4 KiB O_DIRECT reads of the 52 GB table on the boot SSD (SN850X, ext4) measured about
101K pages/s at 8 threads and 193K at 16 (178K at 32), 2026-11-14. A prompt needs at most 16
rows per token (fewer after the row cache), so a 4K-token prompt costs about 0.3 s of reads.
Rows depend only on token ids, so the reader fetches chunk k+1's rows while chunk k computes;
only the first chunk's reads (about 40 ms for 512 tokens) are exposed. Decode reads 16 rows per
token (well under 1 ms at queue depth 16) before layer 1 of the step.

The reader uses 48 I/O threads (2026-11-17, PCIe Gen5 host, same table). Random reads scale
256K / 466K / 794K pages/s at 16 / 32 / 64 threads. Paired fresh-process cold 64K prefills
measured 6,308 / 6,592 / 6,724 / 6,780 tok/s at 16 / 32 / 48 / 64 threads; lanes-bench C1
fixed K3 and C5 adaptive decode at offsets 0 and 5 stayed within spread (48 against 32:
within ±0.1%, identical tokens), because decode gathers overlap the previous round. 64 was
not taken: one of its C5 repetitions dropped 5%.

The speculative draft-column gather sits between graph A's drafts and graph B's layer 1, with
only layer 0 to hide it (`plans/flash-next-ngram-gather.md`, 2026-11-24). The SSD's burst floor
(87 / 242 / 605 / 863 µs for 1 / 32 / 200 / 375 random pages, die collisions) bounds any reader,
so the gather does as little as possible around the reads:

- **Lookups.** They are prefetched.
- **Recency replay.** For decode gathers it is deferred from table-owned copies until the
  consuming graph is launched (`PleRowFeeder::settle`).
- **The pool.** The calling thread reads alongside it, and the pool hands over each batch through
  an atomic claim word.

The opt-in `--ngram-ram-capacity` tier removes reads instead. It holds the rows with the largest
FP16 scales per class, 30% of the slots bigram, which leaves 2.74 device row reads per token at
24 GiB against 8.22 without a tier (and 3.52 for a trigram-only suffix).

## Expert residency design (step 9)

- **Always resident.** Everything every token uses stays in VRAM for the life of the model and
  never enters the expert cache: head, attention/GDN/QSA projections and controls,
  hyper-connections, PLE projections, the router and shared-expert gate, and all 48 shared
  experts (the token embedding is a per-token row gather and lives in mapped host memory).
  Shared experts are NVFP4 with GPTQ and MSE scales in the chosen recipe (133 MB, about
  0.08 ms of reads per decode token; round-to-nearest NVFP4 alone cost KL 0.050, GPTQ+MSE
  0.039 as a family). The routed kernel takes the shared expert as one NVFP4 record in the routed record layout
  (`shared_record` + `shared_matrix_scales`), not through the table.
- **Host store.** All 24,576 routed experts live in pinned host memory (at most 50 GB), one
  record per (layer, expert) holding gate/up and down codes and scales (NVFP4 2,764,800 bytes,
  F3 1,996,800 bytes), loaded once from the artifact into `HostPinnedArena` chunks and
  device-mapped (UVA); the FP32 matrix scales live in a resident table.
- **Device cache.** One VRAM pool of two record size classes, sized at startup from free memory
  after weights, KV and workspaces, plus a device table `expert_ptr[48][512]` (U64: the record's
  VRAM slot or mapped host address, codec tag in bit 0). The
  routed kernel reads each selected expert through its pointer without branching: a resident
  expert from its slot, a non-resident one **directly from mapped host memory over PCIe**. A decode or
  verify step therefore never waits for a host round trip on a miss; a miss costs its bytes at
  PCIe rate inside the kernel. Measured 2026-11-14 (pinned `cudaHostAllocMapped` buffer, random
  256-byte-aligned records of 3.3 KB, 8.3 KB and 2 MB, 85 to 1360 CTAs, 1 to 8 loads in flight
  per thread): every configuration reads at 26.8 GB/s, 93% of `cudaMemcpyAsync` (28.9 GB/s), so an
  F3 expert miss (2.0 MB) costs about 75 us and needs no special load scheduling.
- **Replacement: device-side CLOCK in two pools, filled on miss.** Simulated on recorded decode
  routing (`/home/battlefront/ai/study/scripts/simulate_expert_cache.py`, EVAL + HOLDOUT traces,
  43 x 2048 tokens, all 48 layers, 26.8 GB/s): recency beats frequency by far (one request, about
  20 GB: static CALIB top-K 66% hits, decayed frequency 87%, LRU 92-94%). An admitted miss crosses
  PCIe once, copied into its victim slot by `moe_expert_cache_fill`, which `moe_experts` then reads.
  The pools are one per record size (NVFP4, F3); giving NVFP4
  about 11% of the cache bytes (600-1,200 slots is flat-optimal at both sizes) beats both pinning
  every NVFP4 expert and one byte-sized LRU pool:

  | Expert cache | NVFP4 / F3 slots | C=1 hits, PCIe ms per token | C=4 hits, PCIe ms per step (4 tokens) |
  |---|---|---|---|
  | 19.95 GB | 900 / 8,744 | 93.9%, 2.20 | 90.4%, 12.6 |
  | 19.95 GB, every NVFP4 expert (pinning) | 1,583 / 7,799 | 92.8%, 2.57 | 88.4%, 15.0 |
  | 19.95 GB, one byte-sized LRU pool | - | 93.6%, 2.34 | 87.0%, 17.1 |
  | 23.4 GB | 900 / 10,472 | 95.8%, 1.54 | 93.5%, 8.55 |

  Shared KV capacity trades directly against the cache (NVFP4 QSA state about 10.1 KB per token).
  Same simulation, 11% rule, decode without speculation; aggregate assumes about 2.5-3.3 ms of
  per-step dense/attention/launch time on top of PCIe (an estimate until measured):

  | KV / agents | Expert cache | Hits | PCIe ms per step | Aggregate Gen4 / Gen5 (est.) |
  |---|---|---|---|---|
  | 500K / 1 | 21.8 GB | 95.0% | 1.8 | ~230 / ~290 tok/s |
  | 500K / 2 | 21.8 GB | 93.7% | 4.4 | ~280 / ~410 tok/s |
  | 500K / 4 | 21.8 GB | 92.2% | 10.2 | ~300 / ~490 tok/s |
  | 600K / 6 | 20.5 GB | 88.4% | 22.5 | ~230 / ~410 tok/s |

  Six distinct contexts thrash the cache on Gen4, so four agents is the useful limit there; the
  traces are 2K-token windows, so long agent sessions need their own measurement.

  `plan_expert_slots` applies the 11% rule. Victims are chosen on the device right after each
  layer's routing (`moe_expert_cache_admit`: CLOCK per pool, never evicting an expert the layer's
  current call routes to), `moe_expert_cache_fill` copies the admitted misses into their slots on a
  second stream at PCIe rate while `moe_experts` computes the resident experts, `moe_experts` then
  reads the admitted misses from their slots, and `moe_expert_cache_commit` publishes them, so no
  step waits for the host. Every cache byte buys hit
  rate: size the pools from free VRAM after weights, state and workspaces.
- **Prefill.** From about 300 tokens a chunk touches nearly every expert of a layer, so the
  non-resident experts of layer L+1 are copied into a double-buffered streaming window while
  layer L computes, and the table entries for that layer point into the window for the chunk.
  Below that width (verification, small batches) prefill uses the mapped-read path like decode.

## Routed-expert Op (step 10)

`ops::moe_experts` (`include/ninfer/ops/moe_experts.h` is the authority: signature, record byte
layout, precision and graph invariants). y = sum_j w_j down_e(silu(gate_e x) * up_e x)
+ shared_scale * shared(x) for H 2560, I 640, 512 routed experts, top-10 distinct ids per token, a
shared expert given as one VRAM NVFP4 record in the routed layout, T 1..16384; experts are read through a per-layer I64 [512] pointer table (VRAM
slot or mapped host record, codec in bit 0) with FP32 [512,3] matrix scales and per-layer F3
books.

- **Structure.** Four launches (six with a deferral): one-CTA stable grouping (shared-expert jobs
  first, then experts ascending with deferred experts last, jobs of at most C tokens, device-side
  job counts), gate|up with SwiGLU in the
  epilogue (32-row tiles of 16 gate + 16 up rows), down, and an ordered merge (slots in route
  order, shared last, one BF16 rounding; no float atomics). Records are 1200 chunks of 32 rows x
  K128; weights expand exactly to BF16 in registers one chunk ahead, activations stream through a
  cp.async pipeline, BF16 MMA with FP32 accumulation. Token tile C: 16 / 32 / 64 for T up to
  256 / 1024 / above. Cache fills are not part of this Op: with a `MoeExpertsDeferral`, the
  experts whose records `moe_expert_cache_fill` is still copying run after its ready event, from
  their slots, and the rest overlap the copy.
- **Launch structure.** Each matmul launch has min(work-item bound, one resident wave) CTAs
  (340 gate|up, 510 down at C=16); every (job, tile group) item is claimed from a per-launch
  device counter that the grouping kernel zeroes, so the cost follows the real job count and an
  empty deferred range is two near-empty launches (0.8 + 0.9 us) at every T. Claims (not static
  strides) keep the hardware scheduler's balance: a CTA stalled on a mapped record, or started
  late behind a concurrent fill's CTAs, takes fewer items. Down C=16 is held to three CTAs per SM
  by its launch bounds. Measured and rejected (no gain): programmatic dependent launches between
  the Op's kernels; issuing the grouping kernel's global reads before its first barrier.
- **Launch-structure A/B (2026-11-15, Gen5, `ninfer_moe_experts_bench --suite decode`, nsys
  span per layer, lanes x 4 tokens with recorded-trace expert reuse, a deferral with nothing
  deferred).** T = 1 / 4 / 8 / 16 / 20 / 48: 35.4 / 64.4 / 95.5 / 185.9 / 217.7 / 408.4 us
  before, 34.3 / 64.4 / 92.4 / 173.0 / 201.7 / 368.2 after; the empty deferred pair falls from
  2.1 / 3.9 / 6.4 / 11.3 / 13.9 / 31.2 to 1.7 us. Gate|up at T = 4 / 8 costs 3-3.5 us more
  with claims than with one CTA per item (a static-stride variant recovers it but loses 30% with
  mapped records or a concurrent fill); prefill at T=4096 in VRAM is 1.2% slower (2,983 to 3,018
  us), T=512 2.6% faster. Two findings for the caller: (1) resident gate|up time
  at T = 16/20 is PCIe: ten mapped records add 190-250 us at T = 16, their gate|up bytes at the
  48 GB/s mapped-read roof; (2) a concurrent `moe_expert_cache_fill` slows the single-CTA
  grouping kernel from 3 to 40-60 us and the resident gate|up from 108 to 410-450 us at T = 16,
  because the fill's mapped reads occupy every SM's memory pipeline. In the Program this costs
  nothing measurable (next item).
- **Miss schedule (2026-11-16): the layer is PCIe-bound, not schedule-bound.** A native C=5
  fixed-K3 lanes trace (base artifact with DFlash, 4096-token prompts, context 8192, 64 rounds,
  nsys with graph nodes traced, the same run's admit counters) moves 2,259 MB of missed records
  per round (10,469 NVFP4 + 57,901 F3 misses), and the 48 route-to-merge MoE spans of a round
  take 48.2 ms: 46.9 GB/s, the mapped-read roof (48 GB/s; 88% of the 53 GB/s copy engine). The
  rest of the 61.7 ms round is 13.5 ms of dense, attention and drafter work during which PCIe
  idles. About three quarters of the missed bytes are filter-rejected records that the matmuls
  read through mapped memory; the admitted fills (230 us median per layer) move about 11 of a
  layer's 47 MB. Schedules measured, none retained:
  - *Fill on few CTAs* (12 instead of one per SM). Op bench with a tenth of the routed experts
    filled and deferred: T = 1 / 4 / 8 / 16 / 20 / 48 take 57 / 135 / 174 / 430 / 483 / 983 us
    instead of 76 / 155 / 211 / 533 / 621 / 1202 us (the fill alone copies at 44-52 GB/s on 12
    CTAs; 4 CTAs are below the roof, 8-24 within 11%). With the Program's mix (4% of the routed
    experts admitted, 14% mapped) every grid from 6 to 170 CTAs and fill-then-compute land within
    2.5% of each other at T = 4..48 (T = 20: 924-948 us for 45.9 MB, 48-50 GB/s), because the
    mapped reads keep the link busy whatever the fill does. Program, paired per-layer spans at
    T = 20 against the 170-CTA control: 0.95 and 1.01 in two runs; lanes K3 C=4/5/6, best of two
    to four alternating runs, -1.9 / -1.3 / -3.1% ms per round, inside run-to-run noise (single
    runs moved up to 22%). It also slows the windowed 4096-token prefill's MoE from 3.1 to 18.3
    ms per layer: the window fill beside prefill GEMMs needs every SM. Generated tokens matched
    at every C.
  - *Write-through* (the admitted misses read through mapped memory by the matmul CTAs, which
    store the record into the slot; no fill kernel, no deferred pass): equal to plain mapped reads
    and to the 12-CTA fill within run-to-run variation (0-12% at T = 16..48); it adds an Op
    interface for no gain over the fill.
  - *Misses' work first* in each matmul launch: 10-36% slower at T = 16 / 20 / 48 (every CTA
    stalls on PCIe at once and the VRAM work runs after it instead of beside it); expert order,
    which interleaves the misses, is better.
  - *route + admit + group in one kernel* (grouping before the fill): grouping costs 52 us beside
    the fill but the link is busy during it; the three launches take about 15 us per layer, 0.7
    ms per C=5 round (1.2%), not worth an admit/grouping interface. *Skipping the fill and the
    empty deferred pair on hit-only layers* saves at most 1.7 us per such layer, and C >= 4
    rounds have almost none. *One CTA per item at T <= 4* (3 us per gate|up) only reaches C=1,
    where mapped records make the static grid lose (above).
  The remaining levers at C = 4-6 are bytes and overlap: fewer missed bytes (admission and
  cache capacity), copy-engine transfers (53 against 48 GB/s, but the addresses are known only
  on the device inside the graph), and moving transfers off the layer's critical path, either by
  prefetching layer l's predicted experts during its dense window (implemented: "Predictive
  expert staging" below) or by pipelining two lane groups so one group's dense work overlaps the
  other's transfers: on this trace a 2 + 3 split routes 11% more distinct experts per layer
  (123.3 against 111.3) against up to 13.5 ms per round of dense work to hide.
- **Precision.** The caller selects `MoeActivationProfile`: A16 (BF16 activations, used for
  decode and verification and selectable for prefill) or A8, the default routed-expert prefill
  profile shared with the R9700 helper. A8 encodes every
  gate|up input row (`moe_activation_quantize`: FP32 scale max|x|/448, E4M3 codes by IEEE FP32
  division and RNE satfinite, zero row +0) and every assignment's BF16 gate/up product with the
  same codec, expands weight codes exactly to E4M3 and runs one E4M3 MMA per weight block (F3:
  `kind::f8f6f4` m16n8k32 per G32 unit; NVFP4: m16n8k16 per G16 group, the BF16 rate), the block
  scale fused into the FP32 accumulation; the record's lane-owned units are transposed across each
  quad with four shuffles per row and chunk. One 64-token tile; 255 registers, no spills. The
  FP64-oracle suite (both codecs, mixed host/VRAM, skewed/distinct/concentrated routing,
  subnormal/narrow scales, outlier activations, deferral, graph replay, local partial, T up to
  16384) measures relative L2 4.2-4.5e-2 against the 7e-2 bound derived from u = 2^-4 (expected
  4.5e-2), and 1.7e-3 against the oracle on the represented A8 activations (the partial: 1e-7);
  the codec is bit-exact against an independent host encoder. See [A8 routed-expert prefill](#a8-routed-expert-prefill)
  for the study KL and prefill throughput. A4 is deferred because PCIe, not compute, bounds
  prefill while experts stream.
- **A8 against A16 (2026-11-18, RTX 5090, `ninfer_moe_experts_bench --suite placement --config 0
  --activations both`, VRAM records, uniform routing, 32 NVFP4 + 480 F3, cold-L2 graph replay,
  median of 20).** T = 1,024 / 4,096 / 16,384: A16 954 / 3,003 / 11,297 us (116 / 148 / 157
  TFLOP/s), A8 907 / 2,422 / 9,165 us (122 / 183 / 193 TFLOP/s), 1.05x / 1.24x / 1.23x. Kernel
  split at T = 16,384 (ncu, base clocks): gate|up 7.63 -> 4.95 ms (1.54x of an ideal 1.74x for
  this codec mix), down 6.68 -> 5.66 ms, merge 1.38 ms and grouping 0.41 ms unchanged, the two
  A8 encoders 0.07 + 0.22 ms. Down (five K chunks per item, a 32 KiB FP32 contribution store per
  item) and the merge over the FP32 contributions workspace bound the layer, so the next lever is
  removing that workspace, not more MMA rate.
- **Down epilogue and merge (2026-11-19, same bench and ncu split).** ncu showed the down kernel
  at 54% (A16) / 38% (A8) tensor-pipe activity with 43-44% of all stall samples on its epilogue:
  every output element re-read `sorted[]`, divided by 11 and loaded its route weight, a chain of
  two dependent loads that store aliasing kept from being hoisted. Each work item now loads its
  slots' assignments and weights once into registers before the K loop and stores them to a
  shared slot table after it; the per-sorted-position weights are written by the gate|up items of
  tile group 0, whose setup already waits for the assignment (writing them from the one-CTA
  grouping kernel cost it 68 us at T=16,384); KW = 1 down plans store contributions straight from
  the MMA registers. Output is bit-identical to the previous kernels (A16/A8, ordinary, local
  partial and deferral, T = 1..16,384). Down at T = 16,384: 6.69 -> 3.98 ms A16 (tensor pipe 91%
  active), 5.67 -> 2.63 ms A8 (82%); layer T = 1,024 / 4,096 / 16,384: A16 954 / 3,004 / 11,292 ->
  905 / 2,553 / 9,337 us, A8 909 / 2,419 / 9,163 -> 862 / 1,988 / 6,878 us (A8 over A16 1.05x /
  1.28x / 1.36x); decode suite T = 16 / 48 unchanged within the 2 us timer step. The per-route
  FP32 round trip itself cannot shrink under the slot-ordered FP32 sum: a token's ten routed
  terms come from ten experts, so summing them in one CTA means reading weights per token
  (token-major down) or per slot (slot-ordered passes, ten weight passes). Two fusions of the
  merge (1.39 ms, DRAM-bound) were measured and rejected: the shared expert's down last with the
  merge in its epilogue (-0.1 / -0.05 ms at T = 16,384, +5 to +25 us at T <= 4,096, decode +2 to
  +8 us because the shared expert's K loop moved onto the critical path) and merge items appended
  to the last down launch behind a per-CTA completion count (+0.15 / +0.2 ms at T = 16,384: the
  two 128-thread matmul CTAs per SM keep fewer loads in flight than the standalone merge grid).
  What remains is gate|up (7.65 / 4.84 ms), then down and the merge.
- **BF16 contributions (2026-11-19, same bench, median of 20, baseline and candidate interleaved,
  two rounds agreeing within 0.3%).** Calls above 48 tokens store each per-route contribution
  rounded once to BF16 (computed in FP32, round to nearest even); the merge widens them exactly
  and sums in FP32 in slot order. This is the one contribution storage profile of both cards
  (`kMoeFp32ContributionMaxTokens` in `ninfer/ops/moe_expert_record.h`, which the R9700 grouped
  route also follows, and whose boundary the helper contract asserts equal to the helper's
  persistent route). Decode and verification calls of at most 48 columns keep FP32 contributions;
  verification rounds of 49 to 96 columns (K4..K7 chains) use the grouped route's BF16
  contributions on both cards; `moe_experts_local_partial` follows the same boundary. The helper's
  FP32 sum is separately rounded to BF16 on export and widened for the FP32 join. The
  workspace's contribution region halves (0.92 GB at T = 16,384). Layer T = 1,024 / 4,096 /
  16,384: A16 906 / 2,554 / 9,383 -> 850 / 2,404 / 8,811 us (-6.2 / -5.9 / -6.1%), A8 862 / 1,989
  / 6,897 -> 805 / 1,762 / 6,302 us (-6.6 / -11.4 / -8.6%); decode suite T = 16 / 48 unchanged
  (172 / 367 us, every cache state within the 2 us timer step). The FP64-oracle Op test passes
  with unchanged criteria, including bit-identical repeats and token-order independence at every
  extent; the extra rounding is a documented implementation profile of the prefill route.
- **Measured (RTX 5090, cold L2, graph replay, median per layer, 32 NVFP4 + 480 F3 records).**
  FP64-oracle suite (T 1..8192, subnormal and narrow scales, graph replay with changed tables)
  passes at 0.37-0.50 of its bound; memcheck/racecheck clean; pi Sol and Fable
  found no kernel defect.

  | Placement, routing | T=1 | T=12 | T=512 | T=4096 |
  |---|---|---|---|---|
  | VRAM, uniform | 34.8 us (51% DRAM) | 180 us (79%) | 0.81 ms (78%, 68 TFLOP/s) | 3.04 ms (146 TFLOP/s) |
  | host (mapped), uniform | 0.77 ms (96% PCIe) | 8.5 ms (100%) | 39 ms (100%) | 78 ms (50%: records read twice) |
  | odd experts on host, skewed | - | 2.48 ms | 11.3 ms | 33.2 ms |

  Token tile 16 up to T=256 (every expert is a single
  job up to T=16, so decode and verify read each record once), 32 up to 1024, 64 above; only the
  column blocks a job fills are multiplied.
- **Next changes by payoff.** VRAM decode at T=1 is 34.8 us against a 17.8 us byte floor (1.7 ms
  per token over 48 layers): fold the grouping and merge launches into neighbours, give the BF16
  shared-expert CTAs lookahead, and relieve register pressure (214 registers in gate|up C=16);
  profiling needs ncu access from the builder container. Above T=16 an expert with more tokens
  than one tile reads its record once per job, so host-resident experts at large T need the
  prefill streaming window or a single-reader schedule. Prefill gate|up at 61% of the BF16 MMA
  roof is limited by activation re-reads across row-tile CTAs; then the merge over the BF16
  contributions workspace (0.46 GB at T=8192, 0.92 GB at 16384, see "BF16 contributions").

## Program measurements (2026-11-14, f3-fp8-nvfp4)

The target Program (`src/targets/qwen4/impl/runtime/`: eager chunks, B=1 decode
graph, expert cache with admit, fill, commit and calibration warm start, BF16 paged QSA state of one
lane) on `models/qwen3.8-flash-next-f3-fp8-nvfp4.ninfer`, measured with
`ninfer_qwen3_8_flash_next_parity` (`tools/parity/qwen4/`), RTX 5090, PCIe Gen4.

- Teacher-forced parity on `data/parity_4x512.npy` against the study's same-recipe reference
  (`results/parity_reference_final_4x512.npz`; the recipe itself is KL 0.060 from BF16), 2044
  positions: KL(reference || engine) mean 0.0045, p50 0.0002, p90 0.0104, p99 0.059, max 0.25;
  top-1 98.0%.
- Prefill against decode: 512 tokens prefilled in 128-token chunks against 504 tokens and 8
  single-token steps, 4 sequences: top-1 32/32, KL median 3.7e-5, max 0.011.
- Graph against eager: greedy decode through the decode graph reproduces eager decode for 2048 of
  2048 tokens at both budgets.
- The greedy token stream depends on the QSA state capacity (`--context`), so decode A/Bs fix it;
  at a fixed capacity runs are deterministic.

Bench on `data/holdout.npy` (chunk 2048; one untimed step, then 2048 greedy graph steps; hit
rate and PCIe bytes from the admit Op's device counters over the window; PCIe time at 26.8
GB/s). Each cell is first 256 steps / all 2048 steps:

| Budget | Prompt | Prefill tok/s | Decode tok/s | Replay ms/token | Hit rate | PCIe MB/token |
|---|---|---|---|---|---|---|
| max (about 27 GB) | 1K | 809 | 114.3 / 113.1 | 8.58 / 8.71 | 92.4 / 92.1% | 74 / 77 |
| | 4K | 1194 | 105.9 / 119.9 | 9.26 / 8.18 | 90.9 / 93.8% | 90 / 61 |
| | 16K | 1121 | 122.7 / 131.9 | 8.04 / 7.49 | 94.5 / 96.0% | 54 / 40 |
| 20 GiB (854 + 9,572) | 1K | 709 | 99.5 / 94.4 | 9.89 / 10.46 | 88.8 / 87.2% | 111 / 126 |
| | 4K | 1132 | 95.8 / 102.6 | 10.25 / 9.58 | 88.1 / 89.9% | 117 / 99 |
| | 16K | 1110 | 110.8 / 114.0 | 8.94 / 8.69 | 92.0 / 92.6% | 79 / 73 |

- **Decode cost model.** Every cell fits replay = 5.9-6.0 ms + miss bytes / 26.8 GB/s within
  0.1 ms: the non-PCIe compute is about 6.0 ms per token and each missed record costs its PCIe
  time. The hit rate is the largest decode lever: at C=1 one point is about 4.8 missed records,
  9.6 MB, 0.36 ms per token.
- **Fills.** `moe_expert_cache_fill` copies a layer's admitted misses at the mapped-read roof
  (26.6 GB/s for 3 records, 26.8 GB/s for 57) with one CTA per SM; four per SM measure the same.
  Against the in-kernel fill it replaced, prefill is 31-43% faster; moe_experts no longer has
  miss tails. Running the fill on a forked stream, with `moe_experts` computing the shared and
  resident experts first and the admitted misses from their slots after it, is neutral for decode
  against the same fill in line (all six 2048-step cells within -0.14..+0.10 ms) and 0.5-1% faster
  for prefill.
- **In-graph gaps.** The 0.83 ms first-kernel gap seen under nsys is the profiler's
  `cudaGraphLaunch` cost (about 1 ms on the host for the 1,167-node graph, against 1.7-4.7 us
  unprofiled in a microbench of the same node count with and without memcpy nodes); the real
  gaps are about 0.1 us x 970, 0.1 ms per token. A graph kernel costs at least about 0.62 us, so
  the 1,166 nodes cost about 0.7 ms of the 6.0 ms, which argues for launch fusion.
- **QSA capacity.** At 1K and 20 GiB, capacities of 1,281 / 16,768 / 65,536 tokens replay in
  10.00 / 10.05 / 10.04 ms. Capturing the decode graph once for the whole capacity costs at most
  0.05 ms, which rules out re-capturing per context band.
- **Hit-rate study** (`--mode trace`: 4K prompt, 2048 eager steps whose admits equal the graph's,
  counters per 128 steps, routes and the post-prefill pools dumped). An exact host model of
  `moe_expert_cache_admit` reproduces every bucket of the engine from the dumped post-prefill
  state, and from the warm-start layout it reproduces the engine with prefill admission disabled.
  The hit rate swings with the content, 0.87-0.99 per bucket at the larger budget and 0.81-0.98 at
  20 GiB, and the first 256 steps after this prompt are among the hardest. The three suspects:
  - prefill pollution costs 1.0-1.5 points in the first 128 steps on generated text and 3.3 on
    teacher-forced text, and 0.04-0.3 points over 2048 steps; it wears off within 256 steps;
  - generated against teacher-forced text: 94.0% against 94.4% at the larger budget. The
    engine's routes agree with the study panel's on 8.3 of 10 experts on the same text and give
    the same hit rate (94.7 / 94.6%, 90.7 / 90.6% at 20 GiB);
  - strict LRU beats CLOCK by 0.14-0.4 points (2.5-7% fewer miss bytes), and the 11% NVFP4 split
    is at the optimum (20 GiB: 400 / 600 / 854 / 1,200 / 1,583 NVFP4 slots give 120 / 105 / 98 /
    99 / 104 MB per step).
  The study panel replayed through the same strict CLOCK gives 93.5% at 20 GiB (the simulator
  predicted 93.9%) and 96.3% at the larger budget, so the gap to the bench is the text and the
  measurement window, not the policy: CLOCK and the 11% split stay.

## Prefill measurements (2026-11-14)

Layer-major super-chunk prefill with the streaming window, `--mode bench` on HOLDOUT followed by
CONFIRMATION tokens, larger expert budget, windows of one largest layer each (2 x 1.06 GB), the
tensor-core `hyper_connection_read`, n-gram rows uploaded per sub-chunk. Logits (all positions,
parity 4 x 512) are byte-identical to chunk-major prefill with and without windows. The stall
column is the time of one super-chunk, which a concurrent lane's decode waits behind.

| Sub / super-chunk | 16K prompt tok/s | 64K prompt tok/s | Activations + workspace + windows | Stall |
|---|---|---|---|---|
| 2048 chunk-major, no window (before) | 1,160 | 1,191 | 0.07 + 0.30 + 0 GB | 1.7 s |
| 2048 chunk-major, window | 1,753 | 1,803 | 0.07 + 0.30 + 2.13 GB | 1.1 s |
| 2048 / 8K | 4,016 | 4,477 | 0.21 + 0.30 + 2.13 GB | 1.8 s |
| 2048 / 16K | 4,798 | 5,929 | 0.40 + 0.30 + 2.13 GB | 2.8 s |
| 2048 / 32K | 4,779 | 6,305 | 0.78 + 0.30 + 2.13 GB | 5.2 s |
| 4096 / 8K | 4,285 | 4,717 | 0.23 + 0.61 + 2.13 GB | 1.7 s |
| **4096 / 16K (default)** | **5,205** | **6,217** | **0.42 + 0.61 + 2.13 GB** | **2.6-3.1 s** |
| 4096 / 32K | 5,191 | 6,688 | 0.80 + 0.61 + 2.13 GB | 4.9 s |
| 4096 / whole prompt (64K) | 5,162 | 6,303 | 1.56 + 0.61 + 2.13 GB | 10.4 s |

The 2048 and 4096 / 8K rows predate the per-sub-chunk row upload (it added 0-4%). The whole-prompt
super-chunk is slower than 32K because the n-gram gather of the first super-chunk (O_DIRECT page
reads, about 19 us per token) is mostly exposed: only layer 0 and the early sub-chunks of layer 1
overlap it. 16K is the default: within 7% of 32K at half the stall.

- **Threshold.** A windowed super-chunk costs about 1 s of copying whatever its width; the
  decode path (admit, fill) costs with the misses. At sub 4096 / super 32K, prompts of 512 / 640
  / 768 / 1024 / 1536 tokens prefill at 524 / 654 / 783 / 979 / 1,559 tok/s windowed against
  466-636 / 533 / 595 / 717 / 958 decode-path, so the crossover is at about 512 tokens:
  `window_min_tokens` = 512.
- **Window size** (sub 4096 / super 32K, 16K / 64K prompts): one layer per window 5,045 / 6,556
  tok/s; half a layer 4,532 / 5,670; a quarter 3,036 / 3,003 (the overflow is read through mapped
  memory once per job, about two jobs per record per sub-chunk). Halving the window returns 1 GB
  to the cache, +0.5 hit points (about 0.17 ms per decode token). The full window stays.
- **Decode after prefill** (first 256 steps after the 16K / 64K prompt): 93.4 / 90.6% hits with
  22.8 GB of slots, against 94.2 / 91.8% after the admitting chunk-major prefill with 25.5 GB.
  The windows and super-chunk activations cost about 3 GB of cache, about one hit point, 0.35
  ms per token; on one stream the experts the admitting prefill left were partly useful to the
  following decode. The isolation matters with several lanes.
- **Segment boundaries.** Every `Program::prefill_step` call is one complete layer-major sweep
  that re-borrows and refills the windows, so the Engine adapter splits a super-chunk only where
  it captures state: the request's rewrite checkpoint and its system-prompt frontier. Splitting
  at every historical assistant-turn closure as well (the family runtime does so for exact
  equality with earlier-turn checkpoints, which super-chunk boundaries already break here) ran a
  190-message, 109K-token agent history at 2.4K tok/s, with 7-8 sweeps per super-chunk at about
  300 W; without those splits it runs at 7.0-7.2K tok/s, as fast as plain text of the same
  length (2026-11-17, fresh server, NVFP4 KV, cache 0).
- **Transient window.** The 2.1 GB of dedicated windows cost that hit point all the time,
  prefill or not. The windows now borrow cache slots per windowed super-chunk; see "Transient
  streaming window (2026-11-15)".

## A8 routed-expert prefill

The 2026-11-21 product decision makes A8 the default for routed-expert prefill sub-chunks
(`ForwardOptions::prefill_activation`), with or without the R9700 helper. Use
`--expert-prefill-activation a16` to keep BF16 routed-expert prefill. Dense prefill stays A16;
its separate A8 trial was not adopted. Decode and verification stay A16 with FP32 contributions.

In the dense-A16 qualification on `bf57ce20`, A8 routed experts sped up prefill by 4–10%
(e.g. helper on at 16K: 7,710 → 8,525 tok/s). On the teacher-forced study panel, helper-off
mean KL was 0.01481 → 0.01594 (+7.6%, within the +8% budget), and top-1 was 96.38% → 96.23%.
Helper-on KL was 0.01387 → 0.01620 (above +8%), while top-1 was 96.28% → 96.38%. The product
decision accepts this tradeoff for routed experts. With expert A8 and dense A16, the helper-on
short needle suites passed; the two 240K/260K suites scored 7/10 and 8/10 before the mirror
readback fix. Decode arithmetic was unchanged.

Earlier measurements from when A8 was opt-in:

- **First panel (teacher-forced 4x512 panel, prefill mode, chunk 512, NVFP4 KV, 2,044 positions,
  before the BF16 per-route contributions; helper doc §11.2).** A8 is as close to the study
  reference as A16: helper off, KL mean 0.01557 against 0.01683, top-1 0.9638 against 0.9604. Its
  pairwise distance from A16 (mean 0.0151, p99 0.192) exceeds the route floor (OFF prefill against
  OFF decode, mean 0.0113, p99 0.166), so A8 is a different implementation profile of the same
  formula, not a reproduction of A16, and is gated against the reference rather than against
  A16.
- **Speed (package 10, helper on, 16K / 64K prompts, chunk 4096, super-chunk 16384).** A16 7,452 /
  7,883 tok/s, A8 8,146 / 8,814 (1.09x / 1.12x); the Op-level A8 gain at T = 16,384 is 1.36x
  after the down-epilogue hoist.
- **Panel with BF16 contributions on both cards (2026-11-20, same panel, RTX 5090 + R9700,
  `out/sol/gpu-train/prefill-batch.sh`).** KL against the reference (mean / p99 / top-1):

  | Run | Prefill | Decode-forced |
  |---|---|---|
  | OFF A16 | 0.01481 / 0.239 / 0.9638 | 0.01405 / 0.192 / 0.9653 |
  | OFF A8 | 0.01594 / 0.248 / 0.9623 | 0.01617 / 0.201 / 0.9628 |
  | ON A16 | 0.01518 / 0.230 / 0.9618 | 0.01419 / 0.179 / 0.9658 |
  | ON A8 | 0.01644 / 0.255 / 0.9550 | 0.01503 / 0.190 / 0.9638 |

  Pairwise prefill means: A8 against A16 0.0159 (OFF) and 0.0137 (ON); A16 against the same
  route with FP32 contributions 0.0120 / 0.0109; route floor (prefill against decode-forced, A16)
  0.0111 / 0.0121. Decode-forced A16 is bit-identical to the FP32-contribution build, so decode
  is unchanged; decode-forced A8 differs only through its one-token A8 prefill of position 0,
  which alone moves the panel by a pairwise 0.0121 (about the floor) and its mean by 0.002. That
  sensitivity bounds what the panel resolves: the BF16 contributions moved OFF A16 from 0.01683
  to 0.01481. Against that spread A8 is 0.0011-0.0013 (7-8%) higher in mean KL than A16 on this
  build, and ON A8 top-1 is 0.7 points below ON A16.
- **Prefill bench on the same build (2026-11-20, `--mode bench`, 16K / 64K prompts, chunk 4096,
  super-chunk 16384, NVFP4 KV, two passes alternating with the FP32-contribution A16 baseline,
  means in tok/s).** Helper off: baseline 5,840 / 6,448, A16 with the down hoist and BF16
  contributions 6,076 / 6,833 (1.04x / 1.06x), A8 6,135 / 7,130 (1.05x / 1.11x). Helper on:
  baseline 7,413 / 7,864, A16 7,431 / 7,924 (1.00x / 1.01x), A8 8,363 / 9,046 (1.13x / 1.15x).
  Off, the streaming windows bound prefill, so the faster down and merge show only partly; on,
  the R9700 side bounds it and A8 pays through the halved activation link bytes.
- **Helper-on A8 accuracy is not a helper defect (2026-11-20).** Both cards apply one A8 rule:
  per-row FP32 scale max|x| / 448 (token rows of 2560 for gate/up, (token, expert) rows of 640 for
  the down input), E4M3FN round to nearest even with saturation to 448 and kept subnormals, block
  partials of exact E4M3 products summed in FP32 and scaled per weight block, contributions
  stored once in BF16. The gate/up codes are quantized once on the 5090 and sent to the R9700.
  Against the FP64 oracle evaluated on the A8-represented activations (the represented-A8 control
  of both Op tests), the per-route relative L2 is 0.9-1.4e-3 on the R9700
  (`ninfer_moe_helper_experts_test`, T = 49..16,384) and 1.6-2.3e-3 on the 5090
  (`ninfer_moe_experts_test`); against the BF16-input oracle both are 3.9-4.5e-2, the profile's
  own E4M3 error. On the R9700, FP8 WMMA takes E4M3 subnormal inputs exactly and sums 16 products
  to within 2.5e-7 of their absolute sum. On the panel, A8's mean-KL cost over A16 is the same
  helper off and on (+0.0011 / +0.0013), and the helper-on top-1 difference is not significant:
  33 positions only A16 gets right against 19 only A8 gets right (McNemar p = 0.07), about 14 of
  2,044 positions net. Pairwise, OFF against ON is at the route floor for both profiles (A16
  0.0129, A8 0.0148).

## Lane-batched decode (2026-11-15)

The Program (`runtime/program.*`) serves 1..12 lanes. Per-lane GDN slots, PLE history slots,
sampling counts and token masks sit beside one shared paged QSA pool: one `PagedKVPool` holds
all 12 QSA layers' planes, NVFP4G16 by default (BF16 selectable), with a block-table row per lane.
`open_lane` reserves and maps ceil(reserve / 64) pages, and `close_lane` unmaps the row and
returns them. `prefill_step` appends one super-chunk to one lane and synchronizes. The feeder
prefetches that lane's next super-chunk rows; another lane's prefill cancels the prefetch and
restores that lane's n-gram history. A decode round of B lanes replays two graphs of batch size
B, captured for 1..lanes at construction, with the host row gather overlapping layer zero:
- GDN runs through `gdn_input_proj_conv_snapshot` and `gated_delta_net_snapshot` in place on
  each lane's slot.
- QSA runs over the lanes' block-table rows, and `ple_inject` over their history slots.
- One `moe_experts` call takes the B tokens, and its admit sees their union.
- `ops::sample` and `token_logprobs` (top 20) run over [0, 248077).

Measured with `ninfer_qwen3_8_flash_next_parity --mode lanes-check / lanes-bench` on
`f3-fp8-nvfp4`, RTX 5090 at PCIe Gen4. Prompts are 4,096-token slices of an agent coding
transcript (`out/flashnext/long_tokens.i32`), with calibration warm start.

**Verification.**

| Check | Result |
|---|---|
| B=1 parity, BF16 KV (4 x 512, against `parity_reference_final_4x512.npz`) | KL 0.0045, top-1 98.2% (unchanged) |
| B=1 parity, NVFP4 KV | KL 0.0168, top-1 96.0% (the NVFP4 QSA state's cost) |
| Split prefill vs decode | 32/32 top-1 for BF16 and NVFP4; KL median 3.5e-5 / 2.3e-5, max 0.011 / 0.083 |
| Single-token prefill route vs B=1 decode graph, 512 steps | bit-identical |
| Batched vs solo, B=2 | first tokens 2/2, KL mean 0.017, p50 1.4e-4, top-1 97.5% |
| Batched vs solo, B=4 | first tokens 4/4, KL mean 0.012, p50 1.3e-4, top-1 98.0% |
| Batched vs solo, B=12 | first tokens 12/12, KL mean 0.013, p50 2.9e-4, top-1 97.7% |
| Graph vs eager decode at B = 2, 4, 12 | every column bit-identical |
| B=2 decode with a third lane's 40K prefill interleaved every 8 rounds and a fourth lane's 1K prompt interrupting it | B=2 logits bit-identical; the 40K lane's first token and logits equal an uninterrupted prefill |

Batched vs solo is teacher-forced on the solo greedy tokens, 256 rounds per lane. The batched
routes (K=2560 snapshot projection, `moe_experts` at T=B, QSA split count) differ from the B=1
route only in rounding. The KL mean comes from a few routing-flip spikes; mean KL per 64 rounds
does not grow (B=12: 0.0049, 0.0049, 0.036, 0.0050). The unit tests
`ninfer_flash_next_state_test` (page accounting, admission, reuse, selector alignment) and
`ninfer_flash_next_ple_feeder_test` (two lanes, cancel restores history) pass.

**Aggregate decode** (2,048 greedy rounds after one untimed round; device counters; NVFP4 KV;
PCIe time at 26.8 GB/s; "other" is replay minus that PCIe time):

| KV pool | C | Expert cache | Aggregate tok/s | Per lane | Replay ms/round | Hit rate | Miss MB/round | PCIe ms | Other ms |
|---|---|---|---|---|---|---|---|---|---|
| auto | 1 | 24.6 GB (977 + 10,955) | 150.9 | 150.9 | 6.57 | 98.8% | 12 | 0.5 | 6.1 |
| auto | 2 | 24.4 GB | 119.1 | 59.6 | 16.6 | 90.3% | 188 | 7.0 | 9.6 |
| auto | 4 | 24.0 GB | 113.3 | 28.3 | 35.0 | 82.4% | 662 | 24.7 | 10.3 |
| auto | 6 | 23.6 GB | 102.0 | 17.0 | 58.5 | 76.9% | 1,273 | 47.5 | 11.0 |
| auto | 8 | 23.2 GB | 102.7 | 12.8 | 77.6 | 75.5% | 1,743 | 65.0 | 12.5 |
| auto | 12 | 22.4 GB | 95.9 | 8.0 | 124.7 | 70.3% | 2,965 | 110.6 | 14.1 |
| 500K | 4 | 18.5 GB (734 + 8,232) | 81.8 | 20.5 | 48.6 | 73.1% | 1,024 | 38.2 | 10.4 |
| 600K | 6 | 17.1 GB (679 + 7,608) | 68.7 | 11.4 | 87.1 | 63.6% | 2,028 | 75.7 | 11.4 |

The n-gram gather is 0.01-0.38 ms per round and the host gap about 0.07 ms. Solo runs of
prompts 1-3 give 144.5 / 123.8 / 118.3 tok/s at 98.0 / 95.1 / 93.8% hits.

- **Cost model.** Every row fits replay = other + miss bytes / 26.8 GB/s. The non-PCIe time grows
  only from 6.1 ms at C=1 to 10.3 ms at C=4 and 14.1 ms at C=12, so dense weights are amortized
  as designed (most of the growth is the extra resident expert reads). With the solo hit rates
  kept, C=4 would be about 4 / (10.3 + 5.3) ms = 256 tok/s.
- **What limits it.** The four solo prompts together miss 141 MB per four tokens. Run together
  they miss 662 MB, because the lanes route to nearly disjoint experts (about 39 distinct
  experts per layer per round at C=4) and compete for one CLOCK pool. Hit rates fall over the
  run at C >= 2 (C=4: 88.5% over the first 256 rounds, 82.4% over all), the signature of looping
  working sets just larger than the cache, where CLOCK keeps evicting what a lane needs next.
  Every KV gigabyte costs hit rate: C=4 drops from 82.4% at 24.0 GB to 73.1% at 18.5 GB. The
  plan's simulation (C=4: 90.4%, 12.6 ms per step at 20 GB) used mixed-panel traces with more
  shared experts than these single-domain agent lanes.
- **Against the baseline.** Strata reaches 197-207 tok/s aggregate at C = 1/2/4. Here aggregate
  decode falls from 151 at C=1 to 113 at C=4, so lane batching alone does not beat it on Gen4. The
  levers, by expected payoff:
  - a scan- and loop-resistant admission policy (admit on a repeated miss, or a frequency
    filter in front of CLOCK; a non-admitted miss costs the same PCIe bytes through mapped
    reads), to be decided first by replaying recorded C >= 2 routes through the simulator;
  - the transient streaming window (2.1 GB back to the cache);
  - PCIe Gen5, which halves the dominant term;
  - per-lane fairness in eviction.

## Expert admission policy (2026-11-15)

Lane-batched routes were recorded with `--mode lanes-trace`: the same four to twelve agent-transcript
prompts as the aggregate table, 2,048 eager rounds, bit-identical to the graphs. They are in
`out/flashnext/lanes_trace_auto/c{2,4,6,12}` and `lanes_trace_kv500k/c4`. Each trace was replayed
through `tools/parity/qwen3_8_flash_next/replay_cache.py`, an exact model of
`moe_expert_cache_admit` that reproduces the engine's counters bucket for bucket. Belady OPT with
bypass bounds what any policy could reach (`out/flashnext/scripts/opt.py`). The cost is miss MB
per round. The implied rate is C / (measured other time + miss bytes / 26.8 GB/s). A miss costs
the same bytes whether it is filled or read through mapped memory.

| Trace | CLOCK | GCLOCK 8 | GCLOCK 8 + TinyLFU 8 | CLOCK +2.13 GB | GCLOCK 8 + TinyLFU 8 +2.13 GB | OPT |
|---|---|---|---|---|---|---|
| C=1 (holdout trace) | 58.9 MB / 120.5 tok/s | 56.5 / 121.9 | 64.8 / 117.4 (filter off at C=1) | - | - | - |
| C=2 | 188.1 / 120.6 | 160.0 / 128.8 | 156.2 / 130.0 | 152.9 / 131.0 | 120.0 / 142.5 | 74.3 / 162.2 |
| C=4 | 662.6 / 114.1 | 586.6 / 124.2 | 558.0 / 128.4 (-15.8%) | 552.0 / 129.4 | 455.8 / 146.4 (-31%) | 241.8 / 206.8 |
| C=6 | 1,273 / 102.5 | 1,161 / 110.4 | 1,069 / 117.8 (-16%) | 1,075 / 117.3 | 893 / 135.3 | - |
| C=12 | 2,961 / 96.3 | 2,783 / 101.8 | 2,318 / 119.3 (-22%) | 2,472 / 112.9 | 1,952 / 138.0 | - |
| 500K, C=4 | 1,024 / 82.3 | 947 / 87.4 | 896 / 91.2 (-12.5%) | 869 / 93.4 | 751 / 104.1 | - |

Policies compared:
- **Admit on a second miss** within W rounds: 7% saved at C=4 (W = 4), worse with longer windows.
- **TinyLFU, exact per-expert counts:** 24,576 counters, so no sketch is needed. A miss is admitted
  only when its count exceeds the CLOCK victim owner's. The counts halve every A x (total slots)
  lookups, with A = 8 best (A = 1, 2, 4, 16, 32 and no aging all do worse).
- **GCLOCK:** reference counters capped at 8.
- **Per-lane quotas** were not tried. The best policy still sits far above OPT; that gap is the
  remaining lever.

**Adopted (implemented in the `moe_expert_cache` family):**
- GCLOCK with `reference_limit` 8, always. The parallel window CLOCK stays exact, with counters
  decremented per visit and a (K+1) N exhaustion bound.
- Exact frequency counts with halving every 8 x slots lookups.
- `MoeCacheAdmission::FrequencyFilter` on decode rounds of two or more lanes only. It costs about
  10% of miss bytes at C=1, where GCLOCK alone saves 4%.

The filter pairs the k-th miss with the k-th CLOCK candidate, as the sequential policy does, so
the window kernel stays exact.

The same Op family gained `moe_expert_cache_borrow` and `moe_expert_cache_return`: lent slots
have owner -2, are protected and come back empty. The exact oracle test covers them. They are the
basis of the transient streaming window ("Transient streaming window (2026-11-15)").

Gen4 baseline with the adopted policy (2026-11-15, the tree before the PCIe Gen5 switch):
`flock /tmp/ninfer-gpu-queue.lock docker exec ninfer-builder-flashnext bash
/src/out/flashnext/scripts/gen_baseline.sh gen4`. It writes `out/flashnext/lanes_bench_{auto,kv500k,kv600k}_gen4`
and `policy_{parity,split}_bf16_gen4`; the log is `out/flashnext/scripts/gen_baseline_gen4.log`. The
Gen5 rerun is the same command with tag `gen5`. B=1 parity is unchanged (KL 0.0045, top-1 98.2%)
and split is 32/32.

Measured miss bytes equal the replay's (C=4: 557.8 against 558.0 MB/round), and the cost model
holds. The other time is the replay time minus the PCIe time at 26.8 GB/s.

| KV pool | C | Cache | Aggregate tok/s (CLOCK before) | Per lane | Replay ms | Hit rate | Miss MB/round | PCIe ms | Other ms |
|---|---|---|---|---|---|---|---|---|---|
| auto | 1 | 24.6 GB | 152.2 (150.9) | 152.2 | 6.5 | 98.7% | 12 | 0.5 | 6.0 |
| auto | 2 | 24.4 GB | 127.7 (119.1) | 63.8 | 15.5 | 92.0% | 156 | 5.8 | 9.6 |
| auto | 4 | 24.0 GB | 128.3 (113.3) | 32.1 | 30.9 | 85.1% | 558 | 20.8 | 10.1 |
| auto | 6 | 23.6 GB | 119.1 (102.0) | 19.8 | 50.1 | 80.6% | 1,069 | 39.9 | 10.2 |
| auto | 8 | 23.2 GB | 120.6 (102.7) | 15.1 | 66.0 | 79.2% | 1,473 | 55.0 | 11.1 |
| auto | 12 | 22.4 GB | 121.5 (95.9) | 10.1 | 98.3 | 76.6% | 2,320 | 86.6 | 11.8 |
| 500K | 4 | 18.5 GB | 91.4 (81.8) | 22.9 | 43.5 | 76.4% | 896 | 33.4 | 10.1 |
| 600K | 6 | 17.1 GB | 79.6 (68.7) | 13.3 | 75.1 | 68.7% | 1,734 | 64.7 | 10.4 |

The baseline binary predates a null-pointer guard on the filter's counts read in
`admit_pool`. The guard does not change behavior, since the wrapper requires counts for the
filter; it was added for the static analyzer.

The follow-ups (transient window, the OPT gap, Gen5) are recorded in the sections below.

## PCIe Gen5 (2026-11-15)

The 5090 link was switched from Gen4 to Gen5 x16 on the Gen5-rated extender. Pinned `cudaMemcpy`
moves 52.9 GB/s host to device and 53.7 GB/s back (Gen4: 26.8); 120 s of alternating 1 GiB
copies (about 6.4 TB) left the NVML PCIe replay counter at 0. The identical baseline
(`out/flashnext/scripts/gen_baseline.sh gen5`, same tree, same policy) gives bit-identical
parity, split and per-round hit rates and miss bytes, so the rows below differ only in transfer
time; every row matches `other + miss bytes / 53 GB/s` within about 2%.

| KV pool | C | Gen4 aggregate tok/s | Gen5 aggregate tok/s | Speedup | Gen5 ms/round | Hit rate | Miss MB/round |
|---|---|---|---|---|---|---|---|
| auto | 1 | 152.2 | 157.1 | 1.03x | 6.37 | 98.7% | 12 |
| auto | 2 | 127.7 | 155.4 | 1.22x | 12.87 | 92.0% | 156 |
| auto | 3 | - | 170.1 | - | 17.63 | 87.4% | 362 |
| auto | 4 | 128.3 | 188.8 | 1.47x | 21.19 | 85.1% | 558 |
| auto | 6 | 119.1 | 191.9 | 1.61x | 31.26 | 80.6% | 1,069 |
| auto | 8 | 120.6 | 199.8 | 1.66x | 40.03 | 79.2% | 1,473 |
| auto | 12 | 121.5 | 209.1 | 1.72x | 57.39 | 76.6% | 2,320 |
| 500K | 4 | 91.4 | 144.2 | 1.58x | 27.74 | 76.4% | 896 |
| 600K | 6 | 79.6 | 134.9 | 1.69x | 44.49 | 68.7% | 1,734 |

The C=3 row was measured afterwards with a binary of the same tree
(`out/flashnext/lanes_bench_c3_gen5`); `gen_baseline.sh` covers C = 1, 2, 3, 4, 6, 8 and 12 from
here on. Prefill of the 4K lane prompts rises from 2.8-3.0K to 3.8-4.2K tok/s (1.4x). Host RAM reads at
about 51 GB/s with 8 AVX-512 threads, below the Gen5 link, so CPU-computed experts no longer
offer more miss bandwidth than the GPU path and are dropped as a lever.

## Transient streaming window (2026-11-15)

The two prefill streaming windows are no longer dedicated memory. For each windowed super-chunk,
`Forward::borrow_windows` reads the F3 CLOCK hand (one stream synchronization, outside any graph)
and lends 2 x 533 consecutive F3 slots from it, or from slot 0 when the run would wrap, through
`moe_expert_cache_borrow`. The windows are those slots' bytes; `moe_expert_cache_return` gives
them back empty on the stream after layer 47's `moe_experts`. A host-side failure inside the layer
loop (an n-gram read) waits for the enqueued window copies and returns the slots before
rethrowing. Decode rounds of other lanes between two super-chunks therefore run with the whole
pool, and each super-chunk borrows again from the current hand. The cache gains the 2.13 GB
(C=4: 954 + 10,691 to 1,038 + 11,635 slots). `Forward::device_bytes` no longer counts the windows;
`ProgramMemory::window_bytes` is the cache share they borrow, and the Engine's memory summary no
longer adds them to the workspace.

Verification: the Op's exact oracle test covers borrow and return, including a saturated lend,
under memcheck and racecheck. Prefill with borrowed windows gives byte-identical BF16 logits on
parity 4 x 512 (`policy_parity_bf16_gen5tw` against `_gen5`), identical split results, and graph
and eager decode agree on all 512 tokens after the 16K prompt.

A/B in one session, dedicated windows (`out/flashnext/parity_dedicated_windows`, the tree before
the change) against borrowed ones, `out/flashnext/scripts/window_ab.sh`, Gen5, NVFP4 KV:

| Workload | Prefill tok/s | Decode tok/s, first 256 rounds | Hit rate, first 256 | Decode tok/s, whole run | Hit rate, whole |
|---|---|---|---|---|---|
| C=1, 16K prompt (bench, 512 rounds) | 6,068 / 6,052 | 131.9 / 135.1 | 93.3 / 94.0% | 136.4 / 140.0 | 94.5 / 95.4% |
| C=1, 64K prompt (bench, 512 rounds) | 7,567 / 7,502 | 118.3 / 122.8 | 90.1 / 91.5% | 124.9 / 128.9 | 92.2 / 93.4% |
| C=1, 16K lane prompt (1,024 rounds) | 6,082 / 6,055 | 133.9 / 135.8 | 93.6 / 94.2% | 140.7 / 143.9 | 95.4 / 96.3% |
| C=4, 16K lane prompts (1,024 rounds) | 5,591 / 5,631 | 167.2 / 189.8 | 83.7 / 86.7% | 171.9 / 193.8 | 84.2 / 87.0% |
| C=1, 4K lane prompt (2,048 rounds, idle) | 4,100 / 3,898 | 136.2 / 138.0 | 94.0 / 94.6% | 157.1 / 157.8 | 98.7 / 98.9% |
| C=4, 4K lane prompts (2,048 rounds, idle) | 4,168 / 3,974 | 219.2 / 227.6 | 89.5 / 91.4% | 188.8 / 201.3 | 85.1 / 87.8% |

The 4K rows compare the coordinator's Gen5 baseline with this one. A back-to-back rerun of the 4K
prefills (`window_ab4k.sh`, two runs per binary) gave 3,883 / 3,918 against 3,839 / 3,958 tok/s at
C=1 and 4,082 / 4,175 against 4,171 / 4,209 at C=4, so the 4K prefill difference is run-to-run
noise: prefill is unchanged at every prompt length. Decode gains 2-3% at C=1 and 7-13% at C=4.

Gen5 baseline with borrowed windows (`gen_baseline.sh gen5tw`, outputs `*_gen5tw`). The measured miss
bytes equal the +2.13 GB replay within 0.5% (C=2 / 4 / 6 / 12: 120 / 456 / 893 / 1,954 against
120.0 / 455.8 / 892.7 / 1,952.4 MB/round):

| KV pool | C | Cache | Aggregate tok/s (dedicated windows) | ms/round | Hit rate | Miss MB/round | Prefill tok/s |
|---|---|---|---|---|---|---|---|
| auto | 1 | 26.7 GB | 157.8 (157.1) | 6.34 | 98.9% | 11 | 3,898 |
| auto | 2 | 26.5 GB | 162.2 (155.4) | 12.33 | 93.8% | 120 | 4,101 |
| auto | 3 | 26.3 GB | 186.1 (170.1) | 16.12 | 89.8% | 291 | 3,970 |
| auto | 4 | 26.1 GB | 201.3 (188.8) | 19.87 | 87.8% | 456 | 3,974 |
| auto | 6 | 25.7 GB | 204.7 (191.9) | 29.31 | 83.7% | 893 | 3,864 |
| auto | 8 | 25.3 GB | 218.8 (199.8) | 36.55 | 82.5% | 1,239 | 3,750 |
| auto | 12 | 24.5 GB | 226.1 (209.1) | 53.07 | 80.2% | 1,954 | 3,644 |
| 500K | 4 | 20.6 GB | 155.9 (144.2) | 25.66 | 80.1% | 751 | 3,842 |
| 600K | 6 | 19.2 GB | 141.6 (134.9) | 42.37 | 73.0% | 1,495 | 3,511 |

## Expert policy against OPT (2026-11-15)

Replayed on the same traces at the borrowed-window budget (+2.13 GB), against the adopted GCLOCK 8
+ TinyLFU 8. `out/flashnext/scripts/replay_score.py` evicts the exact lowest-scored resident
expert (a heap, not implementable as a parallel CLOCK; it bounds what any approximation of the
same score can reach). Every expert's score is its access count decayed with a half-life of H
rounds, and a miss replaces the victim only when its own score is higher. Variants:
- `lane`: per-lane scores, an expert valued at the maximum over lanes.
- `quota`: per-lane quotas. A resident expert belongs to the lane that last routed it, and a miss
  evicts the lowest-scored expert of the lane holding the most slots.
- `all`: admit every miss.

Miss MB per round:

| Policy | C=2 | C=4 | C=6 | C=12 |
|---|---|---|---|---|
| GCLOCK 8 + TinyLFU 8 (adopted) | 120.0 | 455.8 | 892.7 | 1,952 |
| Decayed frequency, H = 4 / 16 / 32 / 64 / 128 / 256 | - | 510 / 450 / 433 / 432 / 444 / 466 | - | - |
| Decayed frequency, H = 16, admit every miss | - | 450 | - | - |
| Decayed frequency, H = 32 | - | 433 (-5.0%) | 854 (-4.4%) | 1,888 (-3.3%) |
| Decayed frequency, H = 64 | 110.5 (-7.9%) | 432 (-5.3%) | - | - |
| Per-lane maximum score, H = 16 | - | 471 | - | - |
| Per-lane quotas, H = 64 | - | 445 (-2.5%) | - | - |
| Belady OPT with bypass | 59.4 | 196.6 | 381.3 | 870 |

Working sets explain the gap. Per lane, 3.7K distinct experts in 16 rounds, 7.9K in 64, and 13.0K
in 256; the four C=4 lanes together use 10.9K / 17.9K / 22.2K of the 24,576 experts against 12.7K
slots. Only 27% of a lane's accesses repeat from the previous round, and 70% within 16. OPT's
advantage is foresight over that long, flat reuse tail, which recency and frequency do not
predict. No variant reaches the 10% bar, even with exact eviction; the policy stays as adopted.

## Fill rate on Gen5 (2026-11-15)

Host-side nsys GPU metrics (`--gpu-metrics-set=gb20x` at 20 kHz, the device-wide PCIe RX counter)
were sampled over twelve 4K windowed lane prefills and 64 C=12 decode rounds
(`out/flashnext/scripts/fill_metrics_host.sh`, `profiles/nsys/flashnext_fill_metrics_c12`; the
container's nsys cannot import a capture with GPU metrics). The rates are relative to copy-engine
samples (cudaMemcpy, 53 GB/s):
- Zero-copy bursts in decode (fills and mapped expert reads) run at 96% of that rate.
- The windowed prefill's window fills run at 90%. They overlap the layer compute.

An isolated fill microbenchmark of the production kernel
(`out/flashnext/fillbench/fill_grid.cu`) bounds the kernel itself. At one CTA per SM it copies
47-49 GB/s for 16 to 512 F3 records and 45 GB/s for three, against 51-54 GB/s for cudaMemcpy of
the same bytes. Variants measured:
- Grid: two or four CTAs per SM measure the same or 1-3 GB/s less, except +4.8 GB/s at three
  records (6 MB, about 12 us per call).
- Loads in flight per thread: 2, 8 or 16 measure 44-48 GB/s.

The mapped-read roof on this link is therefore about 48 GB/s, 90% of the copy engine. The grid
(one CTA per SM, four loads in flight) is already at that roof and stays unchanged; the
`moe_expert_cache_fill_blocks` comment records the Gen5 measurement.

## KV pages as expert-cache slots (2026-11-15)

`ninfer-serve --max-concurrency 8 --max-context 65536` reserves 524K tokens of NVFP4 QSA state up
front, and the expert cache is sized from what is left, so served decode runs at the reduced-pool
rows of the Gen5 table (C=4: 155.9 tok/s with a 500K pool against 201.3 auto-sized; C=6: 141.6
against 204.7). Most of that pool holds no live KV most of the time. The cache therefore takes
the pool's unused pages as extra slots, and the KV pool takes them back on demand. A record is a
copy of an immutable host record, so taking pages back only evicts.

**Extent geometry.** The pool is PageMajor, one array per plane, so a run of consecutive page ids
is contiguous within each plane. An extent of E consecutive pages hosts, in every plane, as many
F3 records as fit in E x (plane page bytes). From `ops::qsa_paged_plane_specs`, an NVFP4 page is
746,496 bytes over the 12 QSA layers; per layer the planes are 3 x 16,384 (K codes, V codes,
index keys), 2 x 2,048 (scales), 768 (positions) and 8,192 (block keys) bytes per page.
BF16 pages are 1,876,992 bytes.

| KV format | Extent pages (tokens) | F3 slots per extent | Bytes used |
|---|---|---|---|
| NVFP4 | 122 (7,808) | 36 (the 16,384-byte planes) | 78.9% |
| NVFP4 | 244 (15,616) | 84 (two per 16,384-byte plane, one per block-key plane) | 92.1% |
| BF16 | 122 (7,808) | 108 | 94.2% |
| BF16 | 244 (15,616) | 228 | 99.4% |

The 244-page extent is preferred for NVFP4. Lending or reclaiming an extent costs one small
kernel and no copy at either size, because a reclaim only evicts and reused QSA pages need no
clearing (`State`). Extents are taken back nearest the low, never-lent pages first. Every
allocation, growth and RAM/SSD restore takes the lowest free page IDs, even if a higher
contiguous run exists. A restore creates fresh mappings and can relocate a former high-region
lane into lower holes. No live page moves. Holes return to the cache only as whole aligned
extents; an active lane's existing high pages can still fragment that region. The 13.2-point
byte-use gain is worth more than that
granularity loss whenever more than about 0.7 GB of the pool is idle, which is the case this
design serves. The Op takes any geometry, so the target chooses.

**Op contract (`moe_expert_cache`, implemented).**
- `MoeExpertSlotPool` has F fixed slots (the contiguous array) and X flex slots at
  `flex_address[s - F]`. Slot order is CLOCK order and does not follow addresses.
- `MoeExpertCache::slot_index` I32 [512,L] is the inverse of the owners. The admit hit path reads
  the slot from it instead of dividing the address, and admit and borrow keep it exact.
- `moe_expert_cache_borrow` / `_return` take a `MoeCacheSlotRegion`. A Fixed run is a streaming
  window (contiguous bytes). A Flex run goes back to the KV pool. The host rejects a run outside
  its region, so the transient prefill window can never take KV pages.
- Pool views, counts and the frequency period stay fixed for the Program's life. Graphs bake them
  by value and never need re-capture: lending changes only owner state.
- Lending and reclaiming are ordinary borrows and returns. Lent slots are protected (owner -2), so
  CLOCK skips them, and `moe_experts` never reads them through the tables.
- A CLOCK range whose every slot is protected ends the call's admission after one lap. In helper
  mode the captured pool contains only the flex slots: P is pinned through the expert address
  table, not represented by CLOCK slots. Without the helper, CLOCK sees both fixed and flex slots.

**Primary graph memory with an expert helper.** Startup allocates the KV pool, DFlash and Forward
arenas, link panels and flex-cache metadata, then captures and uploads the actual startup graph
set before planning the fixed expert pools. This avoids estimating CUDA's private allocation
per executable: ordinary decode, draft, masked and unmasked target graphs differ, and the set
scales with configured widths and batches. The graphs capture stable table and flex-cache views,
not the placement or pinned-pool addresses. Startup fills those tables and uploads the final
masks after sizing P and H; no graph replays until the single expert record pass and warm start
are complete. Flex slots still come only from idle whole KV extents and are counted once, in KV.
Auto sizing gives the fixed pools every free byte after graph upload except 32 MiB of runtime
headroom (`kPostCaptureHeadroomBytes`) and the planned device mapping of the pinned host memory
registered after the pools are sized, rounded down to whole records. CUDA maps registered host
memory into the GPU's address space with one 8-byte page-table entry per 4 KiB page
(`HostPinnedArena` registers base pages), so each region costs 2 MiB of VRAM per GiB. The helper
qualification measured 18 MiB for an 8 GiB KV RAM tier and 66 MiB for a 32 GiB one at C8, so a
64 GiB tier needs about 130 MiB, more than the runtime headroom itself. The planned bound
(`host_registration_device_bytes`) is those entries in whole 2 MiB units plus 4 MiB. The one
region registered after the measurement is the tail store's pinned chunks. The Engine's
checkpoint slab (two continuation images per lane, three with a RAM tier) and its RAM tier
(`--kv-ram-capacity`) are allocated and registered on another thread while the dense weights
load (`EngineProgram::start_host_arenas`) and joined before the Program allocates `State`, so
their actual mappings are already outside the measured free VRAM; automatic fixed-slot counts
are therefore up to a few records larger than when those mappings were planned with their
margins. The tail depends on P, since a smaller P leaves more records
outside P and H, so the plan iterates: it plans with the previous pass's tail mapping until the
reserve covers its own plan's tail. Dense streaming uses preallocated staging separate from the
compute stream during capture and joins before this fixed-slot measurement and the helper's
matrix-scale read. The tail and adaptive-slack registrations begin after the fixed pools and
read slots exist, concurrently with streaming into those buffers. The free VRAM drop across
registration must fit its planned bound or startup fails with `StartupMemoryError`; a tail write
waits for that check and for validation of the registered store's placement. The headroom holds what remains: the KV disk tier's page staging
(two pages by default), the tiers' streams and events, kernels outside the graphs that load on
first launch (CUDA loads modules lazily, so only the kernels a run reaches outside its graphs) and
allocation granularity. The helper graph-memory qualification measured 1.8 to 7.8 MiB of
post-startup growth over the lane matrix (C1 to C12, no disk tier); the disk tier adds at most about
10 MiB (BF16 pages: two device staging pages and the mappings of its pinned restore window and spill
bounce), and the 32 MiB headroom holds both with a margin of about 14 MiB. P depends on the configured graph set
and the registered host memory, so helper runs that compare fixed draft arms, lane counts or RAM
tiers also compare slightly different P; the startup line `expert-helper primary-memory` reports
the graph bytes, the tail store's planned mapping and P. Upload failures from exhausted VRAM and impossible
budgets fail startup with `StartupMemoryError`, with no reduced graph set or fallback. The
primary-only Program retains its 1 GiB reserve with Forward planned before the cache (its whole
host store and the caller's checkpoint slab and RAM tier are registered before it measures), and
the R9700 reserves its measured non-record allocations plus the upload checksums and 32 MiB of
headroom. Its decode graphs and maximum prefill scratch are allocated before measuring
that reserve. See [expert-helper placement](qwen3.8-flash-next-expert-helper.md#deterministic-algorithm).

**Invariants for the target.**
- Every page id is in exactly one state: KV-free, KV-mapped, or cache extent.
- The Flex borrow of an extent is enqueued on the main stream before anything maps or writes its
  pages (`qsa_state_append`, prefix copies).
- The Flex return comes after the lane's block-table unmap and after every reader of those pages,
  on every stream.
- Flex slot index F + S x x + j, with S slots per extent and F the fixed slots of the F3 pool
  view (0 with the helper), names extent x counted from the lowest page of the flex region. Pages are then reclaimed from the low end of the slot index first,
  while the warm start places the hottest records at the high end.
- The transient window uses only fixed slots. `Forward::borrow_windows` already sizes its run from
  `slots.bytes`.
- With RAM enabled, retained idle lanes expire after `--kv-idle-timeout` seconds (default 30,
  0 disables), except the most recently idle retained lane. The timer starts at settlement;
  reattachment or a disposable fork cancels it and the next idle transition restarts it. At a
  safe boundary, ordinary originals use complete-state RAM migration, without preserve-off
  rewrite cutting; disposable state is released. Ordinary capture is two-phase: continuation and
  page D2H run on the copy stream, with the original retained and its complete RAM image claimed.
  A later boundary closes only after the lane's completion event is ready, so decode does not
  wait on either D2H transfer. Failed/deferred captures keep VRAM retention and re-arm a full
  timeout without promoting idle recency. Admission preservation does not reset idle timers.
  Deadline maintenance clears cache-idle before tier work. The executor waits even without
  ingress, rather than requiring admission pressure.
- Expiry is useful only while it frees KV the expert cache needs. Flex demand is
  `ceil(max(0, admittable F3 records - fixed F3 slots) / S)` extents, bounded by the X flex-region
  extents, times the extent tokens (NVFP4 244 pages = 15,616 tokens, S = 84; BF16 122 pages =
  7,808 tokens, S = 108). It is computed once at startup from the admission domain (all F3 records,
  or the helper placement's local set, which later tail pinning narrows) and the fixed F3 slots
  that domain may use, and logged with the headroom. A non-capturing expired lane is evicted only
  while no lane is capturing and `lendable_extents < demand extents + ceil(headroom / extent
  tokens)` (headroom default 200,000 tokens). Lendable extents are the cache-held extents plus
  lent-back extents whose pages are all free, so free pages below the region and in partly
  mapped extents do not count; otherwise the lane stays retained and the condition is rechecked
  at every boundary and at least once per second.
- Once all nonexempt idle originals successfully migrate and disposable state is released,
  only active lanes and the exempt lane can pin top-region pages. RAM funding failures retain
  older idle owners until a successful retry or admission-pressure eviction. This is an owner bound, not a claim that
  each owner occupies one contiguous run. Whole free extents return highest first with the
  one-spare-extent hysteresis; no live defragmentation is needed for this bound.

**Background flex refill.** Each `give_back` requests refill until no eligible empty placement
remains. Completion feedback stops empty scans without losing a later returned extent; duplicate
demand admissions do not exhaust an attempt budget and leave slots permanently empty.
Borrowing a low extent also re-requests refill when another cache-held extent remains: eviction
can create eligible nonresident records after an earlier scan stopped with high slots still empty.
At a settled round boundary without prefill, restore or admission traffic and with zero local
demand misses in the latest completed decode/verification round,
`moe_expert_cache_refill_select` chooses the eligible nonresident F3 record with the greatest live
frequency count (ties to the lower layer-major code), and reserves the highest empty flex slot.
The demand gate reads admit's existing counters before the round's existing completion fence;
there is no additional host synchronization. It uses the cache's device frequency state, not an
OFF-build compiled profile. Helper builds pass
the admission mask (F3 records of the tail), so pinned and helper-owned records never refill; full
coverage (empty tail) needs no refill. The reservation has owner -2 but no resident table or inverse-index entry, so demand
continues to read the host record and can admit it elsewhere.

One immutable record copies on `DeviceContext::copy_stream`, using the existing exact fill Op.
At most one refill is in flight. At a later boundary, only after its event is ready,
`moe_expert_cache_refill_publish` installs the owner, reference counter, inverse index and expert
table entry. If demand admitted that record meanwhile, publication releases the redundant slot
instead. Refill uses separate startup-allocated source/destination columns, never demand's
fill/commit columns; every captured address remains stable. Hotter candidates occupy higher
extents, reclaimed last. Prefill, scoring and KV reclaim order that one CUDA fill by its event,
or release a mirror reservation with no CUDA fill queued. Any orphaned HIP readback drains into
staging without holding the CUDA slot or blocking the host; see
[helper mirror refill](qwen3.8-flash-next-expert-helper.md#114-mirrors-of-helper-records-in-flex-slots).
Idle refill progresses through deadline-driven control boundaries, with no polling thread. GPU
correctness, sanitizer and performance qualification of idle reclaim and background refill remain
pending.

Verification of the Op change (RTX 5090, CUDA 13.1). `ninfer_moe_expert_cache_test` compares the
complete state exactly against an independent sequential model after every admit, commit, borrow
and return, with the slot index derived from the model's owners. It covers:
- flex slots at shuffled addresses, with and without fixed slots, in both codec pools;
- 36- and 84-slot extents lent while a fixed run is lent;
- saturated and multi-window flex pools;
- a captured graph with an in-graph flex borrow and return;
- the host region checks.

That test, the fill, window and residency tests, and compute-sanitizer memcheck and racecheck all
report zero errors.

**Target integration (implemented).**
- Core: `PagedKVPool` has a third page state, withheld ([paged KV §5.5](paged-kv-cache.md#55-withheld-pages)).
  Entitlement and admission are unchanged and count withheld pages as capacity.
- `KvExpertExtents` (`runtime/kv_extents.h`) owns the geometry and the per-extent state. It is
  constructed after `State` and before `ExpertResidency`, withholds every extent while the pool is
  still idle, and hands the flex addresses to `ExpertResidency`. That constructor warm-starts all N
  slots, hottest at N - 1 (the top extent, reclaimed last).
- Every Program operation that maps pages calls `make_room` first: `open_lane` for its whole
  reservation, and `resize_lane` (used by `reuse_lane` and by the Engine adapter's retain, window
  grant and window shrink) for its growth. `make_room` borrows the lowest CacheHeld extents, the
  ones nearest the KV frontier, until the free set covers the pages. Every operation that releases
  pages (`close_lane`, `resize_lane`) calls `give_back`. It returns fully free extents, highest
  first, and always leaves one extent of free pages outside them. Without that spare, a lane that
  grows and shrinks across an extent boundary would take back and lend the same extent on every
  request, evicting its 84 records each time.
- Host-tier producers publish a per-lane composite transfer fence: each joins the lane's previous
  fence (including detached rollback-image copies) and records after that lane's submitted
  copy-stream work; RAM restore and live resume record it after their checkpoint-head copies.
  Close, retain, retained consumption, window resizing and suspension release join only their own
  lane's fence before releasing pages, so `give_back` never waits behind another lane's large tier
  restore. Closing the destination lane of a pending disk ticket cancels and drains that ticket's
  workers, state transfers and scatter events before unmapping; closing any other lane neither
  cancels that restore nor depends on its later copy-stream work. A borrow joins only the
  outstanding refill record before changing its protected reservation. Every restore orders its
  copy stream after the compute stream (`order_copy_after_compute`) once the lane is open.
- Pages stay mapped eagerly: `State::open` and `State::resize` map the whole reservation, as before,
  and only unreserved pages are lent. Lazy materialization ahead of the frontier was considered and
  not adopted. A lane's unwritten reservation is its output budget: at most the request's
  `max_tokens` (`--default-max-tokens` 8192) with RAM off, and one window of at most 8192 tokens with
  RAM on. Completion (retain) shrinks the reservation to the frontier. In the HTTP workload below
  (1024-token outputs), reserved but unwritten pages are at most 8 x 1024 tokens, 1.6% of the
  8 x 64K pool. Lazy mapping
  would add a page-taking path, and with it `make_room`, to every Forward entry point that writes KV
  (prefill, decode, verify and score, which the parity tools and tests also call directly). It would
  also interleave decode-time growth of concurrent lanes in the free set. The RAM/SSD tiers and
  `copy_prefix` then copy one run per page per plane instead of one per plane.
- The prefill streaming windows borrow fixed slots only. `Forward::borrow_windows` sizes its run from
  `slots.bytes` (F). A hand among the flex slots, or a run that would pass F - 1, starts at slot 0, the
  first fixed slots the hand reaches after it wraps. The plan's alternative, F - count, would take
  the slots the hand passed most recently, the warmest of the fixed region.
- Memory reporting: `ProgramMemory::flex_cache_bytes` and `MemorySummary::expert_cache_flex_bytes`
  report the flex slots' record bytes, which lie inside the KV payload. `expert_cache_bytes` is the
  fixed slots' own allocation. The server prints both on its KV capacity line
  (`expert-cache=<fixed>+kv-lendable=<flex>`).

**Verification (2026-11-16, RTX 5090 Gen5, CUDA 13.1, Release `sm_120a`).** Before and after are the
same tree without and with this change (`out/opus-kvflex-base`, `out/opus-kvflex`; logs and scripts
in `out/opus-kvflex-logs`).
- Exact: `ninfer_kv_cache_test` (page states), `ninfer_flash_next_kv_extents_test` (geometry at NVFP4
  244/84 and BF16 122/108; CacheHeld/KvLent transitions, pool page states and the cache's device
  owners, tables and slot index against a model), `ninfer_flash_next_expert_residency_test` (flex
  warm start), State and KV-tier tests; compute-sanitizer memcheck on the extents and residency tests
  reports no errors.
- BF16 parity 4 x 512 with a 125-page pool, whose only extent is lent at startup and taken back when
  the lane opens, gives byte-identical log-probabilities to the tree before the change; the split
  results are identical.
- Real Engine modes pass: retained, RAM, SSD and live tiers, reuse parity, DFlash program and Engine
  cases, DFlash retained, RAM and SSD tiers. The default suite (C=4 against solo), `--program-parity`
  and `--dflash-live-tiers` fail with the same first difference on the tree before the change, so
  those failures predate it (the live-tier case uses a 32-page pool, below one extent).

Expert-cache misses per K3 verify round (`lanes-trace`, 4096-token prompts, 256 rounds, NVFP4 KV):

| QSA pool | C | Fixed cache | Flex slots (lent to KV at start) | Hit rate | Miss MB/round |
|---|---|---|---|---|---|
| 524,288 | 4 | 18.14 GiB | 5.15 GiB (0.16) | 76.5% -> 84.3% | 2,246 -> 1,546 |
| 524,288 | 5 | 17.77 GiB | 5.15 GiB (0.31) | 69.5% -> 78.5% | 3,664 -> 2,635 |
| 524,288 | 6 | 17.56 GiB | 5.15 GiB (0.31) | 68.7% -> 78.5% | 4,349 -> 3,055 |
| 500,032 | 4 | 18.41 GiB | 5.00 GiB (0.31) | 77.1% -> 84.3% | 2,193 -> 1,541 |
| 600,000 | 6 | 17.00 GiB | 5.94 GiB (0.31) | 67.2% -> 78.7% | 4,550 -> 3,031 |
| 40,960 (C x 8192) | 5 | 23.23 GiB | 0.31 GiB (0.16) | 80.3% -> 80.6% | 2,287 -> 2,259 |

Public Engine lanes-bench, DFlash K3, 4096-token prompts: 500K C=4 211.8 -> 253.4 tok/s, 600K C=6
178.1 -> 235.9 tok/s (1,024 outputs per request). At the fixed 8192-token context, C=5 measures 234.4,
180.7 and 239.7 tok/s before and 208.3, 245.1 and 239.6 after (512 outputs): identical tokens and
rounds, and run-to-run spread on the shared host exceeds any difference. The trace row above shows
the cache unchanged there, because a C x 8192 pool has two extents and one is reserved.

HTTP serving (`serve_bench.py`, `--max-concurrency 8 --max-context 65536`, auto KV, DFlash
companion, waves of C requests of 1,024 tokens, mean of two waves, aggregate tok/s). The server
reports `expert-cache=17.50 GiB+kv-lendable=5.15 GiB`:

| Client C | K3 before | K3 after | Adaptive before | Adaptive after |
|---:|---:|---:|---:|---:|
| 4 | 189.0 | 290.3 (+54%) | 206.1 | 309.0 (+50%) |
| 5 | 191.1 | 291.4 (+52%) | 209.7 | 318.4 (+52%) |
| 6 | 181.3 | 271.4 (+50%) | 207.5 | 298.6 (+44%) |

## Predictive expert staging (2026-11-17)

Decode and verification rounds copy each layer's predicted non-resident experts into a VRAM
staging span while the layer's dense mixer runs, so the layer's misses read from VRAM instead of
the PCIe link. The overlay is policy-neutral: the cache state, routes, admissions and outputs are
those of the unstaged round, and a wrong prediction costs only its copy.

- **Probe.** A dummy 12-CTA fill of 5.8 MB per layer into a spare span, without consumers, cost
  +0.45 ms per round at C=5 on prompt group A and +1.05-1.1 ms at A C=4 and B C=4 and C=5.
  Nsight showed the 132 us fill ending 22 us after the route on average, so the cost was the
  overrun rather than link or SM contention; that set the go decision and the budget below.
- **Prediction.** Layer l's own router applied to layer l - 1's MoE input (`bf16_projection` on
  `moe_control`, then `moe_route`), on the fill stream as soon as that input exists. Candidates
  are the first four ranks of every token, scored by integer reciprocal-rank weights
  W_j = 360360 / (4 + j), resident experts skipped, ties to the lower id.
- **Verify padding.** `moe_route` consumes the verify round's device valid-column counts for
  both actual and predictive routing. Packed token `b * W + c` with `c >= valid_columns[b]`
  routes from row b's last valid logits, including weights and shared scale; every row has at
  least its root column valid. Padding therefore introduces no distinct experts into admission
  or staging. Admission's routed-set mask also keeps duplicate routes from incrementing lookup,
  miss, reference or eviction-frequency counters more than once per expert per layer. Staging
  still ranks by summed route-rank votes, including replicated votes. Padding expert compute
  remains active, but its outputs are discarded. Prefill and ordinary decode route unchanged.
- **Ops.** `moe_expert_cache_stage` (one CTA) places the ranked candidates greedily in the
  layer's byte budget and writes the stage column (span address or 0) and the source column
  (span address with the codec tag for a placed record, the host record otherwise).
  `moe_expert_cache_fill` with `kMoeStagingFillBlocks` = 12 CTAs copies the placed records;
  the layer's admitted misses are then filled from the source column, a device-to-device copy
  for a staged record. `moe_expert_cache_defer` merges the fill column (admitted slots) over the
  stage column into the `moe_experts` deferral, so staged misses that admit did not admit are
  read from the span. Each Op has an exact host-oracle test (random tables, codecs, budgets and
  exact-fit boundaries; real-record staging, promotion and deferral, eagerly and in a replayed
  graph), clean under memcheck, racecheck and synccheck.
- **Schedule.** Layer l's admit waits only for layer l's stage (which reads the tables admit
  changes). The staging copy for layer l waits for layer l - 1's `moe_experts`, the span's last
  reader, and precedes layer l's admitted fill on the fill stream, whose event is the deferral's
  ready event. A late copy therefore delays only the deferred experts while the resident and
  mapped ones compute. The stage column alternates by layer parity, because layer l - 1's defer
  may still read it while layer l stages. Layers 2-47 stage (layer 0 runs in spec graph A,
  layer 1 starts graph B); prefill chunks do not.
- **Budget.** Per layer (window_ns - 5000) x 46 B/ns, with the dense window measured as
  75,300 + 1,670 T ns for GDN layers and 93,000 + 1,750 T ns for QSA layers at T round tokens;
  the span is the largest budget at the widest round, funded in the activations arena before
  slot sizing, at fixed graph addresses.
- **Identity.** Same binary, staging on and off (`--expert-staging`), lanes-trace C=5 K3,
  48 rounds: routes, counters and the final owner, referenced, CLOCK-hand and frequency state
  identical. Every bench below produced identical tokens to its base.
- **Device timeline** (nsys, C=5 K3, 96 outputs, per staged layer, window plus route-to-admit
  plus admit-to-merge): prompt group A 1,027.4 -> 971.9 us, group B 1,019.7 -> 962.6 us
  (about -2.6 ms per round on each). The 12-CTA copy takes 91 us at the median and ends before
  the layer routes (median lateness 0); the dense window grows 7-8 us per layer.
- **Lanes bench** (fixed K3, 4096-token prompts, 512 outputs, prompt offset 0 = A and 8 = B,
  alternating base and staged builds on the shared host). C=5 only, four pairs per group,
  median ms per round: A 60.92 -> 57.37, B 63.96 -> 59.07. An earlier three-pair sweep over
  C = 1, 4, 5, 6 (mean paired delta): A C=1 -0.54, C=4 -2.34, C=5 -5.59, C=6 -7.17; B C=1
  -0.09, while B C=4-6 were dominated by runs whose every C rose 8-12 ms together (host
  interference) and are inconclusive. C=1 does not regress, so staging stays enabled there.
  At the default per-batch K table (K2 at C=5, `--adaptive-draft`), one pair per group:
  A 59.72 -> 46.34, B 51.13 -> 50.06 ms per round, identical tokens and rounds; single pairs on
  this host bound the sign, not the size.
- **Rejected variants.** Admit waiting for the staging copy, with `moe_experts` reading the
  source column as its expert table, puts the copy on the critical path whenever it overruns the
  window: two alternating C=5 pairs per group measured A -0.46 and +2.35, B +1.14 and -1.62 ms
  per round, against -2.2 (A) and -2.8 (B) for the deferral design in the same session. A
  high-priority fill stream and a separate predictor stream changed nothing measurable.

## Levers against the baseline

- Prefill below 4K: fewer expert bytes at equal quality (0e), a larger expert cache (NVFP4 KV,
  smaller workspaces), and streaming overlapped layer by layer; Gen5 would halve the transfer.
- Prefill above 4K: tensor-core expert GEMMs on the chosen format instead of IQ3_S grid
  decoding.
- Decode: drafter acceptance from the BF16 selector codebook and NVFP4 matrices instead of
  Q4_0 throughout; verification and concurrent requests batched in one round, which Strata
  does not do with DFlash2.

## Measured quality (study harness, EVAL 16x2048 tokens, KL against BF16)

| Variant | Mean KL | Top-1 agreement | PPL |
|---|---|---|---|
| BF16 (independent copy) | 0 | 100% | 4.845 |
| IQ3_S GSQ-RCO experts (3.33 bpw) | 0.141 | 88.8% | 4.880 |
| NVFP4 round-to-nearest experts (4.5 bpw) | 0.090 | 91.4% | 4.930 |
| int8 n-gram table, BF16 experts | 0.029 | 95.9% | 4.876 |
| n-gram rows + 0.01% / 0.1% Gaussian noise | 0.027 / 0.027 | 95.9% / 96.0% | 4.842 / 4.878 |
| n-gram rows through FP16 and back | 0.028 | 96.0% | 4.875 |
| n-gram rows through an identity transform | 0 | 100% | 4.845 |
| NVFP4 round-to-nearest shared experts, BF16 routed experts | 0.050 | 93.7% | 4.828 |
| HC down/up FP8 rows RTN / NVFP4 RTN | 0.039 / 0.132 | 95.1 / 89.5% | 4.808 / 5.094 |
| NVFP4 RTN dense, GDN in / GDN out / attention in / attention out (each alone) | 0.076 / 0.085 / 0.055 / 0.134 | 92.6 / 91.7 / 93.4 / 88.9% | 4.731 / 4.781 / 4.873 / 4.924 |
| NVFP4 RTN dense, all four families | 0.183 | 86.8% | 4.956 |
| FP8 row-scaled dense, all four families | 0.061 | 93.3% | 4.884 |
| FP8 row-scaled head / embedding | 0.029 / 0.033 | 95.2 / 95.6% | 4.877 / 4.849 |
| BF16 residual streams (block outputs and every update rounded to BF16), BF16 experts | 0.027 | 95.8% | 4.820 |

Any perturbation, however small, costs about 0.027 KL on this set: top-10-of-512 routing flips
cascade through 48 layers. That floor is included in every number above, the int8 n-gram table
costs nothing beyond it (kept), BF16 residual streams cost nothing beyond it either (the HC
Ops keep BF16 residuals), and KL differences below about 0.01 need paired per-sequence
intervals before they decide anything.

**Standard served NIAH KV check (2026-11-15).** The existing `out/flashnext-engine` server binary,
`f3-fp8-nvfp4`, RTX 5090 / PCIe Gen5 / CUDA 13.1, C=1, context and KV capacity 262144,
passed the standard 27B battery with both KV formats. Fixtures and exact-answer scoring use
`tools/bench/make_niah_positions.py` and `run_niah_check.py`, at start/q25/mid/q75/end;
thinking and prefix reuse are off. Multi-key means one target among 32 distractors.

| KV | Standard 8K/32K/64K/128K, greedy | Multi-key 8K/32K/64K/128K, greedy | Multi-key 8K/32K/64K/128K, p-less T=1.5 seeds 1-2 | Standard + multi-key 240K, greedy | Standard + multi-key 260K, greedy | Total |
|---|---|---|---|---|---|---|
| NVFP4 | 20/20 | 20/20 | 40/40 | 10/10 | 10/10 | 100/100 |
| BF16 | 20/20 | 20/20 | 40/40 | 10/10 | 10/10 | 100/100 |

The 260K prompts contain 260094 standard / 261131 multi-key tokens. The default selection
budget stays at 512 four-token blocks (2048 tokens plus the partial tail) at every length.
That standard panel had no failures, so its budget was not varied. **Keep NVFP4 KV as the default:** the short-panel
KL increase did not cause a retrieval failure here, while NVFP4 retains its memory advantage.
This qualifies the fixed-needle, B=1 battery on the preserved executable, not general task quality.
Standard greedy prefill medians over five positions at 128K/240K/260K were
19.364/35.565/39.013 s for NVFP4 and 19.415/36.757/40.138 s for BF16. Full per-position tables,
prompt files, telemetry, and timing ranges are in `out/sol/needle/REPORT.md` and its adjacent files.
No runtime code was changed or rebuilt for this check.

**Hard RULER-style follow-up (2026-11-15).** The same executable ran five layouts per suite
at 32K/128K/260K, greedy, thinking off, 192 output tokens, strict complete JSON answers with
no extras. The existing generator/scorer support six-value retrieval, four-query binding,
four interleaved six-variable assignment chains, global top-three word aggregation, and a
prose-style archive-code fact; answer metadata is outside the messages. Flash-Next used the
default 512 blocks. The 27B full-attention control used the specified production NVFP4-shell,
BF16-codebook DFlash2 artifact and the historical adaptive K5 baseline settings.

| Model / KV | Multi-value | Multi-query | Tracking 32K / 128K / 260K | Aggregation | Prose needle |
|---|---|---|---|---|---|
| Flash-Next / NVFP4 | 15/15 | 15/15 | 0/5 / 0/5 / 1/5 | 15/15 | 15/15 |
| Flash-Next / BF16 | 15/15 | 15/15 | 0/5 / 0/5 / 0/5 | 15/15 | 15/15 |
| 27B / NVFP4 | 14/15 | 15/15 | 0/5 / 0/5 / 0/5 | 15/15 | 15/15 |

The 27B multi-value miss was one omitted value at 260K/start; its standard battery passed
100/100. Replaying every failed Flash-Next case once at 1024 blocks recovered 1/14 NVFP4
and 0/15 BF16 cases. These are failure-selected probes, not full 1024-budget qualifications.
Tracking failures are not isolated to QSA or KV precision: all 15 control tracking answers
were valid, normally stopped JSON with wrong/missing/extra variables. Some Flash-Next failures
instead emitted invalid/duplicate answers or exhausted the output allowance. **Retain NVFP4
as the KV default:** BF16 did not fix any failed NVFP4 case. The standard needle success does
not establish general long-context reasoning quality. Full per-model/format/suite/length tables,
all failure prompts and answers, and the 354-request verification are in
`out/sol/needle/ruler/REPORT.md`; no runtime code was changed or rebuilt.

## Long-context selection budget

The checkpoint's QSA indexer selects 2048 tokens (512 blocks of 4) plus the current tail block.
Another engine's paired measurement on this model (peonist-ai/halogen-flash-server issue 57,
2026-11) found the default budget confabulates retrievals that a wider one finds: at 16K-32K
needle depths, 94/96 at 2048, 95/96 at 4096 and 96/96 at 8192 tokens. Their cost was prefill
-4.5% to -6.7% and decode about -2% at 4096, and prefill -19% and speculative decode about -10%
at 8192. Perplexity changed by less than 1%. Consequences here:

- The selection budget is a startup setting (2048 to 8192 tokens, whole blocks), not a kernel
  constant. The delivered default remains 512 blocks (2048 tokens): both KV formats passed
  the standard served 8K-260K NIAH battery. The hard tracking failure probes at 1024 blocks
  recovered only 1/14 NVFP4 and 0/15 BF16 cases and do not qualify a globally wider replacement.
- Teacher-forced KL on sequences of at most 2048 tokens never engages selection, so it cannot
  see quantization damage to block selection. The quality bar adds a needle retrieval battery at
  8K-32K depths for the KV format and the final engine, at each budget considered.
- The indexer projections and its key cache stay BF16.
- GPTQ is used only for the routed experts. The R9700 Qwen3.8-27B build
  (`/ssdpool2nvme/local_llm/ninfer-amd-r9700/docs/maintainer/qwen3.8-27b-artifact.md`) found
  GPTQ on attention query/key projections failing 8K multi-key needle retrieval in 5 of 10 runs,
  kept them independently rounded, and protected early attention layers in FP8/BF16; GPTQ fits
  the calibration distribution in ways teacher-forced KL at 2K cannot see. Here: QSA query/key
  and indexer projections are never GPTQ-rounded, attention-layer protection is decided by the
  needle battery, and the battery compares the GPTQ expert store against round-to-nearest
  experts and IQ3_S, not only the KV format and the final engine.
- The expert GPTQ used 32 calibration windows and damping 0.01 x mean diagonal; the R9700
  build chose 0.1 (0.3 for MLP down) on held-out data with 128 windows. A damping and
  calibration-size sweep on the HOLDOUT panel is a cheap quality lever.

## Open decisions

- **Follow-up inherited from FX1 (`fdfe442b2`):** retained-lane reclaim can block despite
  `may_block=false`. In merge `cddf6e0a1`, `src/runtime/engine/concurrent_executor.h:2143`
  requests non-blocking reclaim, but `src/targets/qwen4/impl/engine/kv_tiers_impl.h:34`
  selects `CaptureSnapshot::ComputeStream`. An unpacked retained image reaches
  `src/targets/qwen4/impl/engine/engine_program_impl.h:556,737`, which synchronizes the
  compute stream after the snapshot D2H copy. A request that needs pages from a just-retained
  long conversation can delay another request that is ready to decode. Use a fenced
  asynchronous snapshot when peers can run and verify that the source stays retained until
  the copy settles. This integration intentionally leaves the FX1 behavior unchanged.

- Sampling: Flash-Next uses the shared `ops::sample` and speculative-round Ops, so with Engine
  integration it inherits the product default (p-less truncation at temperature 1.5, the
  thinking repetition exit, `--no-p-less-sampling` opt-out, DFlash2 p-less verification and
  draft-temperature calibration). The 1.5 default and the p-less constants were measured on the
  27B; the Flash-Next task check confirms or retunes the default temperature.

- Dense weights, decided 2026-11-14 by the dense-format study
  (`/home/battlefront/ai/study/results/dense/REPORT.md`, payloads `quant/dense`, 831 validated
  records): recipe `fallback_mid` — GDN in/out FP8 rows (GPTQ), attention in NVFP4 with MSE
  scales (q/gate and k round-to-nearest, v GPTQ), attention out FP8 rows (GPTQ), shared expert
  NVFP4 (GPTQ + MSE), head FP8 rows (GPTQ), embedding and PLE projections BF16, controls/HC/
  indexer/router BF16 (HC down/up FP8 rows GPTQ, below), per-matrix damping as stored. Whole-model KL against BF16 versus
  Strata's whole GGUF: EVAL 0.131 vs 0.147, HOLDOUT 0.107 vs 0.116 (paired interval crosses
  zero; reused panel), fresh confirmation 0.090 vs 0.104 (paired [-0.022, -0.006]). It reads
  4.80 GB per decode token (dense + shared + head + BF16 controls). Attention-in is stored as one
  NVFP4 parent per QSA layer with a single global divisor (the engine's format; the study's
  per-part globals could not be ingested exactly), regenerated by the study
  (`results/dense/ATTN_PARENT.md`, `quant/dense/attn_parent/`); with it the whole recipe measures
  EVAL 0.1288 vs whole GGUF 0.1468 (paired [-0.038, -0.002]) and confirmation 0.0883 vs 0.1043
  (paired [-0.027, -0.006]). The first EVAL-selected
  all-NVFP4 recipe (3.53 GB per token) failed HOLDOUT and is not used. The BF16 embedding is
  placed in mapped host memory (one 5 KB row per token over PCIe, as the R9700 build does) so
  it costs no VRAM.
- Always-read bytes per decode token in the final artifact (`qwen3.8-flash-next/f3-fp8-nvfp4`,
  55.75 GB): FP8 GDN input 1.51 GB and output 0.57 GB, FP8 hyper-connections 0.65 GB, FP8 head
  0.64 GB, NVFP4 attention input 0.23 GB, FP8 attention output 0.19 GB, NVFP4 shared experts
  0.13 GB, MoE control 0.13 GB, PLE projections 0.07 GB, plus small controls: about 4.17 GB,
  2.5 ms per step at the DRAM roof. The FP8 `hyper_connection_read` (16-read distinct-weight chain,
  Gen5) takes 8.19 us per read at T=1 (SIMT), and with the small-T Tensor Core route (admitted by
  `tools.kdev` `profiled_new_family`; up MMA from T=2, down MMA from T=3) 8.83 / 9.34 / 9.73 /
  9.86 / 10.37 / 13.70 / 15.36 us at T = 2 / 3 / 4 / 6 / 8 / 12 / 16, against 9.09 / 10.37 /
  11.65 / 13.57 / 17.02 / 19.20 / 21.38 us for SIMT; prefill uses the T >= 160 hi+lo BF16
  Tensor Core route (785 us per read at T=4096). HC down/up (`results/dense/HC.md`, records `quant/dense/hc/`, 194
  validated): alone with everything else BF16, FP8 RTN costs 0.039 and NVFP4 RTN 0.132
  (rejected); on top of the chosen recipe, FP8 GPTQ HC measures EVAL 0.1299 and confirmation
  0.0892 (paired vs whole GGUF [-0.025, -0.006]) against 0.1288 / 0.0883 with BF16 HC, so the
  recipe adopts FP8-row GPTQ HC down/up (hc_norm and block_inject stay BF16): 4.16 GB read per
  decode token instead of 4.80.
