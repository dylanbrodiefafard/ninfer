# DeepSeek-V4.1-Flash 1214: quantization-damage record

This is the DeepSeek-V4.1-Flash 1214 instance of
[`docs/maintainer/quantization-damage.md`](../docs/maintainer/quantization-damage.md): what
each step found, what was decided, and what is still open. Calibration data is private and is
never quoted here; all numbers are aggregates. Times are US Central.

## Target and constraints

- 40 layers, hidden 5,120, 384 routed experts per layer (top-6) plus one shared expert,
  Engram n-gram memory at layers 1 and 14.
- Source formats: routed experts MXFP4 (E2M1 with an E8M0 scale per 32, about 18.4 MiB per
  expert); attention and shared experts FP8; router, norms, indexer and compressor BF16;
  hyper-connections and attention sinks FP32.
- Device budget: 96 GB across one RTX 5090 and two R9700 helpers. The shipped builds keep 192
  of 384 routed experts per layer.
- Shipped builds:
  - **1017:** ISTA-DASLab GSQ-RCO Coder.
  - **cal1:** 1214 quantized with our calibration through the llama.cpp quantizer.
  - **Shared codec map** (identical in both):
    - routed down IQ1_M in 28 layers, IQ2_XXS in 8, IQ2_XS in 4;
    - routed gate/up IQ1_M in 16 layers, IQ2_XXS in 17, IQ2_XS in 7;
    - Q5_K for the shared experts, output head, token embedding, attention output and q_b;
    - Q8_0 for attention kv and q_a;
    - BF16 for the router, indexer and compressor;
    - F32 for norms, sinks and hyper-connections.
- Data identity: the hosted DeepSeek flash API serves full 1214. All Fire Emblem decompilation
  transcripts are hosted 1017. The private alias served 1017 from 2026-12-14 09:15 and cal1 from
  2026-12-18 09:30. Opus-written rows are excluded from scoring.

## Problem

- 1017 and cal1 loop, fail to stop, or keep deliberating after their answer.
- A replay of one real request (2026-12-18, 94 vs 90 samples, p-less T 1.0) showed cal1 failing
  the turn-control decision after closing its reasoning: 10 failures vs 1017's 0 (McNemar
  p = 0.004).
  - 9 of the 10 ran to the 32k length cap; 1 wrote visible post-answer deliberation.
  - Tool-call finishes: 8 vs 21.
- The loop panel had cal1 at 0/9 and 1017 at 2/9.
- Usage-ranked selection never scored turn-control rows. 0 of the KL rows targeted
  end-of-turn.

## Step 1: formats and baseline (2026-12-17)

- Damage on assistant-generated positions:
  - pruning (1214 keep): 0.035 nats, top-1 94.9%;
  - quantization (cal1) adds 0.043 nats, top-1 93.9%.
- Quantization error sits in the routed experts: relative RMSE 0.27–0.33, max 0.44. Every
  other class is at or below 0.07.
- **Decision:** routed experts are natively MXFP4, so protected experts are stored as source
  MXFP4 records, which is exactly lossless. No Q8/BF16 or NVFP4 conversion. The 5090 runs MXFP4
  natively; NVFP4 is larger per weight; the R9700 has no FP4 hardware.

## Step 2: super experts

- **Initial blind spot:** the turn-control selector scored only rows it owned, which excluded
  the first token. Fixed by an unowned-row screen, with all nominations sent to ablation.
- **Nomination:** 52 distinct (layer, expert) candidates, 22 of them on the first token. They
  mostly write residual channel 2455. One first-token chain expert per layer from L15 to L35.
- **Ablation** (full 1214, 14 holdout entries, 2,962 rows; done 2026-12-18 21:56). First-token
  peak on channel 2455:

  | Layer | Full | Minus the 52 | Random control | Exposure control | cal1 |
  |---|---:|---:|---:|---:|---:|
  | 20 | 39,936 | 2,752 | — | — | 10,304 |
  | 25 | 139,264 | 2,848 | — | — | 58,880 |
  | 39 | 235,520 | 5,728 | 235,520 | 238,592 | 94,208 |

  The controls leave the peak intact, so all 52 are confirmed. A second scan over diverse
  inputs (2026-12-18 22:24) found the same chain.
- **Shipped builds:**
  - 1017 and cal1 each miss 21 of the 52; 13 are missing from both.
  - Of the 22 first-token experts, 1017 kept 13 and cal1 kept 10.
  - cal1's peak matches the full model through L19 and then drops about 4× at L20, where e180
    is missing.
- **Decision:** all 52 are protected as source MXFP4.

## Step 3: super weights (2026-12-19 01:15)

- The 207 protected records are bit-exact against the source.
- **Shared experts:** Q5_K loses at most 0.9% on their outlier weights. No change.
- **Attention output projections:** scanned; none flagged.
- **Clipped carriers on channel 2455:** four unprotected routed experts carry outlier weights that
  IQ2 clips:

  | Expert | Evidence | Worst error |
  |---|---|---:|
  | L8 / E237 | earliest first-token contributor, 10 tied peaks | 31% |
  | L10 / E102 | early first-token contributor | 22% |
  | L10 / E278 | early first-token contributor | 8% |
  | L39 / E182 | late, ordinary tokens, outside the causal 52 | 43% |

- **Decision (user, 01:24):** protect all four as source MXFP4 in candidate 2, about 75 MB.
  Protection is cheaper than an ablation test.

## Step 4: turn-control experts

- Collected on full 1214 over 3 sealed sweeps (466,672 / 481,962 / 398,980 rows), with
  bootstrap agreement between the audited halves.
- The selector added 70 protected experts to cal1's keep.
- Turn-control rows are included in the importance matrix with explicit weight.
- With the super experts this makes 207 source-MXFP4 records in candidate 1.

## Step 5: keep and codec map

- **Candidate 1** (run max-1214-protected-01, pack PASS 2026-12-19 01:11):
  - the cal1 192 core, the 207 protected records, and S-fill extras within a 16.35 GB budget;
  - 1,702 extra records, widths up to 297 per layer, 9,382 kept layer–expert pairs;
  - 93.5 GB superset artifact.
  - Kept as the fallback.
- **Candidate 2** (run max-1214-protected-02, the release candidate):
  - candidate 1 plus the four super-weight carriers, for 211 records;
  - drops the four lowest-value extras to fit the budget. One of them (L17/E342) fired on 1 of 601
    turn-control rows and on 7,200 ordinary rows; that was accepted.
  - Step 1 collection reruns because the routing changed.
- **Decision (user, 2026-12-18 23:41):** keep the protected experts as source MXFP4 for this
  build. Revisit quantizing them only after production shows no loop, stop or post-answer
  failures, and then as a measured A/B.

## Step 6: small tensors

| Item | Status |
|---|---|
| Token embedding | Decision (user, 2026-12-19 01:45): exact source BF16 in candidate 2 (+0.87 GB host RAM, no VRAM, no speed cost); needs binder support for a BF16 embedding (in progress) |
| Output head special-token rows | Byte-trade arm B-special: the 16 control-token rows in the head and the embedding at exact BF16 (210 KiB), rest Q5_K; reviewed, queued after the B-head arm |
| Attention output | scanned, none flagged |
| Shared experts | Q5_K adequate on the scan; arm A-shared (Q8_0) measures it |
| Norms, router, sinks, hyper-connections, indexer, compressor | already source precision |
| Engram (IQ4_NL) | FP8 vs IQ4_NL A/B queued after the byte-trade arms; needs the FP8 table (about 200 GB) |
| Sink-token KV precision | dropped: DeepSeek KV uses the model-defined format (`--kv-dtype` selects nothing); attention sinks are FP32 |

## Step 7: byte-trade study

Arms, all paired against full 1214 with the null arm as the noise floor, scored on all rows and
separately on turn-control rows:

- null;
- A-shared: shared experts at Q8_0, +0.53 GB;
- B-head: output head at Q8_0, +0.25 GB;
- B-special: special-token rows only;
- then the routed-matrix promotion arms.

The null arm is running (2026-12-19).

## Step 8: gates

**Production sampler** (user, 2026-12-18 21:26): DeepSeek's official preset, T 1.0 and top-p 1.0
(`--no-p-less-sampling`). Every sampled gate uses it for both arms.

**Order** (user, 2026-12-19 00:43): step 3 correctness, then the 4b incident screen, then 4a
quality. Speed reports, and blocks only below 0.5×.

| Gate | Content | Status (candidate 2) |
|---|---|---|
| Step 3 | admission, speed sentinel, numerics, served smoke; seals artifact, server and image | pending |
| 4b | one-host ABBA incident screen against cal1: 100 paired seeds + 9 loop trials | pending |
| 4a | per-layer first-token peak within 10% of full; protected damage screen; paired KL vs cal1 on coding and decomp, Opus rows masked | pending |

## Open items

- Fantasy Life hosted-1214 holdout coverage check. Intake done: 127 runs, 89 functions, no
  overlap with calibration or evaluation. The full 51 M-token replay would take 7.4 GPU days, so
  it runs as a stratified sample (user, 2026-12-19): all 89 functions and all 60,937
  turn-control rows, about 1.5 M tokens, after candidate 2's gates.
- Engram FP8 A/B.
- Incident teacher-forced diagnostic: full vs cal1 unquantized vs cal1 quantized.
- Per-turn producer labels at the next data intake.
- Decomp KL reported separately for Fantasy Life (1214) and Fire Emblem (1017).
