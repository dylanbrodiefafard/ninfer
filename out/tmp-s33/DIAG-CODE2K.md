# S33 code2k: bounded-replay quality miss

**Verdict:** The saved state points to sensitivity to the intended decoder SWA truncation, not a
2K-specific scheduling bug or a single greedy flip. This is a real quality miss on this prompt,
not evidence of a general 2K length effect. Keep pair replay opt-in and unqualified.

## Where it starts

I recomputed KL(full‖replay) from the saved logits in `gpu/run/quality/` and checked both
`.inputs.json` files against the panel and the full arm's first 31 greedy IDs. The inputs are
identical, including after every flip. Rows below are zero-based; the logit position is
`2047 + row`, and the logit predicts the token at the next position. Quotes show literal tokens.

| Row / logit position | Input | Full → replay top-1 | KL (nats) |
|---|---|---|---:|
| 0 / 2047 | newline | `361` (three spaces), both | 0.00000217 |
| 1 / 2048 | `361` | `16786` (` """` + newline), both | 0.02204 |
| 3 / 2050 | `361` | `1823` (` #`), both; its probability falls from 96.3% to 67.7% | 0.26766 |
| 20 / 2067 | `361` | `3083` (` results`) → `1823` (` #`) | 1.20618 |
| 28 / 2075 | `528` (seven spaces) | `20584` (` ["`) → `582` (` "`), tied in replay | 0.04426 |
| 29 / 2076 | `20584` (` ["`) | `17` (`/`) → `78` (`l`) | 0.24200 |

The first clear shift is at the first decode row (1); the first large shift is at row 3.
Mean KL is already 0.0821 before the first flip, and is 0.0624 even omitting all three flip
rows (gate: 0.025). At row 20 replay prefers ` #` over ` results` by 3.375 logits. Row 29
actually consumes ` ["`, not replay's alternative from row 28.

## Why this panel, not code4k

- Both are cold, unsplit Program appends (`step_panel`, no Engine system-prefix boundary or turn
  checkpoint): one 2,048- or 4,096-column encoder sub-chunk, then a **separate** 128-column decoder
  DMA round. Exactly 4,096 is still one encoder sub-chunk. The tail starts at position 1920 or
  3968, respectively; both have the same window size and ring-wrap alignment.
- In `Forward::run` (`src/targets/deepseek_v4_1_flash/impl/runtime/forward.cpp`), decoder replay
  sets `SwaHistory::Truncated`. At tail offset `i`, the decoder cannot read the `127 − i` old
  local rows that a full 128-token SWA window could see. The last query sees a whole window, but
  its higher-layer keys and values already reflect the truncated computation. Decode reads those
  committed rings. In **both** panels, layer-20 compressed rows, index keys and scales are
  byte-identical to full; so are all 128 layer-20 SWA rows. Layer 21 matches only on the final
  tail row, exactly where layer 20's window first becomes whole. Layers 22–39 differ throughout.
  DSpark rings differ too (they come from replayed layers 37–39), but `step_panel` calls plain
  `Program::decode`, which writes draft features without reading the drafter.
- The panels change content as well as length: code2k ends inside an `_aix_support.py` docstring;
  code4k ends in `aifc.py` comments. The full arm's mean top-1 probability is 88.6% vs 99.8%,
  respectively. Code4k actually has *larger* mean decoded SWA-row error in each of the last four
  decoder layers, yet logit KL is only 0.000126. That supports content-dependent readout
  sensitivity, not more severe truncation at 2K.

## S20 and what to gate next

`plans/deepseek-v4.1-flash.md` §4.3/§8.4 describes the same approximation and the S20 gate, not
its results. In the archived S20 `out/tmp-s20/q/` one-helper static runs, the nominal 2K panels
(1,486/1,480 tokens) agree on 158/160 and 157/160 top-1s; the nominal 4K panels (4,007/2,825)
agree on 154/160 and 158/160. The archive retains those token files, not the continuation logits.
The archived `speed/` ABBA warm-up does retain first logits: 1,486-token KL is 0.000565 vs
0.00134 at 4,007 tokens, with the same top-1 in each comparison. Different prompts and placement,
so this counters a universal short-length penalty but does not clear the S33 pair.

**Discriminating test:** On the same static pair and forced history, extend the split-tail test
in `tests/targets/deepseek_v4_1_flash/test_prefill_replay_real.cpp` with code2k at chunk widths
4,096 and 1,984 (tail kept in one vs two chunks). Compare live state and all 32 rows to a
same-placement full-width control that clamps *only* decoder tail SWA to 1920, and to regular
full. Reproducing the divergence with the clamp isolates the approximation; a discrepancy tied
to the split instead points to `Program::prefill_step`'s `ReplayKeep` offsets or the span-local
DMA rounds in `Program::run_prefill_round`. The existing `split4146` CPU state comparison is
not a clean oracle pass: six layer-20 main rows exceed its FP8 envelope in **both** arms, with
identical bytes between the arms. That is a separate baseline discrepancy, not a code2k cause.

**Proposed guardrail:** If enabling pair replay before broader qualification, use full forward
for logical appends shorter than 4,096 tokens (including cold appends); choose at append entry,
not by the remaining sub-chunk length. This adds no approximation to the incoming lane state.
Treat 4,096 as provisional: qualify it on matched short/long suffixes and more than one prompt
per length with the same teacher-forced quality gate. No build or GPU execution was needed for
this diagnosis.
