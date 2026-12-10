# Handoff: Flash-Next checks for the `qwen4-35b-a3b` branch (2026-12-06)

The `qwen4-35b-a3b` branch adds the Qwen4-35B-A3B identity by moving Flash-Next's runtime into a
shared Qwen4-family runtime and changing several Ops and the speculation policy that Flash-Next
also runs. The machine it was developed on has no Flash-Next artifact and builds without HIP, so
none of the Flash-Next changes below have run on the real model. This file lists what to run
before the branch merges into `experimental`, and how to judge it. Delete it once the results are
recorded.

- Branch `qwen4-35b-a3b` on `fork`; base `7f1cb81c0` (`fork/experimental`).
- Contract: AGENTS.md (the Flash-Next paragraphs are unchanged in intent);
  `plans/qwen4-35b-a3b.md` §9.4 (extraction), §9.7d–§9.7e (tap and picker), §9.10–§9.15.

## What changed that Flash-Next runs

1. **Runtime move** (`187ea684d`, `ff5ad820a`, `5c56f9a5a`): the Program, Forward, State, DFlash,
   Engine adapter and KV tiers moved from `src/targets/qwen3_8_flash_next/impl/` to
   `src/targets/qwen4/impl/`, compiled per leaf. At the time, the S4 gate showed Flash-Next greedy
   output and continuation tests bitwise identical (§9.4). Everything below came later.
2. **Speculation policy** (`27031ab6d`, `fc735d840`): the shared online draft-width picker
   (`src/runtime/generation/adaptive_draft.h`) replaced Flash-Next's static speculation tables and
   step-down windows. Primary-only dispatch uses the FX1 compact-batch arms without online
   switching: K3 at C1–C2, K2 at C3–C5 and K1 at C6–C12. With the helper the online picker has a
   K7 ceiling at compact C1–C2 and K5 at C3–C12. It uses FX1 timing and hazard priors, uniform
   drafting-arm probes for pooled hazards, adjacent probes for timing only, and a correction for
   expert-tail misses. Live resume preserves all evidence. A helper request gets
   one quarter of the preceding turn's hazard evidence only when it appends at the committed
   frontier in VRAM/RAM/SSD with the same sampling law; draft temperature resets on every turn. The round-time model and
   absolute hazard units (`plans/qwen4-35b-a3b.md` §9.17) apply to Flash-Next too. Observations
   submitted during KV copies are excluded from the time model, including direct SSD spills and
   cancelled or failed copy holds whose fences have not settled. Clean K0 replays are eligible. DFlash images and SSD fingerprints carry a schema tag; move
   older DFlash SSD caches aside before starting this build. Never measured on Flash-Next.
3. **DFlash2 feature tap** (`27031ab6d`): now a per-leaf choice (`dflash_feature_tap` in
   `src/targets/<leaf>/impl/geometry.h`). Flash-Next keeps `StreamMean`, its behaviour before the
   branch. Qwen4-35B-A3B's drafter turned out to be trained on `NextMixerRead`, layer L+1's
   hyper-connection read: greedy K7 acceptance went from 3.36 to 4.39 tokens per round (§9.7d).
   Whether Flash-Next's drafter was also trained on that tap is unknown; nothing public says.
4. **Shared Op route changes**, each oracle-tested and sanitizer-clean on this machine at Qwen4
   shapes: `cfdba5bd7` (bf16_projection small-T route up to T = 512), `05b3ede03`
   (hyper-connection small-T read through 287 tokens), `4273da1ed` (sliced small-T FP8 mixer
   output), `33eb328f0` (value-only warp top-k in `moe_route`, exact tie fallback). `095ef5b75`
   (the `moe_experts` decode route for at most four tokens) is Qwen4-35B-A3B only; Flash-Next keeps
   its path. Any route Flash-Next's shapes now take differently can change its output bits.
5. **Memory planning** (`7f6245fae`): `Forward::device_bytes`, `Dflash::device_bytes` and
   `State::device_bytes` take explicit lane counts and capacities, and Forward checks the captured
   graph count against `Forward::graph_count`. Flash-Next's automatic pool rule is unchanged.
6. **HIP helper code** was not compiled here (`NINFER_ENABLE_HIP_EXPERT_HELPER=OFF`), so a HIP
   build of this branch is its first compile since the move.

Verified here: the fast unit suite (including every `ninfer_flash_next_*` unit test), clang-tidy
on the non-HIP configuration, and the full suite with the Qwen4-35B-A3B and Qwen3.8-27B
real artifacts: 234 tests, every one passed except the 16 that need the Flash-Next artifact
(`plans/qwen4-35b-a3b.md`, Section 9.16).

## Checks, in order

1. **Build with HIP** (`-DNINFER_ENABLE_HIP_EXPERT_HELPER=ON`) and run
   `./scripts/run-clang-tidy.py --changed 7f1cb81c0` in that build. Pass: it builds with
   `-Werror` and clang-tidy reports nothing on the helper sources.
2. **Real-artifact suites.** With `NINFER_QWEN3_8_FLASH_NEXT_WEIGHTS` and
   `NINFER_QWEN3_8_FLASH_NEXT_NGRAM_TABLE` set (or in `models/weights.env`), run
   `./scripts/run-unit-tests.sh --real`. That covers `ninfer_qwen3_8_flash_next_engine_real_test`,
   `..._program_parity_real_test`, the mode tests (`retained`, `reuse-parity`, `gdn-deferral`,
   `gdn-deferral-engine`, `ram-tiers`, `disk-tiers`, `live-tiers`, `oversize-tiers`,
   `dflash-masks`, `dflash-mask-program`, `--dflash-reuse-calibration`, `idle-timeout`,
   `idle-headroom`, `flex-refill`) and
   `ninfer_artifact_direct_stream_real_test`, plus the helper tests with the R9700 present. Pass:
   all pass.
3. **Output against the base.** Build `7f1cb81c0` beside the branch and compare greedy outputs,
   with the helper off and on, on a fixed prompt set: C1 and C4, plain decode and fixed-K DFlash2.
   Expect identity, except where a shape now takes a route item 4 changed. Report the first
   divergence of each prompt and the Op responsible; an unexplained divergence is a bug.
4. **Speed against the base**, product defaults (adaptive DFlash2, NVFP4 KV), with the same
   build pair, run alternately in one session (runs across sessions drift by 1–2%). Measure C1,
   C4, C8 and C12 with the primary alone, and C1, C2 and C4 with the helper, on prose and code.
   Follow the [picker runbook](../tools/bench/flash_next_qualification/runbook-picker.txt): score
   published tokens per valid full-batch device time and use same-arm full-walk acceptance as a
   content control. A consistent loss beyond repeat spread, or an inconclusive cell, blocks
   qualification. Report arm choices and round times for slow cells.
5. **Feature tap A/B.** Set Flash-Next's `dflash_feature_tap` to `NextMixerRead`, rebuild, and run
   greedy fixed K3 on chat prompts with thinking on, both taps, paired per prompt, with a check
   that the two output texts are identical. The Qwen4 experiment (§9.7d) is the template. If
   `NextMixerRead` raises acceptance, keep it, update AGENTS.md and the Flash-Next docs, and add a
   threshold to `dflash-acceptance` for this leaf. If not, record the result so the question
   stays closed.
6. **Startup memory.** Start `ninfer-serve` at C1, C8 and C12 with the primary alone and with the
   helper. Compare the KV capacity line (pool, expert cache, graphs, free memory) with the base
   build. Pass: same pool and expert cache, and startup does not fail the graph-count check.

## Reporting

Record results in `docs/maintainer/qwen3.8-flash-next-plan.md` (measurements) or as findings on
the branch, then delete this file. Merging into `experimental` waits on checks 1–4; 5 and 6 can
follow.
