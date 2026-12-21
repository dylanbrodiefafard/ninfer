# PM6: teacher-forced localization of reasoning loops

**Window:** Monday 2026-12-21, 05:15–08:50 CST, with an 08:55 watchdog deadline and
09:00 handoff. Do not start GPU work before 05:15. The driver takes `/tmp/ninfer-gpu-queue.lock`
and `/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock` in W0's order, checks five seconds
of 5090 idleness and 45 GiB available host RAM, and requires nice −5. Only the RTX 5090 runs;
the source reference does not use the R9700s. The worktree is not a CUDA build dependency.

## Panel and run order

The private manifests are in `analysis/pm6/c{6,7,8}/panel.json` under the multictx root. Each
pairs two of the screen's first eligible draws (not later same-seed redraws) from the same B
arm and context, one visible reasoning loop and one no-loop/no-recovery control at the same
reasoning-token depth. The anchor is the token containing the start of the second occurrence
in the first witnessed S37 line run or paragraph recurrence in the **initial** reasoning segment.
The 32 next-token targets end at that token; the remaining recurrent text is not fed to the
model. The parser stops at retry framing or channel change. Local sampled IDs are recovered
from unique token byte matches; no answer, tool output from the reply stream, or private prose
is retained. The existing input histories are encoded in place with the 1214 source template;
only prompt IDs are written.

| Order | Pair | Prompt rows | Loop/control draw indices | Estimate |
|---|---|---:|---:|---:|
| 1 | 6 | 87,004 | 0 / 3 | 75 min |
| 2 | 8 | 132,714 | 1 / 0 | 110 min |
| 3 | 7 (fallback if time remains) | 114,319 | 3 / 0 | 90 min |

The two planned chunks total 185 min (08:20 with an on-time start); context 7 is prepared but
not funded on top of both. These are budgets, not measurements, based on the previous 50k
5090 attribution run (ATTR §2.5, 37–39 min per sequence with three to six paths per layer),
allowing for larger index scans, cold pack I/O and reporting. Each chunk is one independent
context, with a shared causal prompt prefix per arm, 2,048-row processing tiles, FP32 reference
math with the reference codec boundaries, and BF16 inter-layer residuals in host memory. The
encoder evaluates the three distinct model paths plus the W0 fork at layer 19. The extra
counterfactual forks at layer 21, on the replay decoder tail. No giant gradient checkpoints or
artifact copies are produced. The launcher checks each estimate against 08:55 after acquiring
both locks, kills an overrun by 08:55, and skips completed chunks on rerun. An interrupted
chunk restarts from layer 0; its `run.log` is retained. A `result.json` is published atomically
only after all its layers and heads complete, and `summary.json` is updated after each chunk.

## Readout for candidate 4

Every arm sees identical IDs and mask-free logits on each sequence: full native 1214 source,
cal1 from the B artifact's core, B (`max-1214-protected-03u4n`, decomp), W0
(`max-1214-protected-03n`, decomp) and W0 with only the four raises. W0 → raises measures the
four raises jointly; raises → B measures the seven drops conditional on those raises. The sealed
packed-object and swap receipts bind the changed scope; source MXFP4 for the raise-only arm is
checked against B's stored native records. No linearized backward or sum of single-unit effects
is used to infer the net result.

Start with mean per-token signed and absolute log-probability gaps to full for the observed
reasoning token, think-close and EOS. Compare improvement from raises and then drops in the loop
window minus its same-depth control. Consult each context independently. Layer residual and
pre-mix errors and missed full-router gate mass are descriptive localization, not a causal
layer decomposition. Record tables show exposure of each edited record in each arm; shortlist
pruned records with excess missed full gate mass on loop versus control, prioritizing signals
seen in both contexts. Route exposure does not identify individual causal effects or rank IQ
precision repairs. Validate shortlisted groups with a separate measured intervention before
promoting them; the established single-unit attribution floor (ATTR §2.2–2.5) still applies.

The prompt is source-template reconstructed, with the hosted prompt count and framing checked;
it is **not** an exact dump of the local serving prompt (the local screen reports 35 more rows
in these contexts). The reference uses cold replay, a shared source Engram, and no DSpark,
recovery edits, batching, or live prefix reuse. Hosted draws supply the prompt-count check,
not the full logits, which are computed on the GPU. The result is a paired numerical diagnostic
on selected B-origin reasoning, not a new loop-rate estimate or a replay of stopped attempts.

## Commands

Run `/tmp/claude-1000/s/926272966620/scratchpad/pm6-run.sh --dry-run` for the CPU-only
five-token panel slice, receipt checks and CPU sharing/report tests. It does not load model
weights. At 05:15 run the same launcher without arguments. It refuses early/late starts. On
resume use the same command. All panel data, logs, caches and results stay under the private
multictx `analysis/pm6/` directory (umask 077). No GPU run is started by preparation.
