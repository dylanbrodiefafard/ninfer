# S33 requalification — CPU preparation complete, GPU qualification pending

Replay remains the 128-token decoder SWA bounded replay that DeepSeek-V4.1-Flash was post-trained
for (8B-active prefill, 16B-active decode; technical report pp. 19–20). No inference code or default
changed. Full is the reference code's path. This protocol treats full-to-replay logit drift as a
diagnostic, not a task-quality verdict. Replay is a candidate default only after qualification
and with the user's approval.

## Evidence from the archived pair run

Reanalyzed the existing `gpu/run/quality` taps from HEAD `23fd0ae28` (RTX 5090 and two R9700s,
static map `same_layer-be5b9edda07bdaee`) on CPU. Gate 3 now reports all 160 aligned positions
without a drift cutoff, including `code2k` at 0.103 mean KL(full‖replay) and 90.6% top-1 agreement.
Those numbers do not measure solved-task accuracy.

**The blocking state check does not pass on that archive.** The `split4146` full and replay
layer-20 compressed rows, keys and key scales match exactly. The independent codec/trajectory
check still rejects 6 of 4,146 main rows, 2 of 4,146 key rows and 7 of 2,560 decoder SWA rows;
none of 384 DSpark rows exceed the envelope. Both modes share the global row/key discrepancies
because those bytes match. This is not evidence of a replay-specific global-state bug, and the
decoder-ring result is not a provenance pass. No state tolerances were relaxed. Resolve or
explain the blocking mismatches before treating the pair as qualified; a ladder result cannot
substitute for that evidence.

## Task quality and served performance

| Measurement | Result |
|---|---|
| Full and replay LAD1 macro accuracy, 220 matched items | Not measured |
| Replay minus full, paired 95% CI | Not measured |
| Uninstrumented full-path control; served 2K/16K/64K TTFT/prefill and C1/C8 decode | Not measured |

[RUN.md](RUN.md) runs the ladder as a separate step after gates 1–5 under the same exclusive
reservation, with a hard 90-minute total for gates 4–5 and the two arms. The existing S35 T=1.0
control took 19.4 minutes and is a scheduling reference, not S33 evidence. In that run 176/220
prompts exceeded 128 tokens (all but the multiplication family); report live coverage in S33.
A paired CI of roughly ±8 pp only rules out large losses, not a few-point regression or a loss
on an untested workload.

## CPU verification

- With CUDA, HIP and ROCR visibility empty, the existing HIP-enabled `/build/deepseek-s33` passed
  all 27 CPU-labeled CTests, including the DeepSeek tests with the real vocabulary. No rebuild
  was needed. Pinned clang-tidy 22.1.8 `--changed 29b9fe9e1` selected no C++/CUDA translation
  units and exited successfully.
- The launcher dry run validated the 10-test inventory, assets, loopback port and 220-item C16
  plan. Python compilation, Bash syntax and diff checks passed. A CPU simulation verified stage
  order and the shared absolute deadline.
- The real ladder runner processed 440 mocked responses with the S35 settings, matching item
  IDs and seeds, counting explicit recovery exhaustion as wrong, generating the paired report
  and rejecting an incomplete capture. Mock scores are not model evidence.
- No GPU query, inference, sanitizer run, or live ladder arm ran during this requalification.
