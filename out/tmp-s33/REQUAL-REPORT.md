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

The archived `split4146` full and replay layer-20 compressed rows, index keys, key scales and
all 128 layer-20 SWA rows match bytewise. The independent codec/trajectory diagnostic flags 6
of 4,146 main rows, 2 of 4,146 key rows and 7 of 2,560 decoder SWA rows; none of the 384 DSpark
rows are outliers. Both modes share the global row/key discrepancies because those bytes match.
The deeper decoder bytes are not expected to match full, and exceeding the replay envelope when
using the full bytes is not a valid full-mode oracle comparison. The archive lacks the encoder
and pending-state taps, same-truncation control and bytewise tier restores required to qualify
state; a ladder result cannot substitute for them.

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

## Follow-up 1

Gate 3 blocks on matched-geometry shared state and provenance, not on the independent envelopes
or full/replay KL and top-1. The split-tail comparison adds live encoder SWA, Engram history,
and an odd frontier with live FP32 pending pairs. The real Program test compares deeper decoder
and DSpark rings at the same truncation across cold, replay-history and full-history arms;
it also checks logical KV pages and complete continuation images at the replay frontier and
turn checkpoint after RAM and reopened-SSD restores. The existing Engine behavior, fault and
sanitizer checks remain in the runbook. Only S33 opts into `docker exec -i` for supervised lock
handoff; the pidfd shutdown and absolute deadlines are unchanged.

CPU-only verification with CUDA, HIP and ROCR devices hidden: the HIP-enabled
`/build/deepseek-s33` parity and replay test targets built, all 27 CPU-labeled CTests passed,
and the launcher dry run found all 10 GPU tests and the 220-item C16 ladder plan without taking
locks. Clang-tidy 22.1.8 `--changed f9ec188c3` reported zero diagnostics and zero failed runs.
The archived envelope outliers still report with exit status 0. CPU fixtures accepted matched
bytes and rejected changed encoder, global, history and pending state or missing replay
provenance. A local lock handoff simulation verified unchanged legacy argv, S33's `-i`, and
both transferred locks. GPU execution of the new checks, served performance and the ladder
remain pending; `full` remains the default.

## Follow-up 2

The replay tier test now reads back all 11 logical pages after RAM and reopened-SSD restores.
It compares the live bytes in each packed plane against the source and checks that checkpoint
restore leaves logical page 10 at `0x5a` in every plane.

The real replay test rebuilt in the HIP-enabled `/build/deepseek-s33` with all GPUs hidden.
It requires CUDA and the real artifact and Engram table, so it was compiled but not run.
Clang-tidy 22.1.8 `--changed` reported zero diagnostics and zero failed runs.
