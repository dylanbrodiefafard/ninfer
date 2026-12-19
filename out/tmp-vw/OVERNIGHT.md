# DeepSeek 1214 stage-one overnight qualification

Historical code-profile campaign. Do not queue its pack or qualification for the protected
max profile; use the verdict chain in [MAXPROFILE.md](MAXPROFILE.md).

**Calibration privacy.** Use the measurement authority's existing audited v4 fit receipt for
steps 1 and 2. The stock collector, watchdog, packer and audit verifiers may process private
files in place, including hashing, tokenizing and verifying them. Transcript text must never
leave `~/ai/deepseek-1214-calib/private/` or be printed, quoted, logged or copied elsewhere.
Step 4 uses the passing holdout receipts and rechecks only the consumed checkpoint, manifest,
numeric token/role sidecars and exact position and role masks. It does not reopen provenance
evidence. Served inputs are synthetic; the client saves no prompts, responses, tool arguments or
reasoning.

## Launch order

From this worktree, after **17:00 host local time on December 18, 2026**, and only once the
operator has stopped production and cleared the full off-hours window, use a fresh campaign ID.
The scripts never stop, signal, query or reconfigure production. Never queue all four commands
at once: run each foreground command as its own operator-managed background task. Each step
refuses to start until the predecessor for that campaign has published exactly `PASS`. Wait for
that verdict before launching the next:

```bash
id=overnight-20261218
receipt="$HOME/ai/deepseek-1214-calib/private/corrected-calib-1214-v4/audit/calibration.receipt.json"

out/tmp-vw/1-collect.sh --execute-reviewed --audit "$receipt" "$id"
# Check out/tmp-vw/runs/$id/step1/verdict before launching step 2.
out/tmp-vw/2-pack.sh --execute-reviewed --audit "$receipt" "$id"
# Check step2/verdict.
out/tmp-vw/3-numerics.sh --execute-reviewed "$id"
# Check step3/verdict.
out/tmp-vw/4-qualify.sh --execute-reviewed "$id"
```

Each step creates `out/tmp-vw/runs/<id>/stepN/` with `stage.log` and an atomic, one-line
`verdict`. A missing verdict is not a pass. Keep partial outputs and logs for diagnosis and use a
fresh campaign rather than overwriting a verdict. Step 1 keeps its sealed collector outputs
under the private measurement directory `stage1-code-<id>`; step 2 writes `superset.ninfer`
under its run directory. There is no publication or production cutover action.

| Step | Work | Planning range | Estimate used for cap | Hard cap / stall |
|---|---|---:|---:|---:|
| 1 | Audited code extras collection, measurement watchdog and seal | 1.5–2.2 h GPU | 2 h 12 min | 6 h 36 min / 15 min |
| 2 | CPU delta pack, profile inventory and all retained payload byte checks (including DSpark) | 0.4–0.9 h CPU + 10–25 min reread | 1 h 10 min | 3 h 30 min / 20 min |
| 3 | CUDA, memcheck/racecheck, Split48 on both R9700s, full/replay SSD cross-profile isolation and restore, DSpark logprobs and P5 graph/verify and stocked-copy gates | 0.75–1.5 h GPU | 1 h 30 min | 4 h 30 min / 20 min |
| 4 | Served A/B, code/polling/tool smoke, native packed-weight KL on coding and decomp | roughly 2–4.2 h GPU | 4 h 10 min | 12 h 30 min / 20 min |

Caps are 3× the planning estimate, not permission to overrun the reserved window. Budget roughly
nine hours in sequence; do not start a step that cannot fit. Use `TERM` on the supervisor if the
window closes early. Every step takes `/tmp/ninfer-gpu-queue.lock` before the R9700 coordination
`gpu.lock`, then requires about five seconds of idle samples on the named 5090 and both R9700s.
Startup floors are 25 GiB plus the planned collection backing for step 1, 25 GiB for steps 2–3,
and 61 GiB for step 4 (including the three-stream KL sweeps). The runtime RAM floor is 20 GiB.
The collection RAM planner and final seal run under the same step deadline and stall monitor as
collection; the measurement watchdog does not reacquire locks. GPU test/serve work runs in a
disposable offline container, with no published port. It sees the branch build and, in step 3,
`/build/deepseek-1214-prod` read-only. A separate keeper inherits both lock descriptions before
starting the container. Supervisor exit or `TERM`/`INT`/`HUP` to the keeper requests cleanup.
The keeper retries removal by immutable ID until Docker confirms it. The supervisor also
confirms removal before releasing its locks. Cleanup can outlast the workload cap; do not
bypass the locks if teardown is stuck. The CPU pack holds both locks but hides all
GPU devices from the packer.

## Readout and decision

- Step 3 must pass every numeric gate. For incumbent/cal1, the parity binaries run ranked-band
  placement on the same synthetic token inputs. In each startup log, require the resolved Hot
  (`0000:03:00.0`) and Cold (`0000:16:00.0`) roles. Then require identical owner digest and helper
  bytes, and bit identity of the token, FP32 logit, route and replay state-tap files. Changed
  placement invalidates the isolation comparison.
- Step 4 uses the branch `ninfer-serve` and the same superset for both profiles under the deployed
  inference settings: static helper pair, adaptive DSpark, replay prefill, plain sampling
  (`--no-p-less-sampling`, T=1.0/top-p=1.0), thinking with an 8,192-token budget, 262,144 max
  context, 2,970,000 KV tokens, 6 GiB KV RAM with 16 system-prompt entries, and the same 1214
  Engram with its 4 GiB RAM tier. The server stays configured for 16 concurrent requests; the
  synthetic client sends short waves at C1/C8/C12/C16 and long waves at C8. Fixed-K and full-prefill
  diagnostics are not part of the served release gate. Both arms use the production server's
  `nice -n -10`. No production telemetry, request logging, or round timing is enabled.
- Each cell uses four matched wave pairs by default, in `cal1, code, code, cal1` blocks. Each arm
  visit starts a fresh server, verifies the resolved helper roles and durable-core digest, and
  excludes its matched warmup. In `speed.jsonl`, code/cal1 `completion_tok_s` must be at least
  0.97 and the p95 SSE emission-gap ratio at most 1.03 for every measured pair. Speed requests do
  not enable logprobs. The rate divides the sum of the usage trailers' `completion_tokens` by
  wall time from the first request to the last text or reasoning delta. This is a usage count,
  not a published-token count; SSE gaps are **not** per-token device latency. A band-straddling
  range is inconclusive: repeat the qualification in a fresh campaign
  with a larger even `--repeats N`, not by cherry-picking.
- Both `kl-work.json` and `kl-decomp.json` must show a strictly positive lower bound of the
  equal-family-weight paired 95% CI for `KL(full || cal1) - KL(full || code)`. The teacher-forced
  reference decodes the actual selected packed matrices. It runs full, cal1 and code together in
  each sweep and scores both arms against the same full distribution per position. This is not
  the pruning-only screen or a claim of server-kernel identity.
- Served code structure, tool schema/framing and bounded termination after repeated identical
  tool results must all pass. This is a smoke test, not a proof of exhaustive loop recovery.

**Qualify code only if all four verdicts pass**, including matched cal1 bit identity, positive
quantized KL CIs on both panels, served smoke and no greater than 3% regression in either speed
metric at every C. Otherwise keep the incumbent; investigate a failure or repeat an inconclusive
comparison. These launchers do not promote a candidate automatically.

## Preparation evidence

Built the required executables in the device-free `ninfer-builder-dylan` using `nice -n 19`,
`cmake --build /build -j 4` and explicit targets. `/build` in that builder is the branch volume
mounted at `/build/deepseek-1214-varwidth` in the disposable runner. Dry-run with the commands
above replacing `--execute-reviewed` with `--dry-run`: all four passed after the overnight review
fixes, with GPU devices hidden and no GPU locks. Steps 1–2 verified the existing v4 fit receipt
(983,091 counted rows) and exact code keep; step 4 verified both holdout receipts. Generated
predecessors were deferred. The container keeper removed device-free test containers on success,
failure and cancellation. Step 2 verifies the collection seal when the packer runs. No runtime
qualification gate has passed yet.
