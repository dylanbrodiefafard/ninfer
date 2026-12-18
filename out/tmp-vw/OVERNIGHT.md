# DeepSeek 1214 stage-one overnight qualification

**Hold before step 1.** The existing v4 calibration receipt binds raw transcripts, rendered text
and regeneration request/response evidence. The stock collector and packer rehash those bindings
when they validate the receipt. The launchers refuse that receipt before opening the GPU locks.
Obtain a transcript-free calibration receipt from the measurement audit authority for the exact
same v4 fit, checkpoint and code keep before running. Pass its absolute path with `--audit` to
both steps 1 and 2. Do not edit the existing receipt, bypass its verifier, or run the manual
commands in `STAGE1.md` to get around this check. Step 4 uses the passing holdout receipts and
rechecks only the consumed checkpoint, manifest, numeric token/role sidecars and exact position
and role masks. It does not reopen provenance evidence. Served inputs are synthetic; the client
saves no prompts, responses, tool arguments or reasoning.

## Launch order

From this worktree, after **17:00 host local time on December 18, 2026**, and only once the
operator has stopped production and cleared the full off-hours window, use a fresh campaign ID.
The scripts never stop, signal, query or reconfigure production. Never queue all four commands
at once: each step is a distinct background job and refuses to start until the predecessor for
that campaign has published exactly `PASS`. Wait for that verdict before launching the next:

```bash
id=overnight-20261218
receipt=/absolute/path/to/transcript-free-calibration.receipt.json

nohup out/tmp-vw/1-collect.sh --execute-reviewed --audit "$receipt" "$id" </dev/null >/dev/null 2>&1 &
# Check out/tmp-vw/runs/$id/step1/verdict before launching step 2.
nohup out/tmp-vw/2-pack.sh --execute-reviewed --audit "$receipt" "$id" </dev/null >/dev/null 2>&1 &
# Check step2/verdict.
nohup out/tmp-vw/3-numerics.sh --execute-reviewed "$id" </dev/null >/dev/null 2>&1 &
# Check step3/verdict.
nohup out/tmp-vw/4-qualify.sh --execute-reviewed "$id" </dev/null >/dev/null 2>&1 &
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
and 61 GiB for step 4 (including the KL sweeps). The runtime RAM floor is 20 GiB. GPU test/serve
work runs in a disposable offline container, with no published port. It sees the branch build
and `/build/deepseek-1214-prod` read-only. The CPU pack holds the locks but hides all GPU devices
from the packer. Calibration does not reacquire locks inside its measurement watchdog.

## Readout and decision

- Step 3 must pass every numeric gate. For incumbent/cal1, the parity binaries run ranked-band
  placement on the same synthetic token inputs with ordered helper arguments. First require
  identical owner digest and Hot/Cold bytes; then require bit identity of the token, FP32 logit,
  route and replay state-tap files. Changed placement invalidates the isolation comparison.
- Step 4 uses the branch `ninfer-serve` for both profiles. At C1/C8/C12/C16 it runs fixed K5/K4/K2/K2
  and adaptive, with one warmup plus three paired measured waves per cell; it also runs adaptive
  C8 long in full and replay. No round timing, route counting or request logging is enabled in this
  series. Compare the startup durable-core digest before considering a cell matched. In
  `speed.jsonl`, code/cal1 published wave tok/s must be at least 0.97 and p95 SSE emission-gap
  ratio at most 1.03. Both use matched repeats, excluding warmup; p95 SSE gaps are **not**
  per-token device latency. A band-straddling observed range is inconclusive: with more time,
  repeat the qualification in a fresh campaign with `--repeats N` (>3), not by cherry-picking.
- Both `kl-work.json` and `kl-decomp.json` must show a strictly positive lower bound of the
  equal-family-weight paired 95% CI for `KL(full || cal1) - KL(full || code)`. The teacher-forced
  reference decodes the actual selected packed matrices; both arms share source Engram and
  reference arithmetic. This is not the pruning-only screen or a claim of server-kernel identity.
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
above replacing `--execute-reviewed` with `--dry-run`: step 3 and 4 offline binary/argument/path
checks passed with generated predecessors deferred; step 1 and 2 passed their CLI and input
inventory checks and then correctly blocked on the privacy conflict. No GPU was opened, no GPU
locks were taken, and no transcript data was read in preparation. No runtime gate has passed yet.
