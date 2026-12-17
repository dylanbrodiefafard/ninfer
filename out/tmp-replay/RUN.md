# S36 GPU smoke: operator handoff

Do not run this during the CPU-only work recorded in `out/tmp-replay/REPORT.md`. **Live mode is for an
operator-approved exclusive window only.** Confirm production is stopped and all three cards
(the RTX 5090 and both R9700s) are free before invoking it. The locks and NVIDIA idle probe
do not independently establish that the AMD helpers are free. The gate never stops production
or changes Docker networking, Gateway or tunnels.

From the host's `deepseek-reasoning-replay` worktree, verify the report's CPU checks are green,
then run the offline checks. These do not open sockets, call Docker or access GPUs:

```bash
T=out/tmp-replay
python3.11 -I -m unittest discover -s "$T" -p test_gpu_smoke.py
python3.11 -I "$T/gpu_smoke.py" --dry-run
```

For an approved live run:

```bash
python3.11 -I out/tmp-replay/gpu_smoke.py --authorized-exclusive-window
```

Start Monday–Friday from local midnight to strictly before 09:09. The host zone comes from
`/etc/localtime`, regardless of `TZ`. Startup, checks and requests must finish by the earlier
of invocation + 20 minutes and local 09:10, **minus 60 seconds** reserved for cleanup. The gate
fails fast if either lock is busy: it takes `/tmp/ninfer-gpu-queue.lock` before
`/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock`. It requires at least 20 GB of host
`MemAvailable` and approximately five seconds of consecutive idle host `nvidia-smi` samples
(no compute PIDs and zero GPU utilization on the primary). It also refuses an existing
`ninfer-serve` in the builder or an occupied test listener.

Use the prebuilt `/build/deepseek-reasoning-replay/apps/ninfer-serve` in
`ninfer-builder-dual-gpu`, with this worktree visible at
`/src/out/worktrees/deepseek-reasoning-replay`. The dry run prints the exact Docker environment
and server argv. The gate copies the production pair settings: ordered static helpers,
adaptive DSpark, recovery on, plain sampling, RAM tiers, replay prefill and 2,970,000 shared KV
tokens. HTTP stays on container loopback port **8016**, never 8002. The gate sends synthetic
Chat Completions requests; it never executes any returned tool calls.

A pass requires:

1. A tools-enabled, thinking-on completion with reasoning and a complete call or text.
2. A follow-up replaying only `reasoning_details`, sent while the first reply's frontier is
   still retained. It must log `history_reasoning=1/1(reasoning_details)` and report
   `append_frontier` with a positive cache hit. Its prompt must be longer than the otherwise
   identical follow-up without reasoning by the original reported reasoning-token count,
   within the larger of four tokens or 20% (decoded text is retokenized).
3. Conflicting canonical `reasoning_content` plus `reasoning_details` must return HTTP 200
   and log `history_reasoning=1/1(reasoning_content,reasoning_details;conflicts=1)`.

Keep the printed private capture directory. `gate.log` contains the check summary;
`server.log` contains readiness and the matched submission lines. A failure, timeout or
cleanup ambiguity is not a pass. The in-container parent signals only its own child PIDs,
uses TERM then KILL if necessary, and atomically publishes the server's reap receipt. The
host keeps both locks until it verifies that receipt. If verification fails, the printed
host PID holds both locks indefinitely; do not kill it until the rig operator confirms that
its recorded container server PID is gone and no Docker launch is still pending.
