# Retry refund: deferred GPU check

**Do not run the GPU gate while production or another user owns the devices.** This check
neither stops production nor changes container networking. It sends fixture requests only to
container loopback **127.0.0.1:18024** and never executes a proposed tool.

## Offline dry-run

From this host worktree:

```bash
python3.11 -I out/tmp-refund/gpu_gate.py --dry-run
```

This runs in `ninfer-builder-dual-gpu` with CUDA, HIP and ROCr devices hidden. It checks the
exact candidate files and CTest inventory and loads the three private requests through the
existing `progress_replay.py` reader. It prints sizes and limits, not contents. It does not probe
the GPUs, take locks, load weights, open a listener or make an HTTP request.

The offline transport tests use only synthetic requests on ephemeral loopback ports:

```bash
python3.11 -m unittest discover -s out/tmp-refund -p test_gpu_gate.py
```

The replay sets `max_tokens: 16384` rather than the latest progress harness's 65,536 so a larger
limit cannot mask this regression. It keeps fixture thinking caps (8,192 when unspecified),
xhigh effort, production's plain sampler, and a fixed seed. Treat this as a behavioral smoke
test, not a performance or quality comparison.

## GPU window (operator only)

1. Before reserving the GPUs, ensure `ninfer-serve`, `ninfer_deepseek_v4_1_flash_engine_real_test`,
   and `ninfer_qwen3_6_27b_recovery_kv_real_test` are built in `/build/deepseek-retry-refund`. If
   needed, build in `ninfer-builder-dual-gpu` with `nice -n 19`, `-j 4`, and devices hidden, after
   all other builds in that container have finished. Do not touch the production build.
2. Confirm the operator has drained all GPU workloads and that the production PCI topology and
   device IDs in [`gpu_gate.py`](gpu_gate.py) are correct for this window. Run on the local Linux
   Docker host, not a remote Docker context; the builder shares the host `/proc/meminfo` and uses
   cgroup v2. The gate shares the neighboring `tmp-placement-ab/locked_exec.py` lock handoff and
   `tmp-s33/gpu_run.py` idle probe and subreaper cleanup. Do not run either GPU stage standalone.

   ```bash
   python3.11 -I out/tmp-refund/gpu_gate.py --run
   ```

After the offline input check, the absolute host reservation deadline is 75 minutes, including
the idle probe, lock handoff, both stages and teardown. The host acquires `/tmp/ninfer-gpu-queue.lock` then
`/ssdpool2nvme/local_llm/.ninfer-coordination/gpu.lock`, nonblocking, and checks for idle GPUs.
It hands both open lock descriptions to the in-container subreaper. The supervisor owns each
stage's private process group; the CTest and candidate server inherit the locks. On interruption,
launcher disconnect or timeout the supervisor terminates just that stage, escalates to KILL if
needed, and reaps its exact child and all adopted descendants before releasing the locks. A
survivor or ambiguous cleanup fails the gate with the locks quarantined; do not return to
production or manually release the locks until the operator confirms all owned processes have
exited. The host deadline does not override this quarantine.

| Stage | Hard cap | Minimum host `MemAvailable` and container headroom | Evidence |
| --- | ---: | ---: | --- |
| Engine tests | 37 min | 56 GiB | Qwen recovery KV and primary-only DeepSeek Engine; two real passes, no skips |
| Candidate replay | 37 min | 24 GiB | Static pair with DSpark; the three incident fixtures on the owned server |

Memory is checked before **each** GPU stage while both locks are held. The host floor is always
at least 20 GiB. The primary-only DeepSeek footprint includes about 46 GB of pinned tail,
embeddings and Engram (the DeepSeek plan §4.5); the pair has no expert tail and configures 6 GiB
KV RAM plus 4 GiB Engram RAM. The floors leave room for staging, runtime and operating overhead;
the cgroup check also respects a finite `memory.high`. Insufficient memory stops the run.

The replay stage rechecks the port immediately before launch. Before every private POST, the
stage uses the child's pidfd to check liveness, checks that the child owns the loopback listener,
and verifies the exact per-run model ID from `/v1/models` on the TCP connection that will carry
that POST. It rechecks liveness and ownership after reading the model response. The POST cannot
reconnect or follow redirects. A busy port, failed bind, failed attestation, transport failure
or timeout stops the run. The normal server stop signals that exact child through its pidfd and
waits for exit. The production endpoint is never queried.

Join the private `gpu.*/requests.jsonl` and `gpu.*/replay.jsonl` in send order (one request in
flight). For real retries, inspect `retry_started.remaining_tokens`, `discarded_output_tokens`
and terminal usage. With no published answer text or scores the replacement starts at 16,384,
even if the failed reasoning was streamed. Published answer IDs stay charged. Reasoning still
streams promptly, and standard completion usage includes all work and can exceed 16,384.
A successful answer or accepted tool call should not hit `length` merely because an earlier
attempt looped. Distinguish a replacement exhausting its own allowance or a reported
`kv_shortage` from the refund regression. A fixture that never reaches recovery is a control,
not a pass for the refund path. Keep the JSONL private.
