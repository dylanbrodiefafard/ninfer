# Production DeepSeek 1214 Nsight launcher

```sh
out/tmp-prod/nsight-1214.sh --pack max-1214-protected-03u4n --dry-run
out/tmp-prod/nsight-1214.sh --pack max-1214-protected-03u4n --execute
# Optional: append --until 18:00 for a scheduled cutoff.
```

Budget 60 minutes for all six cells before margin: 12 minutes for startup, 270 seconds for
each short cell, 12 minutes for `c6-100k`, and 18 minutes for `c6-190k`. The long-cell budgets
include tokenizer sizing, one cold prefix prefill, six restores, trace export, and drain.
Without `--until` the container times out at the startup allowance plus the pending cells'
budgets, with 50% margin and a 90-minute cap (90 minutes for the full campaign). These are
planning budgets, not measured runtimes. With `--until`, use a future cutoff **today in the
host's local time**. The launcher does not start a capture unless that cell's full worker
budget fits. The container watchdog independently enforces either deadline and shuts down if
the bind-mounted client heartbeat is more than 60 seconds old. The client refreshes it every
10 seconds while the guard lives.

The launcher refuses when `ninfer-serve-1214-prod` is running. Append `--stop-prod` to preview or
authorize a stop of that exact container by full ID. The manifest must match the running server's
argv for an authorized stop. The launcher prints the restart command and never restarts it.

The launcher selects the latest incident manifest across all packs in
`/home/battlefront/ai/deepseek-1214-calib/private/prod-incidents` by its UTC start timestamp.
`--production-manifest PATH` asserts that selection; it cannot select an older incident.
`--pack` must match the selected manifest. To profile a different artifact deliberately, pass
`--pack PACK --pack-override PACK`. The replacement is pinned from that pack's published step-3
receipt and bound at the original artifact path, so even the override leaves server argv unchanged.

### Profiling another server build

The manifest's build does not draft at four or more concurrent requests. To profile the
`deepseek-main` build, which does, once production is stopped:

```sh
out/tmp-prod/nsight-1214.sh --pack max-1214-protected-03u4n --execute \
  --server-build-override deepseek-main ab29c459ce96db57d023988139a885869ef8da40 \
  7c8af77d9bf5f6756ca6185fb2af3ba3a55453c4762fcc895ac0dc3625e20c9d
```

`--server-build-override BUILD REVISION SHA256` mounts `/build/BUILD` from the same volume and
runs its `apps/ninfer-serve`. The image, inputs and every server argument after the executable
still come from the manifest. Both servers need the same shared libraries, all from the image;
neither build has libraries of its own. Before startup the container requires
`/build/BUILD/source-revision` to hold exactly `REVISION SHA256`, and then hashes the server.
`--stop-prod` still compares the running server with the manifest, not with the override. The
override is written to `launch.json`, every `metrics.json` and `summary.md`, and has its own
output directory. The latest manifest must still name `deepseek-1214-max-c2`: after production
moves to another build, this launcher refuses until its build pin is updated.

A missing or unfinished build directory is only caught inside the container, which with
`--stop-prod` is after production has stopped. Check the receipt first; it must print the
revision and SHA-256 passed above:

```sh
docker exec ninfer-builder-dylan cat /build/deepseek-main/source-revision
```

The override also selects the drafting cells, in this order: `c4`, `c1`, `c8`, `c12`, `c6-100k`,
`c6-190k`. `c4` (short prompts) replaces `c16`, so the budget stays at 60 minutes with the
90-minute cap. Each of these cells decodes at full batch for five seconds before its trace
starts, because the server captures each graph shape on first use and its draft-length picker
starts from priors. Their output limits are 3,072 tokens (4,096 for `c1`, 1,536 for the C6
cells) so that the streams outlast the warm-up and the trace. Without the override, the cells,
limits and immediate trace start are those described below.

The profiler has its own container and loopback namespace: no published ports, no proxy
attachment, and no network alias. It passes the selected manifest's server argv verbatim,
including both telemetry paths. A writable bind overlays that exact directory with the attempt's
private `telemetry/` directory, so production telemetry files are never opened. The image,
build and input pins come from the manifest (except for the explicit artifact override). CUDA
and HIP devices and on-start SHA-256 checks follow `start-deepseek-1214.sh`. Allow time for
hashing and model startup.

The container mounts the same queue and GPU lock files as production and acquires them
non-blockingly, in that order, before hashing or starting Nsight. The watchdog, boot process
and server share the locked file descriptions, so killing the watchdog does not drop the locks
under a live server. Do not unlink or replace the lock files during production or profiling.

Docker writes the full container ID to the attempt's `container-id` file before startup.
Completion, client exit (including SIGKILL), or `--until` triggers host cleanup. The guard (or
surviving client if the guard dies) runs `docker stop --time 60 <full-id>` so the watchdog can
signal and reap the workload, then removes the stopped container with `docker rm <full-id>`.
Force removal is a last resort if stop or normal removal fails. Cleanup checks that the NVIDIA
primary and both AMD helpers have no compute processes; `nvidia-smi` and `amd-smi` must be on
`PATH`. If cleanup cannot verify success within four minutes, it reports the commands for the
recorded ID. The watchdog still enforces its own deadline and heartbeat. Verify GPU idleness
before restarting production.

Results go to `profiles/nsys/deepseek-1214-prod/<pack>/<identity>/`. The completed `c1`, `c8`,
`c12`, `c16`, `c6-100k`, and `c6-190k` directories hold the `.nsys-rep`, SQLite export, and
`metrics.json`. `summary.md` is updated after each capture.

The four short-context cells still use distinct cold prompts and a 3,072-token output limit.
Each C6 cell generates a deterministic synthetic build-system casebook (code and prose) and
sizes it with the isolated server's `/v1/messages/count_tokens` endpoint. One untimed,
cache-writing request with a one-token output limit populates the server's RAM system-prefix
cache. All six measured requests use that system prefix, distinct short user suffixes, and a
768-token output limit. This pays the long prefill once per cell; it does not share mutable
lane state. The pinned server must have the RAM system-prompt tier enabled and large enough
for the prefix. All measured streams use `ninfer.cache_write: false`.

After each 3.5-second capture, the worker drains the streams for OpenAI usage. Short requests
must all report zero cached tokens. Each C6 stream must report a prompt length within 1% of
its target and reuse all but at most 256 tokens. If the cache cannot serve that prefix, the
cell is not published as long-context decode. Re-run with a new cutoff to skip completed
cells or recover a flushed trace with its usage receipt. Incomplete or rejected traces remain
with the attempt logs. The resume identity uses the pinned image ID, the pack,
server and Engram SHA-256 pins, server argv with only the incident-specific telemetry directories
omitted, the Nsight trace flags, and the capture worker's SHA-256, parameters and trace duration.
A production restart with the same inputs and settings, a new cutoff, or a new attempt path
does not invalidate completed captures.

### Rounds by draft length

`summary.md` has a "By draft length" section, and `metrics.json` a `draft_lengths` list, with one
row per cell and draft length K (K0 is plain decode; a round verifies K + 1 columns per lane):
the round count, round time, time before the target graph's launch (host work, drafting and its
readback), time from that launch to settlement, and the share of every phase. A new shape, or
one recaptured after the server evicted it, builds its graphs inside the round. Such rounds are
counted in their own column but excluded from the row's times and shares, and included in the
pooled tables. A lane whose budget is shorter than K still occupies K + 1 columns, so K is the
width of the batch, not every lane's drafted extent. The server runs a shape without graphs when
its memory cannot hold them; those forwards have no target graph, so they are only counted.

The picker favors one length per batch size and probes the others about every 32 rounds. Expect
one or two lengths per cell above the 30-round confidence threshold and single-digit counts for
the rest. The December 17 traces, which drafted at every width, gave 223 K5 rounds at C1, 83 K4
at C8, 79 K2 at C12 and 65 K2 at C16, and at most 8 of any other length.

`nsight_experts_1214.py` reports the same split per weight codec, in each cell's
`draft_lengths`:

```sh
python3.11 -B out/tmp-prod/nsight_experts_1214.py <output directory>/c4/capture.sqlite
```

`deepseek-main` and `deepseek-1214-max-c2` register the same CUDA kernels. The differences in
`src/ops` are inside the `iq_*_decode_kernel` bodies and the R9700 helper, so the phase names
apply to both. The launch and settlement sequence of a round is also the same; `deepseek-main`
keeps the draft and target graphs of a shape together and evicts them together.

### Host timings from /metrics

Each cell saves the profiled server's `/metrics` just before `nsys start` and just after
`nsys stop` (`server-metrics-before.prom` and `server-metrics-after.prom`). `summary.md` and
`server_metrics` in `metrics.json` give the changes per decode round: Engram rows by source (hot
RAM, row cache, disk), disk bytes, disk batch latency, host gather time, and the host's helper
join phase. The denominator is the number of rounds the server counted in the same window.

That window is wider than the trace, because decoding continues while Nsight starts, stops and
exports; its length is reported. It mixes draft lengths, includes graph builds, and can include
smaller batches if streams end during the export. Gather time is host time, not proven GPU
stall. A gather can hold a round up only where the GPU is idle in the pre-H2D window, so read the
two together. A build without these series, such as `deepseek-1214-max-c2`, is reported as "not
exposed". A failed scrape is logged in `capture.log`, reported as "scrape failed", and does not
affect the capture.

### Reading the attribution

The report uses complete, settled decode/verify rounds at the requested concurrency. For
each phase it takes the median of the individual round wall-time shares, not the fraction of
all captured time. The share table shows the settled round count beside each cell's medians
and flags fewer than 30 rounds as low-confidence. JSON includes the per-round shares and
verify width. Each kernel belongs to one class, and durations within a class are unioned.
Different kernels can overlap across streams, so the shares are not a partition. The current
DeepSeek path exposes `token_grammar.masks` NVTX where applicable, not per-phase NVTX. The
analyzer uses phase-specific CUDA names for attention/KV, routed experts, Engram activation
and sampling. In the target graph it identifies the shared expert's projections and SwiGLU
by launch geometry and demangled signatures; DSpark draft graphs are attributed to sampling.
Generic kernels without a reliable phase label stay in `other_cuda`. `pair_mailbox_acquire_join`
is reported separately from MoE and includes the NVIDIA wait for the R9700s and the partial-sum
join, not the helpers' kernel time.

Engram's feeder executes two host callbacks, each followed by a `24 × 144 bytes × verify
columns` H2D copy. The analyzer matches both copies by target launch, direction, size and
stream. It reports their time and the GPU-idle part of the pre-copy windows (target graph
submission to first upload start; first upload end to second upload start). These windows
bound the callback durations from above but include scheduling and other dependency waits;
they are not measured host gather or disk service time. A dash means unavailable, not zero.
The row store serves hot RAM rows, then its LRU row cache, then coalesced O_DIRECT page reads.
The pinned server does not export per-round row-source counters to NVTX or other traced
activity. H2D bytes include hits and misses alike, so neither hot-section misses nor disk
row misses can be inferred from this trace; use the `/metrics` section where it is available.

GPU idle means no traced CUDA kernel, copy or memset, with a separate share for idle before
the target graph launch. It can indicate host-side delays but not their cause. Compare the two
C6 cells directly: if wall time grows with attention/KV activity while the Engram windows
stay small, Engram callback/H2D is unlikely to explain the slowdown. Large idle shares in
the pre-copy windows make the gather path a candidate, not proof of SSD misses. Large helper
join shares instead show waiting or joining on the primary. Compare verify widths and use the
short cells for scale; synthetic text and a warmed Engram cache do not reproduce production's
n-gram distribution or a specific disk stall.

The December 17 whole-decode run (`NSIGHT-1217.md`; recovered driver and client in
`/tmp/ninfer-nsys-1217.3dh064bm/`) launched an interactive Nsight session in the old dual-GPU
builder, then bracketed 3.5 seconds of simultaneous streaming decode with `nsys start` and
`nsys stop`. The `deepseek-helper-1214-TWSYfx` follow-up used the same synthetic prompt panel
with ROCprofv3 and per-layer helper timestamps. This launcher uses the same CUDA graph-node
method, not the additional ROCm instrumentation. The dual-GPU image's Nsight importer needs
`/src/out/nsyslibs` prepended to `LD_LIBRARY_PATH` for `libdw.so.1` and `libelf.so.1`.

CPU checks: `python3.11 -B out/tmp-prod/test_nsight_1214.py` and
`python3.11 -B out/tmp-prod/test_nsight_experts_1214.py`.
