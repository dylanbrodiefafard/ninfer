# Production DeepSeek 1214 Nsight launcher

```sh
out/tmp-prod/nsight-1214.sh --pack max-1214-protected-03u4n --dry-run
out/tmp-prod/nsight-1214.sh --pack max-1214-protected-03u4n --execute
# Optional: append --until 18:00 for a scheduled cutoff.
```

Without `--until`, captures run to completion with no campaign deadline. With `--until`, use a
future cutoff **today in the host's local time**. The launcher does not start a capture unless
its full 270-second worker budget (including drain and export) fits before the cutoff. The
container watchdog enforces the cutoff even if the profiling client exits or hangs.

The launcher refuses when `ninfer-serve-1214-prod` is running. Append `--stop-prod` to preview or
authorize a stop of that exact container by full ID. The manifest must match the running server's
argv for an authorized stop. The launcher prints the restart command and never restarts it.

The launcher selects the latest incident manifest across all packs in
`/home/battlefront/ai/deepseek-1214-calib/private/prod-incidents` by its UTC start timestamp.
`--production-manifest PATH` asserts that selection; it cannot select an older incident.
`--pack` must match the selected manifest. To profile a different artifact deliberately, pass
`--pack PACK --pack-override PACK`. The replacement is pinned from that pack's published step-3
receipt and bound at the original artifact path, so even the override leaves server argv unchanged.

The profiler has its own container and loopback namespace: no published ports, no proxy
attachment, and no network alias. It passes the selected manifest's server argv verbatim,
including both telemetry paths. A writable bind overlays that exact directory with the attempt's
private `telemetry/` directory, so production telemetry files are never opened. The image,
build and input pins come from the manifest (except for the explicit artifact override). CUDA
and HIP devices and on-start SHA-256 checks follow `start-deepseek-1214.sh`. Allow time for
hashing and model startup.

The container mounts the same queue and GPU lock files as production and acquires them
non-blockingly, in that order, before hashing or starting Nsight. The profiled workload holds
both locks even if host cleanup fails or the detached host guard is killed. Do not unlink or
replace the lock files during production or profiling.

Docker writes the full container ID to the attempt's `container-id` file before startup.
Client exit (including SIGKILL) or `--until` triggers host cleanup. The guard retries removal
by that ID and checks that the NVIDIA primary and both AMD helpers have no compute processes.
`nvidia-smi` and `amd-smi` must be on `PATH`. Host cleanup stops trying after four minutes;
that limit does not release the locks of a running container. If cleanup fails, use the exact
`docker rm -f <full-id>` command reported in `guard.log` or construct it from `container-id`
if the guard was killed. Verify GPU idleness before restarting production.

Results go to `profiles/nsys/deepseek-1214-prod/<pack>/<identity>/`. Completed `c1`, `c8`,
`c12`, and `c16` directories hold the `.nsys-rep`, SQLite export and metrics. `summary.md` is
updated after each capture and reports total prefix reuse in cached tokens for each cell.
Requests use deterministic, cell-specific prompt prefixes and `ninfer.cache_write: false`.
After the timed trace ends, the worker drains each stream to read its usage: every stream
must report zero cached tokens before the cell can be published. Allow time for this drain
as well as the timed capture and export. Re-run the same command with a new cutoff to skip
completed captures or recover a flushed trace with its usage receipt. Incomplete or rejected
traces remain with the attempt logs. The resume identity uses the pack, server and Engram
SHA-256 pins, server argv with only the incident-specific telemetry directories omitted, and
Nsight launch and start trace flags. A production restart with the same inputs and settings,
a new cutoff, or a new attempt path does not invalidate completed captures.

The December 17 whole-decode run (`NSIGHT-1217.md`; recovered driver and client in
`/tmp/ninfer-nsys-1217.3dh064bm/`) launched an interactive Nsight session in the old dual-GPU
builder, then bracketed 3.5 seconds of simultaneous streaming decode with `nsys start` and
`nsys stop`. The `deepseek-helper-1214-TWSYfx` follow-up used the same synthetic prompt panel
with ROCprofv3 and per-layer helper timestamps. This launcher uses the same CUDA graph-node
method, not the additional ROCm instrumentation. The dual-GPU image's Nsight importer needs
`/src/out/nsyslibs` prepended to `LD_LIBRARY_PATH` for `libdw.so.1` and `libelf.so.1`.

CPU checks: `python3.11 -B out/tmp-prod/test_nsight_1214.py`.
