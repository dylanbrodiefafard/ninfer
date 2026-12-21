# Production DeepSeek 1214 Nsight launcher

```sh
manifest=/path/to/the/production/incident/manifest.json
out/tmp-prod/nsight-1214.sh --production-manifest "$manifest" --pack max-1214-protected-03u4n --dry-run --until 18:00
out/tmp-prod/nsight-1214.sh --production-manifest "$manifest" --pack max-1214-protected-03u4n --execute --until 18:00
```

Use a future cutoff **today in the host's local time**. The default is to refuse when
`ninfer-serve-1214-prod` is running. Append `--stop-prod` to preview or authorize a stop of
that exact container by full ID. The manifest must match the running server's argv for an
authorized stop. The launcher prints the restart command for that server and never restarts it.

The profiler has its own container and loopback namespace: no published ports, no proxy
attachment, and no network alias. It passes the manifest's server argv verbatim, including both
telemetry paths. A writable bind overlays that exact container directory with the attempt's
private `telemetry/` directory, so production telemetry files are never opened. If `--pack`
explicitly selects a different pack, only the artifact argument changes. Use the same manifest
when resuming. The image, read-only weights and build, CUDA and HIP devices, runtime options,
and on-start SHA-256 checks follow `start-deepseek-1214.sh`. Allow time for hashing and model
startup.

The launch takes the existing queue and GPU locks non-blockingly, in that order. A detached
host guard inherits both before it can start the container. Client exit (including SIGKILL) or
the cutoff triggers removal by the recorded full ID. The guard releases the locks only after a
successful all-state Docker listing confirms the ID is gone and the NVIDIA primary and both
AMD helpers report no compute processes. `nvidia-smi` and `amd-smi` must be on `PATH`. If removal
fails or cleanup cannot be verified, the launcher exits nonzero and prints the exact cleanup
command; the guard keeps checking with both locks held. If the client was killed, the command
is in the attempt's `guard.log`. Do not kill the guard to free the locks; resolve the container,
GPU activity, or failing status probe and let the guard verify cleanup.

Results go to `profiles/nsys/deepseek-1214-prod/<pack>/<identity>/`. Completed `c1`, `c8`,
`c12`, and `c16` directories hold the `.nsys-rep`, SQLite export and metrics. `summary.md` is
updated after each capture and reports total prefix reuse in cached tokens for each cell.
Requests use deterministic, cell-specific prompt prefixes and `ninfer.cache_write: false`.
After the timed trace ends, the worker drains each stream to read its usage: every stream
must report zero cached tokens before the cell can be published. Allow time for this drain
as well as the timed capture and export. Re-run the same command with a new cutoff to skip
completed captures or recover a flushed trace with its usage receipt. Incomplete or rejected
traces remain with the attempt logs. The identity includes production input pins, the server
argv and the worker source.

The December 17 whole-decode run (`NSIGHT-1217.md`; recovered driver and client in
`/tmp/ninfer-nsys-1217.3dh064bm/`) launched an interactive Nsight session in the old dual-GPU
builder, then bracketed 3.5 seconds of simultaneous streaming decode with `nsys start` and
`nsys stop`. The `deepseek-helper-1214-TWSYfx` follow-up used the same synthetic prompt panel
with ROCprofv3 and per-layer helper timestamps. This launcher uses the same CUDA graph-node
method, not the additional ROCm instrumentation. The dual-GPU image's Nsight importer needs
`/src/out/nsyslibs` prepended to `LD_LIBRARY_PATH` for `libdw.so.1` and `libelf.so.1`.

CPU checks: `python3.11 -B out/tmp-prod/test_nsight_1214.py`.
