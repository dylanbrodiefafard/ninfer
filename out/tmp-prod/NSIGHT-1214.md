# Production DeepSeek 1214 Nsight launcher

```sh
out/tmp-prod/nsight-1214.sh --pack max-1214-protected-03u4n --dry-run --until 18:00
out/tmp-prod/nsight-1214.sh --pack max-1214-protected-03u4n --execute --until 18:00
```

Use a future cutoff **today in the host's local time**. The default is to refuse when
`ninfer-serve-1214-prod` is running. Append `--stop-prod` to preview or authorize a stop of
that exact container; the launcher prints the restart command for the running pack, which may
not be the profiling pack. It never restarts it. The launch takes the existing queue and GPU
locks non-blockingly, in that order, and holds both through container cleanup. The profiler has
its own container and loopback namespace: no published ports, no proxy attachment, and no
network alias. The image, read-only weights and build, CUDA and HIP devices, runtime options,
and on-start SHA-256 checks follow `start-deepseek-1214.sh`. Allow time for hashing and model
startup. Logs use a private attempt directory. The deadline covers startup and trace export;
any in-progress capture can be interrupted, and container removal uses the recorded full ID.

Results go to `profiles/nsys/deepseek-1214-prod/<pack>/<identity>/`. Completed `c1`, `c8`,
`c12`, and `c16` directories hold the `.nsys-rep`, SQLite export and metrics. `summary.md` is
updated after each capture. Re-run the same command with a new cutoff to skip completed
captures or recover a flushed trace. Incomplete or rejected traces remain with the attempt logs.
The identity includes production input pins, the server argv and the measurement code.

The December 17 whole-decode run (`NSIGHT-1217.md`; recovered driver and client in
`/tmp/ninfer-nsys-1217.3dh064bm/`) launched an interactive Nsight session in the old dual-GPU
builder, then bracketed 3.5 seconds of simultaneous streaming decode with `nsys start` and
`nsys stop`. The `deepseek-helper-1214-TWSYfx` follow-up used the same synthetic prompt panel
with ROCprofv3 and per-layer helper timestamps. This launcher uses the same CUDA graph-node
method, not the additional ROCm instrumentation. The dual-GPU image's Nsight importer needs
`/src/out/nsyslibs` prepended to `LD_LIBRARY_PATH` for `libdw.so.1` and `libelf.so.1`.

CPU checks: `python3.11 -B out/tmp-prod/test_nsight_1214.py`.
