# S31 pair qualification — GPU run pending

**Do not start while production or another GPU user owns the cards.** This gate does not stop
production, launch on its port, or change any deployed flags. It uses the RTX 5090 and the Hot
`0000:03:00.0` and Cold `0000:16:00.0` R9700s on independent admitted links (at least Gen4 x8/x8/x4).
Baseline A is `/build/deepseek-morning/apps/ninfer-serve` with production map
`same_layer-be5b9edda07bdaee`;
B is `/build/deepseek-s31/apps/ninfer-serve` with the served ranked map and startup mirrors. Both
are HIP-enabled Release builds. An OOM, skip, timeout, topology mismatch or missing cell does
not qualify the candidate. Do not change production based on CPU-only results.

## Offline preflight (safe while GPUs are busy)

From this host checkout, after the CPU build (see [REPORT.md](REPORT.md)):

```sh
python3.11 -I out/tmp-s31/gpu_gate.py --dry-run
```

This uses `docker exec -i` in `ninfer-builder-dual-gpu` with all GPUs hidden. It checks the
loopback port is available, resolves both server executables and checks their compiled map IDs
and CLI options, and checks the exact local GSQ-RCO Coder DSpark artifact, IQ4_NL Engram file,
test binaries, and CTest discovery. `--run` repeats this preflight before taking either lock. The
offline check does not reserve hardware, load weights, initialize a GPU, launch a server or issue
requests.

## One supervised GPU reservation, at most 90 minutes

Once the owner has released the hardware, run from the host:

```sh
python3.11 -I out/tmp-s31/gpu_gate.py --run
```

Leave `out/tmp-s31/gpu/` absent before launch; archive the directory between runs. The supervisor
uses the shared GPU locks and idle check (up to 30 seconds), then hands both locks into Docker
with `docker exec -i`. It owns the only test processes and keeps both locks until they exit.
It bounds every stage as well as the whole run. Each stage runs in its own process group;
interruption, disconnect or deadline stops only that group, with TERM and then KILL if necessary.
Each normal serving stop signals its own child through a pidfd and waits for that exact process
before starting another. Readiness must return that child's unique model ID on `127.0.0.1:18083`.
Never use `pkill`, kill a Docker client as a substitute for stopping its server, or stop the
production process if any check fails. If a child survives KILL, the runner fails and keeps the
locks quarantined until cleanup completes.

| Stage | Hard cap | Evidence |
| --- | ---: | --- |
| Dispatch | 6 min | Candidate partition and fused mailbox GPU oracles under memcheck and racecheck; both fused publishers must move Primary records to Hot and to Cold |
| Stocked copy | 5 min | Candidate P5, real static ranked banks and teacher-forced replay-prefilled decode: check joined compact IDs against router columns, require Primary-to-helper coverage, and match each copy-bearing BF16 partial bitwise against same-packet replay with a fresh artifact bank |
| Engine suite | 37 min | Candidate pair: base, RAM/SSD KV tiers, prefill scheduling, DSpark logprobs, replay; require all five CTests to pass, not skip |
| A1 → B1 → B2 → A2 | 10 min per leg | One fresh server per leg; five concurrency cells each for code and prose |
| Compare | 1 min | Per-leg summary and paired results; any incomplete cell leaves the gate pending |

The stage caps sum to 89 minutes within the 90-minute reservation, which also caps handoff and
scheduling. The stage deadlines reserve time for shutdown. The Engine gate sets both helper
addresses, unsets `NINFER_DEEPSEEK_V4_1_FLASH_ADAPTIVE`, forces
`NINFER_DEEPSEEK_V4_1_FLASH_REPLAY_DSPARK=1` and uses `ctest --parallel 1`. Its exact CTest selection,
artifact paths, device filters, and commands are in [`gpu_gate.py`](gpu_gate.py). Only the candidate runs the Engine tests. They exercise the pair
with real weights, including durable-only prefill. The Op gate independently checks exact
publication, partition/column maps and FP32 join order. The stocked-copy gate isolates the bank
and response path at the same assignment and BF16 boundary, not the logits of two different
assignments. No cross-placement greedy agreement is required.

## Served comparison

Both arms use the registered **production sampler** (`--no-p-less-sampling`, no sampling
parameter overrides), adaptive DSpark, `--prefill-mode replay`, static residency,
`--kv-capacity 2970000`, 6 GiB KV RAM, 4 GiB Engram RAM, and production limits. No extra primary flex, adaptive movement, or
round diagnostic stamps. Each arm sends the same synthetic code and prose requests with the
same seeds at C1/C4/C8/C12/C16, with fixed per-cell generation caps and disposable state.
Rows within a wave start together and the second pair reverses the cell order. Before sending
requests, require the exact startup map `same_layer-be5b9edda07bdaee` for A. B must identify the
served ranked map and have
less than one smallest encoded record of unused usable space per helper. The startup reserve
is not part of usable bank space, so physical free VRAM is not expected to reach zero.

Compare A1/B1 and A2/B2. `summary.json` retains actual C/K mix, median replay time, tokens per
round, matched decode tok/s, wall throughput, prefill tok/s and TTFT separately. The comparison
requires 32 rounds per scored exact C/K in every leg, with scored shapes covering at least 60%
of each wave. It excludes materially early finishes, recovery, more than 5% output count drift,
and joint C/K total variation above 0.15. A missing or inconclusive cell is not a win. Require
at least one repeatable decode gain above within-arm drift, no repeatable matched-decode loss
above the larger of 5% or within-arm drift, and no repeatable prefill loss beyond 10%. Inspect
acceptance and round latency together: routing can change sampled trajectories and tokens per
round without making a forward faster. See `gpu/comparison.json` and each leg's startup log
before drawing a conclusion or proposing deployment.
