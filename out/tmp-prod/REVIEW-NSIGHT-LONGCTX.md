# GO — DeepSeek 1214 Nsight long-context campaign

Reviewed `ad6e76c00..19d735bec` against review 6 and the local production manifest for
`max-1214-protected-03u4n`. GO to attempt the isolated run after production is stopped.
This is not live qualification of either C6 cell. No GPU, Docker daemon, or server was used.

## Findings

- **MoE attribution undercounts identifiable expert work.**
  `out/tmp-prod/nsight_capture_1214.py:52–61,411–419` puts `moe_group_kernel` and
  `moe_merge_kernel` in `other_cuda` even though they are routed-expert operations
  (`src/ops/launcher/iq_clamped_experts.cu:147–182`). In read-only replay, classifying those
  two names as MoE raised the short-cell medians by 0.22–0.50 percentage points. This is
  non-blocking for the run: treat the MoE column as a lower bound, not the complete cost.
- **The trace is not guaranteed to contain 3.5 seconds at C6.** The readiness events latch
  after four nonempty SSE chunks; they do not track whether those requests are still live
  when tracing starts (`out/tmp-prod/nsight_capture_1214.py:253–264,280–309`). Early EOS or
  staggered admission can shorten the usable overlap. The analyzer rejects zero settled
  full-width intervals but accepts one (`out/tmp-prod/nsight_capture_1214.py:512–541`).
  Check the reported round count and verify widths before using either cell's medians to
  compare bottlenecks. This does not let a trace with no C6 decode publish as C6.

## Verification

- **Lock custody, cutover, and overrun.** Both production flocks are acquired in production
  order inside the private container and inherited by the workload. The watchdog keeps its
  FDs through termination and reaping; the workload retains its copies if PID 1 is force
  stopped. The container still has no network or published ports. `--stop-prod` is opt-in and
  compares production argv before stopping the full ID, not the name
  (`out/tmp-prod/nsight_1214.py:68–169,204–231,393–405,897–901,973–977`). A failed or timed-out
  `docker exec` aborts the attempt rather than moving on with a possibly live capture worker.
  The client's `finally` closes the guard pipe; the guard stops/removes the recorded container
  and has a four-minute cleanup budget. The watchdog independently sees a stale heartbeat
  after 60 seconds (10-second refresh) or the deadline even if the Docker client dies.
  The prior review's global GPU-idleness race after own-ID removal remains non-blocking
  (`out/tmp-prod/nsight_1214.py:624–717,728–731,783–835`).
- **Deadlines.** All six cells sum to 60 minutes including the 12-minute readiness allowance;
  the relative watchdog limit is 90 minutes for all six and shrinks on resume. `--until`
  replaces that relative limit, even when more than 90 minutes away. The client and watchdog
  enforce the cutoff, and the launcher checks the next cell's complete worker allowance
  before invoking it: 270, 720, or 1,080 seconds. Teardown can extend past the cutoff
  (`out/tmp-prod/nsight_1214.py:85–109,381–386,449–453,734–736,783–809,875–892`).
- **C6 capacity and reuse.** The manifest sets 16 lanes, max context 262,144, KV capacity
  2,970,000 (46,407 pages resolved), and a 6,144 MiB RAM tier with 16 system entries. At
  the upper edge of each accepted prompt range, including the 768-output limit, six lanes
  need at most 9,546 or 18,066 pages. Even retaining both priming lanes adds at most 4,578
  pages, still under half the pool. The two RAM prefix images fit comfortably at roughly
  260 MiB combined, including compressed pages and continuation state
  (`src/targets/deepseek_v4_1_flash/impl/runtime/state.cpp:11–20,64–79`). The prime and all six
  streams send the same OpenAI system messages and vary only the user suffix. The frontend
  captures before the user-turn marker; the prime writes that entry, and disposable RAM
  restores do not consume it (`src/targets/deepseek_v4_1_flash/impl/frontend/frontend.cpp:148–173`,
  `src/targets/deepseek_v4_1_flash/impl/engine/engine_program.cpp:869–910`,
  `src/runtime/kv_tiers/host_tiers.cpp:56–62`). The same pinned build's production logs show
  system-prefix RAM hits, though not for these prompts at C6. Publication requires all six
  usage receipts to be within 1% of target and to show no more than 256 uncached tokens each,
  plus independently identified full-width settled CUDA rounds
  (`out/tmp-prod/nsight_capture_1214.py:171–223,265–314,512–541`,
  `out/tmp-prod/nsight_1214.py:530–553`).
- **Attribution.** The 40 per-layer acquire/join kernels identify a target graph; the
  verify shape and commit/readback determine batch width and settlement. Acquire/join is
  primary-GPU wait plus reduction, not R9700 kernel time. Draft sampler markers identify
  the draft graph; attention/KV and other tagged shares are unions of the identified
  kernels' intervals. The two matched Engram H2Ds agree with the pinned feeder's two
  same-stream callback/upload pairs of `24 × 144` bytes per target column. The pre-upload
  windows bound host gather but include dependency and scheduling time; neither the windows
  nor upload bytes measure disk misses. Idle is the complement of traced CUDA kernels,
  copies, and memsets, not a host or AMD activity metric
  (`out/tmp-prod/nsight_capture_1214.py:320–466`,
  `src/targets/deepseek_v4_1_flash/impl/runtime/engram_feeder.cpp:181–199`).

All 18 Python 3.11 CPU tests passed, including mock long streams, cutoff, stale heartbeat,
and lock retention. `bash -n` and `git diff --check` passed. Read-only replay of the
December 17 C1/C8/C12/C16 SQLite exports recovered 235/85/83/67 complete rounds and found
both Engram uploads in every selected round. These are short-context traces, not evidence
of tonight's long-context timing, cache hit rate, or live GPU teardown.
