# DeepSeek main: 1214 integration and release gate

`deepseek-main` is the production source line. Merge finished DeepSeek work into it and build
from a committed revision on that line. `/build/deepseek-main/source-revision` names the exact
source snapshot used for that build and its server SHA-256, on one line separated by a space;
publish it atomically only after a successful build. The gate binds that revision and server
SHA-256 to its results. The production launcher writes `attempt.json` before starting, and
publishes `manifest.json` only after `/health` returns 200 inside that exact new container.
Failed and unconfirmed attempts do not change lineage. The observed serving max-c2 launch
`5bda55aba` is admitted as the one historical readiness record. For the first migration,
both it and cal1 prod `839e7ab0f` are required; after that, check the last confirmed deployment.
The explicit `--allow-rollback` exception lists omitted commits and does not waive other pins.

## Merge conflicts

| File | Resolution |
|---|---|
| `AGENTS.md` | Retained the profile-specific routing priors and matched-keep rule. |
| `docs/maintainer/quantization-damage.md` | Retained the extended max-profile decision-metric, gap attribution, and gate process; prod's baseline process is included there. |
| `docs/serving.md` | Added prod's vendor reasoning replay precedence and validation; kept max-c2's Qwen-only framing guard and DeepSeek content-close contract. |
| `plans/deepseek-1214-quantization-damage.md` | Retained the candidate results and current routed-first gate order; prod's conflicting pending-gate table and ordering were superseded. |
| `src/serve/generation_service.cpp` | Kept protocol-selected reasoning logprobs and used the existing recovery callback to log once, rather than introducing a second console emission in the handoff. |
| `src/serve/generation_service.h` | Kept protocol selection and the existing recovery callback signature; the callback captures the request ID. |
| `src/serve/http_server.cpp` | Kept chat reasoning logprobs for both stream and non-stream and the owned log context on stream callbacks; imported the warning on longer ignored reasoning. |
| `src/targets/deepseek_v4_1_flash/impl/engine/engine_program.cpp` | Initialize the S30 picker and open tiers with max-c2's bound model identity. |
| `src/targets/deepseek_v4_1_flash/impl/frontend/frontend.cpp` | Carry token origins through channel stop-string holds/refunds; detect visible content and terminate on content think-close with max-c2's policy. |
| `src/targets/deepseek_v4_1_flash/impl/frontend/output_parser.h` | Kept turn-terminator semantics with prod's committed-token attribution parameter. |
| `tests/ops/test_iq_clamped_experts.cpp` | Kept mixed MXFP4/IQ coverage and added prod's 20-column pure-IQ shape. |
| `tests/targets/deepseek_v4_1_flash/test_converter.py` | Kept wrong-family rejection and the mixed-keep rejection case. |
| `tests/targets/deepseek_v4_1_flash/test_engine_real.cpp` | Kept the profile/SSD transitions, but use fixed K5 in existing numerical comparisons instead of allowing S30 to change the arithmetic route. |
| `tests/targets/deepseek_v4_1_flash/test_output_session.cpp` | Kept the EOS/think-close terminator mask case. |
| `tools/convert/deepseek_v4_1_flash/route_counts.py` | Retained both the audited full-model source-ID mode and the assistant-generated packed-keep mode under mutually exclusive flags. |

Thinking-type `f881437c8` and Engram metrics `2ff4a80f0` merged without conflicts. The
nothink-close branch was not merged.

## Placement, picker and flag comparison

- The 03u4n invocation selects **decomp**, whose active source IDs join the audited full-1214
  count table. `2502f9a8b` measures a 192-wide pruned cal1 keep; it cannot supply counts for
  decomp-only records and reflects a different model/route policy. Leave decomp's existing
  planner input untouched (the full count table is byte-identical). The generated count and keep
  arrays in `2502f9a8b` match the incumbent cal1 policy already shipped in max-c2 exactly. Keep that
  policy for cal1 and the teacher-forced policy for code.
- K3 full walks from today's plain-sampling log had survival by hop of 0.821 / 0.632 / 0.477
  (342,209 walks; 0.644 accepted per drafted token). The 1017 pooled startup prior transferred
  to plain sampling predicts 0.727 / 0.556 / 0.438 (0.574). With the seed times it still ranks
  K3 first at C4, K4 narrowly first at C6 and K2 first at C12; substituting today's survival
  through K3 still favors drafting over K0 at each of those widths. This is a startup sanity
  check, not a speed prediction. Clean timings supersede seed timings per arm/context; request
  hazards update on each eligible settled round with roughly 11 rounds' evidence half-life.
  Probe opportunities occur about every 32 rounds, with the pooled and timing roles split;
  cross-arm calibration takes longer than request-local adaptation. No priors were retuned.
- Compared `start-deepseek-1214.sh` with `start-clientlog-2026-12-16.sh` and its pair wrapper.
  Same helpers/ordering, static residency, DSpark adaptive flag, replay prefill, C16/context/KV
  and RAM/Engram capacity, sampler and telemetry; explicit T=1, top-p=1 match cal1 defaults.
  The substantive execution change is **03u4n decomp vs cal1**: broader active inventory and
  different record codecs/placement can change per-round cost and acceptance. The production
  binary's missing S30, not a flag change, explains K0 at C4+. Startup rehashes affect readiness,
  not warmed decode.

## Run after production is stopped

```sh
python3.11 -B out/tmp-prod/deepseek_main_gate.py --dry-run
python3.11 -B out/tmp-prod/deepseek_main_gate.py --execute --only engine
python3.11 -B out/tmp-prod/deepseek_main_gate.py --execute --only c16
python3.11 -B out/tmp-prod/deepseek_main_gate.py --execute --only ab
out/tmp-prod/start-deepseek-1214.sh --pack max-1214-protected-03u4n --dry-run
```

| Part | Estimate | Cap | Resumes by |
|---|---:|---:|---|
| `engine` | 15 min | 22 min | Engine case |
| `c16` | 9 min | 13 min | mode (K0, K5, adaptive) |
| `ab` | 47 min | 55 min | restart pair |
| all | 71 min | 90 min | |

Without `--only`, `--execute` runs all three under one lock acquisition. The estimates come from
earlier Engine logs, server starts and decode rates, not from a run of this gate. Times start
after both locks are acquired and include one hash pass of the artifact and n-gram table per
launch (about 3 minutes). Repeat a command to resume it. Receipts are under
`out/tmp-prod/deepseek-main-gate/`: `engine.json`, `c16.json` and `ab.json`, then `complete.json`
once all three exist and every main server used the same expert placement. `complete.json` records
completion of the campaign; it holds the speed verdict below but is not a deploy approval, and the
launcher accepts it whatever the verdict says.

The gate neither stops nor contacts production. It checks that production and the legacy server
are down, waits for both GPU locks without a scheduled start time, and re-acquires the same lock
inodes inside a network-isolated container. The worker and GPU children inherit the descriptors.

The plan binds both servers, the Engine test, the inputs and the gate scripts. The Engine test
hash is pinned in the script for the exact main server it was built with; a new build needs a new
entry. The worker copies the three binaries into a private in-memory directory, hashes the copies,
and runs only those, so a rebuild in the shared volume cannot change the bytes under test. A
served receipt is written only after its server passed the closing liveness and allocation checks.

**Engine.** Replay and profile-specific retained/SSD transitions on 03u4n and the ordered helpers.

**C16.** Three main starts at 16 lanes and the production KV budget (2,970,000 requested tokens):
fixed K0, fixed K5 and adaptive, each with a warm-up and two measured waves. The server captures
the plain K0 graph of every width before it is ready, so K0 must replay with no later preparation.
A drafting arm must be captured at its first full-width use, warm-up included, and then replay.
The ramps between waves use more shapes than the device keeps, so an arm may be recaptured at the
start of a wave; a recapture while its wave runs at full width fails. `graph_turnover` in each
receipt counts evictions, recaptures and drafting shape switches at every width. The server's
graph cache replaces its least recently used shape at the free-memory floor, so in the adaptive case
recaptures should stay well below shape switches; near-equality means that it still thrashes. The
adaptive server also runs the `thinking.type=disabled`
smoke. The server logs graph allocation failures even if eviction allows a retry; any fails.

**A/B.** Six pairs of adjacent visits, alternating AB and BA; every visit is a fresh server start
with the production flags. Prompts and seeds match within a pair and differ between pairs. Pairs
2 and 3 reverse the cell order.

| Width | Cells per visit | Pairs | Purpose |
|---|---|---:|---|
| C4 | code and prose, 3 waves each, 512 measured tokens per lane | 6 | decision, target half-width 5% |
| C6 | code and prose, 2 waves each, 512 measured tokens per lane | 6 | decision, target half-width 5% |
| C1, C2 | code and prose, 3 and 2 waves, 256 tokens per lane | 4 | screen for a slowdown of about 10% |
| C12, C16 | code, 1 wave, 256 tokens per lane | 4 | screen for a slowdown of about 10% |

Each cell first runs a full-width warm-up that must include at least 12 rounds without a graph
preparation. Production does not log preparations; it runs only K0 from C4 up, whose graphs exist
before readiness, so there the check covers full width alone. A wave in which a stream ends before
the window is replaced whole, at most twice, under the same rule in both arms, and counted.

The primary metric is `full_width_tok_s`: client wall-clock decode of all tokens while every lane is
inside the window, output ranks 32 to 544 (288 for screens). `ab.json` gives the mean
main/production ratio per width and panel with a 95% Student t interval over restart pairs, every
pair's delta, each arm's spread across visits (an upper bound on restart noise, since prompts
differ between pairs), and whether the half-width met its target. The speed verdict is `pass` if the
interval's lower bound is above 0 at C4 and C6 and above -10% at C1, C2, C12 and C16; otherwise it
is `inconclusive` and names the widths. The cohort rate, from the first lane's first rank to the
last lane's last, is secondary: it includes the arrival stagger and the wait for the slowest lane,
which penalizes drafting because plain lanes advance in lockstep, and which a server that refills
finished lanes does not pay. The code prompts offer a tool but set `tool_choice` to `none`, because
a call would end the turn early.

Each arm must keep one expert placement across its restarts. If the arms' placements differ, the
run continues, records both digests and sets `placement_differs` in the verdict: each build would be
deployed with its own placement.

Lanes and waves are never counted as independent replicates. The per-visit records add p95
inter-token gap, forward-only round time (max-c2's `replay_ms` is already forward-only; main
subtracts `settlement_ms`), tokens per round, arm counts, acceptance and graph preparations.
