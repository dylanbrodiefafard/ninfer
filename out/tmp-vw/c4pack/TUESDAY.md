# Two packs for Wednesday: from the expert lists to production

A has today's formats and MXB3. B has the same recipe with VQ4B6 in place of IQ1_M, and its own list, because
a VQ4B6 record is 146,432 bytes larger. A is the complete backup and goes first wherever both need the same
resource. 03u4n stays the way back.

Everything here is resumable: repeat a stopped command. Paths are below the main checkout.
`P` = `out/worktrees/deepseek-1214-c4-packb`; the server for 03u4n, A and B is `deepseek-1214-c4-vq4`.
Without that server, A alone runs from `out/worktrees/deepseek-1214-c4-merge` on `deepseek-1214-c4-server`.

## 1. Build the packs (CPU, beside production)

Inputs: the approved lists, and `merge.py`'s importance file of the finished collections.

```bash
export IMPORTANCE=.../importance.gguf
M=/ssdpool2nvme/local_llm/ninfer-dylan/models/deepseek-1214-packs
E=$P/out/tmp-vw/c4pack/run.sh
# Before approval, as soon as the importance and the books are final: the likeliest lists
LIST=.../likely-a.json $E $M/early-a encode
LIST=.../likely-b.json $E $M/early-b encode --share $M/early-a
# After approval: only what is still missing
LIST=.../final-a.json $E $M/max-1214-c4a encode --share $M/early-a --share $M/early-b
LIST=.../final-b.json $E $M/max-1214-c4b encode --share $M/max-1214-c4a --share $M/early-a --share $M/early-b
```

then `assemble` and `verify` for each pack with the same variables.

- `--share` copies every plane that A has in the same codec, after checking its SHA-256. It refuses planes from
  another importance file, checkpoint or encoder, and copies nothing from a layer that is not finished.
- The packer refuses a list whose pinned records do not fit the 5090, one over 82,385,141,760 routed bytes, and
  one that weakens a protected record. While `helper_default` is off for VQ4B6, it refuses B.
- `verify` checks that every VQ4B6 plane ends with the known books.
- `--inventory shared` builds the fallback in the older format; that file is 146 GB instead of 94 GB.
- The packer runs 24 workers at idle CPU priority on CPUs 8-15, 24-31, 4-7 and 20-23, about 0.3 GB each. They
  keep 30 GiB free, pause while `out/tmp-prod/TIMED-RUN`
  exists (the production gate's timed parts), and keep their disk traffic below 300 MB/s on average (`--max-mbps`).
- No step reads 03u4n's pack or the Engram table. The dense model comes from 03n's pack. Only the evening's
  first container and the start script read production's files.

| Step | CPU | Disk traffic | Time by day |
|---|---|---:|---|
| A encode, from nothing | about 17 CPU hours | 250 GB | about 1 h |
| B encode, about 7,100 VQ4B6 experts | about 24 CPU hours | 280 GB | about 1.4 h |
| assemble, each pack | small | 187 GB | 10 min at 300 MB/s |
| verify, each pack | about 2.4 CPU hours | 366 GB | 20 min at 300 MB/s |

Measured on 2026-12-21 at 23:37, beside both GPU runs and 18 to 21 busy CPUs of other work: a VQ4B6 expert
costs 12.2 CPU seconds with 16 workers and 11.5 with 24, an IQ1_M expert 6.6. The GPU run's layer times did not
grow. The workers got only about 8 CPUs, so 24 workers were hardly faster than 16. The times by day assume 18
free CPUs, which is what the host's records show for 10:00 to 17:30 on 12-18 and 12-21 (15 to 25). They are
estimates until the encode runs by day. The traffic counts reads and writes, as if nothing were cached.

Latest approval: list A by 13:00 and list B by 13:30, if the likely lists are encoded first and share at least
60% of the final planes; otherwise 12:00 and 12:30. Both leave about 1.5 hours to spare before 17:30.

## 2. Qualify them (Tuesday evening, production stopped)

```bash
G="$P/out/tmp-prod/deepseek_pack_gate.py"
$G --pack max-1214-c4b --backup max-1214-c4a --split layer-balanced --seal     # CPU, before 17:30; both plans
# 1. The parts that can block a pack, B first
$G --pack max-1214-c4b --execute --until 08:50 --only correct --only startup --only longctx --only server
$G --pack max-1214-c4a --execute --until 08:50 --only correct --only startup --only longctx --only server
# 2. Everything else
$G --pack max-1214-c4b --execute --until 08:50
$G --pack max-1214-c4a --execute --until 08:50
```

`--dry-run` shows when each part would end, `--report` the results. `--baseline-split` must be the split that
production uses with 03u4n on Tuesday.

A takes over from B's campaign what does not depend on A, and only finished work of the same build and settings:

| Part | A's own | Taken from B's session |
|---|---|---|
| `correct`, `startup`, `longctx` | all | nothing |
| `server` | nothing | all: it tests the program, with B loaded |
| `coding`, `starts` | nothing | B's runs score A as a fifth arm |
| `leaks`, `turns`, `replies` | its replies | 03u4n's replies; the seeds are the same |
| `speed` | its own pairs beside 03u4n | nothing: only neighbouring starts compare fairly |

| Step | Minutes | Ends, from 17:30 |
|---|---:|---|
| B: blocking parts | 60 | 18:30 |
| A: blocking parts | 44 | 19:15 |
| B: the rest, with A's scores | 322 | 00:35 |
| A: the rest | 107 | 02:25 |
| extra speed pairs of both | 120 | 04:25 |

When to give up on B:

- **17:30:** B is not verified, or its server or kernels have not passed. A runs alone on `deepseek-1214-c4-server`
  (5 h 52 min).
- **About 18:30:** a blocking part of B failed. If A passes the same part, the pack is at fault: A continues on
  this server and needs 5 h 52 min in all. If A fails too, the server is at fault: A moves to
  `deepseek-1214-c4-server`. Archive `out/tmp-prod/deepseek-pack-gate/max-1214-c4a` first and seal it there.
- **01:30:** the last time at which A can still start from nothing, with 1.5 hours to spare.
- **05:30:** the last time to leave B for A if A has its blocking parts and its scores (107 minutes, 1.5 hours to
  spare).

The parts of one pack alone:

| Order | Part | Estimate, min | Cards | Leave out if short |
|---:|---|---:|---|---|
| 0 | codec gate `primary`, `racecheck`; `helper` | 3, 11; 7 | 5090; R9700s | racecheck |
| 1 | `correct` | 27 | all | never |
| 2 | `startup` | 10 | all | never |
| 3 | `speed` (4 pairs, C1 to C12) | 39 | all | with a reason |
| 4 | `longctx` | 7 | all | never |
| 5 | `server` | 16 | all | never |
| 6 | `coding` | 40 | R9700s | with a reason |
| 7 | `leaks` | 41 | all | with a reason |
| 8 | `turns` | 65 | all | with a reason |
| 9 | `replies` | 27 | all | with a reason, second |
| 10 | `starts` | 80 | R9700s | with a reason, first |
| 11 | `speed-2`, `speed-3`, `speed-4` (2 pairs each) | 20 each | all | only by time |

The ten parts of the receipt add up to 5 h 52 min, and the extra speed pairs to one hour more. From 17:30 to
08:50 there are 15 hours, so one complete repetition fits. Four speed pairs resolve about 6%, ten about 3%.
The extra pairs are part of the plan: they run whenever they fit before `--until`, whatever the first four
showed. Otherwise the interval would be too narrow. `--report` says how many ran, and why the others did not.
Only `coding` and `starts` leave a card free, the 5090. They wait until both locks are free, so start `coding`
before any other 5090 work, and then the codec gate's 5090 parts beside it. The codec gate's `helper` part
can run beside a job that needs only the 5090.

`--until 08:50` means the next 08:50; the command prints the full date. It starts no part that is estimated to
end later, and never cuts off a part that runs. A step ends early
only when its output is silent, or at a backstop of three times the estimate. Stopping the command also ends
its container or its scoring workers; a repeated command skips finished steps.

To start without a measured part, when the owner decides so:

```bash
$G --pack max-1214-c4b --finish --without starts --reason "..."
```

The start script then also needs `--accept-gate-status`, as it does when coding is clearly worse.
The build has to allow MXB3 on the R9700s (`helper_default` in `iq_expert_record.h`); `--seal` checks it.
`auto` keeps on the 5090 only the codecs whose flag is off: MXFP4, or none once its flag is on too. The packer
reads the flags of its own checkout, so pack from the revision that the server is built from.

Someone has to read the replies that `--report` counts as leaks, loops or broken calls.

## 3. Start it (Wednesday)

```bash
$P/out/tmp-prod/start-deepseek-1214.sh --pack max-1214-c4b --dry-run --build deepseek-1214-c4-vq4
$P/out/tmp-prod/start-deepseek-1214.sh --pack max-1214-c4b --execute --build deepseek-1214-c4-vq4
```

The same commands with `max-1214-c4a` start the backup. The script reads the pack, server, split and pins from
the gate's receipt. The way back to 03u4n is one command, printed by `--help`.

## The servers

- `deepseek-1214-c4-vq4`: `deepseek-1214-c4-server` plus `deepseek-1214-codec-vq4`. It must load 03u4n, A and B.
- `deepseek-1214-c4-server`: `deepseek-main-cand1222` (1d020f39f), `deepseek-1214-codec` and
  `deepseek-1214-c4-pack`.

Each builds into `/build/<name>` in `ninfer-builder-dylan`; publish `source-revision` there only after the build
and its CPU tests pass.
