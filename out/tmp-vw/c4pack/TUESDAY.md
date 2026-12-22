# Candidate 4: from the expert list to production

Everything here is resumable: repeat a stopped command. Paths are below the main checkout.
`P`= `out/worktrees/deepseek-1214-c4-pack`, `G` = `out/worktrees/deepseek-1214-c4-merge`.

## 1. Build the pack (CPU, may run beside production)

Inputs: the approved list, and `merge.py`'s importance file of the finished collections.

```bash
export LIST=.../final.json IMPORTANCE=.../importance.gguf
W=/ssdpool2nvme/local_llm/ninfer-dylan/models/deepseek-1214-packs/max-1214-c4
$P/out/tmp-vw/c4pack/run.sh $W encode   --threads 16
$P/out/tmp-vw/c4pack/run.sh $W assemble
$P/out/tmp-vw/c4pack/run.sh $W verify  
```

- `--pins` is how the server will start. The packer refuses a list whose pinned records do not fit the 5090,
  a list over 82,385,141,760 routed bytes, and one that weakens a protected record.
- `--inventory shared` builds the fallback in the older format. That file is 146 GB instead of 94 GB, because
  the loader binds all cal1 planes; start-up hashing then takes about half a minute more.
- The packer and its workers run at idle priority, so production always goes first. A busy host makes the
  encode slower; its CPU seconds do not depend on that.
- The packer pauses below 30 GiB of free memory and while `out/tmp-prod/TIMED-RUN` exists.
- `verify` reads 94 GB from the pack and 70 GB from the checkpoint, neither of them production's files.

| Step | Measured time |
|---|---|
TIMES

## 2. Qualify it (Tuesday evening, production stopped)

```bash
$G/out/tmp-prod/deepseek_pack_gate.py --pack max-1214-c4 --split layer-balanced --pins auto --seal     # CPU, before 17:30
$G/out/tmp-prod/deepseek_pack_gate.py --pack max-1214-c4 --dry-run                   # when each part would end
$G/out/tmp-prod/deepseek_pack_gate.py --pack max-1214-c4 --execute --until 08:50
$G/out/tmp-prod/deepseek_pack_gate.py --pack max-1214-c4 --report
```

`--baseline-split` must be the split that production uses with 03u4n on Tuesday.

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
$G/out/tmp-prod/deepseek_pack_gate.py --pack max-1214-c4 --finish --without starts --reason "..."
```

The start script then also needs `--accept-gate-status`, as it does when coding is clearly worse.
The build has to allow MXB3 on the R9700s (`helper_default` in `iq_expert_record.h`); `--seal` checks it.
`auto` keeps on the 5090 only the codecs whose flag is off: MXFP4, or none once its flag is on too. The packer
reads the flags of its own checkout, so pack from the revision that the server is built from.

Someone has to read the replies that `--report` counts as leaks, loops or broken calls.

## 3. Start it (Wednesday)

```bash
$G/out/tmp-prod/start-deepseek-1214.sh --pack max-1214-c4 --dry-run --build deepseek-1214-c4-server
$G/out/tmp-prod/start-deepseek-1214.sh --pack max-1214-c4 --execute --build deepseek-1214-c4-server
```

The script reads the pack, server, split and pins from the gate's receipt. The way back to 03u4n is one
command, printed by `--help`.

## The server

`deepseek-1214-c4-server` holds `deepseek-main-cand1222` (1d020f39f), `deepseek-1214-codec` and
`deepseek-1214-c4-pack`. They merge without conflicts. It builds into `/build/deepseek-1214-c4-server` in
`ninfer-builder-dylan`; publish `source-revision` there only after the build and its CPU tests pass.
