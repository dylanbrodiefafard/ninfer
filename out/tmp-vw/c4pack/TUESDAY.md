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
- The packer pauses below 30 GiB of free memory and while `out/tmp-prod/TIMED-RUN` exists.
- `verify` reads 94 GB from the pack and 70 GB from the checkpoint, neither of them production's files.

| Step | Measured time |
|---|---|
TIMES

## 2. Qualify it (Tuesday evening, production stopped)

```bash
$G/out/tmp-prod/deepseek_pack_gate.py --pack max-1214-c4 --split layer-balanced --pins auto --seal     # CPU, before 17:30
$G/out/tmp-prod/deepseek_pack_gate.py --pack max-1214-c4 --execute
$G/out/tmp-prod/deepseek_pack_gate.py --pack max-1214-c4 --report
```

`--baseline-split` must be the split that production uses with 03u4n on Tuesday.

| Order | Part | Estimate, min | Cards | Leave out if short |
|---:|---|---:|---|---|
| 0 | codec gate `primary`, `racecheck`; `helper` | 3, 11; 7 | 5090; R9700s | racecheck |
| 1 | `correct` | 22 | all | never |
| 2 | `startup` | 10 | all | never |
| 3 | `speed` | 33 | all | never |
| 4 | `coding` | 40 | R9700s | never |
| 5 | `turns` | 65 | all | second block |
| 6 | `leaks` | 41 | all | second block |
| 7 | `replies` | 27 | all | last |
| 8 | `longctx` | 7 | all | never |
| 9 | `server` | 16 | all | never |
| 10 | `starts` | 80 | R9700s | first |

The parts of the pack gate add up to 5 h 40 min. From 17:30 to 08:30 there are 15 hours, so one complete
repetition fits. Only `coding` and `starts` leave a card free: the codec gate's 5090 parts can run beside
them. The codec gate's `helper` part can run beside a job that needs only the 5090.

Each part ends early only when its output is silent, or at a backstop of three times the estimate.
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
