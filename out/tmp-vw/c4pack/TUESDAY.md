# The packs for Wednesday: from the expert lists to production

**With `deepseek-1214-c4-v9k`** (this checkout) there can be a third pack, **B+** (`max-1214-c4p`): B's recipe with turn weight 0.45
and 83.20 GB of experts. It fits only with the server's `--expert-helper-margin 128`, which this build and `deepseek-1214-c4-v9` have. The packer
marks it, and the gate and the start script then pass the option on. The coordinator chooses before 12:30:

| `deepseek-1214-c4-v9k` | Packs, in the order of building | In the evening commands below |
|---|---|---|
| passed, `margin` included | B+, then B (or its variant with turn weight 0.45), then A if time and space allow | `--pack max-1214-c4p --backup max-1214-c4b` |
| failed, but `deepseek-1214-c4-v9` passed with `margin` | the same | the same, from `out/worktrees/deepseek-1214-c4-v9` |
| both failed | B (or that variant), then A | as written, from `out/worktrees/deepseek-1214-c4-packb` on `deepseek-1214-c4-v7` |

03u4n, A and B start without the option. What this file says about B as the first pack holds for B+, and what it says about
A as the backup for B. If the server fails in the evening, seal the packs again in the `deepseek-1214-c4-v9` checkout, or
without B+ in the `deepseek-1214-c4-packb` checkout. `--seal` of B+ needs no option of its own. Its receipt also needs the codec
gate's part `margin`, which the evening command does not run and without which it does not start. Every receipt of this
build needs `racecheck` and `pairs` as well (VQ4B6 beside IQ1_M and IQ2_XXS downs). `racecheck` and `margin` can come
from `deepseek-1214-c4-v9`, once passed there: `deepseek_codec_gate.py --build deepseek-1214-c4-v9k --adopt --only margin`.
The older gates do not ask for `pairs`. Before a pack with such downs starts on `deepseek-1214-c4-v9`, check `pairs.json` of
`deepseek-1214-c4-v9k` (the 5090 kernels are the same); on the R9700s only the pack's own part `correct` covers them there.

A has today's formats and MXB3. B has the same recipe with VQ4B6 in place of IQ1_M, and its own list, because
a VQ4B6 record is 146,432 bytes larger. A is the complete backup and goes first wherever both need the same
resource. 03u4n stays the way back.

Everything here is resumable: repeat a stopped command. Paths are below the main checkout.
`$P` = `out/worktrees/deepseek-1214-c4-v9k`; the server for all packs is `deepseek-1214-c4-v9k`.
Without any of these servers, A alone runs from `out/worktrees/deepseek-1214-c4-merge` on `deepseek-1214-c4-server`.

**Decided on 2026-12-22 at 08:29:** B+ is the first pack and B (`b-downs`) its backup, both on `deepseek-1214-c4-v9k`, with today's
formats instead of VQ4B6 in every down plane. A stands by, sealed alone. A memory problem of B+: B takes over within the
same command. A problem of VQ4B6, which B has too: change to A, see "Change to A" in section 2.

**Which checkout:** if the codec gate of `deepseek-1214-c4-v9k` passes, everything after the encode runs from this checkout.
Otherwise `out/worktrees/deepseek-1214-c4-v9` with its own copy of this file, and then `deepseek-1214-c4-packb` with
`deepseek-1214-c4-v7`, are the ways back. Never mix them: each gate knows only its own build. They share
`out/tmp-prod/deepseek-pack-gate/` in the main checkout, so seal the packs from only one of them. Before a change to the other,
move the folders of both packs there to `out/archive/`, move `pack-gate/` in the private store to another name there (the
gate refuses replies of another build), and seal again. That also holds when A moves to `deepseek-1214-c4-server`,
whose older gate does **not** refuse them: there, only moving the folder keeps the old server's replies out.

If production has meanwhile served a commit that the build lacks, `--seal` stops. After the shorter decode loop
(3b485b92c) has served, `deepseek-1214-c4-v7` lacks it: add `--allow-rollback` to `--seal` and to the start script.
`deepseek-1214-c4-v9` and `deepseek-1214-c4-v9k` contain that commit, so they need no such option. `deepseek-1214-c4-v8` lacks it,
was never sealed and is not used.

**Times on Wednesday:** GPU work may run until about 09:10, and production starts by 09:30.

## 1. Build the packs (CPU, beside production)

Inputs: the approved lists, and `merge.py`'s importance file of the finished collections.

```bash
export IMPORTANCE=.../importance.gguf
M=/ssdpool2nvme/local_llm/ninfer-dylan/models/deepseek-1214-packs
C=/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-c4-encode/out/tmp-vw/c4pack   # the frozen checkout
L=/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-c4-experts/out/tmp-vw/c4x/lists
# Before approval, as soon as the importance is final and VQ4B6 has passed on the 5090
cp $C/early-limits.json /home/battlefront/ai/deepseek-1214-packs-early/limits.json      # rates and memory by the clock
$C/early.sh today $L/a.json $L/b.json      # 3-bit planes and today's codecs; runs through the gates
# Phase 2 from the second frozen checkout, with error feedback. FACTORS and PLAIN are final before it starts:
# a change encodes all VQ4B6 planes again.
C2=/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-c4-encode-vq4/out/tmp-vw/c4pack
export FACTORS=.../vq4-factors-d80 PLAIN=.../plain.json    # private; the pack holds checksums and records only
$C2/early.sh vq4b6-first $L/a.json $L/b.json      # down planes and plain records, which never have feedback
$C2/early.sh vq4b6 $L/a.json $L/b.json            # the rest; if the verdict on feedback is no: FEEDBACK=no $C2/early.sh ...
touch /ssdpool2nvme/local_llm/ninfer-dylan/out/tmp-prod/ENCODE-PAUSE                    # stops it within seconds; delete it to go on
# After approval: only what is still missing
E=/home/battlefront/ai/deepseek-1214-packs-early
S=(--pins none --threads 16 --max-mbps 150 --share $E/common --share $E/a --share $E/b-today --share $E/b-first --share $E/b)
LIST=.../final-a.json $C/run.sh $M/max-1214-c4a encode "${S[@]}"
LIST=.../final-b.json $C2/run.sh $M/max-1214-c4b encode "${S[@]}" --share $M/max-1214-c4a \
    --vq4b6-factors $FACTORS --vq4b6-plain $PLAIN      # the same as in phase 2, or the packer stops
```

If the verdict on error feedback is no, B's encode takes `--vq4b6-no-feedback` in place of `--vq4b6-factors` and
`--vq4b6-plain`, and B's `assemble` needs `--vq4b6-no-feedback` too: without it, it refuses a pack without feedback.

B+'s planes come from the second frozen checkout too, which knows no margin and takes the limit as a number. `assemble` and
`verify` then run from `$P` with the margin, which marks the pack:

```bash
E1="--share $E/plus-today --share $E/plus-first --share $E/plus"
LIST=.../final-b-plus.json $C2/run.sh $M/max-1214-c4p encode --budget 83200000000 "${S[@]}" $E1 --vq4b6-factors $FACTORS --vq4b6-plain $PLAIN
LIST=.../final-b-plus.json $P/out/tmp-vw/c4pack/run.sh $M/max-1214-c4p assemble --expert-helper-margin 128    # and verify, with the same option
```

(Run these lines with bash.) Do not move, clean or change the early folder before both packs are verified. Then
`assemble` and `verify` for each pack with the same variables, from `$P` and without `--pins none`: the pins do
not change the planes, but the finished pack must fit the pins of the server.

- **Every encode runs from one frozen checkout**, a detached worktree at the commit of the first encode. The files
  that decide the bytes are part of the reuse key, so one changed comment would make `--share` refuse all early
  planes. Later merges and fixes go to `$P` only.
- `--threads 16` keeps the workers on CPUs 8-15 and 24-31; use it whenever GPU runs need the other CPUs.

- `--share` uses the planes that another pack's stage already has, in place, without copying them: keep those files
  until the packs are assembled. `assemble` checks every plane's SHA-256. Planes from another importance file,
  checkpoint or encoder are refused, and a layer that is not finished gives none.
- **Limits** (`limits.json`, read again twice a second): 150 MB/s and 30 GiB available until 04:55, 100 MB/s and
  40 GiB during the production gate, 100 MB/s and 30 GiB beside production. The early encode runs through the gates.
  It stops within a second or two, also in the middle of a plane, while `TIMED-RUN` or `ENCODE-PAUSE` exists. A stop
  of the command itself loses at most the layers under way.
- The early planes go to the root drive, away from the checkpoint and the packs, so reading and writing do not
  compete on one drive. The checkpoint and the packs are read past the page cache.
- The packer refuses a list whose pinned records do not fit the 5090, one over 82,385,141,760 routed bytes
  (83,200,000,000 with `--expert-helper-margin 128`), and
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
| common planes, encode | about 1 CPU hour | 44 GB | minutes |
| B, the rest | 15 to 24 CPU hours | 210 GB | about 1 h |
| A, the rest | about 13 CPU hours | 206 GB | about 0.8 h |
| assemble, each pack | small | 187 GB | 21 min at 150 MB/s |
| verify, each pack | about 2.4 CPU hours | 366 GB | 41 min at 150 MB/s |

Measured on 2026-12-21 at 23:37, beside both GPU runs and 18 to 21 busy CPUs of other work: a VQ4B6 expert
costs 12.2 CPU seconds with 16 workers and 11.5 with 24, an IQ1_M expert 6.6. The GPU run's layer times did not
grow. The workers got only about 8 CPUs, so 24 workers were hardly faster than 16. The times by day assume 18
free CPUs, which is what the host's records show for 10:00 to 17:30 on 12-18 and 12-21 (15 to 25). They are
estimates until the encode runs by day. The traffic counts reads and writes, as if nothing were cached.

Approval: both lists by 12:30, at the latest 14:00. That assumes that the early encode is finished and that the final lists
differ from it by a few hundred planes. Assemble and verify then take about an hour per pack at 150 MB/s, B first; if
the `vq4b6` phase is late, A first. Watch production's response times during the first pack; if they do not change,
use `--max-mbps 200` for the second.

## 2. Qualify them (Tuesday evening, production stopped)

```bash
G="$P/out/tmp-prod/deepseek_pack_gate.py"
"$P/out/tmp-prod/deepseek_codec_gate.py" --build deepseek-1214-c4-v9k --seal    # only if tonight's gate of this build is not sealed
$G --pack max-1214-c4p --backup max-1214-c4b --split layer-balanced --seal     # CPU, before 17:30; both plans
$G --pack max-1214-c4a --split layer-balanced --seal                           # A alone, once it is verified
# 17:30, one command for the whole night; repeat it after any stop
$G --pack max-1214-c4p --backup max-1214-c4b --execute --until 09:10 --play-from 19:00
# The moment people stop playing (the ValCraft session or the owner says so), from any shell
$G --play-over
# They play again. With --play-from HH:MM: since then, also when --play-over was a mistake
$G --play-on
```

### Change to A

When VQ4B6 itself is at fault: `correct` fails for B+ and for B in the same way, or the replies or scores of both show the same
damage. Nothing has to be archived or sealed again: A has its own plan, results and replies.

```bash
# 1. Stop the running command with Ctrl-C, or `kill -TERM` its process ID. It ends its container or scoring run itself. Then check:
docker ps --filter name=ninfer-deepseek                 # no row
# 2. A's untimed parts, 5 h 14 min; repeat the command after a stop
$G --pack max-1214-c4a --execute --until 09:10 --only correct --only startup --only longctx --only server \
    --only coding --only leaks --only replies --only turns --only starts
# 3. The four speed pairs, 39 min, after play has ended. This command does not wait for the end of play by itself
$G --pack max-1214-c4a --execute --until 09:10 --only speed
# 4. The report and, once every part is there, the start receipt; then Wednesday's start with this pack
$G --pack max-1214-c4a --report
$G --pack max-1214-c4a --finish
$P/out/tmp-prod/start-deepseek-1214.sh --pack max-1214-c4a --dry-run --build deepseek-1214-c4-v9k
```

- A runs all its parts itself, 5 h 53 min: sealed alone, it takes nothing over from the other two, neither `server` nor
  03u4n's replies. The codec gate of the build counts for it too and is not repeated.
- With 1.5 hours to spare before 09:10, change by 01:45. Later, leave out parts in the order given below, with `--finish --without`.
- If people play, do step 3 last, or from 04:30 on in any case.
- The results of B+ and B stay where they are. Going back means running their command again.

From 19:00 the ValCraft server may use every CPU, so no timed part starts that would end after 19:00. After
`--play-over` the timed parts that are left come next, as soon as the running part ends. Without `--play-over` they
run from 04:30 on (`--speed-latest`). Before play has begun, a repeated command may change `--play-from`; later only
an earlier time counts. `--play-over` before 19:00 is undone when the command is repeated with `--play-from 19:00`. Say
`--play-over` by Wednesday morning in any case: an open end marks the pairs of the next evening as well.

**Watch `out/tmp-prod/evening-FAILED`** in the main checkout: every failed part adds a line at once. The command goes on
after most failures and repeats them at its very end. If a part of the codec gate fails (about 20:00), it ends at once,
because a fix of the build would void everything after it; read the reason first. After a passing
one, such as too little free memory, repeat the command; `--go-on` runs the rest in spite of a real failure.

A takes over from B's campaign what does not depend on A, and only finished work of the same build and settings:

| Part | A's own | Taken from B's session |
|---|---|---|
| `correct`, `startup`, `longctx` | all | nothing |
| `server` | nothing | all: it tests the program, with B loaded |
| `coding`, `starts` | nothing | B's runs score A as a fifth arm |
| `leaks`, `turns`, `replies` | its replies | 03u4n's replies; the seeds are the same |
| `speed` | its own pairs beside 03u4n | nothing: only neighbouring starts compare fairly |

| Step | Minutes | Ends |
|---|---:|---|
| B: `correct` | 28 | 17:58 |
| B: 4 speed pairs, then 2 more | 39 + 20 | 18:56 |
| B: `startup`, `longctx`, `server` | 33 | 19:30 |
| codec gate of this build: `primary`, `helper`, `program` | 34 | 20:04 |
| A: `correct`, `startup`, `longctx` | 44 | 20:48 |
| B: the rest without speed, with A's scores | 283 | 01:33 |
| A: the rest without speed | 68 | 02:40 |
| after play: codec gate `served`, A's 4 pairs, B's last 4, A's extra 6 | 14 + 39 + 40 + 60 | 2 h 35 min, at whatever time play ends |

- Play ends before 02:40: everything is done by about 05:15. The later the timed parts start, the later the others end.
- Nobody reports the end: the timed parts run from 04:30 to about 07:05, and the report marks their legs.
- If B's first parts take 5 minutes longer than planned, the two extra pairs no longer fit before 19:00 and wait. Then B
  has 4 quiet pairs instead of 6. `--seal` skips the hash of files that `verify` or a codec gate already hashed.
- **If play goes on all night,** we have by 07:00: B with 6 quiet pairs (about +/-4%, or +/-6% with 4), enough to
  accept B if a loss of about 8% at C1 would be tolerable. That is not enough to tell the expected loss of 3-4% from
  zero, or B from A. A has 4 to 10 marked pairs, for information only.
- **The codec gate decides about everything.** B's first pairs run before it. If it fails and the fix changes the
  build, all results of the evening are void, and the packs need a new seal. Without its pass, `served` included, there
  is no receipt, and `--without` cannot excuse it. The race check comes from tonight's codec gate of the six-codec
  server: `--seal` needs its plan and its `racecheck.json`.

**The water-cannon request (promised to the owner)** is part of `replies`, untimed, and needs no command of its own. Its
arm `think-schema` sends the recorded News request to A, to B and to 03u4n, 24 draws each, with only the model name
changed and a fixed seed per draw. Two more arms send it without the schema and with thinking off. The request stays in
`out/sol/quality-cases/news-attribution-20261221.json`; `--seal` pins its checksum. `--report` counts for each pack how
often the reply credits the protesters. Read the replies labelled unclear. To run only this part, with production stopped and
the evening command not running, B first:

```bash
$G --pack max-1214-c4b --execute --only replies     # and max-1214-c4a
```

**Leftover scoring runs** (`planes`, `native56`, `raises` on start2, the downgrade arm; 30 to 40 minutes each on the
R9700s, untimed) have no part in the evening command, but there is room for them. Start them by hand, one at a time:

- when the command prints `only timed parts are left: waiting for --play-over` (about 02:40 until play ends or 04:30). It
  holds no card while it waits. If play ends meanwhile, the timed parts wait for the running score;
- after the command has ended (about 05:15, or 07:05 if nobody reports the end of play). Start the last one by 08:30,
  and only if it ends by about 09:10.

Together that is almost 4 hours if nothing overruns or is repeated, enough for all four. Time that is left after them
goes to speed work. Do not queue one earlier: it would
take the cards between two parts and could push the speed pairs past 19:00. Repeats of failed parts come first.

The runner records the host's busy CPUs for every leg. `--report` shows them and names legs far above the median. The
speed intervals and the comparison of B with A use the quiet pairs alone; the pairs under play stand apart.

Tonight's coding run took 62 minutes with four arms, so the scores may take longer than planned.

Memory, with the ValCraft server at 34 GB from about 15:00 (124 GB in the host; the other services take about
10 GB, an estimate from the process list of 2026-12-22 00:03):

| When | Needs | Available |
|---|---|---|
| afternoon, beside production (about 20 GB) | encode 8 GB, or assemble and verify 8 GB, never both at 24 workers | about 58 GB |
| evening, server parts | 30 GB at the start (checked) | about 78 GB |
| evening, scoring with five arms | 32 GB `coding`, 40 GB `start`, 38 GB `turns` (checked by `gpu.sh`) | about 78 GB |

Never run two reference-scoring jobs at once: two would need up to 80 GB.

When to give up on B so that A still gets its receipt by 09:10, with 1.5 hours to spare:

| What A can use | A still needs | Leave B by |
|---|---:|---|
| nothing: B's server is at fault, A moves to `deepseek-1214-c4-server` | 5 h 52 min | 01:50 |
| its blocking parts, `server` and the scores, but not 03u4n's replies | 2 h 52 min | 04:40 |
| the same, and 03u4n's replies in `leaks`, `turns` and `replies` | 1 h 47 min | 05:50 |

- **17:30:** B is not verified, or its server or kernels have not passed: A runs alone on `deepseek-1214-c4-server`.
- **By about 19:30:** a blocking part of B failed. If A passes the same part, the pack is at fault and A continues on
  this server. If A fails too, the server is at fault: archive
  `out/tmp-prod/deepseek-pack-gate/max-1214-c4a`, and seal A again on `deepseek-1214-c4-server`.

If time runs short, drop in this order: the extra speed pairs, `starts`, `turns`, `replies`. `replies` goes last because it
holds the promised water-cannon check and takes only 27 minutes. Never drop A's blocking parts. Dropping a part needs `--finish --without`, see below; a part
cannot be cut to one block or unit, so `turns` and `starts` go as a whole.

`--report` compares B with A directly: replies by the same context and seed, speed as each pack beside its own
03u4n, and the scores on the same rows (`final - backup`). Do not judge them by whether their intervals overlap.

The parts of one pack alone:

| Order | Part | Estimate, min | Cards | Leave out if short |
|---:|---|---:|---|---|
| 0 | codec gate `primary`, `racecheck`; `helper` | 3, 11; 7 | 5090; R9700s | racecheck |
| 1 | `correct` | 28 | all | never |
| 2 | `startup` | 10 | all | never |
| 3 | `speed` (4 pairs, C1 to C12) | 39 | all | with a reason |
| 4 | `longctx` | 7 | all | never |
| 5 | `server` | 16 | all | never |
| 6 | `coding` | 40 | R9700s | with a reason |
| 7 | `leaks` | 41 | all | with a reason |
| 8 | `replies` | 27 | all | with a reason, last |
| 9 | `turns` | 65 | all | with a reason, second |
| 10 | `starts` | 80 | R9700s | with a reason, first |
| 11 | `speed-2`, `speed-3`, `speed-4` (2 pairs each) | 20 each | all | only by time |

The ten parts of the receipt add up to 5 h 52 min, and the extra speed pairs to one hour more. From 17:30 to
09:10 there are more than 15 hours, so one complete repetition fits. Four speed pairs resolve about 6%, ten about 3%.
The extra pairs are part of the plan: they run whenever they fit before `--until`, whatever the first four
showed. Otherwise the interval would be too narrow. `--report` says how many ran, and why the others did not.
Only `coding` and `starts` leave a card free, the 5090. They wait until both locks are free, so start `coding`
before any other 5090 work, and then the codec gate's 5090 parts beside it. The codec gate's `helper` part
can run beside a job that needs only the 5090.

`--until 09:10` means the next 09:10; the command prints the full date. It starts no part that is estimated to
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
$P/out/tmp-prod/start-deepseek-1214.sh --pack max-1214-c4b --dry-run --build deepseek-1214-c4-v9k
$P/out/tmp-prod/start-deepseek-1214.sh --pack max-1214-c4b --execute --build deepseek-1214-c4-v9k
```

The same commands with `max-1214-c4a` start the backup. The script reads the pack, server, split and pins from
the gate's receipt.

**The way back to 03u4n** (ranked split; its dry run passed on 2026-12-22 at 01:11):

```bash
$P/out/tmp-prod/start-deepseek-1214.sh --pack max-1214-protected-03u4n --execute --build deepseek-main-next \
    --allow-rollback --accept-gate-status --yes
```

Do not use the command that `--help` prints: it names no build and so means `deepseek-main-cand1222`, which has no
completed gate. 03u4n does not start on `deepseek-1214-c4-v9k`, because no gate writes a receipt for it there. After a
start on `deepseek-1214-c4-v9k`, every older build needs `--allow-rollback`.

## The servers

- `deepseek-1214-c4-v9k`: `deepseek-1214-c4-v9` with faster R9700 kernels for IQ1_M, IQ2_XXS, IQ2_XS and MXB3.
- `deepseek-1214-c4-v9`: `deepseek-1214-c4-v8` with the option `--expert-helper-margin`.
- `deepseek-1214-c4-v8`: `deepseek-1214-c4-v7` with shorter decode loops on the 5090 (e8c681c6f). `deepseek-1214-c4-v7` is
  `deepseek-1214-c4-vq4` plus `deepseek-1214-codec-v7`, whose slots make VQ4B6 about 10%
  faster on the 5090. The parts of its codec gate that passed in the night before are not repeated in the evening.
- `deepseek-1214-c4-vq4`, the fallback: `deepseek-1214-c4-server` plus `deepseek-1214-codec-vq4`. It must load 03u4n, A and B.
  This checkout cannot qualify a pack on it, because both gates name `deepseek-1214-c4-v9k`. Use the gates of a8d95c029
  for it, or give up the plan sealed for `deepseek-1214-c4-v9k` and change `BUILD` and `CODEC_BUILDS`.
- **Back to `deepseek-1214-c4-v7`:** run the evening from `out/worktrees/deepseek-1214-c4-packb`, whose gates name it, on
  the codec gate plan sealed for it at 01:35. Keep that checkout unchanged until then. Seal the packs from only one of
  the two checkouts.
- `deepseek-1214-c4-server`: `deepseek-main-cand1222` (1d020f39f), `deepseek-1214-codec` and
  `deepseek-1214-c4-pack`.

Each builds into `/build/<name>` in `ninfer-builder-dylan`; publish `source-revision` there only after the build
and its CPU tests pass.
