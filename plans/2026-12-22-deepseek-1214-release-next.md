# DeepSeek 1214: the joined release after 2026-12-23

Branch `deepseek-1214-release-mailbox`, build `/build/deepseek-1214-anon-mailbox` (aeb9376ca, server
6d734d7799d8…). It is `deepseek-1214-release-next` plus the fix for the pauses of the R9700s, and replaces
that release if the fix is wanted. Until then the branch, build and seals of release-next stay as they are.
The build needs no repetition: this branch differs from aeb9376ca only in `out/` and `plans/`.

## 1. Parts

Base: `deepseek-1214-next-fault-type` at 15d97fecb. Each part is one merge commit, in this order:

| Part | Branch and commit | What it changes |
|---|---|---|
| Placement counts | `deepseek-1214-placement-counts` 711a03f98 | `--expert-placement-counts`, pack gate, start script |
| Recheck under load | `deepseek-1214-recheck-load` 18a5eda65 | rechecks between decode rounds, stop on warm-up and score faults |
| Message checkpoint | `deepseek-1214-message-checkpoint` 2dbcff038 | a dropped reply keeps the chat's cache |
| Engram read-ahead | `deepseek-1214-engram-ahead` 85b4adaed | a prefill reads its rows while the GPUs work |
| `--prefill-step` | `deepseek-1214-prefill-step` 472e89d6f | a shorter prefill step on request; the server starts without it |
| Mailbox | `deepseek-1214-anon-mailbox` aeb9376ca | pinned anonymous memory for the mailbox; ROCr's own host buffers in driver memory, if the release is qualified with it |

### Where the parts meet

- **Read-ahead and message checkpoint.** A prefill step now runs up to two appends: up to the turn
  frontier, and the fewer than 128 tokens behind it. The last chunk of the first append reads the rows
  of the second. The decoder tail and the checkpoint copy run meanwhile; neither uses the feeder, and
  the first append does not sample. One guard covers the whole step.
- **Read-ahead and shorter steps.** Nothing is read ahead past a step, so a decode round between two
  steps never meets an open read. A step of one chunk only gains the overlap within that chunk.
- **Shorter steps and message checkpoint.** `--prefill-step` limits the append up to the turn frontier. The
  fewer than 128 tokens behind it still belong to the step that reaches it.
- **Recheck and long steps.** A recheck part may stay open during a prefill step. Its limit of 30 s is
  applied only if its result is not ready, and the checksum itself finishes during a disk stall.
- **Cancel.** The Engine acts on a cancel between steps and rounds, where no read is open.

### The ROCr setting

The new mailbox alone does not end the pauses: ROCr's save areas stay exposed. With `HSA_USE_SVM=0` and
`HSA_USERPTR_FOR_PAGED_MEM=0` ROCr keeps them in driver memory. `ROCR_DRIVER_MEMORY` in
`out/tmp-prod/deepseek_codec_gate.py` is the only switch, and it is on. Every check, gate, receipt and seal
takes it from there; the start script takes it from the release's receipt and has no option for it.
Programs of older builds, which some checks compare with, run without it, as they were qualified.

To switch it off, before step b: change that line, commit, and repeat the parts that already ran on all
cards (their receipts name the setting). `mailbox-speed` and the parts on the 5090 or the R9700s alone
stay valid.

### When this release replaces release-next

The probe of a93f2914d775e6861 (`out/tmp-prod/deepseek-queue-pause-check`, runs a to d) decides. No gate
part tests that the ROCr setting has an effect: a setting without one would pass them all.

| The probe shows | Then |
|---|---|
| pauses with the old memory (a), none with the new (b), pauses of ROCr's areas (c), none with the setting (d) | this release, setting on |
| pauses in d too | setting off, or stay with release-next; the new mailbox alone does not end the pauses |
| no pauses in a, or pauses in b | stay with release-next: the new mailbox is not justified |

If only the control of `reclaim` fails ("did not stop the queues"), that says nothing against the mailbox:
with the setting, the driver registers memory on another path. Look at it before deciding anything.

If a part reports that the builds place the pack differently and only the usable bytes differ, the setting has
changed the free memory of the R9700s. That is no broken build, but `ahead`, `full`, `program` and `served`
would then fail too, since their comparison builds run without the setting. It needs a decision.
`mailbox-speed` prints after its third server, about 10 minutes, at least how many records have another owner
and the change on each card. It then goes on, so that the speed belongs to that placement.

### Leaving a part out

| Part | How |
|---|---|
| Placement counts | start without a counts file; the server then uses the compiled counts as today |
| `--prefill-step` | start without the option: the steps stay at 16,384 tokens and the first runs at once |
| Engram read-ahead | `git revert -m 1` of its merge |
| Recheck under load | `git revert -m 1` of its merge |
| Message checkpoint | start again at the recheck merge, merge the read-ahead, then add the later commits |

Tried on 0b5056491: server code and tests did not conflict in any of these, only
`deepseek_helper_check.py`. After a revert the server is another one, so everything below runs again.

## 2. Qualification on the GPUs

All commands run from this branch's worktree, with production stopped:

```
H="python3 -B out/tmp-prod/deepseek_helper_check.py"
M="python3 -B out/tmp-prod/deepseek_message_checkpoint_check.py"
C="python3 -B out/tmp-prod/deepseek_codec_gate.py --build deepseek-1214-anon-mailbox"
P="python3 -B out/tmp-prod/deepseek_pack_gate.py --pack PACK"
```

### Before the evening, without a GPU

| Order | Command | Needs |
|---:|---|---|
| a | `$H op --adopt`, then the same for `sanitizer`, `kernels` | the ROCr setting is decided |
| b | `$C --seal` | a |
| c | `$C --adopt --only primary`, then the same for `pairs`, `racecheck` | b |
| d | `$P --seal`, with the split and pins of the pack's own campaign and, if used, `--counts FILE` | b, c |

### On the cards

Minutes are estimates. Everything that could force another build comes before the 133
minutes of replies. "Timed" parts hold TIMED-RUN. The pack gate refuses its other parts until order 7
has passed.

| Order | Command | Minutes | Needs | Why |
|---:|---|---:|---|---|
| 0a | `$H mailbox` | 19 | - | the new mailbox with the ROCr setting, on each R9700: the whole suite, word-atomicity, reclaim, stalled and failed rounds |
| 0b | `$H mailbox-speed` | 42 | release-next build | decode, prefill and both at once: without the new mailbox, with it, and with driver memory too. Timed |
| 0c | `$H disk` | 2 | - | 5090 only; cannot be taken over, one of its programs links the mailbox |
| 1 | `$H feeder` | 1 | - | Engram rows byte for byte, failed reads; 5090 only |
| 2 | `$H engine`, `decode`, `failed`, `recheck` | 8 | - | damaged and lost results of the R9700s |
| 3 | `$H ahead` | 17 | recheck-load build at 18a5eda65 | replay prefill bit-identical to it; prefill times; three 40 s disk stalls. Timed |
| 4 | `$M program --execute` | 4 | - | **must run:** the only bit comparison of the turn frontier with the read-ahead across it |
| 5 | `$C --execute --only program` | 25 | a to c | logits and placement identical to c4-v9k where the prompt is not split |
| 6 | `$C --execute --only margin` | 12 | a to c | only for a pack with a margin of 128 MiB; then before 7 |
| 7 | `$P --execute --only correct` | 28 | 5, d | the pack's records and logits; the Engine's replay test |
| 8 | `$P --execute --only startup` | 10 | 7 | 16 lanes under the production memory limits; decode graphs |
| 9 | `$H tiers` | 8 | - | restores from RAM and SSD |
| 10 | `$H replay` | 12 | - | interrupted and cancelled prefills, with steps of 16,384 and 4,096 tokens |
| 11 | `$P --execute --only longctx` | 7 | 7 | a prompt near 409,600 tokens under the memory limits |
| 12 | `$P --execute --only server` | 16 | 7 | loop recovery, short loops, forced closes |
| 13 | `$H load` | 5 | - | cost of a recheck under load. Timed |
| 14 | `$P --execute --only speed` | 39 | 7 | against 03u4n. Timed |
| 15 | `$C --execute --only served` | 14 | a to c | decode speed against c4-v9k. Timed |
| 16 | `$M served --execute` | 13 | recheck-load build | cached tokens after a dropped reply. Timed |
| 17 | `$P --execute --only turns`, `leaks`, `replies` | 133 | 7 | replies differ from c4-v9k's, so nothing is taken over |
| 18 | `$H full` | 6 | recheck-load build | full prefill mode bit-identical |
| | **Total** | **421** | | **about 7 h**; 409 without order 6; **541, about 9 h,** without the takeover below |

Orders 0a to 0c need no seal and can run on an earlier night: then 358 minutes are left. Read the changes
of 0b before step b; its last comparison gives the price of the setting alone. It judges nothing itself, but
marks an interval that lies wholly below zero. With 15 intervals, one such mark can well be chance.
Run 0b before the other parts on all cards.

The 421 minutes hold only if the campaign of the same pack on c4-v9k has finished `coding` and `starts`
by then: they are taken over. Otherwise they run here, 120 minutes more. Until then the gate scripts that
both branches share must not change on either.

Afterwards, without a GPU: `$P --report`, then `$P --finish`. The receipt needs every part of the pack
gate, the codec gate, and a pass of a to c and of orders 0a to 4, 9 and 10 with exactly this server, by
its SHA-256, and this ROCr setting. After a rebuild none of the old passes counts; move the old
`out/tmp-prod/deepseek-1214-anon-mailbox` aside first, since `$H --adopt` refuses to replace a receipt.
Then copy its `prompts/` back into the new folder: `ahead` and `full` read them, and they are not in git.

**Not needed for the release:** `python3 -B out/tmp-prod/deepseek_prefill_step_check.py sweep --execute`
(68 min, timed) measures shorter prefill steps on this server. The release starts without `--prefill-step`,
and order 10 already runs that script's `engine` test.

**Memory.** Every server part of the pack gate runs with `--memory 64g --memory-swap 64g`, as the start
script does. Each step records the peak without page cache, the free memory of the 5090
(not in `speed`) and the swap, and fails if anything was swapped out or ended for its memory.
Expected: about 15 GiB at the peak, 0 bytes of swap.
Without these limits run `correct`, `served` and `margin` of the codec gate, and `served` of the message
check, which also keeps 16 system prompts instead of 48.

**At the same time.** Orders 0a, 0b and 2 to 18 need all three cards. Only if the kernel tests cannot be taken over do
they add work that can overlap: `kernels` on the R9700s (14 min) beside `op`, `sanitizer`, `primary`,
`pairs` and `racecheck` on the 5090 (42 min).

### When to seal the pack gate, and what to seal again

Steps a to c belong to the server, not to the pack: they stay valid as long as the build does. Step d waits
for the c4-v9k campaign of the night of 2026-12-22 and for the decision on the counts file. It takes the
settings of the pack's campaign there: `--split layer-balanced --pins auto` for `max-1214-c4p` ("B",
margin 128) and `max-1214-c4b` ("b-downs", margin 512).

| What happens | Step d |
|---|---|
| B passes | `--pack max-1214-c4p`; with `--counts` if the counts comparison shows a gain |
| B fails, b-downs goes into production | `--pack max-1214-c4b`; order 6 falls away (12 min). `coding` and `starts` come from its own campaign beside B |
| A goes into production | `--pack max-1214-c4a` (margin 512), after its own campaign on c4-v9k with the same split and pins; order 6 falls away |
| 03u4n stays because the packs fail | none: this gate needs a new pack |

| What changes later | Again |
|---|---|
| The server or a kernel | everything: build, compare the objects, then a to d |
| `deepseek_codec_gate.py` or a script it pins | b to d |
| Another script that the pack gate pins, the pack, its settings or the counts file | d |

Another pack has a folder of its own under `out/tmp-prod/deepseek-1214-anon-mailbox-packs`. To seal the same
pack with other settings, first move its folder there aside, and its replies in
`private/pack-gate-deepseek-1214-anon-mailbox` if any were drawn. The counts files are in
`private/placement-counts-20261222`, one for each of the three packs.

### What can be dropped

| Part | Minutes | When |
|---|---:|---|
| 13 `load` | 5 | if it passed on recheck-load; its code is the same here |
| 16 `served` of the message check | 13 | if it passed on message-checkpoint |
| 18 `full` | 6 | production never uses full prefill mode |
| 17 `turns`, `leaks`, `replies` | 133 | only the owner: `$P --finish --without PART --reason TEXT` |

### What earlier single-branch results change

| Result | Change |
|---|---|
| `mailbox` fails, or tonight's probe still shows pauses with the new mailbox | go back to release-next, which is built and sealed |
| `mailbox` fails only with the ROCr setting, or the setting costs too much | switch it off, or go back to release-next |
| `feeder` or `ahead` fails on engram-ahead | leave out the read-ahead; orders 1, 3 and 18 fall away (24 min) |
| `load` fails on recheck-load | leave out the recheck; order 13 falls away |
| The message check fails | leave out the message checkpoint; 4 and 16 fall away, and without a counts file 17 is taken over (150 min) |
| `engine`, `decode`, `failed` or `recheck` fails on placement-counts | the fault is probably in the common base: no release before it is fixed |
| The counts comparison shows no gain | seal without `--counts`; the minutes stay the same |
| The pack fails its campaign on c4-v9k | use another pack; `coding` and `starts` need its own campaign |

Leaving a part out makes another server: build, take its checks off `BUILD_CHECKS` in the pack gate, seal
and start again at order 1.
