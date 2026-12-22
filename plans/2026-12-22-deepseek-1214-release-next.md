# DeepSeek 1214: the joined release after 2026-12-23

Branch `deepseek-1214-release-next`, build `/build/deepseek-1214-release-next`. It joins the finished
parts so that they are qualified once.

## 1. Parts

Base: `deepseek-1214-next-fault-type` at 15d97fecb. Each part is one merge commit, in this order:

| Part | Branch and commit | What it changes |
|---|---|---|
| Placement counts | `deepseek-1214-placement-counts` 711a03f98 | `--expert-placement-counts`, pack gate, start script |
| Recheck under load | `deepseek-1214-recheck-load` 18a5eda65 | rechecks between decode rounds, stop on warm-up and score faults |
| Message checkpoint | `deepseek-1214-message-checkpoint` 2dbcff038 | a dropped reply keeps the chat's cache |
| Engram read-ahead | `deepseek-1214-engram-ahead` 85b4adaed | a prefill reads its rows while the GPUs work |
| `--prefill-step` | `deepseek-1214-prefill-step` | open: waits for its review |

### Where the parts meet

- **Read-ahead and message checkpoint.** A prefill step now runs up to two appends: up to the turn
  frontier, and the fewer than 128 tokens behind it. The last chunk of the first append reads the rows
  of the second. The decoder tail and the checkpoint copy run meanwhile; neither uses the feeder, and
  the first append does not sample. One guard covers the whole step.
- **Read-ahead and shorter steps.** Nothing is read ahead past a step, so a decode round between two
  steps never meets an open read. A step of one chunk only gains the overlap within that chunk.
- **Recheck and long steps.** A recheck part may stay open during a prefill step. Its limit of 30 s is
  applied only if its result is not ready, and the checksum itself finishes during a disk stall.
- **Cancel.** The Engine acts on a cancel between steps and rounds, where no read is open.

### Leaving a part out

| Part | How |
|---|---|
| Placement counts | start without a counts file; the server then uses the compiled counts as today |
| `--prefill-step` | not merged yet; without the option the steps stay at 16,384 tokens |
| Engram read-ahead | `git revert -m 1` of its merge |
| Recheck under load | `git revert -m 1` of its merge |
| Message checkpoint | start again at the recheck merge, merge the read-ahead, then add the later commits |

Tried on 0b5056491: server code and tests did not conflict in any of these, only
`deepseek_helper_check.py`. After a revert the server is another one, so everything below runs again.

## 2. Qualification on the GPUs

Minutes are estimates once the cards are free. All scripts are in `out/tmp-prod` of this branch's worktree.

| Order | Part | Minutes | Covers |
|---:|---|---:|---|
| 1 | `deepseek_helper_check.py feeder` | 1 | Engram rows byte for byte, failed reads |
| 2 | `deepseek_helper_check.py ahead` | 15 | replay prefill bit-identical to recheck-load, prefill times, two 40 s disk stalls |
| 3 | `deepseek_helper_check.py full` | 6 | the same in full prefill mode, without the stalls |
| 4 | `deepseek_helper_check.py replay` | 14 | interrupted and cancelled prefills, turn checkpoints, system prompts, constrained output |
| 5 | `deepseek_helper_check.py tiers` | 8 | restores from RAM and SSD (`--kv-tiers`) |
| 6 | `deepseek_helper_check.py decode`, `failed`, `engine`, `recheck`, `load` | 20 | damaged and lost results of the R9700s, rechecks idle and under load |
| 7 | `deepseek_message_checkpoint_check.py program`, `served` | 17 | checkpoints bit-identical to a prefill that ends there, cached tokens after a dropped reply |
| 8 | `deepseek_codec_gate.py program`, `served`, `margin` | 51 | logits and placement identical to c4-v9k, decode speed, full R9700s |
| 9 | `deepseek_pack_gate.py correct`, `startup`, `speed`, `longctx`, `server` | 100 | the pack on this build |
| 10 | `deepseek_pack_gate.py leaks`, `replies`, `turns` | 133 | only with a counts file: another placement gives other replies |

- **Without a counts file: about 4 h** (232 min). `leaks`, `replies` and `turns` are then taken over from c4-v9k.
- **With one: about 6 h** (365 min).
- `coding` and `starts` (120 min) are taken over in both cases.
- The part `engine` of the message check is the same test as the second half of `replay`, so it is left out.
- `deepseek_helper_check.py speed` (20 min) repeats what `served` screens; run it only if that result is unclear.
- `op`, `sanitizer`, `disk` and `kernels`, and `primary`, `pairs` and `racecheck` of the codec gate, are
  taken over with `--adopt` if no kernel changed. Otherwise they add about 60 min.
- `--prefill-step` adds its own check.
