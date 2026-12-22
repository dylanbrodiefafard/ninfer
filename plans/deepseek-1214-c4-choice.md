# DeepSeek 1214 for Wednesday: which new pack?

As of Tuesday, 2026-12-22, 08:20. Production starts on Wednesday, about 09:00.

**I recommend pack B.** It stores the experts that coding uses about twice as precisely as today's pack, covers News far better and gives turn
control much more precision. In this morning's tests it was clearly closer to the full model than today's pack. With one request it is about 3 to 4% slower than today's pack on the same new server. It covers about as much of coding as today's pack.

**What you decide:** which pack goes first, and whether 3 to 4% less speed with one request is fine. Every new pack costs about that much.

**B is not quite the pack described to you at 01:50.** News was added to the choice of experts, the new format showed no gain in one part of the experts, and
the cards turned out to have room for 1 GB more. Everything on this page is about B as it is now. Its pack file is about two thirds assembled.
**Assembling is stopped until you say yes to this version:**

| | At 01:50 | B now |
|---|---:|---:|
| Second, smaller part of each expert | mostly in the new format | mostly in today's formats, the rest at 3 bits |
| Turn control at 3 bits or better | 66 / 72% | 63 / 67% |
| Coding: storage error | .060 | .072 |
| Size of the experts | 82.2 GB | 83.2 GB |

**B's real contents beat today's pack in the tests on the model** (Tuesday morning):
- *Coding:* B is about 30% closer to the full model. All 13 sessions, with 8 different prompts, favour B. Each was tested twice.
- *News:* B is about half as far from the full model as today's pack, on 9 stories, tested once.
- *How turns start with thinking off:* in all 8 cases B most likely calls a tool, as the full model does. Today's pack most likely starts with prose in all 8.
  All cases are first turns of the same kind of decompiling task.

"Closer to the full model" means that B's word choices are more like those of the uncompressed model. It does not measure whether an answer is right. Smaller
B and A were not tested this way.

**No finished pack is scored yet.** That happens on Tuesday evening. If neither B nor A does well there, today's pack stays.

## The packs (calculated)

| | Today | **B** | Smaller B | A |
|---|---:|---:|---:|---:|
| Decode speed, 1 request | 0 | -3.4% | -3.1% | -3.4% |
| Decode speed, 4 requests | 0 | +1.0% | +1.4% | -0.3% |
| Coding: storage error | .135 | .072 | .072 | .112 |
| Coding: missed | 4.3% | 4.1% | 4.1% | 4.1% |
| recent private chats: missed | 4.9% | 4.7% | 4.7% | 4.6% |
| News: missed | 27% | 10% | 10% | 10% |
| Turn control at 3 bits or better | 8% | 63 to 67% | 58 to 60% | 54 to 55% |
| Size of the experts | 82.4 GB | 83.2 GB | 82.2 GB | 82.4 GB |

- **Missed:** the share of the model's expert use that falls on experts left out of the pack. **Read coding and Recent private chats as "about equal", not as
  better:** the same texts were used to choose the packs.
- **Turn control:** how the model starts and ends a turn with thinking off, for example with a tool call instead of prose.
- **Speed here compares pack with pack:** all four on the same new server, with the experts spread over the cards in the same new, more even
  way. It can be off by about half a point. Tuesday evening's speed test measures this same comparison.
- **A** uses only known storage formats. It is the safe choice if B's new format fails in the finished pack.

**On 25 of your recent coding sessions that no pack was chosen on,** every new pack misses slightly less than today's. The gain is consistent,
but probably too small to notice, so it is no reason to choose between the packs.

| Missed (calculated) | Today | B | Smaller B | A |
|---|---:|---:|---:|---:|
| 25 new sessions | 4.3% | 4.1% | 4.1% | 4.0% |
| Difference to today, in points (90% range) | | -0.23 (-0.35 to -0.12) | -0.18 (-0.28 to -0.08) | -0.33 (-0.40 to -0.27) |

- It counts the experts that the full model uses in the first 10,400 tokens of each session. No pack was run on them.
- Passages that also occur in the texts used for choosing are left out. With them the result is the same.
- All 25 sessions are from Monday, and today's pack wrote the replies. If anything, that favours today's pack.

**An older test points slightly the other way, but it is unfair to the new packs:** they were rebuilt from only half of the tasks. Today's
pack was chosen with all coding tasks, though not with recent private chats.

| Missed (calculated) | Today | B | Smaller B | A |
|---|---:|---:|---:|---:|
| Coding | 4.3% | 4.6% | 4.6% | 4.9% |
| recent private chats | 4.9% | 5.3% | 5.4% | 5.4% |
| News | 27% | 11% | 11% | 11% |

## What is tested on the model

| What | Status | Result |
|---|---|---|
| B's new format in the first, larger part of an expert | measured on 954 experts | No measurable loss on coding, and no proven gain. **Slightly worse on News** (one run, 9 stories). B's better coverage of News more than makes up for it, see below. |
| The new format in the second, smaller part | measured | Probably slightly worse on coding and News, so B doesn't use it there. |
| More experts at 3 bits | measured | Closer to the full model on coding. |
| Memory for B's extra 1 GB | measured with a synthetic pack | It fits. Both R9700s were full to within 8 MB, during 16 requests at once and one prompt of 390,000 tokens. The lowest free memory was 186 MB and did not shrink. By calculation B leaves about 100 MB free of the space for experts. B's own check follows on Tuesday evening. |
| B's real contents, News | measured, 9 stories, one run | Clearly closer to the full model: the distance falls from 0.24 to 0.12. Closer in 8 of 9 stories. |
| B's real contents, coding | measured, 13 sessions with 8 prompts, each twice | Clearly closer to the full model, for all 8 prompts: the distance falls from 0.063 to 0.044. |
| B's real contents, turn starts with thinking off | measured, 8 cases | Clearly closer to the full model. The chance that the turn opens with a tool call is 86 to 98% with B, 82 to 96% with the full model and 0.1 to 28% with today's pack. |
| B, smaller B and A as finished packs | **untested** | Tuesday evening: coding, turn starts, News and speed. |

## What else changed since you were told

- **News** was measured for the first time last night. Keeping its experts takes space from coding and turn control.
- **recent private chats** was told as 4.2% missed. It is 4.6 to 4.7%.
- **A was rebuilt** to stay under your 5% limit.
- **Against this morning's production,** two other things change, and both speed up every pack. Both are calculated and won't be measured on
  Tuesday evening:
  - *New R9700 programs.* With them, B would be about 0.5% slower than today's production with one request and 2.7% faster with four.
  - *A more even spread of the experts over the cards.* It would add about 6% with one request and 11% with four. That was calculated for
    today's pack.

## Risks

- **Few texts:** the coding tests on the model use early turns of 13 sessions with 8 different prompts. The count over 25 sessions also
  covers early turns only. Long contexts are not covered.
- **One test run stopped on an invalid number on an R9700.** The cause is unknown. Repeated card tests found no fault, and extra checks are
  being added.
- **Thinking-off tool use outside decompiling** has no weight of its own, by your choice. B misses about 13% of it, today's pack 15%.
