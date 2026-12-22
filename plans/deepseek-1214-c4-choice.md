# DeepSeek 1214 for Wednesday: which new pack?

As of Tuesday, 2026-12-22, 11:53. Production starts on Wednesday, about 09:00.

**I recommend pack B.** This morning its contents were clearly closer to the full model than today's pack on News and in how turns start with thinking off. On
coding they were also closer, but a clean test of that is still missing. With one request it is about 3 to 4% slower than today's pack on the same new server.

## What you decide

1. **Which pack goes first?** I suggest B. Every new pack is about 3 to 4% slower with one request.
2. **May B, smaller B and A be assembled as they are now?** All three differ from what you were told at 01:50. B's file is about two thirds assembled and
   stopped until you say yes.

**If something fails on Tuesday evening:** smaller B replaces B if B does not fit into memory. A replaces both if B's new
1-bit format fails, because A does not use it. **A is not free of new formats, though:** like B, it uses the new 3-bit format, which production has never run. If that one
fails, or if none of the three does well, today's pack stays.

| B | Told at 01:50 | Now |
|---|---:|---:|
| Speed, 1 / 4 requests | -2.9 / +0.8% | -3.4 / +1.0% |
| Coding: missed | 4.0% | 4.1% |
| Coding: storage error | .060 | .072 |
| Turn control at 3 bits or better | 66 / 72% | 63 / 67% |
| Second, smaller part of each expert | mostly in the new 1-bit format | mostly in today's formats, the rest at 3 bits |
| Size of the experts | 82.2 GB | 83.2 GB |

**Why it changed:** News was added to the choice of experts, the new 1-bit format showed no gain in the second part, and the cards have room for 1 GB more. The speed
figure changed because the costs were measured better, not because of the new contents.

## Tests of B's contents on the model (measured)

| Test | Today's pack | **B** | Better in |
|---|---:|---:|---|
| **Coding: distance to the full model** | 0.066 | **0.049** | all 8 sessions, average of two runs; they have only 3 different prompts |
| Older coding value, **not to be used**: with 5 sessions from the locked test set | 0.063 | 0.044 | all 13 sessions, average of two runs |
| News: distance to the full model | 0.240 | **0.119** | 8 of 9 stories, one run |
| Thinking off: chance that a turn opens with a tool call (full model: 82 to 96%) | 0.1 to 28% | **86 to 98%** | all 8 cases |

- **"Closer to the full model"** means that B's word choices are more like those of the uncompressed model. It does not measure whether an answer is right.
- **Coding:** 8 sessions, early turns only. The packs were chosen with text that includes these 8, so this is not a clean test. By the rule we fixed beforehand, which counts
  the 3 prompts, the result is "no clear difference". **Tonight a clean test on 17 of your own recent sessions follows,** before the choice for Wednesday.
- **The older coding value** also used 5 sessions from the locked test set, and you were not asked first. It is shown only because you have seen it.
- **The locked test set was not untouched before that.** On 18 December all 54 of its sessions were scored when the number of experts for today's pack was chosen. No pack
  was fitted to them.
- **Turn starts:** only how the turn begins is scored. All 8 cases are the same kind of decompiling task and share most of their text. 4 of
  them helped to choose B's recipe; the other 4 alone show the same.
- **The new 1-bit format alone** showed no measurable loss on coding and was slightly worse on News. B as a whole is still clearly better on News.
- These tests ran in a reference program, not on the server. **The finished packs are untested.** Coding, turn starts, News and speed follow on
  Tuesday evening. Smaller B and A have not been tested on the model at all.

## The packs (calculated)

| | Today | **B** | Smaller B | A |
|---|---:|---:|---:|---:|
| Speed, 1 request | 0 | -3.4% | -3.1% | -3.4% |
| Speed, 4 requests | 0 | +1.0% | +1.4% | -0.3% |
| Coding: storage error | .135 | .072 | .072 | .112 |
| Coding: missed | 4.3% | 4.1% | 4.1% | 4.1% |
| recent private chats: missed | 4.9% | 4.7% | 4.7% | 4.6% |
| News: missed | 27% | 10% | 10% | 10% |
| Turn control at 3 bits or better | 8% | 63 to 67% | 58 to 60% | 54 to 55% |
| Size of the experts | 82.4 GB | 83.2 GB | 82.2 GB | 82.4 GB |

- **Missed:** the share of the model's expert use that falls on experts left out of the pack. **Read coding and Recent private chats as "about equal".** On 25 new
  sessions of yours, every new pack misses about as much as today's (4.0 to 4.1% against 4.3%). An older test that is unfair to the new packs points slightly
  the other way.
- **Storage error:** by calculation, B stores the experts that coding uses about 1.6 to 1.9 times as precisely as today's pack.
- **Turn control:** how the model starts and ends a turn with thinking off.
- **Speed** compares pack with pack, on the same new server with the same more even split over the cards. It can be off by up to one point. Tuesday
  evening measures this comparison. Against this morning's production, B would be about 0.5% slower with one request and 2.7% faster with
  four, thanks to the new server's faster programs. The more even split comes on top. Both are only calculated.

## Risks

- **Memory:** B needs the reserve on each R9700 cut from 512 to 128 MiB. A server test with a synthetic pack passed, with both cards full, 16 requests at once
  and a prompt of 390,000 tokens. At least 186 MB stayed free. By calculation about 100 MB of the space for experts is left. B's own check follows on
  Tuesday evening.
- **Long contexts** are not covered by any of the quality tests.
- **One test run stopped on an invalid number on an R9700.** The cause is unknown. Repeated card tests found no fault, and extra checks are
  being added.
- **Thinking-off tool use outside decompiling** has no weight of its own, by your choice. B misses about 13% of it, today's pack 15%.
