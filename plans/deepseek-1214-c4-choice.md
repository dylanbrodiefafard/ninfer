# DeepSeek 1214 for Wednesday: which new pack?

As of 2026-12-22, 03:45, for the owner. Production starts on Wednesday, about 09:00.

## In short

- **I recommend pack B in its final form.** By calculation it stores coding experts much more precisely than today's pack, covers News
  far better and gives turn control much more precision. It is about 3 to 4% slower with one request.
- **B changed last night.** Its new storage format helps in two of the three parts of an expert and probably harms in the third. That third
  part now uses today's formats.
- **On coding, B doesn't cover more than today's pack.** On work that no list has seen, it may miss slightly more. A test on 25 of your
  recent sessions runs at about 07:25 and answers this before you decide.
- **No finished pack is scored yet.** That happens on Tuesday evening and decides about production.

## What you decide

1. **Which pack goes first?** I recommend B.
2. **Is slightly less speed with one request fine?** Every new pack costs about 3 to 4% there. With four requests all are about as fast as today
   or slightly faster.

## The packs

| | Today | **B (recommended)** | B, smaller | A |
|---|---:|---:|---:|---:|
| Size of the experts | 82.4 GB | 83.2 GB | 82.2 GB | 82.4 GB |
| Decode speed with 1 request | 0 | -3.4% | -3.1% | -3.4% |
| Decode speed with 4 requests | 0 | +1.0% | +1.4% | -0.3% |
| Coding error | .135 | .072 | .072 | .112 |
| Coding: missed | 4.3% | 4.1% | 4.1% | 4.1% |
| Your recent private chats: missed | 4.9% | 4.7% | 4.7% | 4.6% |
| News: missed | 27% | 10% | 10% | 10% |
| Turn control at 3 bits or better | 8% | 63 to 67% | 58 to 60% | 54 to 55% |
| Turn starts at 3 bits or better | 11% | 85% | 79% | 74% |

- **All figures are calculated.** The speeds compare the packs on the same new server and can be off by about half a point.
- **Missed** is the share of the model's expert use that falls on experts left out of the pack. **These rows were also used to choose the new
  packs, so read coding and recent private chats as "about equal", not as better.**
- **Coding error** is how far the stored weights are from the original ones, for the experts that coding uses.
- **Turn control** is how the model starts and ends a turn with thinking off, for example by calling a tool instead of writing prose.
- **B is 1 GB larger** and leaves less free memory on the R9700s. If the server tests need that space, "B, smaller" takes its place.
- **A** uses only known formats. It is the safe choice if the new format fails in the finished pack.

## Coding on work that the lists have not seen

Each list was built from one half of the tasks and read on the other half:

| Missed | Today | B | B, smaller | A |
|---|---:|---:|---:|---:|
| Coding | 4.3% | 4.6% | 4.6% | 4.9% |
| Your recent private chats | 4.9% | 5.3% | 5.4% | 5.4% |
| News | 27% | 11% | 11% | 11% |

This test is hard on the new packs: today's pack was chosen with all of the coding tasks, and the new ones had only half of all tasks here. By
our measurements, missing 0.3 points more costs far less than the lower coding error should gain.

**Test on 25 sessions that no list used:** *result at about 08:00.* It can only show large differences, of about 0.35 points or more, and
covers the first part of each session.

## What changed since you were told

- **News.** Its expert use was measured for the first time last night. 27% of it falls on experts that today's pack doesn't have. Keeping them
  takes space from 3-bit experts and from coding.
- **Turn control:** you were told about two thirds. B has that, the smaller B and A have less.
- **recent private chats:** you were told 4.2% missed; it is 4.6 to 4.7%.
- **Coding error of B:** you were told .060; it is .072, because of the change last night.
- **A was rebuilt** to stay under your 5% limit. Several formats in one layer cost more time on the R9700s than assumed.
- **Speed:** new R9700 programs make every pack faster, today's most. Compared with today's pack on today's programs, B would be about 0.5%
  slower with one request and 2.7% faster with four.

## What is measured

"Closer" means closer to the full model.

| What | Result |
|---|---|
| New format in two of three parts of an expert, with its correction | Closer on coding, clearly so over 8 groups of sessions. |
| New format in the third part | Slightly worse on coding in 7 of 8 groups, and on News on average. Not proven, but dropped by a rule set beforehand. |
| B as it is now | Not tested in this combination. Tuesday evening does that. |
| More experts at 3 bits | Closer on coding. Leaving out many more experts for it may make it worse again. |
| Turn starts with thinking off, four cases | Versions with 69 to 83% at 3 bits mostly call a tool, as the full model does. Today's pack leans to prose. Four cases are few. |
| Finished packs: coding, turn starts, News, speed | *Tuesday evening* |

## Risks

- **Few texts.** The tests on coding use early turns of 13 sessions, and nothing here covers long contexts.
- **One run stopped on an invalid number on an R9700.** The cause is unknown. Repeated tests found no fault in the cards, and extra checks are
  being added.
- **Thinking-off tool use outside decompiling** has no weight of its own, by your choice. About 13% of it is missed, against 15% today.

If neither B nor A does well on Tuesday evening, today's pack stays in production.
