# DeepSeek 1214 candidate 4: the choice between today's pack, A and B

Draft of 2026-12-21, 23:40. The figures for A and B change when News is collected and the lists are rebuilt.

**Decisions:** approve A by 10:00 and B by 12:00 on Tuesday. Both are for production from Wednesday, about 09:00.

**Recommendation so far:** approve A as the pack for Wednesday. Approve B as well if its format passes on both GPU types, because by
calculation it is clearly better at the same speed. If neither qualifies on Tuesday evening, Wednesday runs today's pack.

| | Today (`03u4n`) | A (`speed-5`) | B (`speed-5-vq4b6`) |
|---|---:|---:|---:|
| Size of the experts | 82.4 GB | 82.4 GB | 82.4 GB |
| Experts kept, of 15,360 | 9,358 | 9,190 | 9,131 |
| Stored at 3 bits or better | 227 | 953 | 1,219 |
| Smallest format | 1-bit, IQ1_M | 1-bit, IQ1_M | new 1-bit, VQ4B6 |

## Calculated, not measured

| | Today | A | B |
|---|---:|---:|---:|
| Coding: use that falls on removed experts | 4.3% | 4.1% | 4.2% |
| Coding on recent private chats, not used for choosing | 4.9% | 5.2% | 5.3% |
| Coding: average weight error of the experts used | 0.135 | 0.094 | 0.070 |
| Thinking-off decompiling: use on removed experts | 4.9% | 3.7% | 3.8% |
| News: use on removed experts | open | open | open |
| Turn starts and ends, thinking off: use at 3 bits or better | 8% | 69% | 74% |
| The same: use on removed experts | 8% | 2% | 2% |
| Coding use on experts in a worse format than today | 0% | 10% | 10% |
| Decode speed, 1 request / 4 requests | 0 | -5% / -2% | -4% / 0% |

A and B gain precision where it is used most, and remove about as much as today. Lower weight error is expected to mean better answers,
but no score of A or B exists yet.

## Measured

| What | Result | Status |
|---|---|---|
| Turn starts with thinking off, four cases: more experts at 3 bits make a turn open with prose less often | log-odds +3.3 today, -1.7 with 3,000 experts raised, -2.9 for the full model | done; four cases are few |
| The same with the 3-bit experts of the first version of A | open | tonight |
| Coding with more experts at 3 bits and fewer experts | open | tonight |
| Coding with only A's worse formats | open | tonight |
| Reading time of each format on each GPU | 3-bit done; VQ4B6 open | tonight |
| Real packs A and B: coding, turn starts, News, speed | open | Tuesday evening; decides |

## Risks

- **Coding is the hard limit.** Neither list may be clearly worse than today's pack in Tuesday evening's score.
- **About 2,300 experts in A and 1,800 in B get a worse format than today.** None of them is in the last two layers.
- **B depends on a new format.** Its kernels must pass on both GPU types, and its speed is still assumed.
- **News** has 15% of the agreed weight, but no say in these drafts.
- **Thinking-off tool use outside decompiling** has no weight, by the owner's choice. About 14% of its use falls on removed experts, as today.

## Weights to approve with the list

Coding 60, decompiling 15 with thinking and 10 without, News 15. Turn control counts 30 beside these 100, so that coding is a bit under half
of the total.
