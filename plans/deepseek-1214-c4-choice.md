# DeepSeek 1214 for Wednesday: pack A or pack B

Draft of 2026-12-22, 02:20, for the owner. Production starts on Wednesday, about 09:00.

## In short

- **Both lists are final and are being encoded.** You approved that in advance.
- **Two things came out differently from what you were told.** Turn control is a little under two thirds, and A's lead on coding is almost
  gone. The packs are not put together until you have seen this.
- **B looks better than A in every calculated figure except turn control, where they are level.** It depends on a new storage format,
  which is still being tested on the model.
- **No score of A or B exists yet.** The real packs are measured on Tuesday evening, and that decides.

## What you decide

1. **Are the final lists fine as they are?** I recommend yes.
2. **Which version of B?** Both are encoded, so either can go into the pack at once.

## The two versions of B

| | Today's pack | B, normal | B, more turn control |
|---|---:|---:|---:|
| Turn control: other tool use, at 3 bits or better | 8% | 58% | 62% |
| Turn control: decompiling with thinking off, at 3 bits or better | 8% | 60% | 66% |
| Turn starts alone, at 3 bits or better | 11% | 79% | 84% |
| Coding: missed | 4.34% | 4.06% | 4.23% |
| Your recent private chats: missed | 4.87% | 4.66% | 4.82% |
| News: missed | 27.1% | 9.8% | 10.2% |
| Speed with 1 / 4 requests | 0 / 0 | -0.9 / +2.9% | -1.0 / +2.8% |

I recommend the normal version. It is better at coding and at your recent private chats, and the turn starts tested so far can't show a
difference between 79 and 84%. Choose the other one if a turn control of about two thirds matters more to you. It still misses less than
today's pack everywhere, though on recent private chats only just.

## Calculated figures

Lower is better for "missed" and for "coding error".

| | Today's pack | A: told | A: final | B: told | B: final | B with more turn control |
|---|---:|---:|---:|---:|---:|---:|
| Speed with 1 request | 0 | -4.3% | -4.2% | -2.9% | -0.9% | -1.0% |
| Speed with 4 requests | 0 | -1.9% | -2.3% | +0.8% | +2.9% | +2.8% |
| Coding error | .135 | .100 | .101 | .060 | .062 | .062 |
| Coding: missed | 4.3% | 4.1% | 4.3% | 4.0% | 4.1% | 4.2% |
| Your recent private chats: missed | 4.9% | 4.2% | 4.8% | 4.2% | 4.7% | 4.8% |
| News: missed | **27%** | not known | **10%** | not known | **10%** | 10% |
| Turn control at 3 bits or better | 8% | about 2/3 or more | 59 to 62% | about 2/3 or more | 58 to 60% | 62 to 66% |

- **Missed** is the share of the model's expert use that falls on experts left out of the pack. The model then uses others instead.
- **Coding error** is how far the stored weights are from the original ones, for the experts that coding uses.
- **Turn control** is how the model starts and ends a turn with thinking off, for example by calling a tool instead of writing prose. It
  works better when the experts it uses are stored at 3 bits.

## Why the figures moved

**News.** Its expert use was measured last night for the first time. Today's pack lacks 27% of the experts that News uses. News has
15% of your weighting, so both lists now keep more of its experts. That takes space from 3-bit experts and from coding.

**B is faster than you were told** because the new format's reading speed has now been measured on all three cards, instead of assumed.

**The faster 5090 kernels hardly show in the speed of the whole model.** They read the new and the 2-bit formats 7 to 9% faster, but in
most layers the 5090 then waits for the two R9700s. The gain is about 0.1% of decode speed. Faster R9700 kernels would help more.

**More turn control and more coding together need more memory.** With 1 GB more for experts, the version with more turn control would miss
4.04% on coding, as little as the normal one. That list is ready. Whether the cards have the space is being checked.

## A or B

| | A | B |
|---|---|---|
| For it | known formats | half the error on coding, and faster |
| Against it | 2,158 experts are stored less precisely than today; they carry 10% of coding use | depends on the new format |
| Compared with today | misses about as much on coding, is more precise, is much better for News | misses less, is much more precise, is much better for News |

**The plan:** B, if its format shows no clear harm in the running test and the finished pack does well on Tuesday evening. If the test does
show clear harm, I recommend A and you decide. If neither qualifies, today's pack stays in production.

## Measured so far

| What | Result |
|---|---|
| Turn starts with thinking off, four cases | The more is stored at 3 bits, the closer to the full model. Today's pack leans to prose; versions with 69 to 83% at 3 bits lean to a tool call, as the full model does. Four cases are few; four more follow. |
| Coding with more 3-bit experts | Closer to the full model, even with somewhat more missed. Beyond a point, leaving out more experts makes it worse again. A second run on the 5090 is checking this. |
| The new format on coding and News | *running* |
| Packs A and B: coding, turn starts, News, speed | *Tuesday evening* |

## Risks

- **The figures above are calculated.** They come from counting which experts are used, and they do not show the quality of answers.
- **Only a few turn starts are measured** so far.
- **One run stopped on an invalid number on an R9700.** The cause is not known. Repeated tests of the cards found no fault, and extra checks
  are being added before Tuesday evening.
- **Thinking-off tool use outside decompiling** has no weight of its own, by your choice. About 13% of its use is missed, against 15% today.
