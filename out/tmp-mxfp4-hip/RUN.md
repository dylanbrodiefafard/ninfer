# Expert codecs on the R9700: qualification and expected cost

The run below covers MXB3, MXFP4 and the IQ kernels of the merged code (branch
`deepseek-1214-codec`). The analysis after it is MXFP4's, from before the MXB3 branch moved the
activation reorder to the shared-memory store. Nothing here has run on a GPU yet; values marked
*estimate* are to be replaced by the results.

## Run

    out/tmp-mxfp4-hip/run.sh

It takes one R9700 lock (`.ninfer-coordination/gpu.lock`) for the whole run, waits for it without a
limit, and stops 15 minutes after it is granted. It then waits up to 60 s for both R9700s to hold less
than 2 GB and for 30 GB of host memory. Stopping the script at any point also ends the program in the
container, and the lock is released only after that. RTX 5090 kernel tests may run beside it. It times
kernels, so the caller sets `out/tmp-prod/TIMED-RUN` once the first log, `results-codec-branch/mxb3.log`,
appears. `CARD`, `BUILD` and `RESULTS` override the card UUID, the build directory and the output
directory. `ONLY=mxfp4` repeats only that codec's correctness step.

`PLAN=vq4b6` runs VQ4B6 instead, in an estimated six minutes: its lane decode, mixed packets and codec pairs,
the mixed packets of all six codecs, then the uniform and routed speed of VQ4B6, IQ1_M and IQ2_XXS
against IQ2_XS and MXB3, and 4,096-column prefill. A correctness step that passed with the same test
binary is skipped when the run is repeated. It has its own
build and results directories.

1. **Correctness** (`mxb3.log`, `mxfp4.log`, `iq.log`): for MXB3 and MXFP4, every weight and scale
   decoded on the card, exact against the format; the Op against the FP64 oracle at 1 to 4,096 columns;
   mixed packets at every narrow width, staged and through the mailbox. For IQ, the eight codec pairs
   of the GGUF. A failure is reported at the end and does not stop the other steps.
2. **Speed** (`uniform-*.log`, `routed-*.log`, `summary.txt`): both formats against IQ2_XS in forward
   and reverse order. The summary's time per byte is the R9700 value of `kCodecService` in
   `src/targets/deepseek_v4_1_flash/impl/runtime/expert_placement.cpp`.
3. **If time remains:** mixed packets of all five codecs (`mixed.log`), the launch cost of the mixed
   schedule and of an unrouted codec (`launch-cost.log`), and 4,096-column prefill (`prefill.log`).

## Static analysis (gfx1201 code of this branch, ROCm core-10.0)

Instructions per wave and 256-K chunk of the inner loop, without waits. MXFP4 has 1.84 times the
bytes of IQ2_XS, no table in LDS and no VGPR spills. Its down kernels spill 1 to 27 SGPRs to VGPR
lanes at caps 5 to 8 and 64 (IQ2_XS: 7 to 32) and its cap-64 gate/up kernel 15 (24).

| Path | IQ2_XS, 1,184 B | MXFP4, 2,176 B | Instructions per byte |
|---|---:|---:|---:|
| 1 column, gate/up | 655 | 345 | 0.55 -> 0.16 |
| 4 columns, gate/up | 402 | 375 | 0.34 -> 0.17 |
| 8 columns, gate/up | 543 | 456 | 0.46 -> 0.21 |
| 8 columns, down | 554 | 459 | 0.47 -> 0.21 |
| 32 columns (two blocks), gate/up | 915 | 734 | 0.77 -> 0.34 |

At one instruction per clock on 128 SIMDs at 2.6 GHz (*assumed*), the slowest of these, the 32-column
pass, could consume about 990 GB/s and one column about 2,100 GB/s, against 620 GB/s of measured cold
reads. The kernels should therefore be limited by memory at every width. Each lane loads 72 bytes per
chunk, each code byte once per wave.

## Cost per use (*estimate*)

| One 18.8 MB record, one round | R9700 | RTX 5090 |
|---|---:|---:|
| Read and compute | 30 us (620 GB/s) to 37 us (510 GB/s, IQ2_XS measured at one column) | 16 us (1.2 TB/s) |
| Link, per column: 5,808 B out, 10,240 B back | 1.2 us hot (13 GB/s), 2.5 us cold (6.5 GB/s) | none |
| First MXFP4 record of an already mixed layer on that card | two more launches, 2.2 to 2.7 us each | the same kind of launches |
| First MXFP4 record of a homogeneous layer on that card | two more, plus merge and publish: 9 to 11 us | not estimated |

The link cost is per column and card, not per expert: it is already paid when the token uses any
other expert on that card. A layer that would otherwise skip the card also pays its exchange, 30 us
in the placement model. The launches are paid every round once the layer has an eligible MXFP4 plane
on the card, routed or not. IQ2_XS costs about 20 us and 8.5 us for its 10.2 MB.

**Where a record belongs.** Time and memory both scale with bytes, so size cancels: an MXFP4 record
earns 5090 memory at the same routing rate as any other. With the full 1214 route counts, 226 experts
kept per layer, 8.6 MB per average record and the 16.47 GiB expert cache of the 12-14 start, the
coldest record that still fits on the 5090 is routed by **2.8% of columns** (10% of 4-column rounds,
29% of 12-column rounds), about twice the median expert. If the measured time per byte is 10% better
or worse than IQ2_XS, the threshold moves to 3.1% or 2.5%. Records below it belong on an R9700. If
all 227 were below it, the 4.27 GB would let the 5090 serve about 65% of lookups instead of 58%.
