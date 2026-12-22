# MXFP4 experts on the R9700: qualification and expected cost

Branch `deepseek-1214-mxfp4-hip`. Nothing here has run on a GPU yet. Everything below marked
*estimate* is to be replaced by `results/summary.txt`.

## Run

    out/tmp-mxfp4-hip/run.sh

It takes only the R9700 lock (`.ninfer-coordination/gpu.lock`), one card, and stops 15 minutes after
the lock is granted. The production server must be down: the script waits up to 60 s for both R9700s
to hold less than 2 GB and for 30 GB of host memory, then gives up. Stopping the script at any point
also ends the program in the container, and the lock is released only after that. RTX 5090 kernel tests may run beside it. It times kernels, so the caller sets
`out/tmp-prod/TIMED-RUN` for its duration. `CARD`, `BUILD` and `RESULTS` override the card UUID, the
build directory and the output directory.

1. **Correctness** (`ninfer_iq_clamped_experts_helper_test --mxfp4`, at most 8 minutes): every weight
   and scale decoded on the card, exact against the OCP formula over the whole scale range; the Op
   against the FP64 oracle for MXFP4/MXFP4, MXFP4/IQ2_XS and IQ1_M/MXFP4 at 1 to 4,096 columns
   (every path and item width, repeated experts, inactive routes, a row's bits independent of the
   other rows); mixed packets with MXFP4 beside each GGUF codec, staged and through the mailbox.
   Any failure stops the script.
2. **Speed** (at most 4 x 100 s): MXFP4 and IQ2_XS in both planes and one plane each, in forward and
   reverse order, at 1 to 8 columns per expert and with router-like routes up to 128 columns.
   `summarize.py` prints the time per byte relative to IQ2_XS per plane; the record value goes into
   `helper_service` of `mxfp4` in `include/ninfer/ops/iq_expert_record.h`.

3. **Launch cost** (at most 60 s): the same IQ2_XS records and routes under the homogeneous schedule,
   the mixed schedule with one codec, and the mixed schedule with an unrouted MXFP4 bucket.

The existing GGUF kernels need no new run: all 116 compile to the same gfx1201 instructions as at
00cc021b7.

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
