# Overlap probe: does decode beside a running prefill chunk beat taking turns?

Early stop for way B of `plans/deepseek-1214-speed-after-b.md` (branch `deepseek-1214-speed-plan`), section 4.5.

    /ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-overlap-probe/out/tmp-overlap-probe/run.sh

- All three cards, one at a time. About 11 minutes, at most 17 after the locks are granted. It takes both GPU locks itself, 5090 first.
- It creates `out/tmp-prod/TIMED-RUN` in the main checkout after taking the locks and renames it to `TIMED-RUN.done-overlap` at the end. Do not create that file for
  it: the script waits up to 60 s for another run's file to go, then gives up.
- Needs 30 GB of available RAM, no server on any card, and no heavy CPU work beside it. Its own host memory is under 1 GB.
- Results: `out/tmp-overlap-probe/results/`, verdict in `report.txt`. The folder must not exist before the run.

**Rule, fixed before the run** (`report.py`; changed once, on 12-22, before any result existed). The score is prefill speed kept + decode speed kept. Decode sizes are
5 columns (1 request) and 13 columns (4 requests). Settings are normal and high decode priority; one in which a side blocks the other does not count.

- **PASS:** on both kinds of card a setting has a mean score of at least 1.05 at both sizes, the same one on both R9700s, and a mean decode call at most 3 times as long.
- **PASS, SLOW DECODE:** the same, but decode calls take more than 3 times as long. Today decode stands still during a prefill step, so this can still be better.
- **STOP:** on some card no setting reaches 1.05 at either size, or every setting blocks.
- **UNCLEAR:** the rest, for example a score that is good at one size only, or a different setting on each R9700.
- **NO VERDICT:** a card's results are incomplete, and the complete ones do not already show a STOP.

After a pass the report estimates what a running answer gets beside a prefill, against today's average over a step of 16,384 tokens and its 12 decode rounds.
It adds the delays of both kinds of card. The longest pause is not measured; the report gives a rough upper estimate.

## What runs

- The served kernels (libraries of `/build/deepseek-1214-next`, sources as fe31cd1b6, plus stream priorities in `hip_device`), with pack B's formats and owners (`workload.py`), random weights and records.
- **R9700:** rounds of 40 mapped mailbox calls as one graph, beside prefill calls of 4,096 columns with DMA in and out on two streams, as `expert_helper.hip`.
- **5090:** a graph of 40 layers beside eager encoder chunks of 20 layers, each with its publications, DMA, waits and joins.
- **The other cards** are host threads that answer after the time those cards need alone. The first three steps measure these times per layer.
- Before the timed runs, each side runs while the kernels of the other wait. If it stands still, two streams share a hardware queue. That is the case that could
  block for good in the server. Here the waiting side is released after 3 seconds, so the probe goes on and reports it.
- Order per width: decode, prefill, together normal, together high, and back. Two repeats.

## What the score does and does not say

- The other cards are not slowed by the overlap, so the score is an upper bound for a server that already has way A. A pass is not a promise.
- Left out of the 5090's round: drafting, sampling, Engram and embedding uploads, expert copies. Left out of prefill: the Engram gathering between chunks, in which
  no card works. Decode could use that time, so for a server without way A the score is too low (560 of 3,832 s of prefill on 12-21).
- Between two decode rounds the R9700s get no request for 3.72 ms at 1 request and 4.55 ms at 4, as in the server: medians of the Nsight trace of `03u4n` from 12-21
  (`profiles/nsys/deepseek-1214-prod/max-1214-protected-03u4n/1211732c70b5b740214b`, read by a8c8734c0ae101ed1). It has drafting, sampling and the Engram upload in it.
- On the 5090 drafting and sampling are missing work, which can only raise its score. Its idle time before the Engram upload, 0.7 and 1.3 ms, comes from the same trace.
- Column routes are drawn independently, so a call reads slightly more different experts than in real text.

## Priorities and queues, from the documentation and source

- **NVIDIA.** Priority is a hint: it does not preempt running work, and only affects kernels, not copies
  ([guide](https://docs.nvidia.com/cuda/cuda-programming-guide/02-basics/asynchronous-execution.html),
  [reference](https://docs.nvidia.com/cuda/cuda-runtime-api/group__CUDART__STREAM.html)). A graph runs at the priority of the stream it is launched on unless it
  was instantiated with `cudaGraphInstantiateFlagUseNodePriority` (CUDA 13.1 `driver_types.h`). Streams beyond `CUDA_DEVICE_MAX_CONNECTIONS` (default 8, at most 32) share a
  work queue and wait for each other ([variables](https://docs.nvidia.com/cuda/cuda-programming-guide/05-appendices/environment-variables.html)). The run sets 32.
- **AMD.** In the current ROCm source `DEBUG_HIP_IGNORE_STREAM_PRIORITY` defaults to true, so a stream priority does nothing. The run sets it to 0. Each priority then has its
  own hardware queues, up to `GPU_MAX_HW_QUEUES` (default 4 per process and card,
  [variables](https://rocm.docs.amd.com/projects/HIP/en/latest/reference/env_variables.html)). The kernel driver turns the priority into a pipe priority only. I found no official
  text on whether a gfx12 card interrupts running work for it. The installed library knows the variable; that its default is the same was not checked.
- The server sets none of these variables today.

## How it ends by itself

1. The device kernels stop at an abort word; the program sets it and exits after 10 s without progress, at its own time limit, or on a signal. It does not join streams.
2. `timeout` in the container ends it 10 s after that limit, and with SIGKILL 5 s later.
3. The script stops waiting for docker 20 s after that. It keeps both locks until no probe program is left.

Checked without a GPU, against stand-in CUDA and HIP libraries that answer like a card: all shapes and arguments of both programs, the wire handling and the
shared-queue case; a stall, the time limit and a signal on the R9700 program. The script ran against a stand-in docker: a normal run, a failed step, a docker error at
the end, another run's TIMED-RUN file and a signal. Not checked: speed, and anything the real drivers do.
