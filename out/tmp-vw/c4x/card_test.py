"""Does a card give the same bits every time? For a card that produced a non-finite value.

Repeats for the given time, each pass with the packed experts of one layer as the scoring runs use them:

  small    20,000 different small copies while the card is busy, each compared on the card
  bank     the layer's packed banks are copied and their sum is compared with the host's
  work     every kept expert is decoded and multiplied with a fixed input; the bits of the results are
           summed and compared with the first pass
  memory   blocks that fill the free device memory are written once and summed again in every pass

The sums of `bank` and `work` are printed, so that two cards of one model can be compared with each other.
Exit status 3 after any difference, so that gpu-inner.sh does not repeat it.

usage: card_test.py [--minutes M] [--layer L] [--experts N] [--device DEVICE]
"""

import argparse
import sys
import time

import forward
import torch
from forward import c3fwd

BLOCK = 1 << 28  # int32 values of one memory block: 1 GiB.
RESERVE = 6 << 30
CHUNK = 1 << 26


def bits(x):
    """Sum of a tensor's bits; exact, and independent of the order."""
    kind = {1: torch.uint8, 2: torch.int16, 4: torch.int32}[x.element_size()]
    # The sum widens its input to eight bytes per value first, so it takes at most CHUNK values at a time.
    parts = x.contiguous().view(kind).flatten().split(CHUNK)
    return torch.stack([part.sum(dtype=torch.int64) for part in parts]).sum()


def small_copies(device, busy):
    wrong = torch.zeros((), dtype=torch.int64, device=device)
    base = torch.arange(8192, device=device)
    for i in range(20_000):
        if i % 100 == 0:
            busy = busy @ busy
            busy /= busy.abs().amax()
        size = 1 + (i * 37) % 8192
        host = torch.arange(
            i, i + size
        )  # Freed at the end of the turn, like the reference's index arrays.
        wrong += (host.to(device, non_blocking=True) != base[:size] + i).sum()
    return int(wrong)


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--minutes", type=float, default=4)
    parser.add_argument("--layer", type=int, default=9)
    parser.add_argument("--experts", type=int, default=forward.N)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    device = torch.device(args.device)
    c3fwd.RUN = c3fwd.TMPVW / "runs" / forward.RUN
    c3fwd.PackedWeights._decode_bank = forward.packed_bank
    ref, failures, first = c3fwd.ref, 0, None
    print(torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu", flush=True)
    keep = c3fwd.read_keep(c3fwd.RUN / "step1/keep.json", max_experts=320)
    with (
        c3fwd.base.ReadFiles() as files,
        c3fwd.Artifact.open(str(c3fwd.RUN / "step2/superset.ninfer")) as artifact,
        torch.inference_mode(),
    ):
        source = c3fwd.base.Source(c3fwd.SOURCE, files)
        quant = c3fwd.PackedWeights(artifact, source, keep, c3fwd.DECOMP)
        decode = c3fwd.base.ExpertDecode(device)
        make = torch.Generator(device).manual_seed(1)
        rows = {
            k: torch.randn((64, k), generator=make, device=device).bfloat16()
            for k in (ref.DIM, ref.INTER)
        }
        busy = torch.rand((4096, 4096), device=device)
        blocks, sums = [], []
        if device.type == "cuda":
            free, _ = torch.cuda.mem_get_info(device)
            for _ in range((free - RESERVE) // (4 * BLOCK)):
                blocks.append(
                    torch.randint(
                        -(2**31),
                        2**31 - 1,
                        (BLOCK,),
                        generator=make,
                        device=device,
                        dtype=torch.int32,
                    )
                )
                sums.append(int(bits(blocks[-1])))
        end, passes = time.monotonic() + 60 * args.minutes, 0
        while passes < 2 or time.monotonic() < end:
            wrong = small_copies(device, busy) if device.type == "cuda" else 0
            banks = quant.experts(args.layer, device)
            loaded, results = [int(bits(data)) for data, _ in banks], []
            finite = torch.ones((), dtype=torch.bool, device=device)
            for projection, (data, info) in enumerate(banks):
                x = rows[ref.INTER if projection == 2 else ref.DIM]
                for start in range(0, args.experts, 4):
                    weight = decode.gguf(data[start : start + 4], info).bfloat16()
                    finite &= weight.isfinite().all()
                    results.append(
                        bits(c3fwd.mm(x.expand(len(weight), -1, -1), weight.transpose(1, 2)))
                    )
            again = [int(bits(data)) for data, _ in banks]
            result = torch.stack(results).tolist()
            first = first or (loaded, result)
            bad = {
                "small": wrong,
                "bank": sum(a != b for a, b in zip(loaded + again, first[0] * 2, strict=True)),
                "not finite": int(not finite),
                "work": sum(a != b for a, b in zip(result, first[1], strict=True)),
                "memory": sum(int(bits(b)) != s for b, s in zip(blocks, sums, strict=True)),
            }
            passes += 1
            if any(bad.values()):
                failures += 1
                print(f"pass {passes} {time.strftime('%T')}: differences {bad}", flush=True)
            elif passes % 10 == 1:
                print(f"pass {passes} {time.strftime('%T')}: equal", flush=True)
            del banks
    print(f"bank {first[0]}, work {sum(first[1])}, {len(blocks)} GiB of memory checked")
    print(f"{passes} passes, {failures} with differences")
    sys.exit(3 if failures else 0)


if __name__ == "__main__":
    main()
