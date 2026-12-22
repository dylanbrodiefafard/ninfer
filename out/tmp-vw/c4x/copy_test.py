"""Does a `non_blocking` copy from ordinary host memory still see the source after the call returns?

The device is kept busy, so that the copy cannot start at once. The source is overwritten as soon as the call
returns; a card that reads it later gets the new values. Takes a few seconds and 2 GB of device memory.

usage: copy_test.py [DEVICE]
"""

import sys

import torch

SIZES = [1 << n for n in (12, 14, 16, 18, 20, 22, 24, 26, 28)]


def main():
    device = torch.device(sys.argv[1] if len(sys.argv) > 1 else "cuda:0")
    print(torch.cuda.get_device_name(device), torch.__version__)
    load = torch.rand((8192, 8192), device=device)
    unsafe = 0
    for size in SIZES:
        wrong, pending = 0, 0
        for _ in range(8):
            host = torch.full((size,), 1, dtype=torch.uint8)
            for _ in range(4):
                load = load @ load
                load /= load.abs().amax()
            done = torch.cuda.current_stream(device).record_event()
            copy = host.to(device, non_blocking=True)
            pending += not done.query()  # The call returned while the earlier work still ran.
            host.fill_(2)
            torch.cuda.synchronize(device)
            wrong += int((copy != 1).any())
        unsafe += wrong
        print(
            f"{size:>10d} bytes: {wrong} of 8 copies saw the new values; {pending} returned early",
            flush=True,
        )
    print("UNSAFE" if unsafe else "safe at these sizes")


if __name__ == "__main__":
    main()
