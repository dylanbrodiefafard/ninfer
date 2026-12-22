"""Encode the IQ1_M planes of 03u4n's most used experts in VQ4B6, for `arms.py vq4` (CPU only).

Takes the experts in the order of their coding router share and writes one file each (vq4.py), with the v4
importance that 03u4n's own planes used. So a test arm differs from 03u4n by the codec alone, and the experts
that are there when it is made are the most used ones. The same command resumes.

usage: encode_vq4.py OUT [--count N] [--threads N]
"""

import argparse
import functools
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import arms
import forward
import numpy as np
import torch
import vq4
from forward import c3fwd


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("out", type=Path)
    parser.add_argument("--count", type=int, default=3000)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    args.out.mkdir(parents=True, exist_ok=True)
    pack = arms.Pack()
    order = arms.most_used(pack, arms.v4_shares(), "iq1_m")[: args.count]
    cpu, encoder = torch.device("cpu"), vq4.encoder()
    decode = c3fwd.base.ExpertDecode(cpu)
    importance = functools.cache(forward.ExpertImportance)
    for layer in range(arms.LAYERS):
        importance(layer)  # Read once, before the threads.
    start = time.monotonic()

    with c3fwd.base.ReadFiles() as files, ThreadPoolExecutor(args.threads) as pool:
        source = c3fwd.base.Source(c3fwd.SOURCE, files)

        def encode(record):
            layer, expert = record
            path = args.out / vq4.name(layer, expert)
            if path.exists():
                return False
            planes = {}
            for projection, matrix in enumerate(vq4.MATRICES):
                if pack.pairs[layer][projection == 2] != "iq1_m":
                    continue
                lazy = c3fwd.LazySource(source, layer, projection, cpu)
                exact = decode.mxfp4(*lazy.get(torch.tensor([expert])))[0].float().numpy()
                columns = importance(layer).columns(projection, expert)
                planes[matrix] = encoder.encode(exact, columns, threads=1)
            partial = path.with_suffix(".partial")
            with partial.open("wb") as stream:
                np.savez(stream, **planes, books=encoder.BOOKS, recipe=encoder.recipe())
            partial.replace(path)
            return True

        made = 0
        for at, new in enumerate(pool.map(encode, order), 1):
            made += new
            if at % 50 == 0 or at == len(order):
                pace = (time.monotonic() - start) / max(made, 1)
                print(f"{at} of {len(order)}, {pace:.2f} s each", flush=True)


if __name__ == "__main__":
    main()
