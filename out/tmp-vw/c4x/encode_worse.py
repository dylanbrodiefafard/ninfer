"""Encode the planes that a list stores in a worse codec than 03u4n does, for `arms.py downgrades` (CPU only).

Uses the pinned llama.cpp encoder and the v4 importance, like 03u4n's own planes, so that a test arm differs from
03u4n by the codec alone. Writes one directory for each pair of codecs, OUT/GATE_UP_DOWN with `keep` for a plane
that keeps 03u4n's bytes, each with one GGUF a layer and ids.json, the donor format of forward.py. The layers
with the most coding router share on such planes come first. A finished layer is kept, so the same command
resumes, and `downgrades` can use what is there.

usage: encode_worse.py LIST.json OUT [--threads N]
"""

import argparse
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import arms
import codec_error
import forward
import gguf
import numpy as np
import torch
from forward import c3fwd

PARTS = ((0, 1), (2,))  # The matrices of gate and up, and of down.


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("list", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=5)
    args = parser.parse_args()
    torch.set_num_threads(1)
    pack, plan, cpu = arms.Pack(), arms.read_json(args.list), torch.device("cpu")
    groups = arms.worse_groups(pack, plan)
    ggml, decode = codec_error.Ggml(), c3fwd.base.ExpertDecode(cpu)
    share = np.nanmean(arms.v4_shares()["code"], axis=0)
    use = {x: sum(share[x, ids[x]].sum() for ids in groups.values()) for x in range(arms.LAYERS)}
    jobs = [
        (x, pair) for x in sorted(use, key=lambda x: -use[x]) for pair in groups if groups[pair][x]
    ]

    def matrix(source, layer, projection, codec, experts):
        """The encoded matrix of every expert, [experts, rows, bytes]."""
        lazy = c3fwd.LazySource(source, layer, projection, cpu)
        importance = forward.ExpertImportance(layer)

        def encode(expert):
            exact = decode.mxfp4(*lazy.get(torch.tensor([expert])))[0].float().numpy()
            return ggml.blocks(codec.upper(), exact, importance.columns(projection, expert))

        return np.stack(list(pool.map(encode, experts)))

    with c3fwd.base.ReadFiles() as files, ThreadPoolExecutor(args.threads) as pool:
        source = c3fwd.base.Source(c3fwd.SOURCE, files)
        for at, (layer, pair) in enumerate(jobs):
            out = args.out / "_".join(pair)
            out.mkdir(parents=True, exist_ok=True)
            index = out / "ids.json"
            done = arms.read_json(index) if index.exists() else [[] for _ in range(arms.LAYERS)]
            ids = groups[pair][layer]
            if done[layer] == ids:
                continue
            writer = gguf.GGUFWriter(path=None, arch="deepseek41")
            for part, codec in enumerate(pair):
                for projection in PARTS[part] if codec != "keep" else ():
                    writer.add_tensor(
                        f"blk.{layer}.{forward.EXPERTS[projection]}",
                        matrix(source, layer, projection, codec, ids),
                        raw_dtype=gguf.GGMLQuantizationType[codec.upper()],
                    )
            partial = out / "partial"
            writer.write_header_to_file(partial)
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
            partial.replace(out / f"layer-{layer:02d}.gguf")
            done[layer] = ids
            (out / "ids.partial").write_text(json.dumps(done))
            (out / "ids.partial").replace(index)
            print(
                f"{at + 1} of {len(jobs)}: layer {layer} {'_'.join(pair)}, {len(ids)} experts",
                flush=True,
            )


if __name__ == "__main__":
    main()
