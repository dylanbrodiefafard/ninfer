#!/usr/bin/env python3
"""Count unmasked native 1214 DSpark routes on the archived M0.4 teacher rounds."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path("/ssdpool2nvme/local_llm")
M0 = ROOT / "ninfer-dylan/out/sol/deepseek-v41/m0"
NATIVE = ROOT / "models/deepseek_v4.1_flash_1214"


def count_routes(m0: Path, native: Path, threads: int, capture: Path | None, private: bool):
    sys.path.insert(0, str(m0 / "scripts"))
    from dspark import select_rounds
    from dspark_lib import BLOCK, NOISE_TOKEN, STAGES, Safetensors
    from dspark_model import Drafter
    from m0_lib import Dump

    torch.set_num_threads(threads)
    rng = np.random.default_rng(1)
    if private:
        lengths = [2048] * 16
        starts = np.cumsum([0, *lengths[:-1]])
        tokens = np.concatenate(
            [np.memmap(capture / f"{i}.u32", "<u4", "r", shape=(n,)) for i, n in enumerate(lengths)]
        )
        # The render manifest has no per-token assistant spans. Draw from all
        # prefix positions with a full ring and five following teacher tokens.
        eligible = np.concatenate(
            [s + np.arange(127, n - 5) for s, n in zip(starts, lengths, strict=True)]
        )
        positions = np.sort(rng.choice(eligible, 2000, replace=False))
    else:
        dump = Dump(m0 / "dumps/teacher")
        tokens = dump.tokens
        starts = [seq["start"] for seq in dump.sequences]
        lengths = [seq["n_tokens"] for seq in dump.sequences]
        positions = select_rounds(dump, 2000, rng)
    if len(positions) != 2000:
        raise ValueError(f"expected 2000 teacher rounds, got {len(positions)}")

    # Only the lead and noise embeddings enter the three routers. The output,
    # Markov and confidence heads run after routing and are not needed here.
    leads = tokens[positions + 1]
    ids = np.repeat(leads[:, None], BLOCK, axis=1)
    ids[:, 1:] = NOISE_TOKEN
    shard = Safetensors(native / "model-00002-of-00048.safetensors")
    words = shard.raw("embed.weight")[ids]
    emb = torch.from_numpy((words.astype(np.uint32) << 16).view(np.float32))
    drafter = Drafter(native, None, None)

    # Read and project only rows covered by the selected windows, at their
    # original sequence-relative positions. A projection is row-independent.
    batch_inputs = []
    for seq, (start, length) in enumerate(zip(starts, lengths, strict=True)):
        selected = np.flatnonzero((positions >= start) & (positions < start + length))
        if not selected.size:
            continue
        pos = positions[selected] - start
        windows = pos[:, None] + np.arange(-127, 1)
        rows, index = np.unique(windows, return_inverse=True)
        if capture is None:
            feats = dump.feats[start + rows]
        else:
            if not private:
                captured = np.memmap(capture / f"{seq}.u32", "<u4", "r", shape=(length,))
                if not np.array_equal(captured, tokens[start : start + length]):
                    raise ValueError("public capture tokens differ from the M0.4 archive")
            blob = capture / f"{seq}.bf16"
            if blob.stat().st_size != length * 3 * 5120 * 2:
                raise ValueError("invalid captured feature extent")
            feats = np.memmap(blob, "<u2", "r", shape=(length, 3, 5120))[rows]
        feats = torch.from_numpy(
            (feats.reshape(len(rows), -1).astype(np.uint32) << 16).view(np.float32)
        )
        rings = drafter.ring_rows(drafter.main_x(feats), torch.from_numpy(rows))
        batch_inputs.append((selected, pos, index.reshape(windows.shape), rings))

    counts = np.zeros((STAGES, 128), dtype=np.int64)
    done = 0
    for selected, pos, index, rings in batch_inputs:
        for lo in range(0, len(pos), 128):
            batch = slice(lo, lo + 128)
            x = emb[selected[batch]][:, :, None, :].repeat(1, 1, drafter.hc, 1)
            pre = torch.zeros(len(x), BLOCK, drafter.hc)
            pre[..., 0] = 1
            for k, stage in enumerate(drafter.stages):
                x, pre, routes = drafter._block(
                    stage, x, pre, rings[k][index[batch]], torch.from_numpy(pos[batch])
                )
                counts[k] += np.bincount(routes.flatten().numpy(), minlength=128)
            done += len(x)
        print(f"{done}/{len(positions)} rounds", file=sys.stderr, flush=True)
    if not np.all(counts.sum(axis=1) == len(positions) * BLOCK * 3):
        raise ValueError("incomplete route histogram")
    return counts.tolist()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--m0", type=Path, default=M0)
    parser.add_argument("--native", type=Path, default=NATIVE)
    parser.add_argument("--threads", type=int, default=12)
    parser.add_argument("--capture", type=Path, help="Complete 1214 capture from gpu_gate.py")
    parser.add_argument(
        "--private", action="store_true", help="Use the 16 private calibration prefixes"
    )
    args = parser.parse_args()
    if any(
        os.environ.get(name) != ""
        for name in ("CUDA_VISIBLE_DEVICES", "HIP_VISIBLE_DEVICES", "ROCR_VISIBLE_DEVICES")
    ):
        parser.error(
            "set CUDA_VISIBLE_DEVICES, HIP_VISIBLE_DEVICES and ROCR_VISIBLE_DEVICES to empty"
        )
    if args.out.exists():
        parser.error("output already exists")
    if args.private and args.capture is None:
        parser.error("private replay requires a 1214 feature capture")
    start = time.monotonic()
    counts = count_routes(args.m0, args.native, args.threads, args.capture, args.private)
    with args.out.open("x") as f:
        json.dump(
            {"rounds": 2000, "route_counts": {str(k): row for k, row in enumerate(counts)}},
            f,
            indent=2,
        )
        f.write("\n")
    print(f"Completed in {time.monotonic() - start:.1f} seconds", file=sys.stderr)


if __name__ == "__main__":
    main()
