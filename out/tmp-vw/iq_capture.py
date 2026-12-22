"""Capture routed expert inputs of the original model for the error-feedback encoder.

Runs the candidate 4 collection's forward (all 384 experts, original weights) over whole sessions of
the collection corpora and saves, per layer, every token's expert input and routes: the capture that
`tools.convert.deepseek_v4_1_flash.expert_inputs` reads.

Sessions come only from the `corpus` directories, which `c4x/inputs.py` fills from the train split
(News by story, thinking-off calls by task, decompiling by function). As a second guard, a session
that holds 60% or more of any test prompt's 24-token runs is left out.

usage: iq_capture.py --out DIR [--rows N] [--layers N] [--dry-run]
"""

import argparse
import json
import os
import signal
import sys
import time
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

C4X = Path(__file__).resolve().parents[3] / "deepseek-1214-c4-experts/out/tmp-vw/c4x"
sys.path.insert(0, str(C4X))
import collect  # noqa: E402

base, ref = collect.base, collect.ref
PRIVATE = Path("/home/battlefront/ai/deepseek-1214-calib/private/c4x-20261221")
CORPORA = ("panel/corpus", "news/panel/corpus")
TESTS = ("panel", "news/panel", "offdec2/part-1/panel", "offdec2/part-2/panel")
# Share of the rows: coding, News, decompiling with thinking and without.
MIX = (
    (0.60, ("work", "chat_regenerated", "chat_context", "valcraft_regenerated", "valcraft_jobs",
            "valcraft_context")),
    (0.15, ("news",)),
    (0.15, ("fe", "fantasy", "fantasy_tooling")),
    (0.10, ("off", "offdec")),
)  # fmt: skip
SESSION_ROWS = 3000  # Longer sessions are cut, for variety.
RUN = 24
MAX_TEST_SHARE = 0.6
SEED = 6


def runs(tokens):
    return {tokens[i : i + RUN].tobytes() for i in range(len(tokens) - RUN + 1)}


def choose(target):
    """[(workload, token file, rows)] at the mix's shares."""
    prompts = [
        runs(np.fromfile(group["prompt"], np.uint32))
        for name in TESTS
        for group in json.loads((PRIVATE / name / "test/manifest.json").read_text())["groups"]
    ]
    pool = {}
    for name in CORPORA:
        for row in json.loads((PRIVATE / name / "manifest.json").read_text())["sessions"]:
            entry = (PRIVATE / name / row["tokens"], min(row["length"], SESSION_ROWS))
            pool.setdefault(row["workload"], []).append(entry)
    rng = np.random.default_rng(SEED)
    chosen = []
    for share, workloads in MIX:
        for name in workloads:
            rng.shuffle(pool[name])
        rows = 0
        while rows < share * target and any(pool[name] for name in workloads):
            for name in workloads:
                while pool[name] and rows < share * target:
                    path, length = pool[name].pop()
                    own = runs(np.fromfile(path, np.uint32)[:length])
                    if all(len(p & own) < MAX_TEST_SHARE * len(p) for p in prompts):
                        chosen.append((name, path, length))
                        rows += length
                        break
    return chosen


class Inputs(collect.ClassSums):
    """Keeps the rows and routes of one layer instead of summing them."""

    def __init__(self, classes, device):
        super().__init__(classes, device)
        self.rows, self.parts = 0, {"x": [], "tok": [], "exp": [], "w": []}

    def routes(self, routes, _label):
        order = routes.order
        experts = torch.repeat_interleave(
            torch.arange(collect.N, device=order.device),
            routes.offsets.diff(),
            output_size=len(order),
        )
        values = {
            "x": routes.graph_input.to(torch.bfloat16).view(torch.uint16),
            "tok": (order // ref.TOP_K + self.rows).int(),
            "exp": experts.short(),
            "w": routes.weights[order].float(),
        }
        for name, value in values.items():
            self.parts[name].append(value.cpu().numpy().copy())
        self.rows += len(routes.graph_input)

    def grouped(self, *_):
        pass


class NoEnergy(collect.Energy):
    def grouped(self, *_):
        pass


def save(path, layer, inputs, *_):
    arrays = {name: np.concatenate(parts) for name, parts in inputs.parts.items()}
    order = np.argsort(arrays["exp"], kind="stable")  # Tiles are grouped by expert one by one.
    for name in ("tok", "exp", "w"):
        arrays[name] = arrays[name][order]
    partial = path.with_name(f"L{layer:02d}.partial")
    with partial.open("wb") as stream:
        np.savez(stream, **arrays)
    partial.replace(path.with_name(f"L{layer:02d}.npz"))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--rows", type=int, default=64000)
    parser.add_argument("--layers", type=int, default=ref.N_LAYERS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    chosen = choose(args.rows)
    sessions, offset = [], 0
    for _, path, length in chosen:
        sessions.append(base.Session(path, offset, length, True))
        offset += length
    plan = list(base.sweeps(sessions, 1, collect.SPOOL_BYTES, collect.TILE))
    if len(plan) != 1:
        raise ValueError("the capture must fit one sweep")
    collect.ClassSums, collect.Energy, collect.save = Inputs, NoEnergy, save
    with collect.ReadFiles() as files:
        source = collect.Source(collect.SOURCE, files)
        need = sum(collect.host_ram_plan(source, plan).values()) / 2**30 + collect.FREE_FLOOR_GIB
        summary = {"rows": offset, "sessions": len(chosen), "free_gib_needed": round(need, 1),
                   "disk_gib": round(offset * ref.DIM * 2 * args.layers / 2**30, 1)}  # fmt: skip
        print(json.dumps(summary), flush=True)
        if args.dry_run:
            return
        base.check_source(source, range(args.layers))
        device = torch.device("cpu") if args.device == "cpu" else base.gated_device()
        if args.device == "cuda" and collect.available_gib() < need:
            raise MemoryError(f"the capture needs {need:.0f} GiB of free host memory")
        args.out.mkdir(parents=True, exist_ok=True)
        if any(args.out.glob("L*.npz")):
            raise FileExistsError(f"{args.out} already holds a capture")
        listing = [[name, length] for name, _, length in chosen]
        (args.out / "sessions.json").write_text(json.dumps(listing))
        token_map, _ = collect.build_compressed_token_map(collect.SOURCE / "tokenizer.json")
        constants = collect.derive_constants(np.asarray(token_map, dtype=np.int64))
        start = time.monotonic()
        with torch.inference_mode(), ExitStack() as stack:
            timing = collect.Timing(device)
            pages = collect.PageReads(stack, timing, collect.CACHE, ())
            tools = timing, pages, collect.ExpertDecode(device)
            labels = np.zeros(offset, np.uint8)
            collect.collect_sweep(
                source, plan[0], labels, ["all"], args.layers, constants, tools, args.out
            )
        print(f"capture complete in {(time.monotonic() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
