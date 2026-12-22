"""Capture routed expert inputs of the original model for the error-feedback encoder.

Runs the candidate 4 collection's forward (all 384 experts, original weights) over whole sessions of
the collection corpora and saves, per layer, the expert inputs and routes of chosen rows: every
reply row (reasoning, text, tool_call, control), every prompt tail and a spread sample of the
context, by the collection's own labels. Rows it ignores and its `first` and `overlong` rows run but
are not saved. `expert_inputs.py` of `tools.convert.deepseek_v4_1_flash` reads the result, and
`kinds.json` names the kind of each saved row.

Sessions come only from the `corpus` directories, which `c4x/inputs.py` fills from the train split
(News by story, thinking-off calls by task, decompiling by function). As a second guard, a session
that shares much of a test request's own text is left out; text that many sessions share, such as
system prompts and tool lists, does not count.

usage: iq_capture.py --out DIR [--layers N] [--dry-run]
"""

import argparse
import json
import os
import signal
import sys
import time
from collections import Counter
from contextlib import ExitStack
from pathlib import Path

import numpy as np
import torch

C4X = Path(__file__).resolve().parents[3] / "deepseek-1214-c4-experts/out/tmp-vw/c4x"
sys.path.insert(0, str(C4X))
import collect  # noqa: E402

base, ref = collect.base, collect.ref
PRIVATE = Path("/home/battlefront/ai/deepseek-1214-calib/private/c4x-20261221")
CORPORA = ("panel/corpus", "news/panel/corpus", "offdec2/fit/panel/corpus")
TESTS = ("panel", "news/panel", "offdec2/part-1/panel", "offdec2/part-2/panel")
# Rows to run per group of workloads: coding, News, decompiling with thinking and without (with the
# other thinking-off calls). Coding replies are the rarest per row, so coding runs the most rows.
MIX = (
    (120_000, ("valcraft_jobs", "work", "chat_regenerated", "valcraft_regenerated")),
    (20_000, ("news",)),
    (85_000, ("fantasy_tooling", "fe", "fantasy")),
    (45_000, ("offdec", "off")),
)
REPLY = ("reasoning", "text", "tool_call", "control")
CONTEXT_ROWS = 14_000  # Saved context rows, in proportion to each session's own.
RUN = 24
MAX_TEST_SHARE = 0.2  # Of the test request's own runs.
COMMON_SESSIONS = 12  # Runs found in more corpus sessions are common text.


def runs(tokens):
    return {tokens[i : i + RUN].tobytes() for i in range(len(tokens) - RUN + 1)}


def test_requests(common):
    """The runs of every test prompt with its replies, without common ones."""
    requests, seen = [], Counter()
    for name in TESTS:
        for group in json.loads((PRIVATE / name / "test/manifest.json").read_text())["groups"]:
            paths = [group["prompt"], *(c["path"] for c in group["continuations"])]
            own = set().union(*(runs(np.fromfile(path, np.uint32)) for path in paths))
            requests.append((group["cluster"], own))
    for cluster in {cluster for cluster, _ in requests}:
        seen.update(set().union(*(own for name, own in requests if name == cluster)))
    return [
        {run for run in own if seen[run] == 1 and common[run] <= COMMON_SESSIONS}
        for _, own in requests
    ]


def choose():
    """Sessions as (workload, token file, kind of every row), at most the rows of MIX."""
    pool, common = {}, Counter()
    for name in CORPORA:
        manifest = json.loads((PRIVATE / name / "manifest.json").read_text())
        kind_of = np.full(256, "ignored", dtype=object)
        kind_of[: len(manifest["classes"])] = [c.split("/")[1] for c in manifest["classes"]]
        for row in manifest["sessions"]:
            kinds = kind_of[np.fromfile(PRIVATE / name / row["labels"], np.uint8)]
            tokens = np.fromfile(PRIVATE / name / row["tokens"], np.uint32)
            if len(kinds) != row["length"] or len(tokens) != row["length"]:
                raise ValueError(f"{name}/{row['tokens']}: one label and token per row is required")
            entry = (row["workload"], PRIVATE / name / row["tokens"], kinds)
            pool.setdefault(row["workload"], []).append((np.isin(kinds, REPLY).mean(), entry))
            common.update(runs(tokens))
    tests = [own for own in test_requests(common) if own]
    chosen = []
    for rows, workloads in MIX:
        left = rows
        queues = [
            [entry for _, entry in sorted(pool[name], key=lambda item: -item[0])]
            for name in workloads
        ]
        # The session with the most reply rows per row of each workload in turn.
        while any(queues):
            for queue in queues:
                while queue:
                    entry = queue.pop(0)
                    if len(entry[2]) > left:
                        continue
                    own = runs(np.fromfile(entry[1], np.uint32))
                    share = max(len(test & own) / len(test) for test in tests)
                    if share >= MAX_TEST_SHARE:
                        print(f"left out: {entry[1].name} ({share:.0%} of a test request)")
                        continue
                    chosen.append(entry)
                    left -= len(entry[2])
                    break
    return chosen


def saved_rows(chosen):
    """The mask of the rows to save over all sessions."""
    kinds = np.concatenate([kinds for _, _, kinds in chosen])
    saved = np.isin(kinds, (*REPLY, "tail"))
    context = np.flatnonzero(kinds == "context")
    count = min(CONTEXT_ROWS, len(context))
    saved[context[np.arange(count) * len(context) // max(count, 1)]] = True
    return kinds, saved


class Inputs(collect.ClassSums):
    """Keeps the saved rows and their routes of one layer instead of summing them."""

    def __init__(self, classes, device):
        super().__init__(classes, device)
        self.rows, self.parts = 0, {"x": [], "tok": [], "exp": [], "w": []}

    def routes(self, routes, label):
        # `collect_sweep` numbers the one class of saved rows 0 and every other row 1.
        saved = label == 0
        number = torch.cumsum(saved, 0) - 1 + self.rows
        experts = torch.repeat_interleave(
            torch.arange(collect.N, device=saved.device),
            routes.offsets.diff(),
            output_size=len(routes.order),
        )
        row = routes.order // ref.TOP_K
        wanted = saved[row]
        values = {
            "x": routes.graph_input[saved].to(torch.bfloat16).view(torch.uint16),
            "tok": number[row[wanted]].int(),
            "exp": experts[wanted].short(),
            "w": routes.weights[routes.order[wanted]].float(),
        }
        for name, value in values.items():
            self.parts[name].append(value.cpu().numpy().copy())
        self.rows += int(saved.sum())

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
    parser.add_argument("--layers", type=int, default=ref.N_LAYERS)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    args = parser.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    chosen = choose()
    kinds, saved = saved_rows(chosen)
    sessions, offset = [], 0
    for _, path, own in chosen:
        sessions.append(base.Session(path, offset, len(own), True))
        offset += len(own)
    plan = list(base.sweeps(sessions, 1, collect.SPOOL_BYTES, collect.TILE))
    if len(plan) != 1:
        raise ValueError("the capture must fit one sweep")
    collect.ClassSums, collect.Energy, collect.save = Inputs, NoEnergy, save
    with collect.ReadFiles() as files:
        source = collect.Source(collect.SOURCE, files)
        need = sum(collect.host_ram_plan(source, plan).values()) / 2**30 + collect.FREE_FLOOR_GIB
        starts = np.cumsum([0, *(len(own) for _, _, own in chosen)])
        listing = [
            [name, int(saved[a:b].sum())]
            for (name, _, _), a, b in zip(chosen, starts, starts[1:], strict=False)
        ]
        table = Counter()
        for (name, _, own), a in zip(chosen, starts, strict=False):
            table.update(f"{name}/{kind}" for kind in own[saved[a : a + len(own)]])
        summary = {"rows": offset, "saved": int(saved.sum()), "sessions": len(chosen),
                   "free_gib_needed": round(need, 1), "saved_kinds": dict(sorted(table.items())),
                   "disk_gib": round(int(saved.sum()) * ref.DIM * 2 * args.layers / 2**30, 1)}  # fmt: skip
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
        (args.out / "sessions.json").write_text(json.dumps(listing))
        (args.out / "kinds.json").write_text(json.dumps(kinds[saved].tolist()))
        token_map, _ = collect.build_compressed_token_map(collect.SOURCE / "tokenizer.json")
        constants = collect.derive_constants(np.asarray(token_map, dtype=np.int64))
        start = time.monotonic()
        with torch.inference_mode(), ExitStack() as stack:
            timing = collect.Timing(device)
            pages = collect.PageReads(stack, timing, collect.CACHE, ())
            tools = timing, pages, collect.ExpertDecode(device)
            labels = np.where(saved, 0, collect.IGNORED).astype(np.uint8)
            collect.collect_sweep(
                source, plan[0], labels, ["saved"], args.layers, constants, tools, args.out
            )
        print(f"capture complete in {(time.monotonic() - start) / 60:.1f} min", flush=True)


if __name__ == "__main__":
    main()
