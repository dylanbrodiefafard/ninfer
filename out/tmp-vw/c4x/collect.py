"""Collect the original model's routes and encoder importance over the balanced candidate-4 corpus.

This is the audited v4 collector's sweep (`calibrate_1214_code.collect_sweep`) with three changes:
the router keeps all 384 experts, so the forward is the original model; every row carries a class,
one per workload and row kind; and each sweep publishes its own result, so a stopped run resumes at
the first missing sweep. Sweeps follow corpus order, which puts the new workloads first.

Per sweep and layer, `sweep-NN/layer-LL.npz` holds for every class in the sweep:
  mass, counts [class, expert]        router weight and routed rows
  gate_up, down [class, expert, col]  summed squares of the inputs of the two encoder planes
  energy [class, expert]              summed squares of the routed (gate-weighted) down input
`gate_up` and `down` are the unnormalised sums of the llama.cpp importance format.

usage: collect.py --corpus DIR --out DIR [--dry-run] [--until EPOCH] [--device cpu --layers N]
"""

import argparse
import hashlib
import json
import os
import signal
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from tools.reference.deepseek_v4_1_flash.measure_forward import (
    EXPERTS,
    Block,
    LayerWeights,
    moe_tile,
)
from tools.reference.deepseek_v4_1_flash.measure_io import PageReads, SpoolRing, Timing
from tools.reference.deepseek_v4_1_flash.measure_math import ExpertDecode
from tools.reference.deepseek_v4_1_flash.measure_reasoning_source import (
    CACHE,
    CHUNK,
    TILE,
    host_ram_plan,
)
from tools.reference.deepseek_v4_1_flash.measure_weights import (
    SOURCE_EXPERTS,
    ReadFiles,
    Source,
    layer_suffixes,
)

from tools.reference.deepseek_v4_1_flash import forward as ref
from tools.reference.deepseek_v4_1_flash import measure_1214 as base
from tools.reference.deepseek_v4_1_flash.engram import build_compressed_token_map, derive_constants

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "news-score"))

import holdout

SOURCE = Path("/ssdpool2nvme/local_llm/models/deepseek_v4.1_flash_1214")
# About 330,000 rows a sweep: one lost sweep costs under an hour.
SPOOL_BYTES = 14 * base.GIB
FREE_FLOOR_GIB = 12
IGNORED = 255
N = SOURCE_EXPERTS
STOPPED = 75  # Exit status of a run that ended at its cutoff with sweeps left.


class ClassSums:
    """Per-class sums for the grouped expert inputs of one layer. Replaces `Importance`."""

    def __init__(self, classes, device):
        self.classes, self.device, self.sums = classes, device, {}
        self.counts = torch.zeros((classes, N), dtype=torch.int64, device=device)
        self.mass = torch.zeros((classes, N), dtype=torch.float64, device=device)

    def record(self, *_):
        pass  # Dense matrices keep their encoding.

    def table(self, name, columns):
        if name not in self.sums:
            shape = (self.classes * N, columns)
            self.sums[name] = torch.zeros(shape, dtype=torch.float64, device=self.device)
        return self.sums[name]

    def grouped(self, name, x, slots, _, valid, label):
        cell = (label.long() * N + slots[:, None])[valid]
        self.table(name, x.shape[-1]).index_add_(0, cell, x[valid].float().square().double())

    def routes(self, routes, label):
        expert = torch.repeat_interleave(
            torch.arange(N, device=self.device),
            routes.offsets.diff(),
            output_size=len(routes.order),
        )
        label = label[routes.order // ref.TOP_K].long()
        cell = label * N + expert
        self.counts.view(-1).index_add_(0, cell, torch.ones_like(cell))
        self.mass.view(-1).index_add_(0, cell, routes.weights[routes.order].double())


class Energy:
    """The routed down input, reduced to one number for each class and expert."""

    def __init__(self, classes, device):
        self.sums = torch.zeros(classes * N, dtype=torch.float64, device=device)

    def grouped(self, _name, x, slots, _, valid, label):
        cell = (label.long() * N + slots[:, None])[valid]
        self.sums.index_add_(0, cell, x[valid].float().square().sum(-1).double())


def note_progress():
    if name := os.environ.get("C4X_HEARTBEAT"):
        Path(name).write_text(str(time.time()))


def collect_sweep(source, sweep, labels, classes, layers, constants, tools, out):
    timing, pages, decode = tools
    device = timing.device
    options = SimpleNamespace(chunk=CHUNK)
    labels = labels[sweep.offset : sweep.offset + sweep.tokens]
    present = sorted(set(np.unique(labels).tolist()) - {IGNORED})
    # Ignored rows still run: later rows attend to them. They fall in a class that is not saved.
    local = np.full(256, len(present), np.uint8)
    local[present] = np.arange(len(present))
    labels = local[labels]
    everyone = list(range(N))
    with ExitStack() as stack:
        ring = SpoolRing(stack, device, timing)
        state = base.Spool(stack, None, "pruned", ring, sweep.tokens)
        lookahead = stack.enter_context(ThreadPoolExecutor(max_workers=1))
        base.initialize(sweep.sessions, {"pruned": state}, source, None, CHUNK, device, {})
        ring.settle()
        for layer in range(layers):
            start = time.monotonic()
            bank = LayerWeights(source, None, layer, everyone, False, device, decode)
            for suffix in layer_suffixes(layer):
                bank.dense(suffix, False)
            if layer in ref.ENGRAM_LAYERS:
                bank.dense("engram_gate.weight", False)
            sums = ClassSums(len(present) + 1, device)
            energy = Energy(len(present) + 1, device)
            block = Block(bank, "pruned", importance=sums, weighted=energy, timed=timing.span)
            finite = torch.ones((), device=device, dtype=torch.bool)
            batches = (tile for group in sweep.groups for tile in base.tiles(group, CHUNK, TILE))

            def queue(windows, layer):
                if windows and layer in ref.ENGRAM_LAYERS:
                    return lookahead.submit(
                        base.engram_tile, windows, layer, source, None, constants, pages
                    )
                return None

            carry = None
            windows = next(batches)
            ready = queue(windows, layer)
            while windows:
                encoded = ready.result() if ready is not None else None
                following = next(batches, None)
                ready = queue(following, layer)
                carry, tile = base.layer_tile(state, block, windows, carry, encoded, options)
                label = np.concatenate([labels[w.offset : w.offset + w.rows] for w in windows])
                tile.routes.base = torch.from_numpy(label).to(device, non_blocking=True)
                sums.routes(tile.routes, tile.routes.base)
                moe_tile([tile.routes])
                base.publish_tile(state, windows, tile, finite)
                del tile, encoded
                windows = following
            ring.settle()
            timing.settle()
            if not finite:
                raise FloatingPointError(f"layer {layer}: non-finite residual")
            save(out / f"layer-{layer:02d}.npz", layer, sums, energy, [classes[i] for i in present])
            del block, bank, sums, energy
            note_progress()
            print(f"layer {layer:02d}: {time.monotonic() - start:.1f}s", flush=True)


def save(path, layer, sums, energy, names):
    kept = len(names)
    counts = sums.counts[:kept].cpu().numpy()
    arrays = {
        "classes": np.array(names),
        "counts": counts,
        "mass": sums.mass[:kept].cpu().numpy(),
        "energy": energy.sums.view(-1, N)[:kept].cpu().numpy(),
    }
    for part, name in (("gate_up", EXPERTS[0]), ("down", EXPERTS[2])):
        table = sums.table(f"blk.{layer}.{name}", 1)
        values = table.view(-1, N, table.shape[-1])[:kept].cpu().numpy()
        if not np.isfinite(values).all():
            raise FloatingPointError(f"layer {layer}: non-finite {part} sums")
        arrays[part] = values.astype(np.float32)
    np.savez(path, **arrays)


def plan_corpus(directory):
    holdout.check_corpus(directory / "manifest.json")
    manifest = json.loads((directory / "manifest.json").read_text())
    sessions, labels, offset = [], [], 0
    for row in manifest["sessions"]:
        sessions.append(base.Session(directory / row["tokens"], offset, row["length"], True))
        label = np.fromfile(directory / row["labels"], np.uint8)
        if len(label) != row["length"]:
            raise ValueError(f"{row['labels']}: one label per row is required")
        labels.append(label)
        offset += row["length"]
    plan = list(base.sweeps(sessions, 1, SPOOL_BYTES, TILE))
    if any(sweep.disk for sweep in plan):
        raise ValueError("a sweep exceeds the host memory budget")
    return manifest["classes"], np.concatenate(labels), plan


def identity(directory, sweep, labels, layers):
    digest = hashlib.sha256(Path(__file__).read_bytes())
    digest.update(str((layers, CHUNK, TILE)).encode())
    digest.update((directory / "manifest.json").read_bytes())
    for session in sweep.sessions:
        with session.path.open("rb") as stream:
            digest.update(hashlib.file_digest(stream, "sha256").digest())
    digest.update(labels[sweep.offset : sweep.offset + sweep.tokens].tobytes())
    return digest.hexdigest()


def available_gib():
    """Free host memory plus what this process holds: the caches and buffers kept between sweeps
    are part of the need. File pages are left out, because MemAvailable already counts them."""
    kib = {}
    for name in ("/proc/meminfo", "/proc/self/status"):
        for line in Path(name).read_text().splitlines():
            key, _, value = line.partition(":")
            if key in ("MemAvailable", "RssAnon", "RssShmem"):
                kib[key] = int(value.split()[0])
    return (kib["MemAvailable"] + kib["RssAnon"] + kib["RssShmem"]) / 2**20


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--corpus", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--until", type=float, help="start no sweep that would end after this time")
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    parser.add_argument("--layers", type=int, default=ref.N_LAYERS)
    args = parser.parse_args()
    os.umask(0o077)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    classes, labels, plan = plan_corpus(args.corpus)
    seals = [identity(args.corpus, sweep, labels, args.layers) for sweep in plan]

    def done(i):
        path = args.out / f"sweep-{i:02d}/done.json"
        return path.is_file() and json.loads(path.read_text())["identity"] == seals[i]

    with ReadFiles() as files:
        source = Source(SOURCE, files)
        need = sum(host_ram_plan(source, plan).values()) / 2**30 + FREE_FLOOR_GIB
        rows = [sweep.tokens for sweep in plan]
        print(json.dumps({"sweeps": rows, "done": [i for i in range(len(plan)) if done(i)],
                          "rows": sum(rows), "free_gib_needed": round(need, 1)}))  # fmt: skip
        if args.dry_run:
            return 0
        base.check_source(source, range(args.layers))
        device = torch.device("cpu") if args.device == "cpu" else base.gated_device()
        args.out.mkdir(mode=0o700, parents=True, exist_ok=True)
        token_map, _ = build_compressed_token_map(SOURCE / "tokenizer.json")
        constants = derive_constants(np.asarray(token_map, dtype=np.int64))
        slowest = 0  # Seconds per row of the slowest finished sweep.
        with torch.inference_mode(), ExitStack() as stack:
            timing = Timing(device)
            tools = timing, PageReads(stack, timing, CACHE, ()), ExpertDecode(device)
            for i, sweep in enumerate(plan):
                if done(i):
                    continue
                if args.until and time.time() + slowest * sweep.tokens > args.until:
                    print(f"cutoff: stopping before sweep {i}", flush=True)
                    return STOPPED
                if args.device == "cuda" and available_gib() < need:
                    raise MemoryError(f"sweep {i} needs {need:.0f} GiB of free host memory")
                print(f"sweep {i}: {sweep.tokens} rows, {len(sweep.sessions)} sessions", flush=True)
                start, final = time.monotonic(), args.out / f"sweep-{i:02d}"
                staged = args.out / f"attempt-{i:02d}-{int(time.time())}"
                staged.mkdir()
                collect_sweep(source, sweep, labels, classes, args.layers, constants, tools, staged)
                seconds = time.monotonic() - start
                slowest = max(slowest, seconds / sweep.tokens)
                (staged / "done.json").write_text(
                    json.dumps({"identity": seals[i], "rows": sweep.tokens, "seconds": seconds})
                )
                if final.exists():  # An older identity: keep it beside the new result.
                    final.rename(args.out / f"superseded-{i:02d}-{int(time.time())}")
                staged.rename(final)
                print(f"sweep {i} done in {seconds / 60:.1f} min", flush=True)
    print("collection complete", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
