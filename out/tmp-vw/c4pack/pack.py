"""Build and verify the candidate 4 pack: a typed decomp inventory encoded from the checkpoint.

usage (c4pack/run.sh sets the paths and environment):
  pack.py encode    every plane of the expert list, one file per layer; resumes at the first
                    layer without a finished file
  pack.py assemble  the .ninfer from the finished layers, the base's dense model and the
                    checkpoint's router rows
  pack.py verify    decode every plane of the .ninfer with the project's reader and compare it with
                    the checkpoint; check the expert list, the sizes and the dense model
Every step can be repeated. A finished layer is kept as long as its records, its importance and the
encoder are unchanged, so a new list encodes only the layers it changes.

--inventory shared builds the older format instead, which needs no change in the server: the list must
keep every cal1 expert, and those in the layer's default codecs keep cal1's own bytes.

--iq-encoder FILE replaces llama.cpp's encoder for the 1-2-bit codecs (default: off). FILE defines
IDENTITY (a string that changes with its results) and
encode(layer, source, projection, codec, weight, importance) -> uint8 [rows, K / 256, block bytes].
"""

import argparse
import hashlib
import json
import mmap
import multiprocessing as mp
import os
import re
import shutil
import signal
import sys
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import FIRST_COMPLETED, ProcessPoolExecutor, wait
from contextlib import ExitStack, suppress
from datetime import datetime, timedelta
from pathlib import Path
from types import SimpleNamespace

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import plane_encoder
import vq4_plane
from mixcodec_qual import file_identity
from mixcodec_qual import write as publish_json
from mixcodec_source import AuditedSource, check_source, snapshot_source
from plane_encoder import GGML, PROJECTIONS, Ggml, Importance, encode, load_plugin, source_values

from tools.artifact.container import Artifact
from tools.artifact.mxb3 import BOOKS
from tools.convert.deepseek_v4_1_flash import mxb3_encode, vq4_encode
from tools.convert.deepseek_v4_1_flash import profiles as p
from tools.convert.deepseek_v4_1_flash import typed_decomp as td
from tools.convert.deepseek_v4_1_flash.pack_1214 import PIN
from tools.convert.deepseek_v4_1_flash.pack_1214_delta import (
    MAX_PRIOR_ROWS,
    router_payload,
    source_mxfp4_words,
)
from tools.reference.deepseek_v4_1_flash.ninfer_decode import PLANE_DECODERS

ROOT = Path(__file__).resolve().parents[3]
SOURCE = Path("/ssdpool2nvme/local_llm/models/deepseek_v4.1_flash_1214")
AUDIT = Path(
    "/home/battlefront/ai/deepseek-1214-calib/private/corrected-calib-1214-v4/audit"
    "/calibration.receipt.json"
)
# Layers 20-39 first: the older importance fits what serving runs there least.
LAYER_ORDER = (*range(20, 40), *range(20))
# Of the matrix's mean. Error feedback divides by the root of a column's importance, and a whole segment near
# zero gets targets that the format cannot hold.
LEAST_IMPORTANCE = 1e-6
OLDER_SAMPLES = 4  # Planes of each codec and part that --share-older encodes again.
MIN_ROWS = 32  # Observed rows below which a record's importance is mostly the layer mean.
RAM_FLOOR_GIB = 30
PRIMARY_BYTES = 17_592_673_884  # The 5090's expert bytes at the 1214 pack's production settings.
CODEC_TABLE = ROOT / "include/ninfer/ops/iq_expert_record.h"
# The second eight cores with their second threads, then half of the first eight: the other half stays
# free for production's own threads.
CPUS = (*range(8, 16), *range(24, 32), *range(4, 8), *range(20, 24))
DISK_SPARE_BYTES = 50 * 10**9
MAX_PLANE_ERROR = 0.6  # Relative squared error; another expert's plane gives about 2.
# While one of these exists, nothing here runs: a timed GPU run, or a server that loads its weights.
PAUSE_FILES = tuple(
    Path("/ssdpool2nvme/local_llm/ninfer-dylan/out/tmp-prod") / name
    for name in ("TIMED-RUN", "ENCODE-PAUSE")
)


def read_direct(path, offset, size):
    """Bytes of a file read past the page cache, which holds other programs' data."""
    start = offset // mmap.PAGESIZE * mmap.PAGESIZE
    span = -(-(offset + size - start) // mmap.PAGESIZE) * mmap.PAGESIZE
    fd = os.open(path, os.O_RDONLY | os.O_DIRECT)
    try:
        with mmap.mmap(-1, span) as aligned:
            count = os.preadv(fd, [aligned], start)
            if count < offset - start + size:
                raise OSError(f"{path}: short read at byte {offset}")
            return aligned[offset - start : offset - start + size]
    finally:
        os.close(fd)


def drop_cached(path, offset, size):
    """Drop the cached pages of bytes that were read through a mapping."""
    with open(path, "rb") as stream:
        os.posix_fadvise(stream.fileno(), offset, size, os.POSIX_FADV_DONTNEED)


class Host:
    """Stops this process's work while the host belongs to others: while one of PAUSE_FILES exists, or
    while less memory than the floor is available.

    A thread looks every half second. It stops the workers with SIGSTOP, also in the middle of a plane, and
    holds back the main thread in wait(). Stopped workers use neither CPU nor disk; they keep their memory.
    `limits` is None or a JSON file of [local "YYYY-MM-DD HH:MM", MB/s, GiB] rows, of which the last one
    that has begun applies. It is read again every time, so it can be changed during a run."""

    PERIOD = 0.5
    FLOOR_MARGIN_GIB = 2  # Above the floor before the work goes on, so that it does not flutter.

    def __init__(self, megabytes, floor, limits=None):
        self.megabytes, self.floor, self.limits = megabytes, floor, limits
        self.free, self.closed = threading.Event(), threading.Event()
        if limits is not None:
            self.read_limits()
        self.reason = self.trouble()
        if self.reason is None:
            self.free.set()

    def read_limits(self):
        rows = [
            (datetime.fromisoformat(start).timestamp(), float(rate), float(floor))
            for start, rate, floor in json.loads(self.limits.read_text())
        ]
        begun = [row for row in sorted(rows) if row[0] <= time.time()]
        if not begun or begun[-1][1] <= 0:
            raise ValueError(f"{self.limits}: no row with a positive rate has begun")
        _, self.megabytes, self.floor = begun[-1]

    def trouble(self):
        for path in PAUSE_FILES:
            if path.exists():
                return f"{path.name} exists"
        floor = self.floor + (0 if self.free.is_set() else self.FLOOR_MARGIN_GIB)
        available = available_gib()
        return f"{available:.0f} GiB available" if available < floor else None

    def look(self):
        """One look at the host: stop or continue the workers."""
        if self.limits is not None:
            try:
                self.read_limits()
            except (OSError, TypeError, ValueError) as error:
                print(f"keeping the last limits: {error}", flush=True)
        reason = self.trouble()
        if (reason is None) != (self.reason is None):
            state = "going on" if reason is None else f"paused: {reason}"
            print(f"{datetime.now().astimezone():%H:%M:%S} {state}", flush=True)
        self.reason = reason
        if reason is None:
            self.signal_workers(signal.SIGCONT)
            self.free.set()
        else:
            self.free.clear()
            self.signal_workers(signal.SIGSTOP)

    @staticmethod
    def signal_workers(number):
        for child in mp.active_children():
            with suppress(ProcessLookupError, ValueError):
                os.kill(child.pid, number)

    def watch(self):
        """Start the thread. A thread keeps the scheduling class of its creator: call this before the
        process becomes idle priority, or a busy host would delay the pauses."""

        def run():
            while not self.closed.wait(self.PERIOD):
                self.look()

        self.thread = threading.Thread(target=run, daemon=True)
        self.thread.start()

    def close(self):
        """End the thread and any pause. May be repeated."""
        self.closed.set()
        self.thread.join()
        self.free.set()
        self.signal_workers(signal.SIGCONT)

    def wait(self):
        self.free.wait()


class Pace:
    """Keeps the average rate of this process's bulk reads and writes below the host's limit, so that
    production, which reads its Engram rows from the same pool, does not wait for them."""

    def __init__(self, host):
        self.host, self.due, self.total = host, 0.0, 0

    def __call__(self, count):
        self.host.wait()
        self.total += count
        self.due = max(self.due, time.monotonic()) + count / (self.host.megabytes * 1e6)
        time.sleep(max(0.0, self.due - time.monotonic()))
        self.host.wait()

    def pieces(self, raw, passes=1):
        """The bytes of `raw` in pieces; `passes` counts how often each is read or written."""
        for piece in td.pieces(raw):
            self(passes * len(piece))
            yield piece

    def sha256(self, path):
        digest = hashlib.sha256()
        size = path.stat().st_size
        for offset in range(0, size, 8 << 20):
            piece = read_direct(path, offset, min(8 << 20, size - offset))
            self(len(piece))
            digest.update(piece)
        return digest.hexdigest()

    def report(self):
        print(
            f"about {self.total / 1e9:,.0f} GB read and written, at last at most"
            f" {self.host.megabytes:.0f} MB/s"
        )


def sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def write(path, value):
    path.with_suffix(".tmp").unlink(missing_ok=True)  # Left by a stopped run.
    publish_json(path, value)


def seal(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def available_gib():
    for line in Path("/proc/meminfo").read_text().splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) / 2**20
    raise RuntimeError("/proc/meminfo has no MemAvailable")


class DirectSource(AuditedSource):
    """The checkpoint's tensors read past the page cache."""

    def raw(self, name):
        tensor = self.descriptor(name)
        span = tensor.data_range
        data = read_direct(span.filename, span.offset, span.size)
        return np.frombuffer(data, np.uint8).reshape(*tensor.shape, -1)


def start_worker(audit, snapshot, shards, importance, plugin):
    global worker  # noqa: PLW0603 - The pool initializer owns this per-process state.
    signal.signal(signal.SIGINT, signal.SIG_IGN)
    worker = SimpleNamespace(
        source=DirectSource(audit, snapshot, shards),
        importance=Importance(importance) if importance else None,
        ggml=Ggml(),
        plugin=load_plugin(plugin) if plugin else None,
    )


def plane_digest(job):
    return hashlib.sha256(encode(worker, *job)).hexdigest()


def encode_plane(job):
    layer, source, part, codec, path, offset = job
    begin = time.process_time()
    data = encode(worker, layer, source, part, codec)
    if len(data) != td.plane_bytes(codec, part):
        raise ValueError(f"{layer}:{source}:{part}:{codec}: wrong plane size")
    with open(path, "r+b", buffering=0) as stream:
        if os.pwrite(stream.fileno(), data, offset) != len(data):
            raise OSError(f"{path}: short write")
        # Written now, so that no write-back goes on during a pause.
        os.fdatasync(stream.fileno())
        os.posix_fadvise(stream.fileno(), offset, len(data), os.POSIX_FADV_DONTNEED)
    return hashlib.sha256(data).hexdigest(), time.process_time() - begin


def layer_planes(selection, data, shared, wanted=None):
    """A layer's planes in artifact order (bucket, then part, then source), each a list [source,
    part, codec, file, offset, SHA-256], and the bytes to encode. ``shared`` has the planes that
    another pack's stage holds: they stay in its file. The others go to ``data`` without a digest.
    ``wanted`` limits the planes to those (source, part, codec)."""
    planes, size = [], 0
    for pair, ids in td.buckets(selection):
        for part, codec in zip(td.PARTS, pair, strict=True):
            for source in ids:
                if wanted is not None and (source, part, codec) not in wanted:
                    continue
                place = shared.get((source, part, codec))
                planes.append([source, part, codec, *(place or (str(data), size, None))])
                if place is None:
                    size += td.plane_bytes(codec, part)
    return planes, size


def list_planes(raw):
    """{(layer, source, part, codec)} of an expert list. The codecs may be unknown to this checkout."""
    data = json.loads(raw)
    pairs = {**dict.fromkeys(data["mxfp4"], p.NATIVE_PAIR), **data["codecs"]}
    return {
        (*map(int, record.split(":")), part, codec)
        for record, pair in pairs.items()
        for part, codec in zip(td.PARTS, pair, strict=True)
    }


def pinned_codecs(pins):
    """The codecs that the server keeps on the 5090 with --expert-primary-pins ``pins``: for auto,
    those whose helper_default is false in kIqExpertCodecs."""
    if pins == "none":
        return ()
    table = CODEC_TABLE.read_text().split("kIqExpertCodecs[]{", 1)[1].split("};", 1)[0]
    rows = re.findall(r'\{"(\w+)", \d+, \d+, (?:true|false), (true|false)\}', table)
    if [slug for slug, _ in rows] != list(p.CODECS):
        raise ValueError(f"{CODEC_TABLE}: the codec table does not list {list(p.CODECS)}")
    return tuple(slug for slug, default in rows if default == "false")


def encoder_identity(plugin):
    """Everything that decides the encoded bytes. A changed file makes --share refuse earlier planes, so
    all encodes of one evening run from one frozen checkout."""
    files = [Path(plane_encoder.__file__), Path(mxb3_encode.__file__)]
    files += [
        ROOT / "tools/artifact" / name for name in ("mxb3.py", "ggml_layouts.py", "geometry.py")
    ]
    converter = ROOT / "tools/convert/deepseek_v4_1_flash"
    files += [converter / name for name in ("convert.py", "pack_1214_delta.py")]
    return {
        "code": {path.name: sha256(path) for path in files},
        "ggml": sha256(GGML.resolve(strict=True)),
        "llama_revision": PIN,
        "books": hashlib.sha256(repr(BOOKS).encode()).hexdigest(),
        "prior_rows": MAX_PRIOR_ROWS,
        "plugin": load_plugin(plugin).identity if plugin else None,
    }


def vq4_identity(codec):
    """What decides the bytes of the planes in one VQ4 codec only."""
    root = Path(vq4_encode.__file__).parent
    files = [root / "vq4_encode.py", root / "vq4_encoder.cpp", ROOT / f"tools/artifact/{codec}.py"]
    files.append(Path(vq4_plane.__file__))
    return {path.name: sha256(path) for path in files}


def without_code(inputs):
    """The inputs that no unchanged result can excuse: all but the hashes of the encoders' files."""
    common = {key: value for key, value in inputs.items() if key not in vq4_plane.BOOKS}
    encoder = {key: value for key, value in common["encoder"].items() if key != "code"}
    return common | {"encoder": encoder}


def has_feedback(record, inputs, codec="vq4b6"):
    """Whether the gate|up plane in this VQ4 codec of the record "layer:expert" was encoded with error
    feedback. ``inputs`` names the factors and the records that stay plain; down planes never have it."""
    made = inputs.get(codec, {})
    return "factors" in made and record not in made["plain"]


def feedback_key(inputs, codec, layer, source, part):
    """The checksum of the factor that a VQ4 plane was encoded with, None without error feedback. Down
    planes and plain records are the same with and without factors."""
    if part == "down" or not has_feedback(f"{layer}:{source}", inputs, codec):
        return None
    return inputs[codec]["factors"][str(layer)]


def vq4_key(inputs, codec, *plane):
    """What decides one VQ4 plane beyond the general inputs: the encoder's files and the feedback."""
    made = inputs.get(codec, {})
    files = {key: value for key, value in made.items() if key not in ("factors", "plain")}
    return files, feedback_key(inputs, codec, *plane)


def vq4_counts(selection, inputs, codec="vq4b6"):
    """How a pack's planes in one VQ4 codec were encoded."""
    counts = {"gate_up_feedback": 0, "gate_up_plain": 0, "down": 0}
    for layer, chosen in enumerate(selection):
        for expert, (gate_up, down) in chosen.items():
            if gate_up == codec:
                fed = has_feedback(f"{layer}:{expert}", inputs, codec)
                counts["gate_up_feedback" if fed else "gate_up_plain"] += 1
            counts["down"] += down == codec
    return counts


def blank_records(importance, stored):
    """The VQ4 gate|up records with a segment of 256 columns that have almost no importance."""

    def blank(columns):
        return (columns.reshape(-1, 256).max(1) < LEAST_IMPORTANCE * columns.mean()).any()

    return [
        f"{layer}:{expert}"
        for layer, chosen in enumerate(stored)
        for expert, pair in chosen.items()
        if pair[0] in vq4_plane.BOOKS
        and any(
            blank(importance.columns(layer, matrix, expert)) for matrix in PROJECTIONS["gate_up"]
        )
    ]


INVENTORIES = {"separate": p.SEPARATE, "shared": p.SHARED_CORE}


def unchanged(path, identity):
    path = Path(path)
    return path.is_file() and file_identity(path.stat()) == identity


class Campaign:
    def __init__(self, args, host):
        self.args, self.host = args, host
        self.pace = Pace(host)
        raw = args.list.read_bytes()
        self.list_sha256 = hashlib.sha256(raw).hexdigest()
        self.selection = td.parse_selection(raw)
        if not args.allow_weak_protected:
            td.require_protected(self.selection, json.loads(args.protected.read_bytes()))
        self.bytes = sum(map(td.routed_bytes, self.selection))
        if self.bytes > args.budget:
            raise ValueError(f"the list needs {self.bytes:,} bytes, the budget is {args.budget:,}")
        self.pinned = td.require_startable(
            self.selection, pinned_codecs(args.pins), args.primary_bytes
        )
        self.inventory = INVENTORIES[args.inventory]
        with Artifact.open(args.base) as base:
            core = p.core_keep(base)
        self.stored = td.stored_records(self.selection, core, self.inventory)
        planes = list_planes(raw).intersection(
            *(list_planes(path.read_bytes()) for path in args.common_with)
        )
        planes = {plane for plane in planes if plane[-1] not in args.without}
        self.codecs = {codec for *_, codec in planes}
        # With --common-with or --without: the planes to encode, {layer: {(source, part, codec)}}.
        self.wanted = None
        if args.common_with or args.without:
            self.wanted = defaultdict(set)
            for layer, *plane in planes:
                self.wanted[layer].add(tuple(plane))
        self.proved = {}  # {WORK of --share-older: the codecs that prove_older() accepted}
        self.stage = args.work / "planes"
        self.artifact = args.work / "superset.ninfer"

    def summary(self):
        pairs = Counter("+".join(pair) for layer in self.selection for pair in layer.values())
        widths = [len(layer) for layer in self.selection]
        print(
            f"{sum(widths)} experts, {min(widths)}-{max(widths)} a layer, {self.bytes:,} bytes,"
            f" {self.args.budget - self.bytes:,} below the budget,"
            f" {self.pinned:,} of the 5090's {self.args.primary_bytes:,} pinned"
            f" (--pins {self.args.pins}),"
            f" {sum(map(len, self.stored))} to encode; {dict(pairs.most_common())}",
            flush=True,
        )

    def layer_seal(self, layer, inputs):
        records = [[s, *pair] for s, pair in self.stored[layer].items()]
        if self.wanted is not None:
            return seal({"planes": sorted(self.wanted[layer]), **inputs})
        return seal({"records": records, **inputs})

    def shared_planes(self, layer, inputs):
        """{(source, part, codec): (file, offset, digest)} of the --share packs' planes of one layer.
        They must come from the same importance, checkpoint and encoders, and for a pack with a VQ4 codec
        its planes also from the same VQ4 encoder and books, each with the feedback that it gets here. Of the
        --share-older packs only the codecs count that prove_older() found unchanged. A layer that a pack has
        not finished gives none. assemble compares each plane with its SHA-256."""
        found = {}
        for work, codecs in self.proved.items():
            for source, part, codec, *place in self.older_receipt(work, layer, inputs)["planes"]:
                if codec in codecs:
                    found.setdefault((source, part, codec), tuple(place))
        for work in self.args.share:
            path = work / f"planes/layer-{layer:02d}.json"
            if not path.is_file():
                continue
            receipt = json.loads(path.read_text())
            theirs = receipt["inputs"]
            data = path.with_name(receipt["file"])
            if {k: v for k, v in theirs.items() if k not in vq4_plane.BOOKS} != {
                k: v for k, v in inputs.items() if k not in vq4_plane.BOOKS
            } or file_identity(data.stat()) != receipt["data"]:
                raise ValueError(f"{path}: other importance or encoder, or its planes changed")
            for source, part, codec, *place in receipt["planes"]:
                if codec in vq4_plane.BOOKS:
                    if codec not in inputs:
                        continue
                    plane = (codec, layer, source, part)
                    if vq4_key(theirs, *plane) != vq4_key(inputs, *plane):
                        raise ValueError(
                            f"{path}: {codec} {part} of {source} has another encoder or feedback; encode with"
                            " the same --vq4b6 options from the same checkout, or do not share this folder"
                        )
                found.setdefault((source, part, codec), tuple(place))
        return found

    @staticmethod
    def older_receipt(work, layer, inputs):
        """The receipt of a pack that other encoder files made; no planes if the layer is unfinished."""
        path = work / f"planes/layer-{layer:02d}.json"
        if not path.is_file():
            return {"planes": []}
        receipt = json.loads(path.read_text())
        if without_code(receipt["inputs"]) != without_code(inputs):
            raise ValueError(f"{path}: other importance, checkpoint, ggml or MXB3 books")
        for source, part, codec, *_ in receipt["planes"]:
            if codec in vq4_plane.BOOKS and codec in inputs:
                plane = (codec, layer, source, part)
                if feedback_key(receipt["inputs"], *plane) != feedback_key(inputs, *plane):
                    raise ValueError(f"{path}: {codec} {part} of {source} has other feedback")
        files = {str(path.with_name(receipt["file"])): receipt["data"], **receipt["shared"]}
        if not all(map(unchanged, files, files.values())):
            raise ValueError(f"{path}: its planes changed")
        return receipt

    def prove_older(self, pool, inputs):
        """Accept the codecs of the --share-older packs that this checkout still encodes to the same bytes.
        A few planes of each codec and part, with and without error feedback, are encoded again; one
        difference rules the codec out. A VQ4 codec of this pack must pass, so that its planes are never
        encoded again unnoticed; VQ4 planes that this pack does not use are left out."""
        for work in self.args.share_older:
            planes = defaultdict(list)
            for layer in range(td.LAYERS):
                receipt = self.older_receipt(work, layer, inputs)
                for source, part, codec, *_, digest in receipt["planes"]:
                    if codec in vq4_plane.BOOKS and codec not in inputs:
                        continue
                    key = feedback_key(receipt["inputs"], codec, layer, source, part)
                    planes[codec, part, key is not None].append((digest, layer, source))
            jobs, expected = [], []
            for (codec, part, _), known in sorted(planes.items()):
                for digest, layer, source in sorted(known)[:OLDER_SAMPLES]:  # In effect random.
                    self.pace(td.plane_bytes("mxfp4", part))
                    jobs.append((layer, source, part, codec))
                    expected.append(digest)
            found = {codec for codec, *_ in planes}
            changed = {
                job[3]
                for job, digest, now in zip(
                    jobs, expected, pool.map(plane_digest, jobs), strict=True
                )
                if digest != now
            }
            print(f"{work}: {len(jobs)} planes encoded again; unchanged {sorted(found - changed)},"
                  f" changed and not used {sorted(changed)}", flush=True)  # fmt: skip
            if refused := sorted(changed & vq4_plane.BOOKS.keys()):
                raise ValueError(
                    f"{work}: this checkout encodes {refused} to other bytes; encode from the checkout that"
                    " made these planes, or do not share this folder"
                )
            self.proved[work] = found - changed

    def finished(self, layer, inputs):
        path = self.stage / f"layer-{layer:02d}.json"
        if not path.is_file():
            return None
        receipt = json.loads(path.read_text())
        same = receipt["seal"] == self.layer_seal(layer, inputs)
        files = {str(self.stage / receipt["file"]): receipt["data"], **receipt.get("shared", {})}
        return receipt if same and all(map(unchanged, files, files.values())) else None


def open_source(stack, args):
    """The audited checkpoint: private metadata and descriptors that match the audit."""
    snapshot = args.work / f"source-{os.getpid()}"
    stack.callback(lambda: shutil.rmtree(snapshot, ignore_errors=True))
    shards, metadata = snapshot_source(json.loads(AUDIT.read_bytes()), SOURCE, snapshot)
    return snapshot, shards, metadata


def bounded(pool, function, jobs, limit):
    """Yield (job index, result) with at most `limit` jobs queued."""
    pending, jobs = {}, enumerate(jobs)
    while True:
        while len(pending) < limit and (item := next(jobs, None)) is not None:
            pending[pool.submit(function, item[1])] = item[0]
        if not pending:
            return
        for future in wait(pending, return_when=FIRST_COMPLETED).done:
            yield pending.pop(future), future.result()


def worker_pool(stack, host, args, snapshot, shards):
    pool = ProcessPoolExecutor(
        args.threads,
        mp_context=mp.get_context("fork"),
        initializer=start_worker,
        initargs=(SOURCE, snapshot, shards, args.importance, args.iq_encoder),
    )
    stack.push(lambda *_: pool.shutdown(cancel_futures=True))

    def abandon(kind, *_):
        """After an error or a signal, also during a pause: the layers under way are lost in any case."""
        if kind is not None:
            host.close()
            host.signal_workers(signal.SIGKILL)

    stack.push(abandon)
    return pool


def encode_layers(campaign):
    args = campaign.args
    campaign.summary()
    campaign.stage.mkdir(mode=0o700, parents=True, exist_ok=True)
    inputs = {
        "importance": sha256(args.importance),
        "encoder": encoder_identity(args.iq_encoder),
        "checkpoint": sha256(AUDIT),
    }
    used = [codec for codec in vq4_plane.BOOKS if codec in campaign.codecs]
    if used:
        if (args.vq4b6_factors is None) != args.vq4b6_no_feedback:
            raise ValueError("VQ4 codecs need either --vq4b6-factors or --vq4b6-no-feedback")
        feedback = {}
        if args.vq4b6_factors is not None:
            # prove_older() also encodes records of the layers that --layers leaves out.
            every = args.layers is None or args.share_older
            chosen = range(td.LAYERS) if every else args.layers
            feedback = vq4_plane.use_factors(
                args.vq4b6_factors, args.vq4b6_plain, chosen, campaign.pace.sha256
            )
        for codec in used:
            inputs[codec] = vq4_identity(codec) | feedback
            # Compiled once, before the workers fork.
            vq4_encode.encode(
                np.zeros((1, 256), np.float32),
                np.ones(256, np.float32),
                p.CODECS[codec].format,
                threads=1,
            )
    layers = [layer for layer in LAYER_ORDER if args.layers is None or layer in args.layers]
    todo = [layer for layer in layers if campaign.finished(layer, inputs) is None]
    need = sum(td.routed_bytes(campaign.stored[layer]) for layer in todo) + DISK_SPARE_BYTES
    if shutil.disk_usage(campaign.stage).free < need:
        raise OSError(f"{campaign.stage}: {need:,} free bytes are needed")
    print(f"{len(layers) - len(todo)} layers are finished, {len(todo)} to encode", flush=True)
    importance = Importance(args.importance)
    if used and args.vq4b6_factors is not None:
        blank = set(blank_records(importance, campaign.stored)) - set(feedback["plain"])
        if blank:
            raise ValueError(
                "feedback cannot encode records with 256 columns of almost no importance; add them to"
                f" --vq4b6-plain: {json.dumps(sorted(blank))}"
            )
    start = time.monotonic()
    with ExitStack() as stack:
        snapshot, shards, metadata = open_source(stack, args)
        pool = worker_pool(stack, campaign.host, args, snapshot, shards)
        campaign.prove_older(pool, inputs)
        jobs, owners, state = [], [], {}
        for layer in todo:
            data = (
                campaign.stage / f"layer-{layer:02d}.{campaign.layer_seal(layer, inputs)[:12]}.bin"
            )
            planes, size = layer_planes(
                campaign.stored[layer],
                data,
                campaign.shared_planes(layer, inputs),
                None if campaign.wanted is None else campaign.wanted[layer],
            )
            own = [plane for plane in planes if plane[-1] is None]
            state[layer] = SimpleNamespace(planes=planes, size=size, data=data, left=len(own))
            jobs += [(layer, *plane[:-1]) for plane in own]
            owners += own
        total = sum(len(plan.planes) for plan in state.values())
        print(f"{len(jobs)} planes to encode, {total - len(jobs)} shared", flush=True)

        def publish(layer):
            plan = state[layer]
            plan.data.touch()
            with plan.data.open("rb") as stream:
                os.fsync(stream.fileno())
            drop_cached(plan.data, 0, plan.size)
            low = {
                str(s): importance.rows(layer, s)
                for s, pair in campaign.stored[layer].items()
                if importance.rows(layer, s) < MIN_ROWS and pair != p.NATIVE_PAIR
            }
            write(
                campaign.stage / f"layer-{layer:02d}.json",
                {
                    "seal": campaign.layer_seal(layer, inputs),
                    "inputs": inputs,
                    "file": plan.data.name,
                    "data": file_identity(plan.data.stat()),
                    # The files of other packs that hold planes of this layer.
                    "shared": {
                        path: file_identity(Path(path).stat())
                        for path in sorted({plane[3] for plane in plan.planes} - {str(plan.data)})
                    },
                    "under_32_rows": low,
                    "planes": plan.planes,
                },
            )

        for layer, plan in state.items():
            if plan.left == 0:
                publish(layer)

        def prepared():
            opened = None
            for job in jobs:
                # The plane that is written and its checkpoint record.
                campaign.pace(td.plane_bytes(job[3], job[2]) + td.plane_bytes("mxfp4", job[2]))
                if args.until is not None and time.time() >= args.until:
                    return  # The planes under way are finished; an unfinished layer starts again.
                if job[0] != opened:
                    opened = job[0]
                    with state[opened].data.open("wb") as stream:
                        stream.truncate(state[opened].size)
                yield job

        seconds, done_bytes, all_bytes = defaultdict(list), 0, sum(s.size for s in state.values())
        for index, (digest, spent) in bounded(pool, encode_plane, prepared(), 2 * args.threads):
            layer, _, part, codec, *_ = jobs[index]
            plan = state[layer]
            owners[index][-1] = digest
            plan.left -= 1
            seconds[codec, part].append(spent)
            if plan.left:
                continue
            publish(layer)
            done_bytes += plan.size
            elapsed, cpu = time.monotonic() - start, sum(map(sum, seconds.values()))
            print(
                f"layer {layer:02d}: {len(plan.planes)} planes, {elapsed / 60:.1f} min and"
                f" {cpu:,.0f} CPU seconds in all, about"
                f" {elapsed * (all_bytes / done_bytes - 1) / 60:.0f} min left by bytes",
                flush=True,
            )
        check_source(SOURCE, metadata | shards)
    if missing := sum(plan.left > 0 for plan in state.values()):
        print(f"stopped at --until: {missing} layers are unfinished; repeat the command to go on")
        sys.exit(75)
    for (codec, part), values in sorted(seconds.items()):
        print(f"  {codec:8s} {part:8s} {len(values):5d} planes, {np.mean(values):6.2f} CPU s each")
    campaign.pace.report()
    print(
        f"encoded in {(time.monotonic() - start) / 60:.1f} min at {args.threads} processes,"
        f" {sum(map(sum, seconds.values())):,.0f} CPU seconds"
    )
    return inputs


def stage_receipts(campaign):
    """Every layer's receipt, all from the same importance and encoder and from this list."""
    receipts = []
    for layer in range(td.LAYERS):
        path = campaign.stage / f"layer-{layer:02d}.json"
        if not path.is_file():
            raise FileNotFoundError(f"layer {layer} is not encoded")
        inputs = json.loads(path.read_text())["inputs"]
        if receipts and inputs != receipts[0]["inputs"]:
            raise ValueError(f"layer {layer} comes from another importance or encoder")
        receipt = campaign.finished(layer, inputs)
        if receipt is None:
            raise ValueError(f"layer {layer} differs from the list or changed on disk")
        receipts.append(receipt)
    if receipts[0]["inputs"]["importance"] != sha256(campaign.args.importance):
        raise ValueError("the layers were encoded with another importance file")
    return receipts


def assemble(campaign):
    args = campaign.args
    campaign.summary()
    receipts = stage_receipts(campaign)
    made = receipts[0]["inputs"]
    counts = {codec: vq4_counts(campaign.selection, made, codec) for codec in vq4_plane.BOOKS}
    for codec, planes_of in counts.items():
        if any(planes_of.values()):
            print(f"{codec} planes: {planes_of}", flush=True)
        without_factors = "factors" not in made.get(codec, {})
        if planes_of["gate_up_plain"] and without_factors and not args.vq4b6_no_feedback:
            raise ValueError(
                f"no {codec} plane has error feedback; pass --vq4b6-no-feedback if intended"
            )
    if campaign.artifact.exists():
        raise FileExistsError(f"{campaign.artifact}: move it away to assemble again")
    need = args.base.stat().st_size + campaign.bytes + DISK_SPARE_BYTES
    if shutil.disk_usage(args.work).free < need:
        raise OSError(f"{args.work}: {need:,} free bytes are needed")
    index = [{(plane[0], plane[1]): plane[2:] for plane in r["planes"]} for r in receipts]
    start = time.monotonic()

    def planes(layer, pair, ids, part):
        for source in ids:
            codec, path, offset, digest = index[layer][source, part]
            campaign.pace(2 * td.plane_bytes(codec, part))
            data = read_direct(path, offset, td.plane_bytes(codec, part))
            if codec != pair[td.PARTS.index(part)] or hashlib.sha256(data).hexdigest() != digest:
                raise ValueError(f"{layer}:{source}:{part}: the encoded plane changed on disk")
            yield data

    with ExitStack() as stack:
        snapshot, shards, metadata = open_source(stack, args)
        source = AuditedSource(SOURCE, snapshot, shards)
        base = stack.enter_context(Artifact.open(args.base))
        td.assemble(
            base,
            campaign.artifact,
            campaign.selection,
            campaign.inventory,
            router_rows=lambda *row: router_payload(source, *row).tobytes(),
            planes=planes,
            copied=lambda raw: campaign.pace.pieces(raw, passes=2),
        )
        check_source(SOURCE, metadata | shards)
    keep = {str(layer): list(chosen) for layer, chosen in enumerate(campaign.selection)}
    native = [[s for s, c in chosen.items() if c == p.NATIVE_PAIR] for chosen in campaign.selection]
    write(args.work / "keep.json", {"kept_experts": keep})
    write(args.work / "native.json", native)
    # The layout that ninfer_deepseek_v4_1_flash_expert_load_real_test checks.
    records = [defaultdict(dict) for _ in campaign.selection]
    for layer, receipt in enumerate(receipts):
        for expert, pair in campaign.selection[layer].items():
            records[layer][str(expert)]["new"] = list(pair)
        for expert, part, codec, *_, digest in receipt["planes"]:
            plane = records[layer][str(expert)][part] = {"sha256": digest}
            if codec in vq4_plane.BOOKS:
                key = feedback_key(receipt["inputs"], codec, layer, expert, part)
                plane["feedback"] = key is not None
    write(
        args.work / "receipt.json",
        {
            "list_sha256": campaign.list_sha256,
            "inventory": args.inventory,
            "inputs": receipts[0]["inputs"],
            "base": {"path": str(args.base), "stat": file_identity(args.base.stat())},
            "durable_bytes": campaign.bytes,
            "primary_pins": args.pins,
            **{f"{codec}_planes": planes_of for codec, planes_of in counts.items()},
            "layers": [{"layer": i, "records": r} for i, r in enumerate(records)],
        },
    )
    size = campaign.artifact.stat().st_size
    print(f"{campaign.artifact}: {size:,} bytes in {(time.monotonic() - start) / 60:.1f} min")
    campaign.pace.report()


def verify_plane(job):
    layer, source, part, codec, path, offset, digest = job
    size = td.plane_bytes(codec, part)
    data = read_direct(path, offset, size)
    if len(data) != size or hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{layer}:{source}:{part}: stored bytes differ from the encoded plane")
    books = vq4_plane.BOOKS.get(codec)
    if books is not None and data[-books.nbytes :] != books.tobytes():
        raise ValueError(f"{layer}:{source}:{part}: the plane does not end with the known books")
    rows, k = (2 * p.INTERMEDIATE, p.HIDDEN) if part == "gate_up" else (p.HIDDEN, p.INTERMEDIATE)
    stored = PLANE_DECODERS[p.CODECS[codec].format](np.frombuffer(data, np.uint8), rows, k)
    if part == "gate_up":
        tiles = stored.reshape(-1, 2, 8, k)  # Eight gate rows, then eight up rows.
        views = [tiles[:, half].reshape(-1, k) for half in (0, 1)]
    else:
        views = [stored]
    errors = []
    for matrix, view in zip(PROJECTIONS[part], views, strict=True):
        exact = source_values(*source_mxfp4_words(worker.source, layer, source, matrix))
        if codec == "mxfp4" and not np.array_equal(view, exact):
            raise ValueError(f"{layer}:{source}:{matrix}: source precision is not exact")
        difference = (view - exact).astype(np.float64) ** 2
        plain = difference.sum() / (exact.astype(np.float64) ** 2).sum()
        if not plain < MAX_PLANE_ERROR:
            raise ValueError(f"{layer}:{source}:{matrix}:{codec}: relative error {plain:.3f}")
        weight = worker.importance.columns(layer, matrix, source).astype(np.float64)
        weighted = (difference.sum(0) @ weight) / ((exact.astype(np.float64) ** 2).sum(0) @ weight)
        errors.append((matrix, float(plain), float(weighted)))
    return errors


def same_base(artifact, base, inventory, pace):
    """The dense objects, and a shared inventory's core planes, are the base's, byte for byte, and
    nothing else came from it."""
    wanted = {spec.name: spec for spec in td.base_specs(base, inventory)}
    routed = {spec.name for spec in p.validate_profile_directory(artifact)} - {
        p.DECOMP_MIRROR_FLOOR
    }
    if {obj.name for obj in artifact.objects} != wanted.keys() | routed:
        raise ValueError("the pack holds other objects than the base's and its own experts")
    total = 0
    for name, spec in wanted.items():
        if p.object_spec(artifact.find(name)) != spec:
            raise ValueError(f"{name}: descriptor differs from the base")
        with artifact.payload(name) as left, base.payload(name) as right:
            if any(a != b for a, b in zip(pace.pieces(left, 2), td.pieces(right), strict=True)):
                raise ValueError(f"{name}: bytes differ from the base")
            total += (spec_bytes := len(left))
        for file in (artifact, base):
            file.release(name)
            drop_cached(file.path, file.payload_offset + file.find(name).offset, spec_bytes)
    return total


def verify(campaign):
    args = campaign.args
    campaign.summary()
    receipt = json.loads((args.work / "receipt.json").read_text())
    keep = json.loads((args.work / "keep.json").read_text())["kept_experts"]
    if receipt["list_sha256"] != campaign.list_sha256:
        raise ValueError("the pack was built from another expert list")
    start = time.monotonic()
    with ExitStack() as stack:
        snapshot, shards, metadata = open_source(stack, args)
        pool = worker_pool(stack, campaign.host, args, snapshot, shards)
        source = AuditedSource(SOURCE, snapshot, shards)
        artifact = stack.enter_context(Artifact.open(campaign.artifact))
        jobs, stored_bytes = [], 0
        for layer, chosen in enumerate(campaign.selection):
            rows = np.frombuffer(
                bytes(artifact.payload(p.layer_prefix(layer) + "router/decomp/rows")), "<i4"
            )
            ids = rows.reshape(-1, 3)[:, 0].tolist()
            if ids != list(chosen) or keep[str(layer)] != ids:
                raise ValueError(f"layer {layer}: the pack's experts differ from the list")
            for part in ("gate", "bias"):
                stored = bytes(artifact.payload(p.layer_prefix(layer) + "router/decomp/" + part))
                stride = p.router_stride(len(ids))
                if stored != router_payload(source, layer, ids, part, stride).tobytes():
                    raise ValueError(
                        f"layer {layer}: router {part} rows differ from the checkpoint"
                    )
            seen = {}
            for obj in artifact.objects:
                prefix = p.layer_prefix(layer) + p.DECOMP.extra_path + "codec/"
                if not obj.name.startswith(prefix) or obj.name.endswith("/source_ids"):
                    continue
                pair, part = obj.name.removeprefix(prefix).split("/")
                codec = pair.split("-")[td.PARTS.index(part)]
                members = np.frombuffer(
                    bytes(artifact.payload(f"{prefix}{pair}/source_ids")), "<i4"
                ).tolist()
                stored_bytes += obj.bytes
                for slot, expert in enumerate(members):
                    seen.setdefault(expert, []).append(codec)
                    digest = receipt["layers"][layer]["records"][str(expert)][part]["sha256"]
                    offset = (
                        artifact.payload_offset + obj.offset + slot * td.plane_bytes(codec, part)
                    )
                    jobs.append(
                        (layer, expert, part, codec, str(campaign.artifact), offset, digest)
                    )
            if {e: tuple(codecs) for e, codecs in seen.items()} != campaign.stored[layer]:
                raise ValueError(f"layer {layer}: stored records or codecs differ from the list")
        if stored_bytes != sum(map(td.routed_bytes, campaign.stored)):
            raise ValueError("the stored planes and the list differ in bytes")
        with Artifact.open(args.base) as base:
            dense = same_base(artifact, base, campaign.inventory, campaign.pace)
        if args.layers is not None:
            jobs = [job for job in jobs if job[0] in args.layers]
        print(f"lists, routers and {dense:,} base bytes match; {len(jobs)} planes to decode")
        sys.stdout.flush()
        errors = defaultdict(list)

        def paced():
            for job in jobs:
                # The stored plane and its checkpoint record.
                campaign.pace(td.plane_bytes(job[3], job[2]) + td.plane_bytes("mxfp4", job[2]))
                yield job

        for at, (index, result) in enumerate(
            bounded(pool, verify_plane, paced(), 2 * args.threads), 1
        ):
            for matrix, plain, weighted in result:
                errors[jobs[index][3], matrix].append((plain, weighted, jobs[index][:2]))
            if at % 1000 == 0:
                print(f"{at} planes, {(time.monotonic() - start) / 60:.1f} min", flush=True)
        check_source(SOURCE, metadata | shards)
    print("codec    matrix  planes  plain error mean/max   weighted mean/max   worst record")
    table, samples = {}, {}
    for (codec, matrix), values in sorted(errors.items()):
        plain, weighted = (np.array([v[i] for v in values]) for i in (0, 1))
        worst = max(values)[2]
        # score_arms.py must find the same error for this record through the scoring reader.
        samples[f"{codec}/{matrix}"] = [*worst, float(plain.max())]
        table[f"{codec}/{matrix}"] = [float(weighted.mean()), float(weighted.max())]
        print(
            f"{codec:8s} {matrix:6s} {len(values):6d}   {plain.mean():.4f} / {plain.max():.4f}"
            f"    {weighted.mean():.4f} / {weighted.max():.4f}   {worst[0]}:{worst[1]}"
        )
    digest = campaign.pace.sha256(campaign.artifact)
    write(
        args.work / ("verified.json" if args.layers is None else "verified-part.json"),
        {
            "sha256": digest,
            "artifact": file_identity(campaign.artifact.stat()),
            "list_sha256": campaign.list_sha256,
            "planes": len(jobs),
            "weighted_error": table,
            "worst_records": samples,
        },
    )
    print(f"PASS {digest} in {(time.monotonic() - start) / 60:.1f} min")
    campaign.pace.report()


def next_time(text):
    """A local "YYYY-MM-DD HH:MM", or the next HH:MM, as seconds since the epoch."""
    now = datetime.now().astimezone()
    if re.fullmatch(r"\d{1,2}:\d{2}", text):
        hour, minute = map(int, text.split(":"))
        until = now.replace(hour=hour, minute=minute, second=0, microsecond=0)
        until += timedelta(days=until <= now)
    else:
        until = datetime.fromisoformat(text).astimezone()
        if until <= now:
            raise argparse.ArgumentTypeError(f"{text} has passed")
    print(f"no plane starts after {until:%A %Y-%m-%d %H:%M}", flush=True)
    return until.timestamp()


def layer_list(text):
    layers = [int(part) for part in text.split(",")]
    if not set(layers) <= set(range(td.LAYERS)):
        raise argparse.ArgumentTypeError("expected layers 0-39, separated by commas")
    return layers


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("command", choices=("encode", "assemble", "verify"))
    parser.add_argument("--list", type=Path, required=True, help="arms.py final output")
    parser.add_argument("--importance", type=Path, required=True, help="merge.py output")
    parser.add_argument("--work", type=Path, required=True, help="output directory on NVMe")
    parser.add_argument(
        "--base", type=Path, required=True, help="1214 artifact with the dense model and DSpark"
    )
    parser.add_argument("--protected", type=Path, required=True, help="03u4n's native.json")
    parser.add_argument("--allow-weak-protected", action="store_true")
    parser.add_argument("--budget", type=int, default=82_385_141_760, help="routed bytes")
    parser.add_argument(
        "--pins",
        choices=("auto", "none"),
        default="auto",
        help="the server's --expert-primary-pins; auto keeps the codecs on the 5090 whose R9700"
        " kernels are not qualified",
    )
    parser.add_argument("--primary-bytes", type=int, default=PRIMARY_BYTES)
    parser.add_argument("--threads", type=int, choices=range(1, 25), default=24)
    parser.add_argument("--ram-floor", type=float, default=RAM_FLOOR_GIB, help="GiB to leave free")
    parser.add_argument(
        "--max-mbps", type=float, default=300, help="limit of the bulk disk traffic, MB/s"
    )
    parser.add_argument(
        "--limits",
        type=Path,
        help="JSON rows [time, MB/s, GiB to leave free] instead of these two; see Host",
    )
    parser.add_argument("--inventory", choices=tuple(INVENTORIES), default="separate")
    parser.add_argument("--until", type=next_time, metavar="TIME", help="encode: stop then")
    parser.add_argument("--layers", type=layer_list, help="only these, for a rehearsal")
    parser.add_argument(
        "--share",
        type=Path,
        action="append",
        default=[],
        metavar="WORK",
        help="use the planes that this pack also has, in place: keep its files; may be repeated",
    )
    parser.add_argument(
        "--share-older",
        type=Path,
        action="append",
        default=[],
        metavar="WORK",
        help="like --share, for a pack from other encoder files: a few planes of each codec are encoded"
        " again, and only codecs with identical bytes are used",
    )
    parser.add_argument(
        "--common-with",
        type=Path,
        action="append",
        default=[],
        metavar="LIST",
        help="encode only the planes that this expert list has in the same codec, for other packs to"
        " --share; may be repeated; such a stage cannot be assembled",
    )
    parser.add_argument(
        "--without",
        action="append",
        default=[],
        choices=tuple(p.CODECS),
        help="leave the planes in this codec out, as with --common-with; may be repeated",
    )
    parser.add_argument(
        "--vq4b6-factors",
        type=Path,
        metavar="DIR",
        help="private Lnn.npy factors with SHA256SUMS: error feedback for VQ4B6 and VQ4B7 gate and up planes",
    )
    parser.add_argument(
        "--vq4b6-plain",
        type=Path,
        metavar="JSON",
        help='with --vq4b6-factors: a list of "layer:expert" records that get no feedback',
    )
    parser.add_argument(
        "--vq4b6-no-feedback",
        action="store_true",
        help="allow a pack whose VQ4B6 or VQ4B7 planes have no error feedback",
    )
    parser.add_argument("--iq-encoder", type=Path, help="replacement 1-2-bit encoder")
    args = parser.parse_args()
    # Production and GPU runs come first: this process and its workers use only idle CPU time.
    os.sched_setaffinity(0, CPUS[: max(args.threads, 16)])
    host = Host(args.max_mbps, args.ram_floor, args.limits)
    host.watch()
    os.sched_setscheduler(0, os.SCHED_IDLE, os.sched_param(0))
    if args.vq4b6_plain and not args.vq4b6_factors:
        parser.error("--vq4b6-plain needs --vq4b6-factors")
    if (args.common_with or args.without) and args.command != "encode":
        parser.error("--common-with and --without belong to encode")
    os.umask(0o077)
    args.work.mkdir(mode=0o700, parents=True, exist_ok=True)
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    try:
        campaign = Campaign(args, host)
        {"encode": encode_layers, "assemble": assemble, "verify": verify}[args.command](campaign)
    finally:
        host.close()


if __name__ == "__main__":
    main()
