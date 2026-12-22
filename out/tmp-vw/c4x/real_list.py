"""Score a list with the planes that the packer encoded, before the pack is assembled (CPU only).

`convert` undoes the pack's tile layout and writes what forward.py's donors read: one LL-EEE.npz with gate and up for
each VQ4B6 expert, and for each IQ codec and plane pair a directory with layer-LL.gguf and ids.json. Each of these
planes is checked against the packer's SHA-256 and packed again to the same bytes. forward.py cannot read the 3-bit
format, so these planes become Q8_0, which holds their values exactly; that is checked for every plane.

A converted plane is kept until the packer has another one, so the command can run while the packer still encodes.
`arms` accepts only planes that are the same in the finished WORK folder.

For two lists that share most planes, `--only DONOR` converts one donor directory of the second list, and `arms --base OUT` takes
the other directories from the first list's folder. `join` puts both lists into one arms file, with the first list once more as
`NAME-again` to show the noise.

usage: real_list.py convert LIST.json OUT --work WORK... [--threads N]
       real_list.py arms    LIST.json OUT ARMS.json --work WORK [--base OUT]
       real_list.py join    FIRST.json SECOND.json ARMS.json --names FIRST SECOND

`tools` must come from the packer's checkout, and gguf from llama.cpp.
"""

import argparse
import hashlib
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

import gguf
import numpy as np

from tools.artifact.ggml_layouts import decode_iq_lane_tiles_plane, encode_iq_lane_tiles_plane
from tools.convert.deepseek_v4_1_flash import typed_decomp as td
from tools.reference.deepseek_v4_1_flash.ninfer_decode import PLANE_DECODERS

PACK = Path(
    "/ssdpool2nvme/local_llm/ninfer-dylan/models/deepseek-1214-packs/max-1214-protected-03u4n/step1"
)
PAUSES = [
    Path("/ssdpool2nvme/local_llm/ninfer-dylan/out/tmp-prod") / name
    for name in ("TIMED-RUN", "ENCODE-PAUSE")
]
LAYERS, PARTS = td.LAYERS, td.PARTS
ROWS = {"gate_up": td.p.INTERMEDIATE, "down": td.p.HIDDEN}  # Of one matrix.
COLUMNS = {"gate_up": td.p.HIDDEN, "down": td.p.INTERMEDIATE}
MATRICES = {"gate_up": ("gate", "up"), "down": ("down",)}
KINDS = {
    "mxb3": gguf.GGMLQuantizationType.Q8_0,
    "iq1_m": gguf.GGMLQuantizationType.IQ1_M,
    "iq2_xxs": gguf.GGMLQuantizationType.IQ2_XXS,
    "iq2_xs": gguf.GGMLQuantizationType.IQ2_XS,
}


def read_json(path):
    return json.loads(Path(path).read_text())


def write_json(path, value):
    part = path.with_suffix(".part")
    part.write_text(json.dumps(value))
    part.replace(path)


def donor_name(pair, part):
    """The donor directory of one plane. A whole 3-bit expert has one directory, because forward.py counts
    decoded planes by donor and expert; the name `mxb3` itself is forward.py's own encoder."""
    codec = pair[PARTS.index(part)]
    if codec == "vq4b6":
        return codec if part == "gate_up" else "vq4b6-down"
    return "mxb3-all" if pair == ["mxb3", "mxb3"] else f"{codec}-{part}"


def wanted(plan):
    """[{donor directory: {(expert, part): codec}}] by layer."""
    layers = [defaultdict(dict) for _ in range(LAYERS)]
    for record, pair in plan["codecs"].items():
        layer, expert = map(int, record.split(":"))
        for part, codec in zip(PARTS, pair, strict=True):
            layers[layer][donor_name(pair, part)][expert, part] = codec
    return layers


def packed_planes(works, layer):
    """{(expert, part, codec): (file, offset, SHA-256)} of a layer's finished planes in the WORK folders. They must
    come from the same inputs; VQ4B6 settings are compared between the folders that have them."""
    found, inputs, vq4 = {}, None, None
    for work in works:
        path = work / f"planes/layer-{layer:02d}.json"
        if not path.is_file():
            continue
        receipt = read_json(path)
        theirs = dict(receipt["inputs"])
        made = theirs.pop("vq4b6", None)
        if inputs not in (None, theirs) or (made and vq4 not in (None, made)):
            raise ValueError(f"{path}: other importance, encoder or feedback")
        inputs, vq4 = theirs, made or vq4
        for expert, part, codec, *place in receipt["planes"]:
            if found.setdefault((expert, part, codec), place)[2] != place[2]:
                raise ValueError(f"{path}: {expert} {part} {codec} differs between the folders")
    return found


def q8_blocks(values):
    """Q8_0 blocks [rows, K / 32 * 34] of 3-bit values. 32 weights are a book entry of at most 7 bits times one power
    of two, so a scale that puts the largest of them in [64, 128) leaves integers."""
    groups = values.reshape(-1, 32).astype(np.float64)
    top = np.frexp(np.abs(groups).max(1, keepdims=True))[1]
    scale = np.ldexp(1.0, top - 7)
    blocks = np.empty((len(groups), 34), np.uint8)
    blocks[:, :2] = scale.astype("<f2").view(np.uint8)
    blocks[:, 2:] = (groups / scale).astype(np.int8).view(np.uint8)
    blocks = blocks.reshape(len(values), -1)
    if not np.array_equal(gguf.quants.dequantize(blocks, KINDS["mxb3"]), values):
        raise ValueError("Q8_0 does not hold the 3-bit values exactly")
    return blocks


def split(rows, part):
    """{matrix: its rows}. A gate and up plane has eight gate rows, then eight up rows."""
    tiles = rows.reshape(-1, len(MATRICES[part]), 8, *rows.shape[1:])
    return {m: tiles[:, i].reshape(-1, *rows.shape[1:]) for i, m in enumerate(MATRICES[part])}


def segments(place, part, codec):
    """({matrix: encoded rows}, books) of one packed plane."""
    path, offset, digest = place
    size, name = td.plane_bytes(codec, part), td.p.CODECS[codec].format
    with open(path, "rb", buffering=0) as stream:
        data = os.pread(stream.fileno(), size, offset)
        os.posix_fadvise(stream.fileno(), offset, size, os.POSIX_FADV_DONTNEED)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path} at {offset}: the plane differs from its SHA-256")
    plane = np.frombuffer(data, np.uint8)
    shape = len(MATRICES[part]) * ROWS[part], COLUMNS[part]
    if codec == "mxb3":
        values = split(PLANE_DECODERS[name](plane, *shape), part)
        return {matrix: q8_blocks(value) for matrix, value in values.items()}, None
    rows = decode_iq_lane_tiles_plane(plane, name, *shape)
    books = plane[-4096:] if codec == "vq4b6" else None
    if encode_iq_lane_tiles_plane(rows, name, books).tobytes() != data:
        raise ValueError(f"{path} at {offset}: the plane does not survive the round trip")
    return split(rows, part), None if books is None else books.view(np.int8).reshape(32, 32, 4)


def wait(ram_floor):
    while any(path.exists() for path in PAUSES) or available_kib() < ram_floor * 2**20:
        time.sleep(5)


def available_kib():
    lines = Path("/proc/meminfo").read_text().splitlines()
    return next(int(x.split()[1]) for x in lines if x.startswith("MemAvailable:"))


def publish(part, path):
    """On disk and out of the page cache before it gets its name."""
    with part.open("rb") as stream:
        os.fsync(stream.fileno())
        os.posix_fadvise(stream.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
    part.replace(path)


def vq4b6_expert(target, planes):
    """One expert's npz file. `planes` has its gate and up plane or its down plane."""
    ((_, part, codec, place),) = planes
    matrices, books = segments(place, part, codec)
    with target.with_suffix(".part").open("wb") as stream:
        np.savez(stream, books=books, **matrices)


def gguf_group(layer, target, planes):
    """One layer's file of a donor directory, its experts in the order of the ID list."""
    rows = defaultdict(list)
    for _, part, codec, place in planes:
        for matrix, encoded in segments(place, part, codec)[0].items():
            rows[matrix].append(encoded.reshape(len(encoded), -1))
    writer = gguf.GGUFWriter(target.with_suffix(".part"), "deepseek2")
    for matrix, encoded in rows.items():
        name = f"blk.{layer}.ffn_{matrix}_exps.weight"
        writer.add_tensor(name, np.stack(encoded), raw_dtype=KINDS[planes[0][2]])
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()


def run_job(processes, rate, ram_floor, job):
    """Write one file, at this process's part of the write rate."""
    make, target, planes = job
    wait(ram_floor)
    start = time.monotonic()
    make(target, planes)
    size = target.with_suffix(".part").stat().st_size
    publish(target.with_suffix(".part"), target)
    time.sleep(max(0.0, size * processes / rate - (time.monotonic() - start)))
    return planes


def convert_layer(pool, args, layer, donors):
    """Convert what the packer has finished. Returns (planes written, planes still missing)."""
    packed, state = packed_planes(args.work, layer), args.out / f"done/layer-{layer:02d}.json"
    done, jobs, missing = read_json(state) if state.is_file() else {}, [], 0
    for name, experts in donors.items():
        planes = [
            (*key, codec, packed.get((*key, codec))) for key, codec in sorted(experts.items())
        ]
        missing += sum(place is None for *_, place in planes)
        fresh = [p for p in planes if p[3] and done.get(f"{p[0]}:{p[1]}") != [p[2], p[3][2]]]
        if name.startswith("vq4b6"):
            for plane in fresh:
                target = args.out / name / f"{layer:02d}-{plane[0]:03d}.npz"
                jobs.append((vq4b6_expert, target, [plane]))
        elif fresh and all(place for *_, place in planes):
            # One file holds the whole group, so it waits until the packer has finished the group.
            target = args.out / name / f"layer-{layer:02d}.gguf"
            jobs.append((partial(gguf_group, layer), target, planes))
    # Until its new file is there, a plane counts as not converted.
    for _, _, planes in jobs:
        for expert, part, *_ in planes:
            done.pop(f"{expert}:{part}", None)
    write_json(state, done)
    for planes in pool.map(partial(run_job, args.threads, args.rate * 1e6, args.ram_floor), jobs):
        done.update({f"{e}:{part}": [codec, place[2]] for e, part, codec, place in planes})
    write_json(state, done)
    return sum(len(planes) for *_, planes in jobs), missing


def convert(args):
    layers = wanted(read_json(args.list))
    if args.only:
        layers = [
            {n: experts for n, experts in donors.items() if n == args.only} for donors in layers
        ]
        if not any(layers):
            raise ValueError(f"the list has no planes for {args.only}")
    ids = defaultdict(lambda: [[] for _ in range(LAYERS)])
    for layer, donors in enumerate(layers):
        for name, experts in donors.items():
            ids[name][layer] = sorted({expert for expert, _ in experts})
    for name in ("done", *ids):
        (args.out / name).mkdir(mode=0o700, parents=True, exist_ok=True)
    for name, experts in ids.items():
        # vq4.py's directory has no list: forward.py tells the two kinds apart by it.
        folder = {"vq4b6": "done", "vq4b6-down": "done/down"}.get(name, name)
        path = args.out / folder / "ids.json"
        path.parent.mkdir(mode=0o700, exist_ok=True)
        if path.is_file() and read_json(path) != experts:
            raise ValueError(f"{args.out} belongs to another list")
        write_json(path, experts)
    left = 0
    with ProcessPoolExecutor(args.threads) as pool:
        for layer in args.layers or range(LAYERS):
            start = time.monotonic()
            written, missing = convert_layer(pool, args, layer, layers[layer])
            left += missing
            took = time.monotonic() - start
            print(
                f"layer {layer:02d}: {written} planes in {took:.0f} s, {missing} not encoded yet",
                flush=True,
            )
    print(f"{left} planes are missing" if left else "every plane is converted", flush=True)


def arms(args):
    plan = read_json(args.list)
    if len(args.work) != 1:
        raise ValueError("`arms` takes the one finished WORK folder")
    layers = wanted(plan)
    names = {name for donors in layers for name in donors}
    # Each donor directory comes whole from one folder: this list's own if it has it, else the shared one.
    home = {
        n: args.out if args.base is None or (args.out / n).is_dir() else args.base for n in names
    }
    for name, folder in home.items():
        experts = [sorted({e for e, _ in donors.get(name, {})}) for donors in layers]
        if not name.startswith("vq4b6") and read_json(folder / name / "ids.json") != experts:
            raise ValueError(f"{folder / name} belongs to another list")
    for layer, donors in enumerate(layers):
        packed = packed_planes(args.work, layer)
        done = {
            folder: read_json(folder / f"done/layer-{layer:02d}.json")
            for folder in set(home.values())
        }
        for name, planes in donors.items():
            for (expert, part), codec in planes.items():
                place = packed.get((expert, part, codec))
                if place is None or done[home[name]].get(f"{expert}:{part}") != [codec, place[2]]:
                    raise ValueError(
                        f"{layer}:{expert} {part}: {codec} is not converted from this folder"
                    )
    keep = read_json(PACK / "keep.json")["kept_experts"]
    before = {f"{layer}:{expert}" for layer in range(LAYERS) for expert in keep[str(layer)]}
    native = {
        f"{i}:{expert}"
        for i, experts in enumerate(read_json(PACK / "native.json"))
        for expert in experts
    }
    if not set(plan["mxfp4"]) <= native:
        raise ValueError("the list keeps an expert at MXFP4 that 03u4n does not")
    kept = {*plan["mxfp4"], *plan["codecs"]}
    donor = {}
    for record, pair in plan["codecs"].items():
        names = [donor_name(pair, part) for part in PARTS]
        donor[record] = names[0] if names[0] == names[1] else "+".join(names)
    used = {name for value in donor.values() for name in value.split("+")}
    donors = {name: {"dir": str(home[name] / name)} for name in sorted(used)}
    for name, entry in donors.items():
        if not name.startswith("vq4b6"):
            entry["ids"] = str(home[name] / name / "ids.json")

    def ordered(records):
        return sorted(records, key=lambda r: tuple(map(int, r.split(":"))))

    real = {"add": ordered(kept - before), "drop": ordered(before - kept), "donor": donor}
    write_json(args.arms, {"donors": donors, "null": False, "arms": {"real": real}})
    print(
        f"{len(donor)} experts encoded anew, {len(real['add'])} added, {len(real['drop'])} removed"
    )


def join(args):
    first, second = read_json(args.list), read_json(args.out)
    donors = dict(first["donors"])
    for name, entry in second["donors"].items():
        if donors.setdefault(name, entry) != entry:
            raise ValueError(f"the two files have different donors {name}")
    one, two = args.names
    real = first["arms"]["real"]
    joined = {one: real, two: second["arms"]["real"], f"{one}-again": real}
    write_json(args.arms, {"donors": donors, "null": False, "arms": joined})


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("command", choices=("convert", "arms", "join"))
    parser.add_argument("list", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("arms", type=Path, nargs="?")
    parser.add_argument("--work", type=Path, nargs="+")
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument(
        "--rate", type=float, default=200, help="MB written per second, all processes"
    )
    parser.add_argument("--ram-floor", type=float, default=45, help="GiB of memory to leave free")
    parser.add_argument("--only", metavar="DONOR", help="convert: this donor directory alone")
    parser.add_argument(
        "--base", type=Path, help="arms: OUT folder of a list with the same other planes"
    )
    parser.add_argument("--names", nargs=2, help="join: the arms' names")
    parser.add_argument("--layers", type=int, nargs="+", help="convert only these layers")
    args = parser.parse_args()
    if (args.command != "convert") != (args.arms is not None):
        parser.error("`arms` and `join`, and only they, need ARMS.json")
    if (args.command == "join") != (args.names is not None) or (args.command == "join") == (
        args.work is not None
    ):
        parser.error("`join` needs --names, the others need --work")
    os.umask(0o077)
    {"convert": convert, "arms": arms, "join": join}[args.command](args)


if __name__ == "__main__":
    sys.exit(main())
