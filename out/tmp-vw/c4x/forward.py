"""Run c3fwd.py on the production pack with arms from a file, and collect the full model's routes.

c3fwd supplies the layer-streamed forward, its launcher contract and its sharding. This driver adds:

  --arms-file FILE   arms by name (see arms.py). An arm starts from `packed`, the pack as served.
                     `add` admits records, or raises kept ones, at source precision; `drop` removes
                     records from the routable set; `donor` serves kept records, or one plane pair
                     of them, from another encoding
  --collect DIR      for the `full` arm, per group: routes and router weight of all 384 experts,
                     split into rows that predict a native reply and all other rows. Per workload:
                     the squared-activation sums an IQ encoder needs, for all 384 experts

Scores keep c3fwd's `head` block (KL to `full`, and log P of each probe's target, end-of-turn,
think-close and the tool block). Its attention and per-class error captures are switched off: they
cost one device read per probe, layer and arm.

usage: forward.py [--arms-file FILE] [--collect DIR] C3FWD_ARGS...
"""

import argparse
import hashlib
import json
import struct
import subprocess
import sys
import types
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "news-score"))

import c3fwd
import gguf
import numpy as np
import torch
from iq_bank_decode import decode_bank
from tools.reference.deepseek_v4_1_flash.measure_forward import EXPERTS
from tools.reference.deepseek_v4_1_flash.measure_stats import Importance

RUN = "max-max-1214-protected-03u4n"
N = c3fwd.SOURCE_EXPERTS
LAYERS = c3fwd.ref.N_LAYERS
TOP_K = c3fwd.ref.TOP_K


@dataclass(frozen=True)
class Arm(c3fwd.Arm):
    donor: tuple = ()  # (layer, expert, donor index)


def pairs(items):
    return tuple(sorted(tuple(map(int, item.split(":"))) for item in items))


def donor_key(expert, donor):
    """Donor records share c3fwd's per-tile set of overridden experts as negative numbers."""
    return -(1 + expert + N * donor)


PLANES = {"gate_up": (0, 1), "down": (2,), "": (0, 1, 2)}
DEVICE_CODECS = {"IQ1_M", "IQ2_XXS", "IQ2_XS"}  # What the reference's device decoder reads.
MAX_DECODED = 64  # Records of other codecs per layer, held decoded: 71 MB each.


# The 3-bit format and its encoder, read from one commit of deepseek-1214-iq3 and not from its files.
ENCODER_COMMIT = "9e99a519389a13a09a39ce5bfdf1530fd2633315"
ENCODER = {
    "tools.artifact.mxb3": (
        "tools/artifact/mxb3.py",
        "3e06aa5cb4d30a374d4d7f553c8ea315d14796ceabf26d65baec50551a21c2b5",
    ),
    "mxb3_encode": (
        "tools/convert/deepseek_v4_1_flash/mxb3_encode.py",
        "77cd3ed4e4f6e05ea982d143a211cebfbc565e7d0d3ae0b6af89d3b6d92a417e",
    ),
}
IMPORTANCE = Path(
    "/home/battlefront/ai/deepseek-1214-calib/private/max-profile-max-1214-protected-02/worker"
    "/imatrix-llama-collector.gguf"
)
IMPORTANCE_KEEP = Path(
    "/ssdpool2nvme/local_llm/ninfer-dylan/out/worktrees/deepseek-1214-max-c2/out/tmp-vw/runs"
    "/max-max-1214-protected-02/step1/keep.json"
)
PRIOR_ROWS = 128  # The packer's weight of the layer mean in every expert's importance.


def product_encoder():
    """The committed 3-bit format and encoder, beside the measurement worktree's `tools`."""
    for name, (path, digest) in ENCODER.items():
        text = subprocess.run(
            ["git", "-C", str(Path(__file__).parent), "show", f"{ENCODER_COMMIT}:{path}"],
            check=True,
            stdout=subprocess.PIPE,
        ).stdout
        if hashlib.sha256(text).hexdigest() != digest:
            raise ValueError(f"{path} is not the expected encoder")
        module = types.ModuleType(name)
        sys.modules[name] = module
        exec(compile(text, path, "exec"), module.__dict__)
    return sys.modules["mxb3_encode"]


class ExpertImportance:
    """The importance that the packer would use, from the v4 calibration collection."""

    def __init__(self, layer):
        ids = json.loads(IMPORTANCE_KEEP.read_text())["kept_experts"][str(layer)]
        self.slots = {expert: slot for slot, expert in enumerate(ids)}
        found = {t.name: t for t in gguf.GGUFReader(IMPORTANCE).tensors}
        self.sums = []
        for part in EXPERTS:
            name = f"blk.{layer}.{part}"
            sums, counts = found[f"{name}.in_sum2"].data, found[f"{name}.counts"].data
            if len(sums) != len(ids):
                raise ValueError(f"{name}: the importance and its expert list differ")
            mean = sums.sum(0, dtype=np.float64) / counts.sum(dtype=np.float64)
            self.sums.append((sums, PRIOR_ROWS * mean))

    def columns(self, projection, expert):
        """An expert that the collection never saw has the layer mean alone."""
        sums, prior = self.sums[projection]
        slot = self.slots.get(expert)
        return (prior if slot is None else sums[slot] + prior).astype(np.float32)


class BookCodec:
    """The product's MXB3_BOOK64 encoder on the device: the same tables, choices and ties.

    `encode` returns the source's nibble layout with book codes in it, the book of each group of 32
    weights and the exponent word that the format stores for it.
    """

    def __init__(self, device):
        self.product = product_encoder()
        self.format = sys.modules["tools.artifact.mxb3"]
        self.books = torch.tensor(self.format.BOOKS, dtype=torch.float32, device=device) / 16
        self.code = torch.from_numpy(self.product._CODE).to(device)  # [excess, book, E2M1 word]
        self.error = torch.from_numpy(self.product._ERROR).to(device)

    @staticmethod
    def words(data):
        return torch.stack((data & 15, data >> 4), -1).reshape(-1, 32)

    def best(self, mass, level):
        """The first book of least error. The errors are exact integers, so ties are exact."""
        error = mass @ self.error[level].T
        index = torch.arange(error.shape[1], device=error.device)
        return torch.where(error == error.amin(1, keepdim=True), index, len(index)).amin(1)

    def encode(self, data, scales, importance):
        form, rows, words = self.format, len(scales), self.words(data)
        empty = (words & 7).amax(-1).view(rows, -1, 8) == 0
        word = scales.view(rows, -1, 8).int().masked_fill(empty, 0)
        base = word.amax(-1, keepdim=True).clamp(form.MIN_BASE)
        offset = (base - word).clamp(max=form.MAX_OFFSET)
        excess = (base - word - offset).clamp(max=len(self.code) - 1).masked_fill(empty, 0).view(-1)
        weight = torch.from_numpy(self.product._integer_importance(importance)).to(data.device)
        weight = weight.repeat(rows, 1)
        mass = torch.zeros((len(words), 16), dtype=torch.float64, device=data.device)
        mass.scatter_add_(1, words.long(), weight)
        book = self.best(mass, 0)
        for level in excess.unique().tolist():
            if level:
                rare = excess == level
                book[rare] = self.best(mass[rare], level)
        code = self.code[excess[:, None].long(), book[:, None], words.long()].view(rows, -1, 2)
        packed = code[..., 0] | code[..., 1] << 4
        return packed, book.to(torch.uint8), (base - offset).to(torch.uint8).view(rows, -1)

    def decode(self, data, book, exponents):
        """`book[code] * 2^(exponent - 127)` as [rows, columns]; exact in BF16."""
        values = self.books[book.long()[:, None], self.words(data).long()]
        scale = torch.ldexp(torch.ones_like(values[:, :1]), exponents.view(-1, 1).int() - 127)
        return (values * scale).view(len(exponents), -1).to(torch.bfloat16)


def vector_rows(plane, rows, columns):
    """The fields of a VQ4B6 plane by row: 6-bit codes [rows, columns / 4], descriptors
    [rows, columns / 32] and base bytes [rows, columns / 256], and the books that end the plane.

    Chunk layout: storage-layouts.md Section 8.8. Rows are g + 8 r of a 16-row tile; code 2 ib + h of
    lane 4 g + t holds the weights 32 ib + 8 t + 4 h .. + 3 of a 256-weight segment.
    """
    tiles, segments = rows // 16, columns // 256
    table = plane[-4096:].view(torch.int8).view(32, 32, 4)
    chunks = plane[:-4096].view(tiles * segments, 912)
    packed = chunks[:, :768].contiguous().view(torch.int32).long() & 0xFFFFFFFF
    low = packed[:, :128].view(-1, 8, 4, 2, 2)  # g, t, u, r
    words = torch.cat((low, packed[:, 128:].view(-1, 8, 4, 1, 2)), 3)
    codes = [words[..., n // 5, :] >> 6 * (n % 5) & 63 for n in range(15)]
    codes.append(sum((words[..., u, :] >> 30) << 2 * u for u in range(3)))
    codes = torch.stack(codes, -1).view(tiles, segments, 8, 4, 2, 8, 2)  # g, t, r, ib, h
    codes = codes.permute(0, 4, 2, 1, 5, 3, 6).reshape(rows, -1)
    described = chunks[:, 768:896].view(tiles, segments, 8, 2, 8).permute(0, 3, 2, 1, 4)
    base = chunks[:, 896:].view(tiles, segments, 8, 2).permute(0, 3, 2, 1)
    fields = (codes, described.reshape(rows, -1), base.reshape(rows, -1))
    return *(field.to(torch.uint8) for field in fields), table


def vector_weights(codes, described, base, table, dtype=torch.bfloat16):
    """A VQ4B6 matrix, rounded to `dtype` (FP32 holds it exactly): entry times (5 + gain) times
    (1 + (B mod 8) / 8) 2^(B // 8 - 32). Bit 5 of a code complements the entry's four values, and bit 5 of
    a descriptor the last two of each."""
    described, base = described.repeat_interleave(8, 1).long(), base.long()
    values = table[described & 31, codes.long() & 31]
    flip = (codes >> 5)[..., None].expand(*codes.shape, 4).clone()
    flip[..., 2:] ^= (described >> 5 & 1)[..., None].to(torch.uint8)
    values = torch.where(flip != 0, ~values, values).float()
    scale = torch.ldexp(1 + (base & 7) / 8, (base >> 3) - 32).repeat_interleave(64, 1)
    weights = values * ((5 + (described >> 6)) * scale)[..., None]
    return weights.flatten(1).to(dtype)


PACK_PARTS = (("gate_up", 4608, 5120), ("down", 5120, 2304))
PACK_FORMATS = {
    "GGML_IQ1_M": "IQ1_M",
    "GGML_IQ2_XXS": "IQ2_XXS",
    "GGML_IQ2_XS": "IQ2_XS",
    "MXB3_BOOK64": "mxb3",
    "MXFP4_E2M1": "source",
    "VQ4B6_BOOK32": "vq4b6",
}


class PackedArtifact:
    """The routed records of a typed 1214 pack, read from its own bytes.

    The measurement worktree's container reader does not know the 3-bit and vector formats, so this
    reads the directory itself. Records come from the codec buckets, and in a shared inventory also from the
    core planes. c4pack/pack.py verify checks the same bytes against the checkpoint.
    """

    def __init__(self, path):
        with Path(path).open("rb") as stream:
            magic, size = struct.unpack("<8sQ", stream.read(16))
            if magic != b"NINFER\x00\x02":
                raise ValueError(f"{path}: not a NInfer v2 artifact")
            objects = json.loads(stream.read(size))["objects"]
        self.payload = (16 + size + 4095) // 4096 * 4096
        self.objects = {o["name"]: o for o in objects}
        self.data = np.memmap(path, np.uint8, "r")
        self.version = int(self.ids("text/routed_experts/decomp_codec_inventory_version")[0])
        if self.version not in (1, 2):
            raise ValueError(f"{path}: unknown inventory version")

    def raw(self, name):
        obj = self.objects[name]
        start = self.payload + obj["offset"]
        return self.data[start : start + obj["bytes"]]

    def ids(self, name):
        return self.raw(name).view("<i4")

    def experts(self, layer):
        """{source ID: ((format, plane bytes) of gate|up, the same of down)}, in router order."""
        prefix = f"text/layers/{layer}/"
        rows = self.ids(prefix + "router/decomp/rows").reshape(-1, 3)
        found = {}
        bucket = prefix + "routed_experts/decomp_extra/codec/"
        members = {
            name.removesuffix("source_ids"): self.ids(name).tolist()
            for name in self.objects
            if name.startswith(bucket) and name.endswith("/source_ids")
        }
        if self.version == 1:
            core = self.ids("text/routed_experts/kept_experts").reshape(LAYERS, -1)[layer].tolist()
            taken = {e for ids in members.values() for e in ids}
            members[prefix + "routed_experts/"] = [None if e in taken else e for e in core]
        for stem, ids in members.items():
            for slot, expert in enumerate(ids):
                if expert is None:
                    continue
                if expert in found:
                    raise ValueError(f"{layer}:{expert}: two stored records")
                record = []
                for part, *_ in PACK_PARTS:
                    planes = self.raw(stem + part).reshape(len(ids), -1)
                    record.append((PACK_FORMATS[self.objects[stem + part]["format"]], planes[slot]))
                found[expert] = tuple(record)
        listed = rows[:, 0].tolist()
        if sorted(found) != listed:
            raise ValueError(f"layer {layer}: the router and the stored records differ")
        return {expert: found[expert] for expert in listed}

    @staticmethod
    def book_rows(plane, rows, columns):
        """An MXB3 plane as BookCodec's (nibble codes, book of each group, exponent of each group).

        Chunk layout: storage-layouts.md Section 8.7. Rows are g + 8 r of a 16-row tile, weights
        32 (4 q + s) + 8 t + j of a 256-weight segment.
        """
        tiles, segments = rows // 16, columns // 256
        chunks = plane.view(tiles * segments, 1680)
        words = chunks[:, :1536].reshape(-1, 3, 8, 4, 2, 2, 4)  # u, g, t, q, r, byte
        nibbles = torch.stack((words & 15, words >> 4), -1).flatten(-2)  # j
        last = sum((nibbles[:, u] >> 3) << u for u in range(3))
        codes = torch.cat((nibbles & 7, last[:, None]), 1)  # s, g, t, q, r, j
        # To tile, r, g, segment, q, s, t, j: rows first, then weights.
        codes = codes.view(tiles, segments, 4, 8, 4, 2, 2, 8).permute(0, 6, 3, 1, 5, 2, 4, 7)
        codes = codes.reshape(rows, columns)
        described = chunks[:, 1536:1664].reshape(tiles, segments, 8, 2, 8).permute(0, 3, 2, 1, 4)
        described = described.reshape(rows, -1)  # g, r, ib
        base = chunks[:, 1664:].reshape(tiles, segments, 8, 2).permute(0, 3, 2, 1)
        base = base.reshape(rows, segments).repeat_interleave(8, 1)
        packed = codes[:, ::2] | codes[:, 1::2] << 4
        return packed, (described & 63).flatten(), base - (described >> 6)

    def planes(self, record, device):
        """{projection: (rows, info), ("book", BookCodec's arrays), ("vector", vector_weights'
        arguments) or "source"} of one record."""
        out = {}
        for (name, raw), (part, rows, columns) in zip(record, PACK_PARTS, strict=True):
            projections = PLANES[part]
            if name == "source":
                out |= dict.fromkeys(projections, name)
                continue
            plane = torch.from_numpy(np.array(raw)).to(device)
            if name == "mxb3":
                codes, books, exponents = self.book_rows(plane, rows, columns)
                fields = codes, books.view(rows, -1), exponents
            elif name == "vq4b6":
                *fields, table = vector_rows(plane, rows, columns)
            else:
                blocks = decode_bank(plane[None], "GGML_" + name, rows, columns)[0]
                fields = (blocks.reshape(rows, -1),)
            if part == "gate_up":  # Each tile holds eight gate rows, then eight up rows.
                split = [f.view(-1, 2, 8, f.shape[-1]).unbind(1) for f in fields]
                views = [[f[half].reshape(rows // 2, -1) for f in split] for half in (0, 1)]
            else:
                views = [list(fields)]
            for projection, view in zip(projections, views, strict=True):
                if name == "mxb3":
                    out[projection] = "book", (view[0], view[1].flatten(), view[2])
                elif name == "vq4b6":
                    out[projection] = "vector", (*view, table)
                else:
                    info = SimpleNamespace(ne=(columns, len(view[0]), 1), type_name=name)
                    out[projection] = view[0].reshape(1, -1), info
        return out


class Donors:
    """Alternative encodings of single records.

    A donor directory has one GGUF per layer, its experts in the order of an ID list. An arm names a
    donor as NAME (the whole record), NAME:gate_up or NAME:down. An entry {"pack": FILE} reads the
    records of a typed pack instead, each in its own codecs. Two names need no directory:
    `source` is the checkpoint's own MXFP4 record, `mxb3` its 3-bit encoding by BookCodec.
    """

    def __init__(self, entries, arms):
        self.packs = {n: PackedArtifact(e["pack"]) for n, e in entries.items() if "pack" in e}
        entries = {name: e for name, e in entries.items() if "pack" not in e}
        self.dirs = {name: Path(e["dir"]) for name, e in entries.items()}
        self.ids = {name: json.loads(Path(e["ids"]).read_text()) for name, e in entries.items()}
        known = {"source", "mxb3", *self.dirs, *self.packs}
        used = {v for spec in arms.values() for v in spec.get("donor", {}).values()}
        self.variants = sorted(used)
        for variant in self.variants:
            name, _, planes = variant.partition(":")
            if planes not in PLANES or name not in known:
                raise ValueError(f"unknown donor {variant}")

    def planes(self, tensors, name, layer, expert, device):
        ids = self.ids[name][layer]
        slot, out = ids.index(expert), {}
        for projection, part in enumerate(EXPERTS):
            tensor = tensors.get(f"blk.{layer}.{part}")
            if tensor is None:
                continue  # An encoding of one plane pair only.
            cols, rows, count = map(int, tensor.shape[:3])
            if count != len(ids):
                raise ValueError(f"{name} layer {layer}: experts differ from the ID list")
            raw, kind = tensor.data.reshape(count, -1)[slot : slot + 1], tensor.tensor_type
            if kind.name in DEVICE_CODECS:
                info = SimpleNamespace(ne=(cols, rows, 1), type_name=kind.name)
                out[projection] = torch.from_numpy(raw.copy()).to(device), info
            else:
                block, size = gguf.GGML_QUANT_SIZES[kind]
                weight = gguf.quants.dequantize(raw.reshape(rows, cols // block * size), kind)
                out[projection] = torch.from_numpy(weight).to(device, torch.bfloat16), None
        return out

    def layer(self, layer, wanted, device):
        """{key: {projection: (rows, info)}}. Without `info` the rows are weights. The
        value of a donor without a directory is its name."""
        found, readers, decoded = {}, {}, 0
        for expert, variant in wanted:
            name, _, part = self.variants[variant].partition(":")
            keep = PLANES[part]
            if name in ("source", "mxb3"):
                found[donor_key(expert, variant)] = dict.fromkeys(keep, name)
                continue
            if name in self.packs:
                if name not in readers:
                    readers[name] = self.packs[name].experts(layer)
                planes = self.packs[name].planes(readers[name][expert], device)
                found[donor_key(expert, variant)] = {p: planes[p] for p in keep}
                continue
            if name not in readers:
                path = self.dirs[name] / f"layer-{layer:02d}.gguf"
                readers[name] = {t.name: t for t in gguf.GGUFReader(path).tensors}
            planes = self.planes(readers[name], name, layer, expert, device)
            if missing := set(keep) - planes.keys():
                raise ValueError(f"{name} layer {layer}: no plane {sorted(missing)}")
            found[donor_key(expert, variant)] = {p: planes[p] for p in keep}
            decoded += any(info is None for _, info in planes.values())
        if decoded > MAX_DECODED:
            raise ValueError(f"layer {layer}: {decoded} donor records need decoding on the CPU")
        return found


class Collector:
    """Sums over the `full` arm. Rows of a group map to class 1 when they predict a native reply."""

    def __init__(self, out, groups):
        self.out = out
        self.names = [g["name"] for g in groups]
        self.labels = {}
        for g in groups:
            size = g["prompt_length"]
            labels = np.zeros(size, bool)
            if "labels" in g:
                labels[:] = np.fromfile(g["labels"], np.uint8)[:size] != 0
            elif g["replay"]:
                labels[-1] = True
            self.labels[g["name"]] = labels
        self.workloads = {g["name"]: g["workload"] for g in groups}
        shape = (len(groups), 2, LAYERS, N)
        self.mass, self.counts = np.zeros(shape), np.zeros(shape, np.int64)
        self.importance = {}
        out.mkdir(mode=0o700)

    def generated(self, group, stream, lo, hi):
        return np.ones(hi - lo, bool) if stream else self.labels[group][lo:hi]

    def routes(self, layer, group, routes, label):
        label = torch.from_numpy(label).to(routes.x.device)
        expert = torch.repeat_interleave(
            torch.arange(N, device=label.device),
            routes.offsets.diff(),
            output_size=len(routes.order),
        )
        cell = expert + N * label[routes.order // TOP_K]
        weight = torch.zeros(2 * N, dtype=torch.float64, device=label.device)
        weight.index_add_(0, cell, routes.weights[routes.order].double())
        at = self.names.index(group)
        self.mass[at, :, layer] += weight.view(2, N).cpu().numpy()
        self.counts[at, :, layer] += torch.bincount(cell, minlength=2 * N).view(2, N).cpu().numpy()
        return label

    def sums(self, workload, device):
        return self.importance.setdefault(workload, (Importance(device), Importance(device)))

    def flush(self, layer):
        """The encoder's inputs: summed squares by (context, reply), expert and column."""
        arrays = {}
        for workload, (inputs, weighted) in self.importance.items():
            for part, name in (("gate_up", EXPERTS[0]), ("down", EXPERTS[2])):
                sums, counts = inputs.entries[f"blk.{layer}.{name}"]
                arrays[f"{workload}/{part}/in_sum2"] = sums.cpu().numpy().astype(np.float32)
                arrays[f"{workload}/{part}/counts"] = counts.cpu().numpy()
            energy, _ = weighted.entries[f"blk.{layer}.{EXPERTS[2]}"]
            arrays[f"{workload}/weighted_energy"] = energy.sum(-1).cpu().numpy()
        if arrays:
            np.savez(self.out / f"importance-{layer:02d}.npz", **arrays)
        self.importance = {}

    def finish(self):
        np.savez_compressed(
            self.out / "routes.npz",
            names=self.names,
            workloads=[self.workloads[n] for n in self.names],
            mass=self.mass,
            counts=self.counts,
        )


class Recorder(c3fwd.Recorder):
    """Keep c3fwd's result shape without its per-probe captures."""

    def __init__(self, arms, keys, capture_topk):
        if capture_topk:
            raise ValueError("this driver does not capture index selections")
        super().__init__(arms, [], capture_topk)
        self.index = {k: i for i, k in enumerate(keys)}

    def attention(self, *_):
        raise AssertionError("attention capture is off")

    def output(self, *_):
        pass


def install(arms, donors, collector):
    base_parse, base_added = c3fwd.parse_arm, c3fwd.added_at
    base_window = c3fwd.window

    def parse_arm(name):
        if name not in arms:
            return base_parse(name)
        spec = arms[name]
        donor = tuple(
            (*pairs([record])[0], donors.variants.index(source))
            for record, source in sorted(spec.get("donor", {}).items())
        )
        return Arm(
            name,
            keep=True,
            experts_q=True,
            dense_q=True,
            io_q=True,
            added=pairs(spec.get("add", ())),
            dropped=pairs(spec.get("drop", ())),
            donor=donor,
        )

    def added_at(arm, layer):
        extra = [donor_key(e, d) for at, e, d in getattr(arm, "donor", ()) if at == layer]
        return (*sorted(extra), *base_added(arm, layer))

    used = {}
    for spec in arms.values():
        for record, source in spec.get("donor", {}).items():
            layer, expert = pairs([record])[0]
            used.setdefault(layer, set()).add((expert, donors.variants.index(source)))

    class LW(c3fwd.LW):
        def __init__(self, source, quant, layer, device, decode):
            super().__init__(source, quant, layer, device, decode)
            self.donor = donors.layer(layer, sorted(used.get(layer, ())), device)
            self.books = self.importance = None
            self.encoded = {}

        def book_plane(self, projection, slots):
            """Encoded on first use and kept packed for the layer, at the source's size."""
            key = projection, int(slots)
            self.books = self.books or BookCodec(self.device)
            self.importance = self.importance or ExpertImportance(self.layer)
            if key not in self.encoded:
                data, scales = self.lazy[projection].get(slots)
                columns = self.importance.columns(projection, int(slots))
                self.encoded[key] = self.books.encode(data[0], scales[0], columns)
            return self.books.decode(*self.encoded[key])

        def promoted_expert(self, projection, slots):
            weights = super().promoted_expert(projection, slots)
            keys = {(-key - 1) % N: key for key in self.added.tolist() if key < 0}
            if keys:
                for row, expert in enumerate(slots.tolist()):
                    planes = self.donor[keys[expert]] if expert in keys else {}
                    if projection not in planes:
                        continue
                    if planes[projection] == "mxb3":
                        plane = self.book_plane(projection, slots[row : row + 1])
                    elif planes[projection] == "source":
                        plane = self.experts(projection, slots[row : row + 1], False)[0]
                    elif planes[projection][0] == "book":
                        if self.books is None:
                            self.books = BookCodec(self.device)
                        plane = self.books.decode(*planes[projection][1])
                    elif planes[projection][0] == "vector":
                        plane = vector_weights(*planes[projection][1])
                    else:
                        plane, info = planes[projection]
                        if info is not None:
                            plane = self.decode.gguf(plane, info)[0].to(torch.bfloat16)
                    weights[row] = plane.T
            return weights

    class ArmBlock(c3fwd.ArmBlock):
        def attention(self, *args):
            self.probe_rows = None
            self.importance = self.weighted = None
            return super().attention(*args)

        def route(self, y, parts):
            routes = super().route(y, parts)
            if collector is None or self.arm.name != "full":
                return routes
            segments, self.segments = self.segments, []
            groups = {s[0] for s in segments}
            if len(groups) != 1 or sum(hi - lo for *_, lo, hi in segments) != len(y):
                raise ValueError("a routed tile does not match its rows")
            (group,) = groups
            label = np.concatenate([collector.generated(*s) for s in segments])
            initial = collector.routes(self.L, group, routes, label)
            # moe_tile reads these; `attention` clears them before any dense projection sees them.
            self.importance, self.weighted = collector.sums(collector.workloads[group], y.device)
            return replace(routes, graph_input=y, base=~initial)

    def window(layer, group, block, st, pst, si, a, b, *rest):
        if collector is not None and block.arm.name == "full":
            block.segments = [*getattr(block, "segments", []), (group["name"], si, a, b)]
        return base_window(layer, group, block, st, pst, si, a, b, *rest)

    c3fwd.parse_arm, c3fwd.added_at, c3fwd.window = parse_arm, added_at, window
    c3fwd.LW, c3fwd.ArmBlock, c3fwd.Recorder = LW, ArmBlock, Recorder
    c3fwd.local_ffn = lambda *_: None
    if collector is not None:
        base_group = c3fwd.run_group
        last = collector.names[-1]

        def run_group(layer, group, *rest):
            base_group(layer, group, *rest)
            if group["name"] == last:
                collector.flush(layer)

        c3fwd.run_group = run_group


def selected_groups(rest):
    """The groups that c3fwd will run in this process, in its order."""
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--groups", default="")
    parser.add_argument("--shard", type=c3fwd.parse_shard, default=(0, 1))
    args, _ = parser.parse_known_args(rest)
    slot, count = args.shard
    plan = c3fwd.partition(c3fwd.read_groups(args.manifest, args.groups), count)
    return [g for _, g in plan[slot]], slot


def main():
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--arms-file", type=Path)
    parser.add_argument("--collect", type=Path)
    args, rest = parser.parse_known_args()
    c3fwd.RUN = c3fwd.TMPVW / "runs" / RUN
    print("pack", c3fwd.RUN.resolve(), flush=True)
    spec = json.loads(args.arms_file.read_text()) if args.arms_file else {"arms": {}}
    donors = Donors(spec.get("donors", {}), spec["arms"])
    product_encoder()  # Fail before any card work if the encoder cannot be read.
    collector = None
    if args.collect:
        groups, slot = selected_groups(rest)
        collector = Collector(args.collect.with_name(f"{args.collect.name}.shard-{slot}"), groups)
    install(spec["arms"], donors, collector)
    sys.argv[1:] = rest
    c3fwd.main()
    if collector is not None:
        collector.finish()


if __name__ == "__main__":
    main()
