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
import vq4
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


def parts(variant):
    """[(name, projections)] of a donor: NAME, NAME:gate_up, NAME:down, or GATE_UP+DOWN for two names."""
    first, plus, second = variant.partition("+")
    if plus:
        return [(first, PLANES["gate_up"]), (second, PLANES["down"])]
    name, _, planes = variant.partition(":")
    return [(name, PLANES[planes])]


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


class Donors:
    """Alternative encodings of single records.

    A donor directory has one GGUF per layer, its experts in the order of an ID list. An arm names a
    donor as NAME (the whole record), NAME:gate_up or NAME:down, or as GATE_UP+DOWN with a NAME for each. Two names need no directory:
    An entry without `ids` is a directory of vq4.py's files. `source` is the checkpoint's own MXFP4 record, `mxb3` its 3-bit encoding by BookCodec.
    """

    def __init__(self, entries, arms):
        self.dirs = {name: Path(e["dir"]) for name, e in entries.items()}
        self.ids = {
            n: json.loads(Path(e["ids"]).read_text()) for n, e in entries.items() if "ids" in e
        }
        used = {v for spec in arms.values() for v in spec.get("donor", {}).values()}
        self.variants = sorted(used)
        for variant in self.variants:
            if ":" in variant and ("+" in variant or variant.partition(":")[2] not in PLANES):
                raise ValueError(f"unknown donor {variant}")
            for name, _ in parts(variant):
                if name not in ("source", "mxb3") and name not in self.dirs:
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
        value of a donor without a directory is its name, that of a VQ4B6 plane a vq4.Plane."""
        found, readers, decoded = {}, {}, 0
        for expert, variant in wanted:
            record = found[donor_key(expert, variant)] = {}
            for name, keep in parts(self.variants[variant]):
                if name in ("source", "mxb3"):
                    record.update(dict.fromkeys(keep, name))
                    continue
                if name not in self.ids:
                    planes = vq4.read(self.dirs[name], layer, expert, device)
                    if missing := set(keep) - planes.keys():
                        raise ValueError(
                            f"{name} expert {layer}:{expert}: no plane {sorted(missing)}"
                        )
                    record.update({p: planes[p] for p in keep})
                    continue
                if name not in readers:
                    path = self.dirs[name] / f"layer-{layer:02d}.gguf"
                    readers[name] = {t.name: t for t in gguf.GGUFReader(path).tensors}
                planes = self.planes(readers[name], name, layer, expert, device)
                if missing := set(keep) - planes.keys():
                    raise ValueError(f"{name} layer {layer}: no plane {sorted(missing)}")
                record.update({p: planes[p] for p in keep})
                decoded += any(planes[p][1] is None for p in keep)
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


def checksum(data):
    return int(data.view(torch.int32).sum(dtype=torch.int64))


def checked_upload(host, device, label):
    """A blocking copy whose sum is compared with the host's, repeated once if they differ."""
    want = checksum(host)
    for _ in range(2):
        out = host.to(device)
        if checksum(out) == want:
            return out
        print(f"{label}: the copy on {device} differs from the host's", flush=True)
    raise OSError(f"{label}: two copies to {device} differ from the host's")


STAGED_BYTES = 1 << 16  # Smaller copies stay asynchronous: the reference makes thousands of them.


def wait_for_large_copies():
    """Make a large copy from ordinary host memory wait, also where `non_blocking` is asked for.

    The reference frees that memory as soon as the call returns. Neither CUDA nor ROCm documents that the card has read
    it by then. On both, copies of 4 KB to 256 MB were safe in copy_test.py (2026-12-22, ROCm 10.0), so this is a guard.
    """
    move = torch.Tensor.to

    def to(tensor, *args, **options):
        if (
            options.get("non_blocking")
            and tensor.device.type == "cpu"
            and tensor.nbytes > STAGED_BYTES
        ):
            options["non_blocking"] = tensor.is_pinned()
        return move(tensor, *args, **options)

    torch.Tensor.to = to


def packed_bank(self, obj, device):
    """PackedWeights._decode_bank with a checked copy."""
    count, rows, columns = obj.shape
    with self.artifact.payload(obj) as raw:
        host = torch.from_numpy(np.frombuffer(raw, np.uint8).copy()).view(count, -1)
    return decode_bank(checked_upload(host, device, obj.name), obj.format, rows, columns)


def install(arms, donors, collector):
    wait_for_large_copies()
    c3fwd.PackedWeights._decode_bank = packed_bank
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
            if self.books is None:
                self.books, self.importance = BookCodec(self.device), ExpertImportance(self.layer)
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
                    elif isinstance(planes[projection], vq4.Plane):
                        plane = planes[projection].weights()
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
