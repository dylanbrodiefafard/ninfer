"""Single-record policies for the ATTR §2.4 layer-streamed held-out replay."""

import argparse
import importlib.util
import math
import os
import sys
from collections import defaultdict
from contextlib import ExitStack
from dataclasses import dataclass, replace
from pathlib import Path
from types import SimpleNamespace

import addback
import gguf
import numpy as np
import receipts as R
import tokenizers
import torch

from tools.artifact.container import Artifact
from tools.convert.deepseek_v4_1_flash.profiles import DECOMP, layer_prefix, native_ids

B = addback.B
S = addback.S
core = addback.core
BASE = B.TMPVW / "runs/max-max-1214-protected-03"
CONTROL = B.TMPVW / "runs/max-max-1214-protected-03u4n"


@dataclass(frozen=True)
class Edit:
    layer: int
    expert: int
    mode: str

    def __str__(self):
        return f"{self.layer}:{self.expert}:{self.mode}"


def comparisons(layer, expert, *modes):
    return {f"l{layer}e{expert}_{mode}": Edit(layer, expert, mode) for mode in modes}


UNITS = {
    "codec": comparisons(38, 215, "xs_down", "native") | comparisons(37, 16, "xs", "native"),
    "promote-18": comparisons(18, 307, "admit_native"),
    "promote-19": comparisons(19, 237, "admit_native"),
    "protect": comparisons(15, 77, "drop")
    | comparisons(14, 98, "drop")
    | comparisons(12, 132, "drop"),
    "downstream-ablation": comparisons(38, 215, "gate_up", "down", "native")
    | comparisons(37, 16, "gate_up", "down", "native"),
}


def iq_planes(stream, edit, ids):
    """Verify before mapping; copy only selected projections from that same open file."""
    before = R.stamp(os.fstat(stream.fileno()))
    digest, _ = R.snapshot(stream)
    R.require(digest == R.IQ_DIGESTS[edit.layer], "IQ donor sidecar SHA-256 mismatch")
    tensors = {t.name: t for t in gguf.GGUFReader(R.fd_path(stream)).tensors}
    slot, count = ids.index(edit.expert), len(ids)
    parts = {"down": (2304, 5120)}
    if edit.mode == "xs":
        parts |= {"gate": (5120, 2304), "up": (5120, 2304)}
    planes, slices = {}, {}
    for part, (cols, rows) in parts.items():
        name = f"blk.{edit.layer}.ffn_{part}_exps.weight"
        tensor = tensors[name]
        R.require(
            tensor.tensor_type.name == "IQ2_XS" and tuple(tensor.shape) == (cols, rows, count, 1),
            f"{name}: unexpected donor codec or geometry",
        )
        raw = tensor.data.reshape(count, rows, cols // 256 * 74)[slot].copy()
        planes[part] = raw, (cols, rows)
        slices[part] = {"tensor": name, "shape": [cols, rows], "sha256": R.sha(raw)}
    R.require_fd(stream, before)
    return planes, {"sha256": digest, "ids": ids, "slot": slot, "codec": "IQ2_XS", "slices": slices}


@dataclass
class Policy(core.Policy):
    edit: Edit | None = None

    def kind(self, expert):
        if self.edit and expert == self.edit.expert:
            return self.edit.mode
        return super().kind(expert)


class RecordArm(addback.Arm):
    def __init__(self, name, edit):
        super().__init__(name, mods=[str(edit)])
        self.edit = edit

    @property
    def branch(self):
        return self.edit.layer

    def policy(self, model, layer):
        policy = model.packed_policy(layer)
        edit = self.edit
        if layer != edit.layer:
            return policy
        if edit.mode == "drop":
            return replace(policy, allowed=policy.allowed - {edit.expert})
        if edit.mode == "admit_native":
            return replace(
                policy, allowed=policy.allowed | {edit.expert}, src_experts={edit.expert}
            )
        if edit.mode == "native":
            return replace(policy, src_experts={edit.expert})
        return Policy(allowed=policy.allowed, natives=policy.natives, edit=edit)


class Bank(B.Bank):
    def __init__(self, model, layer):
        super().__init__(model, layer)
        self.controls = {}
        for record, planes in model.iq_controls.items():
            if record[0] == layer:
                self.controls[record[1]] = {
                    part: (torch.from_numpy(raw).to(self.device), shape)
                    for part, (raw, shape) in planes.items()
                }

    def expert(self, expert, kind):
        if kind in ("gate_up", "down"):
            source = super().expert(expert, "src")
            packed = super().expert(expert, "iq")
            return (*source[:2], packed[2]) if kind == "gate_up" else (*packed[:2], source[2])
        if kind in ("xs", "xs_down"):
            planes = self.controls[expert]

            def decode(part):
                raw, shape = planes[part]
                info = SimpleNamespace(ne=shape, type_name="IQ2_XS")
                return self.decode.gguf(raw.unsqueeze(0), info)[0].to(torch.bfloat16).T

            gate, up = (
                (decode("gate"), decode("up")) if kind == "xs" else super().expert(expert, "iq")[:2]
            )
            return gate, up, decode("down")
        return super().expert(expert, kind)


class SourceFiles(B.base.ReadFiles):
    def __init__(self, binding):
        super().__init__()
        self.entries = binding["files"]

    def fileno(self, path):
        fd = super().fileno(path)
        R.require_fd(self.files[path], self.entries[path.name]["canonical_stat"])
        return fd

    def verify(self):
        for path, stream in self.files.items():
            R.require_fd(stream, self.entries[path.name]["canonical_stat"])


class Source(B.base.Source):
    def __init__(self, files, index):
        self.directory, self.files = B.SOURCE, files
        self.index, self.headers = index, {}


class Model(B.Model):
    def __init__(self, device, stack, artifact, keep, natives, source, index, controls):
        # The inherited model's path-based constructor would reopen the sealed inputs.
        ExitStack.__init__(self)
        self.device = device
        self.files = stack.enter_context(SourceFiles(source))
        self.source = Source(self.files, index)
        tokenizer = B.SOURCE / "tokenizer.json"
        self.files.fileno(tokenizer)
        token_map, _ = B.build_compressed_token_map(R.fd_path(self.files.files[tokenizer]))
        self.constants = B.derive_constants(np.asarray(token_map, dtype=np.int64))
        self.artifact, self.keep, self.natives = artifact, [sorted(k) for k in keep], natives
        self.quant = B.PackedWeights(artifact, self.source, self.keep, DECOMP)
        self.decode = B.ExpertDecode(device)
        self.pages = B.base.PageReads(self, B.base.Timing(device), 1 << 30, ())
        self.iq_controls = controls

    def bank(self, layer):
        return Bank(self, layer)


def open_pack(stack, run, binding):
    stream = stack.enter_context((run / "step2/superset.ninfer").open("rb"))
    R.require_fd(stream, binding["artifact"])
    stack.callback(R.require_fd, stream, binding["artifact"])
    return stack.enter_context(Artifact.open(R.fd_path(stream)))


def panel(stack, work):
    private = next(p for p in work.parents if p.name == "private")
    _, archive = R.read(work / "inputs/archive-seal.json")
    reference_sha, reference = R.read(
        private / "attr-20261219-175116/holdout/addback.json", archive["reference"]
    )
    manifest = Path(reference["manifest"]).resolve(strict=True)
    R.require(
        manifest.is_relative_to(private)
        and Path(reference["run"]).resolve() == BASE.resolve()
        and reference["metrics"] == ["tc", "eos"]
        and reference["layers"] == B.ref.N_LAYERS
        and not reference["labels"]
        and reference["max_tokens"] is None,
        "reference is not the complete ATTR W0 served replay",
    )
    stream = stack.enter_context(manifest.open("rb"))
    before = R.stamp(os.fstat(stream.fileno()))
    manifest_sha, _ = R.snapshot(stream)
    R.require(manifest_sha == archive["manifest"], "manifest does not match archived comparators")
    sessions_sha, selection = R.read(work / "inputs/sessions.txt", parse=False)
    sessions = set(selection.decode().strip().split(","))
    names = [name for name in reference["values"] if name.split("-")[0] in sessions]
    seqs = S.load(names, manifest=R.fd_path(stream))
    R.require_fd(stream, before)
    R.require(
        len(sessions) == 8 and sum(len(s.probes) for s in seqs) == 204,
        "reference is not the ATTR held-out split",
    )
    rows, sealed_seqs = [], []
    for s in seqs:
        path = Path(s.path).resolve(strict=True)
        R.require(path.is_relative_to(private), "held-out input is outside private/")
        stream = stack.enter_context(path.open("rb"))
        before = R.stamp(os.fstat(stream.fileno()))
        digest, _ = R.snapshot(stream)
        stack.callback(R.require_fd, stream, before)
        sealed = replace(s, path=str(R.fd_path(stream)))
        ids = sealed.ids()
        for p in s.probes:
            R.require(
                s.replay_start <= p["pos"] < s.length - 1 and ids[p["pos"] + 1] == p["target"],
                "held-out probe does not match its next token",
            )
        for arm in ("full", "noise"):
            R.require(
                np.shape(reference["values"][s.name][arm]["terms"]) == (len(s.probes), 3),
                "reference terms do not match held-out rows",
            )
        rows.append(
            dict(name=s.name, length=s.length, start=s.replay_start, probes=s.probes, sha256=digest)
        )
        sealed_seqs.append(sealed)
    R.require(
        R.sha(R.encode([(r["name"], r["sha256"]) for r in rows])) == archive["tokens"],
        "token sidecars do not match archived comparators",
    )
    return (
        reference,
        sealed_seqs,
        dict(reference=reference_sha, manifest=manifest_sha, sessions=sessions_sha, rows=rows),
    )


def interventions(stack, edits, keep, natives, base, w0):
    binding, controls, codecs = {}, {}, {}
    for edit in edits.values():
        layer, expert, mode = edit.layer, edit.expert, edit.mode
        present = expert in keep[layer]
        R.require(
            present != (mode == "admit_native")
            and (mode in ("drop", "admit_native") or expert not in natives[layer]),
            f"{edit}: intervention would not match W0 membership/codec",
        )
        if not present:
            codec = ["pruned", "pruned"]
        elif expert in natives[layer]:
            codec = ["MXFP4", "MXFP4"]
        else:
            # The unmarked replay bank decodes core and extra planes with the layer codec.
            prefix = layer_prefix(layer) + "routed_experts/"
            codec = [base.find(prefix + part).format for part in ("gate_up", "down")]
        codecs[f"{layer}:{expert}"] = codec
        if mode.startswith("xs"):
            expected = (
                ["GGML_IQ2_XS", "GGML_IQ2_XXS"]
                if mode == "xs_down"
                else ["GGML_IQ2_XXS", "GGML_IQ1_M"]
            )
            R.require(codec == expected, f"{edit}: W0 codec pair differs from the planned contrast")
            if not binding:
                pack, _, swap = R.pack(CONTROL, w0)
                R.require(
                    swap["inputs"]["payload-source-receipt.json"] == R.SOURCE_SHA,
                    "IQ donor source differs from the replay source",
                )
                donor = open_pack(stack, CONTROL, pack)
                binding = {"pack": pack, "controls": {}}
            ids = native_ids(donor, layer, DECOMP)
            path = CONTROL / f"step2/iq2-control/layer-{layer:02d}.gguf"
            with path.open("rb") as stream:
                planes, receipt = iq_planes(stream, edit, ids)
            binding["controls"][str(edit)] = receipt
            controls[layer, expert] = planes
    return binding, controls, codecs


def replay(model, reference, seqs, edits, receipt):
    arms = [addback.Arm("null", mods=["null"], null=True)]
    arms.extend(RecordArm(name, edit) for name, edit in edits.items())
    specs = ["tc", "eos"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    args = SimpleNamespace(layers=B.ref.N_LAYERS, chunk=4096)
    values = addback.run(model, seqs, arms, specs, args, print)
    model.files.verify()
    # Full and perturbed-Full are invariant comparators from this exact W0 replay panel.
    # The packed base and independent packed null are replayed for every unit.
    for seq, scores in values.items():
        scores.update({arm: reference["values"][seq][arm] for arm in ("full", "noise")})
    return {
        "receipt": receipt,
        "arms": [a.name for a in arms] + ["full", "noise"],
        "values": values,
    }


def contrasts(doc, edits, column):
    """Paired absolute-gap contrasts in nats/probe, bootstrapped by session as in ATTR."""
    sessions = defaultdict(list)
    for name, arms in doc["values"].items():
        sessions[name.split("-")[0]].append(arms)
    names = [*doc["arms"], "base"]
    sums, counts = [], []
    for blocks in sessions.values():
        logp = {
            arm: np.concatenate([np.asarray(b[arm]["terms"])[:, column] for b in blocks])
            for arm in names
        }
        full, base, null = (logp[a] for a in ("full", "base", "null"))
        sums.append([np.abs(logp[a] - full).sum() for a in names] + [np.abs(null - base).sum()])
        counts.append(len(full))
    sums, counts = np.array(sums), np.array(counts)
    draws = np.random.default_rng(0).integers(len(counts), size=(2000, len(counts)))
    means = sums.sum(axis=0) / counts.sum()
    boots = sums[draws].sum(axis=1) / counts[draws].sum(axis=1)[:, None]

    def pair(weights):
        vector = np.array([weights.get(a, 0) for a in names] + [0])
        return {
            "mean": float(means @ vector),
            "ci90": (np.percentile(boots @ vector, [5, 95])).tolist(),
        }

    floor = float(means[-1])
    result = {"null_floor": floor, "gain_vs_w0": {a: pair({"base": 1, a: -1}) for a in edits}}
    for arm, edit in edits.items():
        prefix = arm.removesuffix(edit.mode)
        if edit.mode.startswith("xs"):
            native = prefix + "native"
            penalty = pair({arm: 1, native: -1})
            result[arm] = {
                "iq_minus_native_gap": penalty,
                "native_gain_resolved": result["gain_vs_w0"][native]["ci90"][0] > floor,
                "iq_gain_resolved": result["gain_vs_w0"][arm]["ci90"][0] > floor,
                "iq_loss_within_floor": penalty["ci90"][1] <= floor,
            }
        elif edit.mode in ("gate_up", "down"):
            result[arm] = {"plane_minus_native_gap": pair({arm: 1, prefix + "native": -1})}
            if edit.mode == "gate_up":
                result[prefix + "interaction_gain"] = pair(
                    {
                        prefix + "native": -1,
                        arm: 1,
                        prefix + "down": 1,
                        "base": -1,
                    }
                )
    return result


def summary(doc, column, analyze):
    """ATTR holdout recovery for rows/tc and rows/eos, in the sealed row order."""
    names = ["base", *doc["arms"]]
    seq = np.array(
        [
            name.split("-")[0]
            for name, values in doc["values"].items()
            for _ in values["base"]["terms"]
        ]
    )
    lp = {
        arm: np.concatenate(
            [np.asarray(v[arm]["terms"])[:, column] for v in doc["values"].values()]
        )
        for arm in names
    }
    full = lp["full"]
    gw, gn = abs(lp["base"] - full), abs(lp["noise"] - full)
    entry = dict(
        n=len(seq),
        contexts=len(set(seq)),
        w0_abs_gap=float(gw.mean()),
        noise_abs_gap=float(gn.mean()),
        null_vs_w0_abs=float(abs(lp["null"] - lp["base"]).mean()),
    )
    sel = np.ones(len(seq), bool)

    def finite(value):
        return None if math.isnan(value) else value

    for arm in names:
        if arm not in ("base", "full", "noise"):
            gap = abs(lp[arm] - full)
            net, ci = analyze.net_recovery(gw, gap, gn, seq, sel)
            entry[arm] = dict(
                abs_gap=float(gap.mean()),
                net_vs_w0=finite(net),
                ci90=[finite(bound) for bound in ci],
            )
    return entry


def smoke():
    """Compile and run the replay's compiled kernels against their eager CPU results.

    This runs in its own process, so its compiled graphs never enter the measured replay.
    """
    device = torch.device("cuda")
    compiled, eager = B.ExpertDecode(device), B.ExpertDecode(torch.device("cpu"))
    rng = torch.Generator().manual_seed(0)
    for rows, cols in ((2304, 5120), (5120, 2304)):
        data = torch.randint(256, (1, rows, cols // 2), dtype=torch.uint8, generator=rng)
        scales = torch.randint(100, 140, (1, rows, cols // 32), dtype=torch.uint8, generator=rng)
        actual = compiled.mxfp4(data.to(device), scales.to(device)).cpu()
        R.require(torch.equal(actual, eager.mxfp4(data, scales)), "compiled MXFP4 decode differs")
    queries, heads, keys = 32, B.ref.INDEX_HEADS, 4096
    inputs = (
        torch.randn((queries, heads, keys), generator=rng),
        torch.randn((queries, heads), generator=rng),
        torch.arange(keys)[None],
        torch.arange(keys - queries, keys)[:, None],
    )
    actual = compiled.index_scores(*(value.to(device) for value in inputs)).cpu()
    expected = eager.index_scores(*inputs)
    R.require(
        torch.allclose(actual, expected, rtol=1e-5, atol=1e-5), "compiled index scores differ"
    )
    print("smoke: compiled kernels match")


def main(commits, sources):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("units", nargs="+", choices=tuple(UNITS))
    args = parser.parse_args()
    if not args.check and len(args.units) != 1:
        parser.error("run one unit at a time through launch.sh")
    if args.smoke:
        smoke()
        return
    work = Path(os.environ["PI_WORKER_ROOT"]) / "c4exp"
    helper = work / "inputs/analyze.py"
    spec = importlib.util.spec_from_file_location("analyze", helper)
    analyze = importlib.util.module_from_spec(spec)
    exec(compile(sources.read(helper), str(helper), "exec"), analyze.__dict__)
    runtime = dict(
        python=sys.version,
        torch=torch.__version__,
        numpy=np.__version__,
        tokenizers=tokenizers.__version__,
        cuda=torch.version.cuda,
    )
    unit = args.units[0]
    with ExitStack() as stack:
        reference, seqs, panel_binding = panel(stack, work)
        w0, keep, _ = R.pack(BASE)
        base = open_pack(stack, BASE, w0)
        natives = [frozenset(native_ids(base, layer, DECOMP)) for layer in range(B.ref.N_LAYERS)]
        R.require(
            sum(map(len, keep)) == 9363 and sum(map(len, natives)) == 223,
            "unexpected W0 keep or native counts",
        )
        source, index = R.source_inputs(B.SOURCE, R.SOURCE_SHA)
        common = dict(
            panel=panel_binding,
            w0=w0,
            source=source,
            geometry=dict(metrics=["tc", "eos"], layers=B.ref.N_LAYERS, chunk=4096),
        )
        for name in args.units:
            donor, controls, codecs = interventions(stack, UNITS[name], keep, natives, base, w0)
        if args.check:
            return
        digests = sources.digests()
        common["implementation"] = dict(commits=commits, files=digests, runtime=runtime)
        edits = UNITS[unit]
        receipt = dict(
            run=common,
            unit=unit,
            arms=[[name, str(edit)] for name, edit in edits.items()],
            w0_codecs=codecs,
            iq_donor=donor,
        )
        directory = work / "results" / unit / R.sha(R.encode(receipt))
        raw_sha, doc, complete = R.load_result(directory, receipt)
        if doc is None:
            model = Model(torch.device("cuda"), stack, base, keep, natives, source, index, controls)
            doc = replay(model, reference, seqs, edits, receipt)
    R.require(sources.digests() == digests, "unbound project import during forward")
    if complete:
        print(f"{unit}: complete, verified skip")
        return
    if raw_sha is None:
        directory.mkdir(parents=True, exist_ok=True)
        R.publish(directory / "addback.json", doc)
        raw_sha, doc, _ = R.load_result(directory, receipt)
    metrics = {
        metric: {"attr": summary(doc, i, analyze), "paired_nats_per_row": contrasts(doc, edits, i)}
        for i, metric in enumerate(("rows/tc", "rows/eos"))
    }
    R.require(sources.digests() == digests, "unbound project import during reporting")
    R.publish(directory / "report.json", dict(receipt=receipt, raw_sha256=raw_sha, metrics=metrics))
    print(f"{unit}: complete")
