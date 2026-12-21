"""Single-record policies for the ATTR §2.4 layer-streamed held-out replay."""

import argparse
import importlib
import json
import os
import sys
from collections import defaultdict
from contextlib import redirect_stdout
from dataclasses import dataclass, replace
from io import StringIO
from pathlib import Path
from types import SimpleNamespace

import addback
import gguf
import numpy as np
import torch

from tools.artifact.container import Artifact
from tools.convert.deepseek_v4_1_flash.profiles import DECOMP, native_ids

B = addback.B
S = addback.S
core = addback.core
BASE = B.TMPVW / "runs/max-max-1214-protected-03"
CONTROL = B.TMPVW / "runs/max-max-1214-protected-03u4n/step2"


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
    "pm11": comparisons(38, 215, "gate_up", "down", "native")
    | comparisons(37, 16, "gate_up", "down", "native"),
}


def load_json(path):
    return json.loads(path.read_text())


def publish(path, value):
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(value, allow_nan=False) + "\n")
    temporary.replace(path)


def iq_planes(edit, slot, count):
    """Map the existing B diagnostic encoder output in the artifact's native slot order."""
    path = CONTROL / f"iq2-control/layer-{edit.layer:02d}.gguf"
    tensors = {t.name: t for t in gguf.GGUFReader(path).tensors}
    parts = {"down": (2304, 5120)}
    if edit.mode == "xs":
        parts |= {"gate": (5120, 2304), "up": (5120, 2304)}
    for part, (cols, rows) in parts.items():
        tensor = tensors[f"blk.{edit.layer}.ffn_{part}_exps.weight"]
        if tensor.tensor_type.name != "IQ2_XS" or tuple(tensor.shape) != (cols, rows, count, 1):
            raise ValueError(f"{path.name}: unexpected {part} codec or geometry")
        yield part, tensor.data.reshape(count, rows, cols // 256 * 74)[slot], (cols, rows)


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
        for record, (edit, slot, count) in model.iq_controls.items():
            if record[0] == layer:
                self.controls[record[1]] = {
                    part: (torch.from_numpy(raw.copy()).to(self.device), shape)
                    for part, raw, shape in iq_planes(edit, slot, count)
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


class Model(B.Model):
    def bank(self, layer):
        return Bank(self, layer)


def inputs(work, units):
    private = next(p for p in work.parents if p.name == "private")
    reference = load_json(private / "attr-20261219-175116/holdout/addback.json")
    manifest = Path(reference["manifest"])
    if (
        not manifest.resolve().is_relative_to(private)
        or Path(reference["run"]).resolve() != BASE.resolve()
        or reference["metrics"] != ["tc", "eos"]
        or reference["layers"] != B.ref.N_LAYERS
        or reference["labels"]
        or reference["max_tokens"] is not None
    ):
        raise ValueError("reference is not the complete ATTR W0 served replay")
    sessions = set((work / "inputs/sessions.txt").read_text().strip().split(","))
    names = [name for name in reference["values"] if name.split("-")[0] in sessions]
    seqs = S.load(names, manifest=manifest)
    if len(sessions) != 8 or sum(len(s.probes) for s in seqs) != 204:
        raise ValueError("reference is not the ATTR held-out split")
    for s in seqs:
        if (
            not Path(s.path).resolve().is_relative_to(private)
            or Path(s.path).stat().st_size < 4 * s.length
        ):
            raise ValueError("held-out token input missing or truncated")
        for arm in ("full", "noise"):
            if np.shape(reference["values"][s.name][arm]["terms"]) != (len(s.probes), 3):
                raise ValueError("reference terms do not match held-out rows")
    if not (B.SOURCE / "model.safetensors.index.json").is_file():
        raise ValueError("source checkpoint index is missing")
    keep = B.read_keep(BASE / "step1/keep.json", max_experts=320)
    controls = {}
    with Artifact.open(BASE / "step2/superset.ninfer") as base:
        natives = [set(native_ids(base, layer, DECOMP)) for layer in range(B.ref.N_LAYERS)]
        if sum(map(len, keep)) != 9363 or sum(map(len, natives)) != 223:
            raise ValueError("unexpected W0 keep or native counts")
        for unit in units:
            for edit in UNITS[unit].values():
                layer, expert, mode = edit.layer, edit.expert, edit.mode
                present = expert in keep[layer]
                if present == (mode == "admit_native") or (
                    mode not in ("drop", "admit_native") and expert in natives[layer]
                ):
                    raise ValueError(f"{edit}: intervention would not match W0 membership/codec")
                if mode.startswith("xs"):
                    with Artifact.open(CONTROL / "superset.ninfer") as donor:
                        ids = tuple(native_ids(donor, layer, DECOMP))
                    control = (edit, ids.index(expert), len(ids))
                    tuple(iq_planes(*control))  # Validate GGUF headers without decoding weights.
                    controls[layer, expert] = control
    return reference, manifest, seqs, controls


def replay(reference, manifest, seqs, controls, edits, directory):
    arms = [addback.Arm("null", mods=["null"], null=True)]
    arms.extend(RecordArm(name, edit) for name, edit in edits.items())
    specs = ["tc", "eos"]
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    with Model(torch.device("cuda"), run=BASE) as model:
        model.iq_controls = controls
        args = SimpleNamespace(layers=B.ref.N_LAYERS, chunk=4096)
        values = addback.run(model, seqs, arms, specs, args, print)
    # Full and perturbed-Full are invariant comparators from this exact W0 replay panel.
    # The packed base and independent packed null are replayed for every unit.
    for seq, scores in values.items():
        scores.update({arm: reference["values"][seq][arm] for arm in ("full", "noise")})
    publish(
        directory / "addback.json",
        {
            "metrics": specs,
            "arms": [a.name for a in arms] + ["full", "noise"],
            "mods": {a.name: a.mods for a in arms},
            "layers": args.layers,
            "run": str(BASE),
            "manifest": str(manifest),
            "labels": "",
            "max_tokens": None,
            "values": values,
        },
    )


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


def undefined_fraction(token):
    # ATTR's normalized recovery is undefined for nonpositive recovery headroom.
    if token == "NaN":
        return None
    raise ValueError(f"nonfinite ATTR result: {token}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true")
    parser.add_argument("units", nargs="+", choices=tuple(UNITS))
    args = parser.parse_args()
    if not args.check:
        if len(args.units) != 1:
            parser.error("run one unit at a time through launch.sh")
        os.setpriority(os.PRIO_PROCESS, 0, -5)
    work = Path(os.environ["PI_WORKER_ROOT"]) / "c4exp"
    sys.path.insert(0, str(work / "inputs"))
    importlib.import_module("analyze")  # Holdout imports the original c3fwd bootstrap helper.
    holdout = importlib.import_module("holdout")
    reference, manifest, seqs, controls = inputs(work, args.units)
    if args.check:
        return
    unit = args.units[0]
    edits = UNITS[unit]
    directory = work / "results" / unit
    raw = directory / "addback.json"
    if not raw.is_file():
        replay(reference, manifest, seqs, controls, edits, directory)
    doc = load_json(raw)
    sys.argv = [holdout.__file__, str(raw)]
    with redirect_stdout(StringIO()) as output:
        holdout.main()
    summary = json.loads(output.getvalue(), parse_constant=undefined_fraction)
    metrics = {}
    for i, metric in enumerate(("rows/tc", "rows/eos")):
        metrics[metric] = {"attr": summary[metric], "paired_nats_per_row": contrasts(doc, edits, i)}
    publish(directory / "report.json", {"unit": unit, "metrics": metrics})


if __name__ == "__main__":
    main()
