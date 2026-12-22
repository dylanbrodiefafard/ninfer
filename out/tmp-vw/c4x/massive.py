"""CPU check: do the 56 experts at source precision keep their massive activations in 3 bits?

Runs the whole model on the CPU over two short synthetic sequences that carry known massive activations
(the first token, a leading newline, and two positions of the thinking prefix), with these arms:

  full      the source model
  full56    the source model with only the 56 experts in MXB3

After every layer it keeps each row's largest residual, with its channel and sign, and all residuals of
channel 2455. For each of the 56 it also evaluates both codecs on the inputs that `full` gives it, on
every row routed to it, so that its own error is separate from what earlier layers did. Every expert's largest
output weights on that channel are compared as well, for those that no row here reaches.

usage: massive.py LIST.json OUT.json    LIST names the experts under `mxfp4` (see arms.py final)
"""

import json
import sys
from dataclasses import replace
from pathlib import Path

import forward
import numpy as np
import torch

c3fwd = forward.c3fwd
ref = c3fwd.ref
CHANNEL = 2455
SEQS = Path("/home/battlefront/ai/deepseek-1214-calib/private/c3-massive-screen-171204/seqs")
SEQUENCES = {"prefix": ("seq-00.u32", 16), "newline": ("seq-05.u32", 11)}


def output(x, weight, planes):
    """The routed contribution of one expert, as moe_group computes it for `full`."""
    gate, up, down = planes
    hidden = ref.swiglu(c3fwd.mm(x, gate.T), c3fwd.mm(x, up.T), torch.tanh) * weight[:, None]
    return c3fwd.mm(ref_act(hidden), down.T).float()


def decode_source(exact):
    """The reference's MXFP4 decoder, ten times as fast on the CPU; its first result is compared with `exact`."""
    e2m1 = np.array([0, 0.5, 1, 1.5, 2, 3, 4, 6, 0, -0.5, -1, -1.5, -2, -3, -4, -6], np.float32)
    byte = np.arange(256)
    pairs = np.stack((e2m1[byte & 15], e2m1[byte >> 4]), 1).copy().view(np.uint64)[:, 0]
    checked = []

    def decode(self, data, scales):
        rows = pairs[data.numpy()].view(np.float32)
        factor = np.ldexp(np.float32(1), scales.numpy().astype(np.int32) - 127)
        groups = rows.reshape(*factor.shape, 32) * factor[..., None]
        out = torch.from_numpy(groups.reshape(rows.shape)).to(torch.bfloat16)
        if not checked:
            checked.append(torch.equal(out, exact(self, data, scales).to(torch.bfloat16)))
            if not checked[0]:
                raise ValueError("the fast MXFP4 decoder differs from the reference")
        return out

    return decode


def ref_act(x):
    return x.to(torch.bfloat16)


def main():
    plan, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
    records = forward.pairs(plan["mxfp4"])
    donor = dict.fromkeys(plan["mxfp4"], "mxb3")
    everything = [f"{x}:{e}" for x in range(forward.LAYERS) for e in range(forward.N)]
    arms = {"full56": {"add": everything, "donor": donor}}
    groups = [
        {
            "name": name,
            "prompt": str(SEQS / file),
            "prompt_length": size,
            "replay": False,
            "continuations": [],
            "probes": [],
        }
        for name, (file, size) in SEQUENCES.items()
    ]
    manifest = out.with_suffix(".manifest.json")
    manifest.write_text(json.dumps({"groups": groups}))
    c3fwd.RUN = c3fwd.TMPVW / "runs" / forward.RUN
    forward.install(arms, forward.Donors({}, arms), None)

    parse = c3fwd.parse_arm
    c3fwd.parse_arm = lambda name: (
        replace(parse(name), dense_q=False, io_q=False) if name == "full56" else parse(name)
    )
    routed = []

    class ArmBlock(c3fwd.ArmBlock):
        def route(self, y, parts):
            routes = super().route(y, parts)
            if self.arm.name == "full":
                routed.append(routes)
            return routes

    class LW(c3fwd.LW):
        def experts(self, projection, slots, quantized):
            """No arm reads the pack's 1-2-bit experts."""
            if not quantized:
                return super().experts(projection, slots, False)
            rows, columns = (5120, 2304) if projection == 2 else (2304, 5120)
            return torch.zeros((len(slots), rows, columns), dtype=torch.bfloat16)

    # Unpacking a layer's whole bank takes minutes on the CPU, and no arm uses it.
    c3fwd.PackedWeights.experts = lambda *_: None
    c3fwd.base.ExpertDecode.mxfp4 = decode_source(c3fwd.base.ExpertDecode.mxfp4)
    c3fwd.ArmBlock, c3fwd.LW = ArmBlock, LW
    base_group = c3fwd.run_group
    result = {"rows": [], "experts": [], "weights": []}

    def run_group(layer, group, arm_list, blocks, state, *rest):
        routed.clear()
        base_group(layer, group, arm_list, blocks, state, *rest)
        for arm in arm_list:
            x = state[(arm.name, group["name"], 0)].X.float().reshape(-1, ref.HC * ref.DIM)
            peak, at = x.abs().max(1)
            entry = {
                "layer": layer,
                "sequence": group["name"],
                "arm": arm.name,
                "peak": x.gather(1, at[:, None])[:, 0].tolist(),
                "stream": (at // ref.DIM).tolist(),
                "channel": (at % ref.DIM).tolist(),
                "sink": x.view(-1, ref.HC, ref.DIM)[..., CHANNEL].tolist(),
            }
            assert len(peak) == group["prompt_length"]
            result["rows"].append(entry)
        bank = blocks["full"].bank
        first = group["name"] == groups[0]["name"]
        for expert in (e for x, e in records if x == layer):
            slot = torch.tensor([expert])
            source = [bank.experts(p, slot, False)[0].to(torch.bfloat16) for p in range(3)]
            book = [bank.book_plane(p, slot) for p in range(3)]
            if first:
                a, b = source[2][CHANNEL].float(), book[2][CHANNEL].float()
                top = a.abs() == a.abs().max()
                result["weights"].append(
                    {
                        "record": f"{layer}:{expert}",
                        "largest": float(a.abs().max()),
                        "ties": int(top.sum()),
                        "worst_relative_error": float(((b - a).abs() / a.abs())[top].max()),
                        "sum_ratio": float((b * a.sign())[top].sum() / a[top].abs().sum()),
                    }
                )
            for routes in routed:
                lo, hi = routes.offsets[expert : expert + 2].tolist()
                if lo == hi:
                    continue
                index = routes.order[lo:hi]
                row, weight = index // ref.TOP_K, routes.weights[index]
                a, b = (output(routes.x[row], weight, planes) for planes in (source, book))
                top = a.abs().argmax(1)
                for i in range(len(row)):
                    result["experts"].append(
                        {
                            "record": f"{layer}:{expert}",
                            "sequence": group["name"],
                            "row": int(row[i]),
                            "weight": float(weight[i]),
                            "channel": int(top[i]),
                            "same_channel": bool(b[i].abs().argmax() == top[i]),
                            "source": float(a[i, top[i]]),
                            "book": float(b[i, top[i]]),
                            "sink": [float(a[i, CHANNEL]), float(b[i, CHANNEL])],
                            "relative_error": float((b[i] - a[i]).norm() / a[i].norm()),
                        }
                    )
        out.write_text(json.dumps(result))

    c3fwd.run_group = run_group
    c3fwd.REPEAT = False  # `routed` already holds the tile's routes.
    c3fwd.head = lambda *_: None
    names = "full,full56"
    sys.argv[1:] = ["--device", "cpu", "--manifest", str(manifest), "--arms", names,
                    "--out", str(out.with_suffix(".forward.json"))]  # fmt: skip
    np.seterr(all="raise")
    c3fwd.main()


if __name__ == "__main__":
    main()
