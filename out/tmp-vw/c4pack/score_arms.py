"""Write the arms file that scores a finished pack against 03u4n with c4x/run.sh (CPU only).

The arm `final` takes its experts and every encoded plane from the pack's own bytes. The list is
read from the pack and compared with the one it was built from (keep.json) and with the receipt.

The reader's weights are checked too: for the worst record of every codec and matrix, its error
against the checkpoint must be the one that pack.py verify measured with the project's decoder.

usage: score_arms.py WORK OUT.json     (WORK is pack.py's --work directory, after verify)
then:  C4X_ROOT=DIR ARMS=NAME ./run.sh start coding ...    with OUT.json at DIR/NAME.json
"""

import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "c4x"))

import arms
import forward
import torch

MATRICES = {"w1": 0, "w3": 1, "w2": 2}


def check_reader(pack, samples):
    cpu, base = torch.device("cpu"), forward.c3fwd.base
    decode, books = base.ExpertDecode(cpu), forward.BookCodec(cpu)
    with base.ReadFiles() as files:
        source = base.Source(forward.c3fwd.SOURCE, files)
        for name, (layer, expert, expected) in samples.items():
            projection = MATRICES[name.split("/")[1]]
            exact = decode.mxfp4(
                *forward.c3fwd.LazySource(source, layer, projection, cpu).get(
                    torch.tensor([expert])
                )
            )[0].double()
            stored = pack.planes(pack.experts(layer)[expert], cpu)[projection]
            if stored == "source":
                weights = exact
            elif stored[0] == "book":
                weights = books.decode(*stored[1]).double()
            else:
                weights = decode.gguf(*stored)[0].double()
            error = float(((weights - exact) ** 2).sum() / (exact**2).sum())
            if abs(error - expected) > 1e-5 * max(expected, 1e-3):
                raise ValueError(f"{name} {layer}:{expert}: error {error}, verified as {expected}")
    print(f"the scoring reader matches the project's decoder on {len(samples)} matrices")


def main():
    work, out = Path(sys.argv[1]).resolve(strict=True), Path(sys.argv[2])
    path = work / "superset.ninfer"
    pack, production = forward.PackedArtifact(path), arms.Pack()
    keep = json.loads((work / "keep.json").read_text())["kept_experts"]
    records = json.loads((work / "receipt.json").read_text())["layers"]
    verified = json.loads(
        next(
            p for p in (work / "verified.json", work / "verified-part.json") if p.exists()
        ).read_text()
    )
    check_reader(pack, verified["worst_records"])
    kept, donor = arms.mask([[]] * arms.LAYERS), {}
    for layer in range(arms.LAYERS):
        stored = pack.experts(layer)
        receipt = records[layer]["records"]
        if list(stored) != keep[str(layer)] or list(stored) != sorted(map(int, receipt)):
            raise ValueError(f"layer {layer}: the pack, its list and its receipt differ")
        for expert, planes in stored.items():
            kept[layer, expert] = True
            codecs = [name.lower() if name != "source" else "mxfp4" for name, _ in planes]
            if codecs != receipt[str(expert)]["new"]:
                raise ValueError(f"{layer}:{expert}: the pack's codecs differ from its receipt")
            donor[f"{layer}:{expert}"] = "pack"
    spec = {
        # The digest makes run.sh score a rebuilt pack anew.
        "donors": {
            "pack": {
                "pack": str(path),
                "receipt_sha256": hashlib.sha256((work / "receipt.json").read_bytes()).hexdigest(),
            }
        },
        "null": False,
        "arms": {
            "final": {
                "add": arms.names(kept & ~production.kept),
                "drop": arms.names(production.kept & ~kept),
                "donor": donor,
            }
        },
    }
    out.write_text(json.dumps(spec))
    print(f"{int(kept.sum())} experts; {len(spec['arms']['final']['add'])} new,",
          f"{len(spec['arms']['final']['drop'])} removed; the pack, its list and its receipt agree")  # fmt: skip


if __name__ == "__main__":
    main()
