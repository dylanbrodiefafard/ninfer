"""Write the arms file that scores finished packs against 03u4n with c4x/run.sh (CPU only).

Each arm takes its experts and every encoded plane from its pack's own bytes. The list is read
from the pack and compared with the one it was built from (keep.json) and with the receipt.

The reader's weights are checked too: for the worst record of every codec and matrix, its error
against the checkpoint must be the one that pack.py verify measured with the project's decoder.

usage: score_arms.py OUT.json final=WORK [backup=WORK]   (WORK: pack.py's --work directory, verified)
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
            elif stored[0] == "vector":
                weights = forward.vector_weights(*stored[1], torch.float32).double()
            else:
                weights = decode.gguf(*stored)[0].double()
            error = float(((weights - exact) ** 2).sum() / (exact**2).sum())
            if abs(error - expected) > 1e-5 * max(expected, 1e-3):
                raise ValueError(f"{name} {layer}:{expert}: error {error}, verified as {expected}")
    print(f"the scoring reader matches the project's decoder on {len(samples)} matrices")


def pack_arm(work, name, production):
    """The donor and the arm that score one finished pack."""
    path = work / "superset.ninfer"
    pack = forward.PackedArtifact(path)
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
            codecs = [codec.lower() if codec != "source" else "mxfp4" for codec, _ in planes]
            if codecs != receipt[str(expert)]["new"]:
                raise ValueError(f"{layer}:{expert}: the pack's codecs differ from its receipt")
            donor[f"{layer}:{expert}"] = name
    arm = {
        "add": arms.names(kept & ~production.kept),
        "drop": arms.names(production.kept & ~kept),
        "donor": donor,
    }
    print(f"{name}: {int(kept.sum())} experts; {len(arm['add'])} new, {len(arm['drop'])} removed;",
          "the pack, its list and its receipt agree")  # fmt: skip
    # The digest makes run.sh score a rebuilt pack anew.
    digest = hashlib.sha256((work / "receipt.json").read_bytes()).hexdigest()
    return {"pack": str(path), "receipt_sha256": digest}, arm


def main():
    out, production = Path(sys.argv[1]), arms.Pack()
    spec = {"donors": {}, "null": False, "arms": {}}
    for item in sys.argv[2:]:
        name, work = item.split("=", 1)
        donor = f"pack-{name}"
        spec["donors"][donor], spec["arms"][name] = pack_arm(
            Path(work).resolve(strict=True), donor, production
        )
    out.write_text(json.dumps(spec))


if __name__ == "__main__":
    main()
