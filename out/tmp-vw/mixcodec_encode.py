"""Stage a CPU-only candidate 4 approval skeleton from a reviewed W0-relative pair map."""

import argparse
import hashlib
import json
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

import gguf
import torch
from mixcodec_inputs import binding
from mixcodec_qual import load, require, sha, stamp, write

from tools.artifact.container import Artifact
from tools.convert.deepseek_v4_1_flash import mixed_decomp as mix
from tools.convert.deepseek_v4_1_flash import profiles as p
from tools.convert.deepseek_v4_1_flash.pack_1214 import LLAMA, PIN, Source
from tools.convert.deepseek_v4_1_flash.pack_1214_delta import (
    IMATRIX,
    MAX_PRIOR_ROWS,
    MAX_RECIPE,
    encode_iq_planes,
    native_plane,
    require_cal1_quantizer,
    router_payload,
)

PARTS = ("gate_up", "down")
BATCH_RECORDS = 8


def collection_inputs(root, sealed, *, need_importance):
    """Bind collector provenance to W0, opening the imatrix only for new IQ planes."""
    root = root.resolve(strict=True)
    receipt = root / "worker/extras.receipt.json"
    imatrix = root / IMATRIX
    audit = load(root / "manifest-audit-result.json")
    receipt_bytes = receipt.read_bytes()
    collection = json.loads(receipt_bytes)
    bindings = audit["bindings"]
    require(
        root.name == f"max-profile-{sealed['campaign']}"
        and bindings[str(receipt)] == hashlib.sha256(receipt_bytes).hexdigest()
        and collection["recipe"] == MAX_RECIPE
        and collection["checkpoint"] == "1214"
        and all(
            collection[key] == sealed[key]
            for key in ("freeze_sha256", "native_sha256", "imatrix_sha256")
        )
        and bindings[str(imatrix)] == sealed["imatrix_sha256"]
        and audit["invocation"]["source"] == collection["source"],
        "collection receipt does not match the audited W0 adoption",
    )
    if not need_importance:
        return collection, None, None
    imatrix_stamp = stamp(imatrix)
    require(sha(imatrix) == sealed["imatrix_sha256"], "W0 collector imatrix digest mismatch")
    reader = gguf.GGUFReader(imatrix)
    require(
        reader.fields["general.architecture"].contents() == "imatrix"
        and reader.fields["imatrix.datasets"].contents() == [MAX_RECIPE]
        and reader.fields["imatrix.chunk_count"].contents() == 1
        and reader.fields["imatrix.chunk_size"].contents() == collection["imatrix_rows"],
        "unexpected W0 collector imatrix metadata",
    )
    return collection, reader, imatrix_stamp


def requests(w0, changes, protected, ceiling):
    """Resolve the same selections as the packer; return only bytes it will ask us for."""
    donors = []
    encodes = defaultdict(list)
    restored = []
    total = 0
    for layer, core in enumerate(p.core_keep(w0)):
        active, old = mix._w0_records(w0, layer, core)
        delta = {source: choice for (index, source), choice in changes.items() if index == layer}
        selected = mix._resolve(
            layer, core, old, delta, {source for index, source in protected if index == layer}
        )
        total += sum(map(mix._record_size, selected.values()))
        core_slots = {source: slot for slot, source in enumerate(core)}
        inherited = p.default_pair(layer)
        for source in sorted(delta.keys() & selected.keys()):
            pair = selected[source]
            if source not in active:
                restored.append((layer, source))
            if source in core_slots and pair == inherited:
                continue  # This row references cal1 directly, without a bucket.
            previous = old.get(source)
            for projection, (part, codec) in enumerate(zip(PARTS, pair, strict=True)):
                if previous is not None and previous.pair[projection] == codec:
                    continue  # The packer copies this W0 plane directly.
                if source in core_slots and inherited[projection] == codec:
                    core_plane = mix.FileRecord(
                        inherited, p.layer_prefix(layer) + "routed_experts/", core_slots[source]
                    )
                    donors.append((layer, source, part, codec, core_plane))
                else:
                    encodes[layer, part, codec].append(source)
    require(total <= ceiling, f"mixed decomp payload {total} exceeds campaign ceiling {ceiling}")
    return donors, encodes, restored


def store(root, name, data):
    path = root / name
    with path.open("xb") as stream:
        stream.write(data)
    return {"path": name, "sha256": hashlib.sha256(data).hexdigest()}


def populate(args, output, w0, audited, pair_map, work, donors, encodes, restored):
    planes = {}
    recipes = {}
    router_rows = {}
    collection = audited["w0_collection"]
    needs_iq = any(codec != "mxfp4" for _, _, codec in encodes)
    if encodes or restored:
        collector, reader, imatrix_stamp = collection_inputs(
            args.collection, collection, need_importance=needs_iq
        )
        source = Source(Path(collector["source"]))

    def plane(layer, expert, part, codec, data, donor):
        key = f"{layer}:{expert}:{part}:{codec}"
        require(len(data) == mix.plane_bytes(codec, part), f"incorrect plane size: {key}")
        # The codec identity binds the sealed inputs; the donor records the actual path that
        # produced the bytes, including inherited cal1 planes that were never refit.
        recipe = recipes.setdefault(
            codec,
            "mxfp4-source-lossless:iq-lane-tiles-v1"
            if codec == "mxfp4"
            else f"cal1-or-{MAX_RECIPE}+{MAX_PRIOR_ROWS}:{PIN}:{collection['imatrix_sha256']}:iq-lane-tiles-v1:{codec}",
        )
        planes[key] = store(output, f"planes/{layer}-{expert}-{part}-{codec}.bin", data) | {
            "donor": donor,
            "recipe": recipe,
        }

    for layer, expert, part, codec, record in donors:
        data, origin = mix._read_plane(w0, record, part, mix.plane_bytes(codec, part))
        plane(
            layer,
            expert,
            part,
            codec,
            data,
            {
                "kind": "inherited-cal1",
                "seal": audited["w0_sha256"],
                **origin,
            },
        )
    if needs_iq:
        require_cal1_quantizer(args.quantizer)
        torch.set_num_threads(args.threads)
    for (layer, part, codec), ids in sorted(encodes.items()):
        if codec == "mxfp4":
            for expert in ids:
                plane(
                    layer,
                    expert,
                    part,
                    codec,
                    native_plane(source, layer, expert, part),
                    {
                        "kind": "source-mxfp4",
                        "checkpoint": str(source.directory),
                    },
                )
            continue
        for start in range(0, len(ids), BATCH_RECORDS):
            batch = ids[start : start + BATCH_RECORDS]
            with tempfile.TemporaryDirectory(dir=work) as scratch:
                data = encode_iq_planes(
                    args,
                    source,
                    reader,
                    layer,
                    collector["kept_experts"][layer],
                    batch,
                    part,
                    codec,
                    Path(scratch),
                    work / "metadata.gguf",
                )
                for expert, payload in zip(batch, data, strict=True):
                    plane(
                        layer,
                        expert,
                        part,
                        codec,
                        payload,
                        {
                            "kind": "cal1-cpu-quantizer",
                            "checkpoint": str(source.directory),
                            "imatrix_sha256": collector["imatrix_sha256"],
                            "importance": MAX_RECIPE,
                            "prior_rows": MAX_PRIOR_ROWS,
                        },
                    )
    for layer, expert in restored:
        for part in ("gate", "bias"):
            key = f"{layer}:{expert}:{part}"
            data = router_payload(source, layer, [expert], part, 1).tobytes()
            router_rows[key] = store(output, f"router/{layer}-{expert}-{part}.bin", data)
    if needs_iq:
        require(
            imatrix_stamp == stamp(args.collection / IMATRIX), "collector changed during encode"
        )
    return {
        "w0_sha256": audited["w0_sha256"],
        "collection": collection,
        "pair_map": pair_map,
        "planes": planes,
        "recipes": recipes,
        "router_rows": router_rows,
        "checkpoint_audit": None,
        "collection_audit": None,
        "encoder_audit": None,
        "selection_review": None,
    }


def encode(args):
    w0_path, protected, freeze, audited = binding(args.w0)
    w0_stamp = stamp(w0_path)
    # Parse the exact bytes the manifest will name, not a second read of the caller's path.
    with tempfile.TemporaryDirectory(prefix="mixcodec-encode-") as scratch:
        work = Path(scratch)
        pair_map = work / "pair-map.json"
        pair_map.write_bytes(args.pair_map.read_bytes())
        changes = mix.read_pair_map(pair_map)
        require(changes, "candidate selection is empty")
        with Artifact.open(w0_path) as w0:
            donors, encodes, restored = requests(w0, changes, protected, freeze["durable_bytes"])
            args.out.mkdir(mode=0o700, parents=True)
            try:
                (args.out / "planes").mkdir()
                (args.out / "router").mkdir()
                identity = store(args.out, pair_map.name, pair_map.read_bytes())
                approval = populate(
                    args, args.out, w0, audited, identity, work, donors, encodes, restored
                )
                require(w0_stamp == stamp(w0_path), "W0 changed during encode")
                write(args.out / "approval.json", approval)
            except BaseException:
                shutil.rmtree(args.out)
                raise
    print(f"Staged {len(approval['planes'])} planes in {args.out / 'approval.json'} (not approved)")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--w0", type=Path, required=True, help="sealed 03n campaign directory")
    parser.add_argument("--collection", type=Path, required=True, help="W0's adopted 02 collection")
    parser.add_argument("--pair-map", type=Path, required=True)
    parser.add_argument(
        "--out", type=Path, required=True, help="create-only approval bundle directory"
    )
    parser.add_argument("--threads", type=int, choices=range(1, 9), default=8)
    parser.set_defaults(quantizer=LLAMA / "build-cpu/bin/llama-quantize")
    encode(parser.parse_args())


if __name__ == "__main__":
    main()
