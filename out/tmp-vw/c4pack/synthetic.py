"""A pack with a real expert list and patterned planes, to check loading and placement on the CPU.

Every stored plane repeats 32 bytes that name its record, part and codec, so a plane read from a
wrong place has a wrong digest. The dense model comes from a hollow copy of the base: objects above
64 MB are file holes. The pack answers no question about numerics or quality. Lists that need MXB3
or MXFP4 planes in place of cal1 experts, layers below 192 experts and removed cal1 experts are
covered as far as the list has them.

usage: synthetic.py --list FILE --base FILE --out NEW_DIRECTORY [--inventory separate|shared]
Then: ninfer_deepseek_v4_1_flash_expert_load_real_test OUT/superset.ninfer OUT/receipt.json
"""

import argparse
import hashlib
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from mixcodec_synthetic import hollow
from pack import INVENTORIES, SOURCE

from tools.artifact.container import Artifact
from tools.convert.deepseek_v4_1_flash import typed_decomp as td
from tools.convert.deepseek_v4_1_flash.pack_1214 import Source
from tools.convert.deepseek_v4_1_flash.pack_1214_delta import router_payload


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--list", type=Path, required=True)
    parser.add_argument("--base", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--inventory", choices=tuple(INVENTORIES), default="separate")
    args = parser.parse_args()
    args.out.mkdir(mode=0o700, parents=True)
    selection = td.parse_selection(args.list.read_bytes())
    source = Source(SOURCE)
    records = [
        {str(expert): {"new": list(pair)} for expert, pair in chosen.items()}
        for chosen in selection
    ]

    def planes(layer, pair, ids, part):
        codec = pair[td.PARTS.index(part)]
        for expert in ids:
            name = hashlib.sha256(f"{layer}:{expert}:{part}:{codec}".encode()).digest()
            data = name * (td.plane_bytes(codec, part) // len(name))
            records[layer][str(expert)][part] = {"sha256": hashlib.sha256(data).hexdigest()}
            yield data

    hollow(args.base, args.out / "base.ninfer", {})
    with Artifact.open(args.out / "base.ninfer") as base:
        td.assemble(
            base,
            args.out / "superset.ninfer",
            selection,
            INVENTORIES[args.inventory],
            router_rows=lambda *row: router_payload(source, *row).tobytes(),
            planes=planes,
        )
    receipt = {"layers": [{"layer": i, "records": r} for i, r in enumerate(records)]}
    (args.out / "receipt.json").write_text(json.dumps(receipt))
    widths = [len(chosen) for chosen in selection]
    print(
        f"{sum(widths)} experts, {min(widths)}-{max(widths)} a layer,"
        f" {sum(map(td.routed_bytes, selection)):,} routed bytes"
    )


if __name__ == "__main__":
    main()
