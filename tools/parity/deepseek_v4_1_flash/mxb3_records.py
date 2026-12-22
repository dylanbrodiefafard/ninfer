"""Encode eight real experts as MXB3/MXB3 records for `ninfer_iq_clamped_experts_test --mxb3-records`.

The output is the records back to back (gate|up plane, then down plane, 14,515,200 bytes each). Each
stored plane is decoded again and its relative squared error against the source printed, so a wrong
source tensor, importance row or layout shows before any device run. CPU only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import gguf
import numpy as np

from tools.convert.deepseek_v4_1_flash.inventory import HIDDEN, INTERMEDIATE
from tools.convert.deepseek_v4_1_flash.pack_1214 import Source
from tools.convert.deepseek_v4_1_flash.pack_1214_delta import encode_mxb3_planes, native_plane
from tools.reference.deepseek_v4_1_flash.ninfer_decode import PLANE_DECODERS

SHAPES = {"gate_up": (2 * INTERMEDIATE, HIDDEN), "down": (HIDDEN, INTERMEDIATE)}


def relative_error(plane, native, part):
    rows, k = SHAPES[part]
    got = PLANE_DECODERS["MXB3_BOOK64"](np.frombuffer(plane, np.uint8), rows, k)
    want = PLANE_DECODERS["MXFP4_E2M1"](np.frombuffer(native, np.uint8), rows, k)
    return float(
        np.square(got - want, dtype=np.float64).sum() / np.square(want, dtype=np.float64).sum()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True, help="1214 checkpoint directory")
    parser.add_argument(
        "--collection", type=Path, required=True, help="sealed collection worker directory"
    )
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--experts",
        nargs=8,
        default=["1:85", "9:263", "15:355", "18:147", "22:121", "27:98", "33:143", "38:24"],
        metavar="LAYER:ID",
    )
    args = parser.parse_args()
    source = Source(args.source)
    reader = gguf.GGUFReader(args.collection / "imatrix-llama-collector.gguf")
    keep = json.loads((args.collection / "extras.receipt.json").read_text())["kept_experts"]
    with args.output.open("xb") as output:
        for name in args.experts:
            layer, expert = map(int, name.split(":"))
            for part in SHAPES:
                (plane,) = encode_mxb3_planes(source, reader, layer, keep[layer], [expert], part)
                output.write(plane)
                error = relative_error(plane, native_plane(source, layer, expert, part), part)
                print(f"{name} {part}: relative squared error {error:.5f}", flush=True)


if __name__ == "__main__":
    main()
