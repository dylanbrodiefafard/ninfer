"""Encode eight real experts in one book-coded format, `mxb3` or `vq4b6` in both planes, for
`ninfer_iq_clamped_experts_test --mxb3-records` or `--vq4b6-records`.

The output is a header of 32 bytes, "CODEC records REVISION" and a line feed padded with zeros, then the
records back to back, each its gate|up plane, then its down plane. Each
stored plane is decoded again and its relative squared error against the source printed, so a wrong
source tensor, importance row or layout shows before any device run. CPU only.
"""

from __future__ import annotations

import argparse
import json
from functools import partial
from pathlib import Path

import gguf
import numpy as np

from tools.convert.deepseek_v4_1_flash.inventory import HIDDEN, INTERMEDIATE
from tools.convert.deepseek_v4_1_flash.pack_1214 import Source
from tools.convert.deepseek_v4_1_flash.pack_1214_delta import (
    encode_mxb3_planes,
    encode_vq4_planes,
    native_plane,
)
from tools.reference.deepseek_v4_1_flash.ninfer_decode import PLANE_DECODERS

SHAPES = {"gate_up": (2 * INTERMEDIATE, HIDDEN), "down": (HIDDEN, INTERMEDIATE)}


# Format, revision and encoder. The revision, equal to the test's, rises when the meaning of stored bytes
# changes, so the test refuses records of an older definition.
CODECS = {
    "mxb3": ("MXB3_BOOK64", 1, encode_mxb3_planes),
    "vq4b6": (
        "VQ4B6_BOOK32",
        2,
        partial(encode_vq4_planes, format_name="VQ4B6_BOOK32", threads=4),
    ),
    "vq4b7": (
        "VQ4B7_BOOK16",
        1,
        partial(encode_vq4_planes, format_name="VQ4B7_BOOK16", threads=4),
    ),
}
HEADER_BYTES = 32


def relative_error(plane, native, part, format_name):
    rows, k = SHAPES[part]
    got = PLANE_DECODERS[format_name](np.frombuffer(plane, np.uint8), rows, k)
    want = PLANE_DECODERS["MXFP4_E2M1"](np.frombuffer(native, np.uint8), rows, k)
    return float(
        np.square(got - want, dtype=np.float64).sum() / np.square(want, dtype=np.float64).sum()
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--codec", choices=CODECS, required=True)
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
    format_name, revision, encode = CODECS[args.codec]
    source = Source(args.source)
    reader = gguf.GGUFReader(args.collection / "imatrix-llama-collector.gguf")
    keep = json.loads((args.collection / "extras.receipt.json").read_text())["kept_experts"]
    with args.output.open("xb") as output:
        output.write(f"{args.codec} records {revision}\n".encode().ljust(HEADER_BYTES, b"\0"))
        for name in args.experts:
            layer, expert = map(int, name.split(":"))
            for part in SHAPES:
                (plane,) = encode(source, reader, layer, keep[layer], [expert], part)
                output.write(plane)
                error = relative_error(
                    plane, native_plane(source, layer, expert, part), part, format_name
                )
                print(f"{name} {part}: relative squared error {error:.5f}", flush=True)


if __name__ == "__main__":
    main()
