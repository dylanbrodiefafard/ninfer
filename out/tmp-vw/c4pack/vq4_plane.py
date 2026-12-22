"""The VQ4B6 and VQ4B7 part of plane_encoder.py. pack.py seals it with these encoders and books, apart from
the other codecs: a change here encodes only the planes of these two formats again.

With use_factors() the gate and up matrices get the error feedback of `vq4_encode.encode`; down never does.
"""

import json

import numpy as np

from tools.artifact import vq4b6, vq4b7
from tools.convert.deepseek_v4_1_flash import profiles as p
from tools.convert.deepseek_v4_1_flash import typed_decomp as td
from tools.convert.deepseek_v4_1_flash import vq4_encode

BOOKS = {"vq4b6": vq4b6.BOOKS, "vq4b7": vq4b7.BOOKS}  # Stored at the end of each plane.
# {layer: read-only mapping of its factor}, and the (layer, expert) records that stay without feedback.
# Set before the workers fork, so that they share the pages.
FACTORS, PLAIN = {}, set()


def use_factors(directory, plain, layers, sha256):
    """Turn on the feedback for ``layers`` with DIRECTORY/Lnn.npy, checked against its SHA256SUMS
    by ``sha256(path)``.
    ``plain`` is None or a JSON list of "layer:expert". Returns what decides the bytes: checksums and
    records only, because the receipts must not name the private files."""
    rows = [line.split() for line in (directory / "SHA256SUMS").read_text().splitlines()]
    known = {name.lstrip("*"): digest for digest, name in rows}
    FACTORS.clear()
    PLAIN.clear()
    checksums = {}
    for layer in range(td.LAYERS):
        name = f"L{layer:02d}.npy"
        checksums[str(layer)] = known[name]
        if layer not in layers:
            continue
        if sha256(directory / name) != known[name]:
            raise ValueError(f"the factor of layer {layer} differs from its checksum")
        FACTORS[layer] = np.load(directory / name, mmap_mode="r")
    for record in json.loads(plain.read_text()) if plain else ():
        layer, expert = map(int, record.split(":"))
        PLAIN.add((layer, expert))
    records = sorted(f"{layer}:{expert}" for layer, expert in PLAIN)
    return {"factors": checksums, "plain": records}


def segments(worker, layer, source, matrix, codec, weight, importance):  # noqa: ARG001
    """uint8 [rows, K / 256, segment bytes] of one matrix."""
    feedback = FACTORS and matrix != "w2" and (layer, source) not in PLAIN
    factor = FACTORS[layer] if feedback else None
    return vq4_encode.encode(weight, importance, p.CODECS[codec].format, threads=1, factor=factor)
