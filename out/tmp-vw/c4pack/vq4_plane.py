"""The VQ4B6 part of plane_encoder.py. pack.py seals it with the VQ4B6 encoder and books, apart from the
other codecs: a change here encodes only the VQ4B6 planes again."""

from tools.artifact import vq4b6
from tools.convert.deepseek_v4_1_flash import vq4_encode

BOOKS = vq4b6.BOOKS  # Stored at the end of each plane.


def segments(worker, layer, source, matrix, weight, importance):  # noqa: ARG001
    """uint8 [rows, K / 256, 57] of one matrix. An encoder that depends on the record can use the first four
    arguments, so that it needs no change in plane_encoder.py, which would encode every codec again."""
    return vq4_encode.encode(weight, importance, threads=1)
