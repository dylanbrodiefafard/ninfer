"""The VQ4B6 and VQ4B7 part of plane_encoder.py. pack.py seals it with these encoders and books, apart from
the other codecs: a change here encodes only the planes of these two formats again."""

from tools.artifact import vq4b6, vq4b7
from tools.convert.deepseek_v4_1_flash import profiles as p
from tools.convert.deepseek_v4_1_flash import vq4_encode

BOOKS = {"vq4b6": vq4b6.BOOKS, "vq4b7": vq4b7.BOOKS}  # Stored at the end of each plane.


def segments(worker, layer, source, matrix, codec, weight, importance):  # noqa: ARG001
    """uint8 [rows, K / 256, segment bytes] of one matrix. An encoder that depends on the record can use the
    first four arguments, so that it needs no change in plane_encoder.py, which would encode every codec again."""
    return vq4_encode.encode(weight, importance, p.CODECS[codec].format, threads=1)
