"""The VQ4B6 part of plane_encoder.py. pack.py seals it with the VQ4B6 encoder and books, apart from the
other codecs: a change here encodes only the VQ4B6 planes again."""

from tools.artifact import vq4b6
from tools.convert.deepseek_v4_1_flash import vq4_encode

BOOKS = vq4b6.BOOKS  # Stored at the end of each plane.


def segments(weight, importance):
    """uint8 [rows, K / 256, 57] of one matrix."""
    return vq4_encode.encode(weight, importance, threads=1)
