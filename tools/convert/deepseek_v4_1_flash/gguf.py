"""GGUF v3 reader for the DeepSeek-V4.1-Flash GSQ-RCO Coder conversion.

Self-contained (no gguf-py import): it parses each shard's metadata and tensor index and serves
tensor bytes from read-only memory maps, so the converter streams one tensor or expert slice at a
time. GGUF v3 is little-endian: magic "GGUF", u32 version, u64 tensor count, u64 metadata count,
the metadata pairs, the tensor infos (name, u32 rank, u64 ne[rank], u32 ggml type, u64 offset from
the data section), padding to `general.alignment` (32 when absent), then the data section; `ne[0]`
is the contiguous dimension.
"""

from __future__ import annotations

import itertools
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

# ggml type id -> (name, block bytes, block elements) for every type the Coder shards hold.
GGML_TYPES = {
    0: ("F32", 4, 1),
    8: ("Q8_0", 34, 32),
    13: ("Q5_K", 176, 256),
    16: ("IQ2_XXS", 66, 256),
    17: ("IQ2_XS", 74, 256),
    20: ("IQ4_NL", 18, 32),
    29: ("IQ1_M", 56, 256),
    30: ("BF16", 2, 1),
}

_SCALARS = {
    0: "<B",
    1: "<b",
    2: "<H",
    3: "<h",
    4: "<I",
    5: "<i",
    6: "<f",
    7: "<?",
    10: "<Q",
    11: "<q",
    12: "<d",
}
_ARRAY_DTYPES = {
    0: "<u1",
    1: "<i1",
    2: "<u2",
    3: "<i2",
    4: "<u4",
    5: "<i4",
    6: "<f4",
    10: "<u8",
    11: "<i8",
    12: "<f8",
}
_STRING, _ARRAY = 8, 9


class GgufError(ValueError):
    """A shard does not satisfy the GGUF v3 structure the converter relies on."""


@dataclass(frozen=True, slots=True)
class GgufTensor:
    name: str
    type_name: str
    ne: tuple[int, ...]
    shard: int
    file_offset: int  # absolute byte offset of the data in its shard
    nbytes: int


class _Cursor:
    def __init__(self, buffer: mmap.mmap, path: Path):
        self.buffer, self.path, self.pos = buffer, path, 0

    def take(self, fmt: str):
        size = struct.calcsize(fmt)
        if self.pos + size > len(self.buffer):
            raise GgufError(f"{self.path}: header runs past the end of the file")
        (value,) = struct.unpack_from(fmt, self.buffer, self.pos)
        self.pos += size
        return value

    def string(self) -> str:
        n = self.take("<Q")
        if self.pos + n > len(self.buffer):
            raise GgufError(f"{self.path}: string runs past the end of the file")
        raw = bytes(self.buffer[self.pos : self.pos + n])
        self.pos += n
        return raw.decode("utf-8")

    def value(self, vtype: int):
        if vtype in _SCALARS:
            return self.take(_SCALARS[vtype])
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            etype, count = self.take("<I"), self.take("<Q")
            if etype in _ARRAY_DTYPES:
                dtype = np.dtype(_ARRAY_DTYPES[etype])
                end = self.pos + count * dtype.itemsize
                if end > len(self.buffer):
                    raise GgufError(f"{self.path}: array runs past the end of the file")
                array = np.frombuffer(self.buffer, dtype=dtype, count=count, offset=self.pos).copy()
                self.pos = end
                return array
            return [self.value(etype) for _ in range(count)]
        raise GgufError(f"{self.path}: unknown metadata value type {vtype}")


@dataclass(frozen=True, slots=True)
class GgufShard:
    path: Path
    metadata: dict
    tensors: tuple[GgufTensor, ...]
    file_bytes: int


def read_shard(path: Path, index: int) -> GgufShard:
    with path.open("rb") as f:
        buffer = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        if buffer[:4] != b"GGUF":
            raise GgufError(f"{path}: not a GGUF file")
        cursor = _Cursor(buffer, path)
        cursor.pos = 4
        if (version := cursor.take("<I")) != 3:
            raise GgufError(f"{path}: GGUF version {version}, expected 3")
        n_tensors, n_kv = cursor.take("<Q"), cursor.take("<Q")
        metadata = {}
        for _ in range(n_kv):
            key = cursor.string()
            if key in metadata:
                raise GgufError(f"{path}: duplicate metadata key {key}")
            metadata[key] = cursor.value(cursor.take("<I"))
        infos = []
        for _ in range(n_tensors):
            name = cursor.string()
            rank = cursor.take("<I")
            ne = tuple(cursor.take("<Q") for _ in range(rank))
            infos.append((name, ne, cursor.take("<I"), cursor.take("<Q")))
        alignment = int(metadata.get("general.alignment", 32))
        data_start = -(-cursor.pos // alignment) * alignment
        file_bytes = len(buffer)
    finally:
        buffer.close()
    tensors = []
    for name, ne, ggml_type, offset in infos:
        if ggml_type not in GGML_TYPES:
            raise GgufError(f"{name}: ggml type {ggml_type} is not a Coder type")
        type_name, block_bytes, block_elems = GGML_TYPES[ggml_type]
        if not ne or any(d <= 0 for d in ne) or ne[0] % block_elems or offset % alignment:
            raise GgufError(f"{name}: invalid shape {ne} or offset {offset} for {type_name}")
        elems = int(np.prod(ne, dtype=np.int64))
        nbytes = elems // block_elems * block_bytes
        start = data_start + offset
        if start + nbytes > file_bytes:
            raise GgufError(f"{name}: data runs past the end of {path}")
        tensors.append(GgufTensor(name, type_name, ne, index, start, nbytes))
    return GgufShard(path, metadata, tuple(tensors), file_bytes)


class GgufModel:
    """An ordered split model (or its text prefix), indexed by tensor name."""

    def __init__(self, paths: list[Path], *, split_count: int | None = None):
        split_count = len(paths) if split_count is None else split_count
        self.shards = [read_shard(path, index) for index, path in enumerate(paths)]
        self.tensors: dict[str, GgufTensor] = {}
        for index, shard in enumerate(self.shards):
            if (
                int(shard.metadata.get("split.no", -1)) != index
                or int(shard.metadata.get("split.count", -1)) != split_count
            ):
                raise GgufError(f"{shard.path}: split.no/split.count do not name shard {index}")
            spans = sorted((t.file_offset, t.file_offset + t.nbytes, t.name) for t in shard.tensors)
            for (_, end, left), (start, _, right) in itertools.pairwise(spans):
                if start < end:
                    raise GgufError(f"{shard.path}: tensors {left} and {right} overlap")
            for tensor in shard.tensors:
                if tensor.name in self.tensors:
                    raise GgufError(f"duplicate tensor {tensor.name}")
                self.tensors[tensor.name] = tensor
        self._maps: dict[int, np.memmap] = {}

    def metadata(self, shard: int) -> dict:
        return self.shards[shard].metadata

    def raw(self, name: str, start: int = 0, nbytes: int | None = None) -> np.ndarray:
        """A read-only uint8 view of `nbytes` bytes of tensor `name` from byte `start`."""
        tensor = self.tensors[name]
        nbytes = tensor.nbytes - start if nbytes is None else nbytes
        if start < 0 or nbytes < 0 or start + nbytes > tensor.nbytes:
            raise IndexError(f"{name}: byte range [{start}, {start + nbytes}) out of bounds")
        if tensor.shard not in self._maps:
            self._maps[tensor.shard] = np.memmap(self.shards[tensor.shard].path, np.uint8, "r")
        base = tensor.file_offset + start
        return self._maps[tensor.shard][base : base + nbytes]


def coder_shard_paths(gguf_dir: Path) -> list[Path]:
    """Shards 1-5 of the IQ2_XXS build and the shared Engram shard 6 of the local download."""
    stem = "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-{:05d}-of-00006.gguf"
    paths = [gguf_dir / stem.format(i) for i in range(1, 6)]
    sixth = gguf_dir / stem.format(6)
    paths.append(sixth if sixth.exists() else gguf_dir / "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf")
    return paths
