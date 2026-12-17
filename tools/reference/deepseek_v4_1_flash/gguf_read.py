"""Self-contained GGUF v3 reader for the DeepSeek-V4.1-Flash GSQ-RCO Coder shards.

Diagnostic only: it parses the metadata and tensor index of every shard and exposes each tensor's
raw bytes as a read-only memory map, so callers stream one tensor (or one expert slice) at a time
without loading a 20 GB shard. It shares no code with gguf-py or the production converter.

Layout (GGUF v3, little-endian): magic "GGUF", u32 version, u64 tensor count, u64 metadata count,
the metadata key/value pairs, the tensor infos (name, u32 n_dims, u64 ne[n_dims], u32 ggml type,
u64 offset relative to the data section), padding to `general.alignment` (32 when absent), then the
data section. `ne[0]` is the contiguous dimension.
"""

import json
import mmap
import struct
from dataclasses import dataclass
from pathlib import Path

import numpy as np

GGUF_MAGIC = b"GGUF"
DEFAULT_ALIGNMENT = 32

# ggml type id -> (name, block bytes, block elements).
GGML_TYPES = {
    0: ("F32", 4, 1),
    1: ("F16", 2, 1),
    8: ("Q8_0", 34, 32),
    13: ("Q5_K", 176, 256),
    16: ("IQ2_XXS", 66, 256),
    17: ("IQ2_XS", 74, 256),
    20: ("IQ4_NL", 18, 32),
    26: ("I32", 4, 1),
    27: ("I64", 8, 1),
    28: ("F64", 8, 1),
    29: ("IQ1_M", 56, 256),
    30: ("BF16", 2, 1),
}

_SCALAR = {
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
_STRING = 8
_ARRAY = 9
_NUMPY_ARRAY = {
    0: np.uint8,
    1: np.int8,
    2: np.uint16,
    3: np.int16,
    4: np.uint32,
    5: np.int32,
    6: np.float32,
    7: np.bool_,
    10: np.uint64,
    11: np.int64,
    12: np.float64,
}


@dataclass(frozen=True)
class TensorInfo:
    name: str
    type_name: str
    ne: tuple[int, ...]
    shard: int
    data_offset_bytes: int  # absolute byte offset in the shard file
    nbytes: int

    @property
    def n_elems(self) -> int:
        n = 1
        for d in self.ne:
            n *= d
        return n


class _Cursor:
    def __init__(self, buf, pos=0):
        self.buf = buf
        self.pos = pos

    def take(self, fmt):
        size = struct.calcsize(fmt)
        (value,) = struct.unpack_from(fmt, self.buf, self.pos)
        self.pos += size
        return value

    def string(self):
        n = self.take("<Q")
        raw = bytes(self.buf[self.pos : self.pos + n])
        self.pos += n
        return raw.decode("utf-8")

    def value(self, vtype):
        if vtype in _SCALAR:
            return self.take(_SCALAR[vtype])
        if vtype == _STRING:
            return self.string()
        if vtype == _ARRAY:
            etype = self.take("<I")
            count = self.take("<Q")
            if etype in _NUMPY_ARRAY:
                dtype = np.dtype(_NUMPY_ARRAY[etype]).newbyteorder("<")
                nbytes = count * dtype.itemsize
                arr = np.frombuffer(self.buf, dtype=dtype, count=count, offset=self.pos).copy()
                self.pos += nbytes
                return arr
            return [self.value(etype) for _ in range(count)]
        raise ValueError(f"unknown GGUF metadata type {vtype}")


def _parse_header(path: Path):
    """Parse one shard's header. Returns (metadata, tensor tuples, data section start)."""
    with path.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
    try:
        if mm[:4] != GGUF_MAGIC:
            raise ValueError(f"{path}: not a GGUF file")
        cur = _Cursor(mm, 4)
        version = cur.take("<I")
        if version != 3:
            raise ValueError(f"{path}: GGUF version {version}, expected 3")
        n_tensors = cur.take("<Q")
        n_kv = cur.take("<Q")
        meta = {}
        for _ in range(n_kv):
            key = cur.string()
            meta[key] = cur.value(cur.take("<I"))
        tensors = []
        for _ in range(n_tensors):
            name = cur.string()
            n_dims = cur.take("<I")
            ne = tuple(cur.take("<Q") for _ in range(n_dims))
            ttype = cur.take("<I")
            offset = cur.take("<Q")
            tensors.append((name, ne, ttype, offset))
        alignment = int(meta.get("general.alignment", DEFAULT_ALIGNMENT))
        data_start = (cur.pos + alignment - 1) // alignment * alignment
        file_size = len(mm)
    finally:
        mm.close()
    return meta, tensors, data_start, alignment, file_size


class GGUFModel:
    """All or selected shards of one split GGUF model, indexed by tensor name.

    Tensor bytes are served from read-only memory maps. For a partial split, `split_indices`
    lists each supplied path's original zero-based index, and `split_count` is the full count.
    """

    def __init__(self, shards, *, split_indices=None, split_count=None):
        self.paths = [Path(p).resolve(strict=True) for p in shards]
        slots = range(len(self.paths)) if split_indices is None else split_indices
        count = len(self.paths) if split_count is None else split_count
        self.metadata: dict = {}
        self.tensors: dict[str, TensorInfo] = {}
        self._maps: list[np.memmap | None] = [None] * len(self.paths)
        for index, (path, slot) in enumerate(zip(self.paths, slots, strict=True)):
            meta, tensors, data_start, alignment, file_size = _parse_header(path)
            split_no = int(meta.get("split.no", 0))
            if split_no != slot:
                raise ValueError(f"{path}: split.no {split_no}, expected {slot}")
            if int(meta.get("split.count", 1)) != count:
                raise ValueError(f"{path}: expected split.count {count}")
            for key, value in meta.items():
                if key.startswith("split."):
                    continue
                self.metadata.setdefault(key, value)
            for name, ne, ttype, offset in tensors:
                if ttype not in GGML_TYPES:
                    raise ValueError(f"{name}: unsupported ggml type {ttype}")
                type_name, block_bytes, block_elems = GGML_TYPES[ttype]
                n_elems = 1
                for d in ne:
                    n_elems *= d
                if ne[0] % block_elems:
                    raise ValueError(f"{name}: ne0 {ne[0]} not a multiple of {block_elems}")
                if offset % alignment:
                    raise ValueError(f"{name}: offset {offset} not {alignment}-aligned")
                nbytes = n_elems // block_elems * block_bytes
                start = data_start + offset
                if start + nbytes > file_size:
                    raise ValueError(f"{name}: data runs past the end of {path}")
                if name in self.tensors:
                    raise ValueError(f"duplicate tensor {name}")
                self.tensors[name] = TensorInfo(name, type_name, ne, index, start, nbytes)

    def _map(self, shard: int) -> np.memmap:
        if self._maps[shard] is None:
            self._maps[shard] = np.memmap(self.paths[shard], dtype=np.uint8, mode="r")
        return self._maps[shard]

    def raw(self, name: str, start_bytes: int = 0, nbytes: int | None = None) -> np.ndarray:
        """A read-only uint8 view of `nbytes` of tensor `name` starting at `start_bytes`."""
        info = self.tensors[name]
        if nbytes is None:
            nbytes = info.nbytes - start_bytes
        if start_bytes < 0 or nbytes < 0 or start_bytes + nbytes > info.nbytes:
            raise IndexError(
                f"{name}: byte range [{start_bytes}, {start_bytes + nbytes}) out of bounds"
            )
        base = info.data_offset_bytes + start_bytes
        return self._map(info.shard)[base : base + nbytes]

    def gather(self, name: str, byte_index: np.ndarray) -> np.ndarray:
        """The bytes of tensor `name` at the given byte offsets (a scattered read, e.g. table rows)."""
        info = self.tensors[name]
        byte_index = np.asarray(byte_index, dtype=np.int64)
        if byte_index.size and (byte_index.min() < 0 or byte_index.max() >= info.nbytes):
            raise IndexError(f"{name}: gathered byte offset out of bounds")
        return np.asarray(self._map(info.shard)[info.data_offset_bytes + byte_index])

    def row_bytes(self, name: str) -> int:
        """Bytes of one ne0-long row of tensor `name`."""
        info = self.tensors[name]
        _, block_bytes, block_elems = next(v for v in GGML_TYPES.values() if v[0] == info.type_name)
        return info.ne[0] // block_elems * block_bytes


def coder_shards(gguf_dir) -> list[Path]:
    """Shard paths of the local Coder download: shards 1-5 under IQ2_XXS/ and the Engram shard 6.

    Shard 6 is shipped as `DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf` beside the IQ2_XXS directory
    (it is shared by every build); a `...-00006-of-00006.gguf` link inside IQ2_XXS/ is used when
    present.
    """
    root = Path(gguf_dir)
    stem = "IQ2_XXS/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS-{:05d}-of-00006.gguf"
    shards = [root / stem.format(i) for i in range(1, 6)]
    sixth = root / stem.format(6)
    shards.append(sixth if sixth.exists() else root / "DeepSeek-V4.1-Flash-Engram-IQ4_NL.gguf")
    return shards


def kept_experts(gguf_dir, *, dry_1214=False) -> list[list[int]]:
    """kept_experts[L][j]: the base-model expert id of GGUF expert j in layer L (provenance)."""
    path = Path(gguf_dir) / (
        "kept-experts.json"
        if dry_1214
        else "expert-selection/DeepSeek-V4.1-Flash-1017-GSQ-RCO-Coder-IQ2_XXS.kept-experts.json"
    )
    data = json.loads(path.read_text())
    table = data.get("kept_experts", data)
    return [list(map(int, table[str(layer)])) for layer in range(40)]
