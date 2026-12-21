"""Canonical 1214 payload reads bound to the local incarnation in the calibration audit."""

import hashlib
import json
import mmap
import os
import struct
from pathlib import Path

import numpy as np
from gguf.utility import LocalTensor, LocalTensorRange

from tools.convert.deepseek_v4_1_flash.pack_1214 import Source

INDEX = "model.safetensors.index.json"


def file_identity(stat):
    return [stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns]


def stable_metadata(path, digest):
    with path.open("rb") as stream:
        before = file_identity(os.fstat(stream.fileno()))
        data = stream.read()
        if before != file_identity(os.fstat(stream.fileno())):
            raise ValueError(f"{path}: changed during read")
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"{path}: differs from the audited metadata")
    return data, before


def snapshot_source(audit, root, snapshot):
    """Snapshot audited metadata and identify every shard without streaming its payload."""
    root = root.resolve(strict=True)
    if audit["invocation"]["source"] != str(root):
        raise ValueError("expected the canonical audited source")
    snapshot.mkdir(mode=0o700)
    files = {}
    for name, digest in audit["checkpoint"].items():
        rel = Path(name)
        path = root / rel
        if rel.is_absolute() or ".." in rel.parts or audit["bindings"][str(path)] != digest:
            raise ValueError(f"{name}: invalid checkpoint metadata binding")
        data, files[name] = stable_metadata(path, digest)
        target = snapshot / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    index = json.loads((snapshot / INDEX).read_bytes())["weight_map"]
    shards = {}
    for name in set(index.values()):
        if Path(name).name != name or not name.endswith(".safetensors"):
            raise ValueError(f"{name}: invalid checkpoint shard name")
        identity = audit["bindings"][str(root / name)]
        if not isinstance(identity, list) or len(identity) != 5:
            raise ValueError(f"{name}: expected an audited shard incarnation")
        shards[name] = identity
    check_source(root, files | shards)
    return shards, files


def check_source(root, identities):
    for name, identity in identities.items():
        if file_identity((root / name).stat()) != identity:
            raise ValueError(f"{root / name}: differs from the audited checkpoint incarnation")


class ShardTensor(LocalTensor):
    """Copy-on-write tensor bytes backed by the descriptor selected by the audit."""

    def __init__(self, path, mapping, payload, meta):
        begin, end = meta["data_offsets"]
        if not 0 <= begin <= end <= len(mapping) - payload:
            raise ValueError(f"{path}: invalid safetensors range")
        super().__init__(
            meta["dtype"],
            tuple(meta["shape"]),
            LocalTensorRange(path, payload + begin, end - begin),
        )
        self.mapping = mapping

    def mmap_bytes(self):
        span = self.data_range
        return np.frombuffer(self.mapping, np.uint8, span.size, span.offset)


class AuditedSource(Source):
    """Use private metadata and map only canonical shard descriptors matching the audit."""

    def __init__(self, root, snapshot, shards):
        super().__init__(snapshot)
        self.root = root
        self.shards = shards

    def descriptor(self, name):
        shard = self.index[name]
        if shard not in self.headers:
            path = self.root / shard
            with path.open("rb") as stream:
                fd = stream.fileno()
                if file_identity(os.fstat(fd)) != self.shards[shard]:
                    raise ValueError(f"{path}: opened shard differs from the audited incarnation")
                data = mmap.mmap(fd, 0, access=mmap.ACCESS_COPY)
            (length,) = struct.unpack_from("<Q", data)
            payload = 8 + length
            if payload > len(data):
                raise ValueError(f"{path}: truncated safetensors header")
            self.headers[shard] = {
                key: ShardTensor(path, data, payload, meta)
                for key, meta in json.loads(data[8:payload]).items()
                if key != "__metadata__"
            }
        return self.headers[shard][name]
